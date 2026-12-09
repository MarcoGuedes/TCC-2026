"""Testes rápidos do pipeline, com imagens sintéticas (não precisam do STL-10).

Rodar:  python -m pytest -q
"""
import json

import numpy as np
import pandas as pd
import pytest

from tcc.config import CAMPOS_RECEPTIVOS, PIXELS, ConfigTreino
from tcc.dados import imagens_sinteticas
from tcc.modelos import campo_receptivo, construir_decoder, construir_encoder, construir_patchgan
from tcc.taxa import (ajustar_modelo_entropia, bits_por_imagem, bpp_sem_entropia, comprimir_jpeg,
                      desquantizar, quantizar)


@pytest.mark.parametrize("campo,mapa", [("16", 48), ("46", 6), ("94", 3)])
def test_patchgan_campo_receptivo_e_mapa(campo, mapa):
    assert campo_receptivo(CAMPOS_RECEPTIVOS[campo]) == int(campo)
    assert construir_patchgan(campo).output_shape == (None, mapa, mapa, 1)


def test_autoencoder_formatos():
    encoder, decoder = construir_encoder(64), construir_decoder(64)
    x = imagens_sinteticas(2).astype(np.float32) / 255
    z = encoder(x).numpy()
    assert z.shape == (2, 64) and z.min() >= 0 and z.max() <= 1
    assert decoder(z).shape == (2, 96, 96, 3)


def test_quantizacao_e_entropia():
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 1, (500, 32))
    q = quantizar(z)
    assert np.abs(desquantizar(q) - z).max() <= 0.5 / 255 + 1e-6
    bpp = bits_por_imagem(q, ajustar_modelo_entropia(q)) / PIXELS
    assert 0 < bpp.mean() <= bpp_sem_entropia(32) * 1.01
    constante = np.zeros((10000, 32), np.int32)        # código sem variação custa quase nada
    assert bits_por_imagem(constante, ajustar_modelo_entropia(constante)).mean() < 32


def test_jpeg_dados_menor_que_arquivo():
    jpeg = comprimir_jpeg(imagens_sinteticas(4), qualidade=50)
    assert jpeg["reconstrucoes"].shape == (4, 96, 96, 3)
    assert (jpeg["bpp"] < jpeg["bpp_total"]).all()


@pytest.mark.parametrize("modelo", ["cae", "aegan"])
def test_treino_retomada_e_avaliacao(tmp_path, modelo):
    from tcc.avaliacao import Avaliador, avaliar_execucao, avaliar_jpeg
    from tcc.treino import treinar

    cfg = ConfigTreino(modelo=modelo, latente=64, campo="16", epocas=1, passos_por_epoca=2,
                       dados_sinteticos=True, aumento=(modelo == "aegan"))
    pasta = treinar(cfg, tmp_path / "execucoes")
    assert json.loads((pasta / "concluido.json").read_text())["epocas"] == 1

    cfg.epocas = 2                                     # pedir mais épocas retoma da época 1
    treinar(cfg, tmp_path / "execucoes")
    historico = pd.read_csv(pasta / "historico.csv")
    assert list(historico["epoca"]) == [1, 2]

    avaliador = Avaliador(dados_sinteticos=True, pasta=tmp_path / "resultados")
    avaliar_jpeg(avaliador, qualidades=[50])
    linha = avaliar_execucao(avaliador, pasta)
    assert linha["bpp"] <= linha["bpp_max"]
    tabela = pd.read_csv(tmp_path / "resultados" / "metricas.csv")
    assert set(tabela["nome"]) == {"jpeg_q50", cfg.nome_execucao}
    assert tabela[["bpp", "psnr", "ssim", "lpips", "fid"]].notna().all().all()


def test_compressor_rd_treino_e_avaliacao(tmp_path):
    from tcc.avaliacao import Avaliador, avaliar_execucao
    from tcc.compressor import CompressorRD
    from tcc.treino import treinar

    cfg = ConfigTreino(modelo="rd", lambda_taxa=0.02, epocas=1, passos_por_epoca=2,
                       dados_sinteticos=True)
    assert cfg.nome_execucao == "rd_l0.02_s41"
    pasta = treinar(cfg, tmp_path / "execucoes")
    cfg.epocas = 2                                     # pedir mais épocas retoma da época 1
    treinar(cfg, tmp_path / "execucoes")
    historico = pd.read_csv(pasta / "historico.csv")
    assert list(historico["epoca"]) == [1, 2]
    assert historico[["val_ssim", "val_bpp", "val_perda"]].notna().all().all()

    # Os pesos gravados precisam reproduzir o compressor, inclusive o prior do hipercódigo.
    x = (imagens_sinteticas(2) / 255.0).astype(np.float32)
    a, b = CompressorRD(), CompressorRD()
    a.save_weights(str(tmp_path / "pesos.weights.h5"))
    b.load_weights(str(tmp_path / "pesos.weights.h5"))
    rec_a, bits_a = a(x, training=False)
    rec_b, bits_b = b(x, training=False)
    assert rec_a.shape == (2, 96, 96, 3)
    assert np.allclose(rec_a, rec_b) and np.allclose(bits_a, bits_b)
    assert len(a.trainable_variables) == len(b.trainable_variables)
    assert any("escala_bruta" in v.name for v in a.weights)

    avaliador = Avaliador(dados_sinteticos=True, pasta=tmp_path / "resultados")
    linha = avaliar_execucao(avaliador, pasta)
    assert linha["metodo"] == "RD" and linha["bpp"] > 0
    assert pd.read_csv(tmp_path / "resultados" / "metricas.csv")[["bpp", "ssim"]].notna().all().all()


def test_contexto_ancoras_nao_dependem_das_demais_posicoes():
    """O decodificador precisa conseguir ler as âncoras antes de conhecer as outras posições."""
    import tensorflow as tf
    from tcc.compressor import CompressorRD, _mascara_xadrez

    modelo = CompressorRD(canais=8, contexto=True)
    x = (imagens_sinteticas(2) / 255.0).astype(np.float32)
    y = modelo.analise(x)
    hiper = modelo.hiper_sintese(tf.round(modelo.hiper_analise(y)))
    ancoras = _mascara_xadrez(8)

    y_alterado = y + 5.0 * (1.0 - ancoras)
    q_a, bits_a = modelo._bits_com_contexto(y, hiper, training=False)
    q_b, bits_b = modelo._bits_com_contexto(y_alterado, hiper, training=False)
    assert np.allclose(q_a * ancoras, q_b * ancoras)
    assert np.allclose(bits_a * ancoras, bits_b * ancoras)
    assert not np.allclose(q_a * (1.0 - ancoras), q_b * (1.0 - ancoras))


def test_rdgan_comeca_do_rd_e_avalia(tmp_path):
    from tcc.avaliacao import Avaliador, avaliar_execucao
    from tcc.treino import treinar

    opcoes = dict(lambda_taxa=0.05, contexto=True, peso_lpips=0.1, epocas=1, passos_por_epoca=2,
                  dados_sinteticos=True)
    cfg = ConfigTreino(modelo="rdgan", lambda_adv=0.01, **opcoes)
    assert cfg.nome_execucao == "rdgan_l0.05_ctx_lp0.1_adv0.01_rf46_s41"
    with pytest.raises(FileNotFoundError):
        treinar(cfg, tmp_path / "execucoes")

    treinar(ConfigTreino(modelo="rd", **opcoes), tmp_path / "execucoes")
    pasta = treinar(cfg, tmp_path / "execucoes")
    historico = pd.read_csv(pasta / "historico.csv")
    assert historico[["l_adv", "l_d", "val_lpips", "val_bpp"]].notna().all().all()

    avaliador = Avaliador(dados_sinteticos=True, pasta=tmp_path / "resultados")
    linha = avaliar_execucao(avaliador, pasta)
    assert linha["metodo"] == "RD-GAN" and linha["bpp"] > 0


def test_aumento_mantem_formato_e_intervalo():
    import tensorflow as tf
    from tcc.aumento import aumentar_lote
    x = tf.constant(imagens_sinteticas(8) / 255.0, tf.float32)
    y = aumentar_lote(x).numpy()
    assert y.shape == x.shape
    assert 0.0 <= y.min() and y.max() <= 1.0
    assert not np.allclose(y, x.numpy())


def test_validacao_e_teste_fora_do_treino():
    from tcc.dados import separar_dados
    cfg = ConfigTreino(dados_sinteticos=True, aumento=True)
    treino, validacao, teste = separar_dados(cfg)
    chaves = lambda imgs: {img.tobytes() for img in imgs}
    assert not chaves(treino) & chaves(validacao)
    assert not chaves(treino) & chaves(teste)
    assert cfg.nome_execucao == "cae_d1024_aum_s41"


def test_teste_sem_copias_exclui_imagens_repetidas_nas_nao_rotuladas():
    from tcc.dados import teste_sem_copias
    teste = imagens_sinteticas(6, semente=1)
    nao_rotuladas = np.concatenate([imagens_sinteticas(4, semente=2), teste[[1, 4]]])
    posicoes = teste_sem_copias(teste, nao_rotuladas)
    assert posicoes.tolist() == [0, 2, 3, 5]


def test_rd_sem_incentivo_de_taxa_ainda_treina_o_modelo_de_entropia(tmp_path):
    from tcc.treino import Treinador

    cfg = ConfigTreino(modelo="rd", lambda_taxa=0.0, contexto=True, epocas=1, passos_por_epoca=2,
                       dados_sinteticos=True)
    assert cfg.nome_execucao == "rd_l0_ctx_s41"
    treinador = Treinador(cfg, tmp_path / "execucoes")
    compressor = treinador.compressor
    escala_antes = compressor.prior.escala_bruta.numpy().copy()
    analise_antes = compressor.analise.trainable_variables[0].numpy().copy()
    pasta = treinador.treinar()

    assert not np.allclose(escala_antes, compressor.prior.escala_bruta.numpy())
    assert not np.allclose(analise_antes, compressor.analise.trainable_variables[0].numpy())
    historico = pd.read_csv(pasta / "historico.csv")
    assert historico[["bpp", "val_bpp", "val_perda"]].notna().all().all()


def test_blocos_remontam_a_imagem_original():
    from tcc.teste_extra import de_blocos, em_blocos

    imagem = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    blocos, grade = em_blocos(imagem)
    assert blocos.shape == (12, 96, 96, 3) and grade == (3, 4)
    assert np.array_equal(blocos[0], imagem[:96, :96])
    assert np.array_equal(de_blocos(blocos, grade, imagem.shape), imagem)


def test_decis_tem_grupos_iguais_e_seguem_a_ordem_dos_valores():
    from tcc.decis import separar_em_decis

    valores = np.random.default_rng(0).random(1000)
    grupos = separar_em_decis(valores)
    assert np.bincount(grupos).tolist() == [100] * 10
    assert valores[grupos == 0].max() < valores[grupos == 1].min()


def test_decis_interpolam_o_jpeg_no_bpp_do_modelo_sem_extrapolar():
    from tcc.decis import comparar_com_jpeg

    grupos = np.array([0, 0, 1, 1])
    constante = lambda v: {m: np.full(4, float(v)) for m in ("psnr", "ssim", "lpips")}
    jpeg = [dict(bpp=np.array([1.0, 1.0, 3.0, 3.0]), **constante(20)),
            dict(bpp=np.array([2.0, 2.0, 4.0, 4.0]), **constante(30))]
    modelo = dict(bpp=np.array([1.5, 1.5, 5.0, 5.0]), **constante(28))

    dentro, fora = comparar_com_jpeg(modelo, jpeg, grupos)
    assert dentro["jpeg_psnr"] == pytest.approx(25.0) and dentro["dif_psnr"] == pytest.approx(3.0)
    assert np.isnan(fora["jpeg_psnr"]) and np.isnan(fora["dif_psnr"])

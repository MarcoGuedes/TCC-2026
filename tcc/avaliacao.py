"""Avaliação no conjunto de teste: bpp, PSNR, SSIM, LPIPS e FID.

Uso:
    avaliador = Avaliador()
    avaliar_jpeg(avaliador)                            # todas as qualidades do JPEG
    avaliar_execucao(avaliador, "execucoes/cae_d1024_s41")

Cada ponto avaliado (uma qualidade do JPEG ou um modelo treinado) gera:
    resultados/metricas.csv          uma linha por ponto, com as médias no teste
    resultados/por_imagem/<nome>.npz bpp, PSNR, SSIM e LPIPS de cada imagem de teste
    resultados/posicoes_teste.npy    posições, no teste oficial, das imagens avaliadas

O teste usa as 8.000 imagens oficiais menos as que têm cópia idêntica entre as
não rotuladas usadas no treino.
    resultados/amostras/<nome>.npy   reconstruções de algumas imagens, para o painel
    resultados/amostras/original.npy as mesmas imagens originais (referência)

Reavaliar um ponto substitui a linha antiga no CSV.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .compressor import CompressorRD
from .config import (N_AMOSTRAS_PAINEL, PIXELS, QUALIDADES_JPEG, RESULTADOS_DIR, SEMENTE_AMOSTRAS,
                     ConfigTreino)
from .dados import carregar_imagens, para_float, para_uint8, separar_dados, teste_sem_copias
from .fid import FID
from .lpips import LPIPS
from .metricas import psnr_ssim_por_imagem
from .modelos import construir_decoder, construir_encoder
from .taxa import (ajustar_modelo_entropia, bits_por_imagem, bpp_sem_entropia, comprimir_jpeg,
                   desquantizar, quantizar)

COLUNAS = ["nome", "metodo", "latente", "qualidade", "campo", "lambda_rec", "lambda_taxa", "aumento",
           "nao_rotuladas", "contexto", "filtros_base", "peso_lpips", "lambda_adv", "semente", "epocas",
           "bpp", "bpp_total", "bpp_max", "psnr", "ssim", "lpips", "fid", "n_imagens"]
NAO_ROTULADAS_USADAS = 20000   # maior quantidade de imagens não rotuladas usada em algum treino


class Avaliador:
    """Guarda o conjunto de teste e as redes das métricas, carregados uma única vez."""

    def __init__(self, dados_sinteticos: bool = False, pasta: Path = RESULTADOS_DIR):
        self.pasta = Path(pasta)
        self.dados_sinteticos = dados_sinteticos
        _, _, teste_oficial = separar_dados(ConfigTreino(dados_sinteticos=dados_sinteticos))
        if dados_sinteticos:
            self.posicoes_oficiais = np.arange(len(teste_oficial))
        else:
            self.posicoes_oficiais = teste_sem_copias(
                teste_oficial, carregar_imagens("nao_rotuladas", NAO_ROTULADAS_USADAS))
        self.teste = teste_oficial[self.posicoes_oficiais]
        self.pasta.mkdir(parents=True, exist_ok=True)
        np.save(self.pasta / "posicoes_teste.npy", self.posicoes_oficiais)
        self.lpips = LPIPS()
        self.fid = FID()
        self.ref_fid = self._estatisticas_referencia()

        # Sorteio feito sobre o teste oficial, para manter as mesmas imagens de antes.
        rng = np.random.default_rng(SEMENTE_AMOSTRAS)
        n = min(N_AMOSTRAS_PAINEL, len(teste_oficial))
        sorteadas = np.sort(rng.choice(len(teste_oficial), n, replace=False))
        self.indices_amostras = np.flatnonzero(np.isin(self.posicoes_oficiais, sorteadas))
        pasta_amostras = self.pasta / "amostras"
        pasta_amostras.mkdir(parents=True, exist_ok=True)
        np.save(pasta_amostras / "indices.npy", self.indices_amostras)
        np.save(pasta_amostras / "original.npy", self.teste[self.indices_amostras])

    def _estatisticas_referencia(self) -> dict:
        """Estatísticas do FID das imagens originais de teste (calculadas uma vez e guardadas)."""
        arquivo = self.pasta / f"fid_referencia_n{len(self.teste)}.npz"
        if arquivo.exists():
            return dict(np.load(arquivo))
        print("Calculando estatísticas de referência do FID...")
        ref = self.fid.estatisticas(self.teste)
        self.pasta.mkdir(parents=True, exist_ok=True)
        np.savez(arquivo, **ref)
        return ref

    def registrar(self, info: dict, reconstrucoes: np.ndarray, bpp: np.ndarray,
                  bpp_total: np.ndarray | None = None) -> dict:
        """Mede as métricas de um ponto e grava os resultados. Retorna a linha do CSV."""
        psnr, ssim = psnr_ssim_por_imagem(self.teste, reconstrucoes)
        lpips = self.lpips(self.teste, reconstrucoes)
        fid = self.fid.distancia(self.ref_fid, self.fid.estatisticas(reconstrucoes))

        linha = dict(info, bpp=float(bpp.mean()), psnr=float(psnr.mean()), ssim=float(ssim.mean()),
                     lpips=float(lpips.mean()), fid=fid, n_imagens=len(self.teste))
        por_imagem = dict(bpp=bpp, psnr=psnr, ssim=ssim, lpips=lpips)
        if bpp_total is not None:
            linha["bpp_total"] = float(bpp_total.mean())
            por_imagem["bpp_total"] = bpp_total

        (self.pasta / "por_imagem").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.pasta / "por_imagem" / f"{info['nome']}.npz", **por_imagem)
        np.save(self.pasta / "amostras" / f"{info['nome']}.npy", reconstrucoes[self.indices_amostras])
        self._atualizar_csv(linha)
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in linha.items()))
        return linha

    def _atualizar_csv(self, linha: dict):
        arquivo = self.pasta / "metricas.csv"
        tabela = pd.read_csv(arquivo) if arquivo.exists() else pd.DataFrame(columns=COLUNAS)
        tabela = tabela[tabela["nome"] != linha["nome"]]
        nova = pd.DataFrame([{c: linha.get(c) for c in COLUNAS}])
        tabela = nova if tabela.empty else pd.concat([tabela, nova], ignore_index=True)
        tabela.to_csv(arquivo, index=False)


def avaliar_jpeg(avaliador: Avaliador, qualidades=QUALIDADES_JPEG):
    """Avalia o JPEG em cada fator de qualidade."""
    for q in qualidades:
        print(f"[JPEG] qualidade {q}")
        jpeg = comprimir_jpeg(avaliador.teste, q)
        avaliador.registrar(dict(nome=f"jpeg_q{q:02d}", metodo="JPEG", qualidade=q),
                            jpeg["reconstrucoes"], jpeg["bpp"], jpeg["bpp_total"])


def _prever(modelo: tf.keras.Model, x: np.ndarray, lote: int = 250) -> np.ndarray:
    """Aplica o modelo em lotes. Imagens uint8 são convertidas para [0, 1] lote a lote."""
    converter = para_float if x.dtype == np.uint8 else (lambda v: v)
    return np.concatenate([modelo(converter(x[i:i + lote]), training=False).numpy()
                           for i in range(0, len(x), lote)])


def _avaliar_rd(avaliador: Avaliador, pasta_execucao: Path, cfg: ConfigTreino, fim: dict,
                lote: int = 64) -> dict:
    """Avalia o compressor RD (melhor época) ou o RD-GAN (última época).

    O RD-GAN usa a última época porque o treino adversarial pode piorar a perda de
    validação de propósito, em troca de textura. O bpp vem do próprio modelo de
    entropia aprendido, que não depende das imagens de teste.
    """
    adversarial = cfg.modelo == "rdgan"
    compressor = CompressorRD(cfg.canais_codigo, cfg.contexto, cfg.filtros_base)
    prefixo = "final" if adversarial else "melhor"
    compressor.load_weights(str(pasta_execucao / f"{prefixo}_compressor.weights.h5"))
    comprimir = tf.function(lambda x: compressor(x, training=False))
    reconstrucoes, bits = [], []
    for i in range(0, len(avaliador.teste), lote):
        rec, b = comprimir(tf.constant(para_float(avaliador.teste[i:i + lote])))
        reconstrucoes.append(para_uint8(rec.numpy()))
        bits.append(b.numpy())
    info = dict(nome=cfg.nome_execucao, metodo="RD-GAN" if adversarial else "RD",
                lambda_taxa=cfg.lambda_taxa, contexto=cfg.contexto, filtros_base=cfg.filtros_base,
                peso_lpips=cfg.peso_lpips, lambda_adv=cfg.lambda_adv if adversarial else None,
                campo=cfg.campo if adversarial else None,
                semente=cfg.semente, epocas=fim["epocas"], aumento=cfg.aumento,
                nao_rotuladas=cfg.nao_rotuladas)
    return avaliador.registrar(info, np.concatenate(reconstrucoes), np.concatenate(bits) / PIXELS)


def avaliar_execucao(avaliador: Avaliador, pasta_execucao: Path) -> dict:
    """Avalia um modelo treinado (CAE, AE-GAN ou RD).

    O CAE usa os pesos da época com menor L1 de validação; o AE-GAN, os da
    última época. O decoder recebe o código já quantizado em 8 bits, e o bpp
    vem do modelo de entropia ajustado nas imagens de treino.
    """
    pasta_execucao = Path(pasta_execucao)
    cfg = ConfigTreino.de_dict(json.loads((pasta_execucao / "config.json").read_text()))
    fim = json.loads((pasta_execucao / "concluido.json").read_text())
    print(f"[{cfg.modelo.upper()}] {cfg.nome_execucao}")
    if cfg.modelo in ("rd", "rdgan"):
        return _avaliar_rd(avaliador, pasta_execucao, cfg, fim)

    prefixo = "final" if cfg.modelo == "aegan" else "melhor"
    encoder, decoder = construir_encoder(cfg.latente), construir_decoder(cfg.latente)
    encoder.load_weights(str(pasta_execucao / f"{prefixo}_encoder.weights.h5"))
    decoder.load_weights(str(pasta_execucao / f"{prefixo}_decoder.weights.h5"))

    treino, _, _ = separar_dados(cfg)
    modelo_entropia = ajustar_modelo_entropia(quantizar(_prever(encoder, treino)))
    q_teste = quantizar(_prever(encoder, avaliador.teste))
    reconstrucoes = para_uint8(_prever(decoder, desquantizar(q_teste)))
    bpp = bits_por_imagem(q_teste, modelo_entropia) / PIXELS

    adversarial = cfg.modelo == "aegan"
    info = dict(nome=cfg.nome_execucao, metodo="AE-GAN" if adversarial else "CAE",
                latente=cfg.latente, semente=cfg.semente, epocas=fim["epocas"],
                bpp_max=bpp_sem_entropia(cfg.latente),
                campo=cfg.campo if adversarial else None,
                lambda_rec=cfg.lambda_rec if adversarial else None,
                aumento=cfg.aumento, nao_rotuladas=cfg.nao_rotuladas)
    return avaliador.registrar(info, reconstrucoes, bpp)

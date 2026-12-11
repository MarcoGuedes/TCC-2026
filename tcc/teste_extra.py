"""Teste complementar com imagens fora do treino, da validação e do teste.

TCC: Resultados -- imagens inéditas de 96x96 e em 4K.

Conjuntos:

    96   10 imagens 96x96 sorteadas entre as não rotuladas do STL-10 que nenhum
         treino utilizou
    4k   imagens em dados/teste_extra/4k/, recortadas em 16:9 e reduzidas para
         3840x2160

Os modelos aceitam apenas entradas de 96x96, de modo que cada imagem 4K é
dividida em blocos de 96x96 comprimidos individualmente, enquanto o JPEG comprime
a imagem inteira. O bpp conta somente os dados codificados, como no teste
principal. O LPIPS é a média por bloco de 96x96, na escala em que os modelos
foram avaliados. O FID fica de fora, por não ter sentido com tão poucas imagens.

Saídas em resultados/teste_extra/:

    metricas.csv            uma linha por imagem e método
    resumo.csv              média por conjunto e método
    <conjunto>/<nome>.png   grade 96x96 ou recorte ampliado das imagens 4K
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from .compressor import CompressorRD
from .config import DADOS_DIR, EXECUCOES_DIR, PIXELS, QUALIDADES_JPEG, RESULTADOS_DIR, TAMANHO, ConfigTreino
from .dados import carregar_imagens, para_float, para_uint8, separar_dados
from .lpips import LPIPS
from .metricas import psnr_ssim_por_imagem
from .modelos import construir_decoder, construir_encoder
from .taxa import ajustar_modelo_entropia, bits_por_imagem, desquantizar, jpeg_ida_e_volta, quantizar

PASTA_4K = DADOS_DIR / "teste_extra" / "4k"
PASTA_SAIDA = RESULTADOS_DIR / "teste_extra"
LARGURA_4K, ALTURA_4K = 3840, 2160
N_IMAGENS_96 = 10
SEMENTE_96 = 2026
LADO_RECORTE = 384      # recorte central das imagens 4K mostrado nas figuras
ZOOM_RECORTE = 2


# ---------------------------------------------------------------- imagens
def _resumos(imagens: np.ndarray) -> set:
    return {hashlib.md5(imagem.tobytes()).digest() for imagem in imagens}


def maior_uso_de_nao_rotuladas() -> int:
    """Quantas imagens não rotuladas o treino que mais usou somou (sempre as primeiras do arquivo)."""
    usadas = [json.loads(p.read_text()).get("nao_rotuladas", 0) for p in EXECUCOES_DIR.glob("*/config.json")]
    return max(usadas, default=0)


def imagens_96(n: int = N_IMAGENS_96, semente: int = SEMENTE_96) -> tuple[np.ndarray, list[str]]:
    """Sorteia imagens não rotuladas nunca usadas, sem cópia exata nos dados de treino ou de teste."""
    usadas = maior_uso_de_nao_rotuladas()
    todas = carregar_imagens("nao_rotuladas")
    proibidas = _resumos(carregar_imagens("treino")) | _resumos(carregar_imagens("teste")) | _resumos(todas[:usadas])
    ordem = usadas + np.random.default_rng(semente).permutation(len(todas) - usadas)
    escolhidas = []
    for indice in ordem:
        if hashlib.md5(todas[indice].tobytes()).digest() not in proibidas:
            escolhidas.append(int(indice))
        if len(escolhidas) == n:
            break
    print(f"Sorteadas a partir da imagem não rotulada {usadas}: {escolhidas}")
    return np.array(todas[escolhidas]), [f"nao_rotulada_{i}" for i in escolhidas]


def ajustar_para_4k(imagem: Image.Image) -> np.ndarray:
    """Recorta o centro em 16:9 e reduz para 3840x2160. Imagens menores são recusadas."""
    largura, altura = imagem.size
    if largura < LARGURA_4K or altura < ALTURA_4K:
        raise ValueError(f"Imagem {largura}x{altura} é menor que 4K.")
    nova_largura = min(largura, altura * LARGURA_4K // ALTURA_4K)
    nova_altura = nova_largura * ALTURA_4K // LARGURA_4K
    esquerda, topo = (largura - nova_largura) // 2, (altura - nova_altura) // 2
    recorte = imagem.convert("RGB").crop((esquerda, topo, esquerda + nova_largura, topo + nova_altura))
    return np.array(recorte.resize((LARGURA_4K, ALTURA_4K), Image.LANCZOS))


def imagens_4k() -> tuple[list[np.ndarray], list[str]]:
    arquivos = sorted(p for p in PASTA_4K.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return [ajustar_para_4k(Image.open(p)) for p in arquivos], [p.stem for p in arquivos]


def em_blocos(imagem: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Divide em blocos 96x96, repetindo a borda para completar o último bloco. Retorna também (linhas, colunas)."""
    altura, largura = imagem.shape[:2]
    linhas, colunas = -(-altura // TAMANHO), -(-largura // TAMANHO)
    completa = np.pad(imagem, ((0, linhas * TAMANHO - altura), (0, colunas * TAMANHO - largura), (0, 0)), mode="edge")
    blocos = completa.reshape(linhas, TAMANHO, colunas, TAMANHO, 3).transpose(0, 2, 1, 3, 4).reshape(-1, TAMANHO, TAMANHO, 3)
    return blocos, (linhas, colunas)


def de_blocos(blocos: np.ndarray, grade: tuple[int, int], forma: tuple) -> np.ndarray:
    """Remonta a imagem e descarta a borda repetida."""
    linhas, colunas = grade
    imagem = blocos.reshape(linhas, colunas, TAMANHO, TAMANHO, 3).transpose(0, 2, 1, 3, 4)
    return imagem.reshape(linhas * TAMANHO, colunas * TAMANHO, 3)[:forma[0], :forma[1]]


# ---------------------------------------------------------------- compressores
def _em_lotes(funcao, blocos: np.ndarray, lote: int = 64) -> list:
    return [funcao(tf.constant(para_float(blocos[i:i + lote]))) for i in range(0, len(blocos), lote)]


def _modelo_entropia(pasta: Path, cfg: ConfigTreino, encoder) -> np.ndarray:
    """Histograma do código nas imagens de treino, guardado para não ser refeito."""
    arquivo = PASTA_SAIDA / "entropia" / f"{pasta.name}.npy"
    if arquivo.exists():
        return np.load(arquivo)
    treino, _, _ = separar_dados(cfg)
    codigos = np.concatenate([encoder(para_float(treino[i:i + 250]), training=False).numpy()
                              for i in range(0, len(treino), 250)])
    modelo = ajustar_modelo_entropia(quantizar(codigos))
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    np.save(arquivo, modelo)
    return modelo


def carregar_compressor(pasta: Path):
    """Devolve (método, função blocos uint8 -> (reconstrução uint8, bits por bloco)), como na avaliação."""
    cfg = ConfigTreino.de_dict(json.loads((pasta / "config.json").read_text()))
    if cfg.modelo in ("rd", "rdgan"):
        compressor = CompressorRD(cfg.canais_codigo, cfg.contexto, cfg.filtros_base)
        prefixo = "final" if cfg.modelo == "rdgan" else "melhor"
        compressor.load_weights(str(pasta / f"{prefixo}_compressor.weights.h5"))
        passo = tf.function(lambda x: compressor(x, training=False))

        def comprimir(blocos):
            partes = _em_lotes(passo, blocos)
            return (para_uint8(np.concatenate([r.numpy() for r, _ in partes])),
                    np.concatenate([b.numpy() for _, b in partes]))
        return ("RD-GAN" if cfg.modelo == "rdgan" else "RD"), comprimir

    prefixo = "final" if cfg.modelo == "aegan" else "melhor"
    encoder, decoder = construir_encoder(cfg.latente), construir_decoder(cfg.latente)
    encoder.load_weights(str(pasta / f"{prefixo}_encoder.weights.h5"))
    decoder.load_weights(str(pasta / f"{prefixo}_decoder.weights.h5"))
    modelo = _modelo_entropia(pasta, cfg, encoder)

    def comprimir(blocos):
        codigos = np.concatenate([q.numpy() for q in _em_lotes(lambda x: encoder(x, training=False), blocos)])
        q = quantizar(codigos)
        rec = np.concatenate([decoder(desquantizar(q[i:i + 64]), training=False).numpy() for i in range(0, len(q), 64)])
        return para_uint8(rec), bits_por_imagem(q, modelo)
    return ("AE-GAN" if cfg.modelo == "aegan" else "CAE"), comprimir


def execucoes_atuais(filtro: list[str] | None = None) -> list[Path]:
    """Modelos concluídos e treinados com as imagens não rotuladas. O piloto do AE-GAN com 30 épocas fica de fora."""
    pastas = sorted(p.parent for p in EXECUCOES_DIR.glob("*_nr20000*/concluido.json"))
    if filtro:
        return [p for p in pastas if p.name in filtro]
    avaliadas = set(pd.read_csv(RESULTADOS_DIR / "metricas.csv")["nome"])
    return [p for p in pastas if p.name in avaliadas]


# ---------------------------------------------------------------- medidas
def _medir(original: np.ndarray, reconstrucao: np.ndarray, lpips: LPIPS) -> dict:
    psnr, ssim = psnr_ssim_por_imagem(original[np.newaxis], reconstrucao[np.newaxis], lote=1)
    blocos_a, _ = em_blocos(original)
    blocos_b, _ = em_blocos(reconstrucao)
    return dict(psnr=float(psnr[0]), ssim=float(ssim[0]), lpips=float(lpips(blocos_a, blocos_b).mean()))


def _salvar_figura(conjunto: str, nome: str, imagens: list[np.ndarray]):
    pasta = PASTA_SAIDA / conjunto
    pasta.mkdir(parents=True, exist_ok=True)
    if conjunto == "96":
        figura = np.concatenate(imagens, axis=1)
    else:
        figura = []
        for imagem in imagens:
            topo = (imagem.shape[0] - LADO_RECORTE) // 2
            esquerda = (imagem.shape[1] - LADO_RECORTE) // 2
            figura.append(imagem[topo:topo + LADO_RECORTE, esquerda:esquerda + LADO_RECORTE]
                          .repeat(ZOOM_RECORTE, 0).repeat(ZOOM_RECORTE, 1))
        figura = np.concatenate(figura, axis=1)
    Image.fromarray(figura).save(pasta / f"{nome}.png")


def testar_conjunto(conjunto: str, imagens, nomes: list[str], filtro=None, qualidades=QUALIDADES_JPEG) -> list[dict]:
    lpips = LPIPS()
    linhas = []
    _salvar_figura(conjunto, "original", list(imagens))

    def registrar(nome, metodo, recs, bpps):
        for imagem, rec, bpp, nome_imagem in zip(imagens, recs, bpps, nomes):
            linhas.append(dict(conjunto=conjunto, imagem=nome_imagem, nome=nome, metodo=metodo, bpp=float(bpp),
                               **_medir(imagem, rec, lpips)))
        _salvar_figura(conjunto, nome, recs)
        media = pd.DataFrame(linhas[-len(recs):])[["bpp", "psnr", "ssim", "lpips"]].mean().round(3).to_dict()
        print(f"[{conjunto}] {nome}: {media}", flush=True)

    for q in qualidades:
        resultados = [jpeg_ida_e_volta(imagem, q) for imagem in imagens]
        registrar(f"jpeg_q{q:02d}", "JPEG", [r[0] for r in resultados],
                  [r[2] * 8 / (imagem.shape[0] * imagem.shape[1]) for r, imagem in zip(resultados, imagens)])

    for pasta in execucoes_atuais(filtro):
        metodo, comprimir = carregar_compressor(pasta)
        recs, bpps = [], []
        for imagem in imagens:
            blocos, grade = em_blocos(imagem)
            rec, bits = comprimir(blocos)
            recs.append(de_blocos(rec, grade, imagem.shape))
            bpps.append(float(bits.sum()) / (imagem.shape[0] * imagem.shape[1]))
        registrar(pasta.name, metodo, recs, bpps)
    return linhas


def gravar(linhas: list[dict]):
    """Substitui no CSV só os conjuntos que acabaram de ser testados e refaz o resumo."""
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    arquivo = PASTA_SAIDA / "metricas.csv"
    nova = pd.DataFrame(linhas)
    if arquivo.exists():
        antiga = pd.read_csv(arquivo, dtype={"conjunto": str})
        chaves = set(zip(nova.conjunto, nova.nome))
        antiga = antiga[[(c, n) not in chaves for c, n in zip(antiga.conjunto, antiga.nome)]]
        nova = pd.concat([antiga, nova], ignore_index=True)
    nova.to_csv(arquivo, index=False)
    resumo = nova.groupby(["conjunto", "metodo", "nome"], as_index=False)[["bpp", "psnr", "ssim", "lpips"]].mean()
    resumo.to_csv(PASTA_SAIDA / "resumo.csv", index=False)
    print(f"Resultados em {PASTA_SAIDA}")


def executar(conjuntos: list[str], filtro: list[str] | None = None):
    if "4k" in conjuntos and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Rode o teste 4K na GPU: na CPU, o SSIM de fotos grandes saiu diferente do valor de referência.")
    linhas = []
    if "96" in conjuntos:
        imagens, nomes = imagens_96()
        linhas += testar_conjunto("96", imagens, nomes, filtro)
    if "4k" in conjuntos:
        imagens, nomes = imagens_4k()
        if not imagens:
            raise FileNotFoundError(f"Coloque as imagens 4K em {PASTA_4K}.")
        linhas += testar_conjunto("4k", imagens, nomes, filtro)
    gravar(linhas)

"""Taxa de compressão em bits por pixel (bpp) do JPEG e dos modelos neurais.

TCC: Padrão JPEG; Bits por Pixel (bpp); Estimativa de Bits por Pixel (bpp) para
os Modelos Neurais.

JPEG
    ``comprimir_jpeg`` codifica e decodifica cada imagem com o Pillow, com
    subamostragem de cor 4:2:0, e mede dois valores por imagem: o bpp do arquivo
    inteiro (``bpp_total``) e o bpp apenas dos dados codificados (``bpp``), sem o
    cabeçalho e as tabelas. Em imagens 96x96 o cabeçalho ocupa cerca de 0,5 bpp,
    custo que os modelos neurais não têm; por isso as curvas usam ``bpp`` e
    ``bpp_total`` permanece como referência.

Modelos neurais
    O código latente z, em [0, 1], é quantizado em 8 bits por q = round(255 z). O
    custo em bits é estimado por um modelo de entropia fatorado, um histograma por
    componente de q, ajustado no treino e aplicado ao teste. O resultado é o
    tamanho que um codificador de entropia ideal atingiria, e não a medição de um
    codec real.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .config import PIXELS

NIVEIS = 256  # quantização de 8 bits


# ---------------------------------------------------------------- JPEG
def bytes_de_dados_jpeg(arquivo: bytes) -> int:
    """Quantidade de bytes do segmento codificado (entre o marcador SOS e o EOI)."""
    i = arquivo.find(b"\xff\xda")              # SOS: início dos dados codificados
    if i < 0:
        return len(arquivo)
    tamanho_cabecalho_sos = int.from_bytes(arquivo[i + 2:i + 4], "big")
    inicio = i + 2 + tamanho_cabecalho_sos
    fim = len(arquivo) - 2 if arquivo.endswith(b"\xff\xd9") else len(arquivo)  # EOI
    return fim - inicio


def jpeg_ida_e_volta(imagem_u8: np.ndarray, qualidade: int) -> tuple[np.ndarray, int, int]:
    """Comprime e descomprime uma imagem. Retorna (reconstrução, bytes do arquivo, bytes de dados)."""
    buffer = io.BytesIO()
    Image.fromarray(imagem_u8).save(buffer, format="JPEG", quality=qualidade, subsampling=2)
    arquivo = buffer.getvalue()
    reconstrucao = np.array(Image.open(io.BytesIO(arquivo)).convert("RGB"))
    return reconstrucao, len(arquivo), bytes_de_dados_jpeg(arquivo)


def comprimir_jpeg(imagens_u8: np.ndarray, qualidade: int) -> dict:
    """Aplica o JPEG a um lote. Retorna reconstruções e bpp/bpp_total por imagem."""
    reconstrucoes, total, dados = [], [], []
    for imagem in imagens_u8:
        rec, n_arquivo, n_dados = jpeg_ida_e_volta(imagem, qualidade)
        reconstrucoes.append(rec)
        total.append(n_arquivo * 8 / PIXELS)
        dados.append(n_dados * 8 / PIXELS)
    return {"reconstrucoes": np.stack(reconstrucoes),
            "bpp": np.array(dados), "bpp_total": np.array(total)}


# ---------------------------------------------------------------- modelos neurais
def quantizar(z: np.ndarray) -> np.ndarray:
    """z em [0, 1] -> inteiros 0..255."""
    return np.clip(np.round(np.asarray(z) * (NIVEIS - 1)), 0, NIVEIS - 1).astype(np.int32)


def desquantizar(q: np.ndarray) -> np.ndarray:
    """Inteiros 0..255 -> valores em [0, 1] que o decoder recebe."""
    return q.astype(np.float32) / (NIVEIS - 1)


def ajustar_modelo_entropia(q_treino: np.ndarray, suavizacao: float = 1.0) -> np.ndarray:
    """Histograma de cada componente do código, com suavização de Laplace.

    Retorna log2 das probabilidades com forma (dimensão latente, 256).
    """
    contagens = np.full((q_treino.shape[1], NIVEIS), suavizacao, dtype=np.float64)
    for j in range(q_treino.shape[1]):
        contagens[j] += np.bincount(q_treino[:, j], minlength=NIVEIS)
    return np.log2(contagens / contagens.sum(axis=1, keepdims=True))


def bits_por_imagem(q: np.ndarray, log2_prob: np.ndarray) -> np.ndarray:
    """Custo em bits de cada código quantizado sob o modelo de entropia: -Σ log2 p_j(q_j)."""
    colunas = np.arange(q.shape[1])
    return -log2_prob[colunas, q].sum(axis=1)


def bpp_sem_entropia(latente: int, bits: int = 8) -> float:
    """Taxa máxima, sem codificação de entropia (8 bits fixos por componente)."""
    return latente * bits / PIXELS

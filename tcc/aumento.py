"""Aumento de dados: variações aleatórias das imagens de treino a cada época.

Uso:
    from tcc.aumento import aumentar_lote
    ds = ds.map(aumentar_lote)          # lotes float32 em [0, 1], forma (N, 96, 96, 3)

Ou, no treino, ``ConfigTreino(aumento=True)``. Só o conjunto de treino passa por
aqui: validação e teste são sempre usados como estão.

Cada imagem do lote recebe, de forma independente:
    espelhamento horizontal   com probabilidade 0,5
    recorte aleatório         área de 60% a 100% e proporção de 3:4 a 4:3,
                              redimensionado de volta para 96 x 96 (prob. 0,8)
    brilho, contraste, cor    variações leves (até ±0,08 no brilho, ±15% nos demais)
    desfoque leve             gaussiano (sigma 1) misturado à imagem (prob. 0,2)
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from .config import CANAIS, TAMANHO

PROB_ESPELHAR = 0.5
PROB_RECORTAR = 0.8
AREA_MINIMA = 0.6
PROPORCAO = (3 / 4, 4 / 3)
BRILHO = 0.08
CONTRASTE = 0.15
SATURACAO = 0.15
PROB_DESFOCAR = 0.2
SIGMA_DESFOQUE = 1.0


def _kernel_gaussiano(sigma: float, tamanho: int = 5) -> tf.Tensor:
    """Kernel gaussiano 2D para convolução por canal (forma tamanho x tamanho x canais x 1)."""
    eixo = np.arange(tamanho) - tamanho // 2
    g = np.exp(-(eixo ** 2) / (2 * sigma ** 2))
    k = np.outer(g, g)
    k = (k / k.sum()).astype(np.float32)
    return tf.constant(np.tile(k[:, :, None, None], (1, 1, CANAIS, 1)))


KERNEL_DESFOQUE = _kernel_gaussiano(SIGMA_DESFOQUE)


def _sorteio(n, probabilidade):
    """Vetor (n, 1, 1, 1) com 1 onde a operação deve ser aplicada."""
    return tf.cast(tf.random.uniform((n, 1, 1, 1)) < probabilidade, tf.float32)


def _espelhar(x, n):
    return tf.where(_sorteio(n, PROB_ESPELHAR) > 0, tf.reverse(x, axis=[2]), x)


def _recortar(x, n):
    """Escolhe uma caixa por imagem e redimensiona o recorte para o tamanho original."""
    area = tf.random.uniform((n,), AREA_MINIMA, 1.0)
    log_prop = tf.random.uniform((n,), np.log(PROPORCAO[0]), np.log(PROPORCAO[1]))
    proporcao = tf.exp(log_prop)
    altura = tf.minimum(tf.sqrt(area / proporcao), 1.0)
    largura = tf.minimum(tf.sqrt(area * proporcao), 1.0)
    y0 = tf.random.uniform((n,)) * (1.0 - altura)
    x0 = tf.random.uniform((n,)) * (1.0 - largura)
    caixas = tf.stack([y0, x0, y0 + altura, x0 + largura], axis=1)

    # Imagens não sorteadas usam a caixa inteira (ficam iguais).
    sorteadas = tf.random.uniform((n, 1)) < PROB_RECORTAR
    caixas = tf.where(sorteadas, caixas, tf.constant([[0.0, 0.0, 1.0, 1.0]]))
    return tf.image.crop_and_resize(x, caixas, tf.range(n), (TAMANHO, TAMANHO))


def _ajustar_cores(x, n):
    brilho = tf.random.uniform((n, 1, 1, 1), -BRILHO, BRILHO)
    contraste = tf.random.uniform((n, 1, 1, 1), 1 - CONTRASTE, 1 + CONTRASTE)
    saturacao = tf.random.uniform((n, 1, 1, 1), 1 - SATURACAO, 1 + SATURACAO)

    media = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    x = (x - media) * contraste + media + brilho
    cinza = tf.reduce_mean(x, axis=3, keepdims=True)
    return cinza + (x - cinza) * saturacao


def _desfocar(x, n):
    """Mistura cada imagem sorteada com sua versão desfocada (peso de 30% a 100%)."""
    borrada = tf.nn.depthwise_conv2d(tf.pad(x, [[0, 0], [2, 2], [2, 2], [0, 0]], "REFLECT"),
                                     KERNEL_DESFOQUE, strides=[1, 1, 1, 1], padding="VALID")
    peso = _sorteio(n, PROB_DESFOCAR) * tf.random.uniform((n, 1, 1, 1), 0.3, 1.0)
    return x + (borrada - x) * peso


def aumentar_lote(x: tf.Tensor) -> tf.Tensor:
    """Aplica as variações aleatórias a um lote float32 em [0, 1]."""
    n = tf.shape(x)[0]
    x = _espelhar(x, n)
    x = _recortar(x, n)
    x = _ajustar_cores(x, n)
    x = _desfocar(x, n)
    return tf.clip_by_value(x, 0.0, 1.0)

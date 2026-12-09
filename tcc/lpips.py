"""LPIPS (versão 0.1, rede AlexNet) implementado em TensorFlow.

Uso:
    lpips = LPIPS()                                # baixa os pesos na primeira vez
    distancias = lpips(originais_u8, reconstrucoes_u8)   # uma distância por imagem

Quanto menor o valor, mais parecidas as imagens são para a percepção humana
(0 = idênticas). O cálculo:
  1. as imagens vão para [-1, 1] e são normalizadas por canal;
  2. passam pela AlexNet pré-treinada e são extraídas 5 camadas de ativação;
  3. em cada camada, as ativações são normalizadas no eixo dos canais, a
     diferença ao quadrado é ponderada por canal (pesos aprendidos do LPIPS) e
     tirada a média espacial;
  4. a distância é a soma das 5 camadas.

Os pesos oficiais (AlexNet do torchvision e camadas lineares do LPIPS) são
baixados uma vez, convertidos para Keras e guardados em ``dados/pesos/``.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from .config import PESOS_DIR
from .pth import ler_pth

URL_ALEXNET = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
URL_LINEAR = "https://github.com/richzhang/PerceptualSimilarity/raw/master/lpips/weights/v0.1/alex.pth"
ARQUIVO_KERAS = "lpips_alex.weights.h5"

# (filtros, kernel, stride, padding) das 5 convoluções da AlexNet
CONVOLUCOES = [(64, 11, 4, 2), (192, 5, 1, 2), (384, 3, 1, 1), (256, 3, 1, 1), (256, 3, 1, 1)]
CANAIS_SAIDA = [64, 192, 384, 256, 256]
DESLOCAMENTO = np.array([-0.030, -0.088, -0.188], np.float32)
ESCALA = np.array([0.458, 0.448, 0.450], np.float32)


def _baixar(url: str, destino: Path) -> Path:
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baixando {url}")
        urllib.request.urlretrieve(url, destino)
    return destino


def construir_rede_lpips() -> tf.keras.Model:
    """AlexNet até a 5ª convolução + camadas lineares 1x1 do LPIPS.

    Entrada: dois lotes de imagens em [-1, 1]. Saída: distância por imagem.
    """
    a = tf.keras.Input((None, None, 3), name="imagem_a")
    b = tf.keras.Input((None, None, 3), name="imagem_b")
    convs = [layers.Conv2D(f, k, strides=s, activation="relu", name=f"conv{i + 1}")
             for i, (f, k, s, _) in enumerate(CONVOLUCOES)]
    lineares = [layers.Conv2D(1, 1, use_bias=False, name=f"lin{i}") for i in range(5)]

    def ativacoes(x):
        x = (x - DESLOCAMENTO) / ESCALA
        saidas = []
        for i, conv in enumerate(convs):
            if i in (1, 2):                       # max pooling antes da 2ª e da 3ª convolução
                x = layers.MaxPool2D(3, strides=2)(x)
            x = conv(layers.ZeroPadding2D(CONVOLUCOES[i][3])(x))
            saidas.append(x)
        return saidas

    def normalizar(f):
        return f / (tf.sqrt(tf.reduce_sum(f ** 2, axis=-1, keepdims=True)) + 1e-10)

    distancia = 0.0
    for fa, fb, linear in zip(ativacoes(a), ativacoes(b), lineares):
        diferenca = (normalizar(fa) - normalizar(fb)) ** 2
        distancia += tf.reduce_mean(linear(diferenca), axis=[1, 2, 3])
    return tf.keras.Model([a, b], distancia, name="lpips_alex")


def _converter_pesos_pytorch(rede: tf.keras.Model):
    """Copia os pesos oficiais (formato PyTorch) para a rede Keras."""
    alexnet = ler_pth(_baixar(URL_ALEXNET, PESOS_DIR / "alexnet-owt-7be5be79.pth"))
    linear = ler_pth(_baixar(URL_LINEAR, PESOS_DIR / "lpips_v0.1_alex.pth"))
    indices_torch = [0, 3, 6, 8, 10]          # posição de cada Conv2d em alexnet.features
    for i, idx in enumerate(indices_torch):
        peso = alexnet[f"features.{idx}.weight"].transpose(2, 3, 1, 0)   # (out,in,h,w) -> (h,w,in,out)
        rede.get_layer(f"conv{i + 1}").set_weights([peso, alexnet[f"features.{idx}.bias"]])
    for i in range(5):
        peso = linear[f"lin{i}.model.1.weight"].transpose(2, 3, 1, 0)
        rede.get_layer(f"lin{i}").set_weights([peso])


class LPIPS:
    """Calcula a distância LPIPS entre pares de imagens uint8."""

    def __init__(self):
        self.rede = construir_rede_lpips()
        arquivo = PESOS_DIR / ARQUIVO_KERAS
        if not arquivo.exists():
            _converter_pesos_pytorch(self.rede)
            self.rede.save_weights(str(arquivo))
        self.rede.load_weights(str(arquivo))
        self._calcular = tf.function(lambda a, b: self.rede([a, b], training=False))

    def distancia(self, a, b):
        """Distância entre tensores float em [0, 1]; permite usar o LPIPS como perda."""
        return self.rede([a * 2.0 - 1.0, b * 2.0 - 1.0], training=False)

    def __call__(self, a_u8: np.ndarray, b_u8: np.ndarray, lote: int = 200) -> np.ndarray:
        resultado = []
        for i in range(0, len(a_u8), lote):
            a = tf.cast(a_u8[i:i + lote], tf.float32) / 127.5 - 1.0
            b = tf.cast(b_u8[i:i + lote], tf.float32) / 127.5 - 1.0
            resultado.append(self._calcular(a, b).numpy())
        return np.concatenate(resultado)

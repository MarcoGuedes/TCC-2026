"""Compressor treinado para taxa e distorção ao mesmo tempo (modelo "rd").

Uso:
    compressor = CompressorRD(canais=64)
    reconstrucao, bits = compressor(imagens, training=False)   # bits por imagem
    perdas = perda_rd(imagens, reconstrucao, bits, lambda_taxa=0.02)

Diferenças em relação ao CAE de ``modelos.py``:
    * totalmente convolucional: o código é um mapa 12x12xN em que cada posição
      descreve a sua região da imagem, em vez de um vetor único para a imagem toda;
    * blocos residuais em cada escala;
    * a taxa entra na perda, então a rede aprende a gastar bits onde compensa;
    * hiperprior: um segundo código, pequeno (3x3), informa a média e a escala
      de cada posição do código principal, o que reduz o custo da entropia.

Os dois códigos são arredondados para inteiros na avaliação e recebem ruído
uniforme em [-0,5; 0,5] no treino, que imita o arredondamento e deixa o gradiente
passar. Os bits são os que um codificador de entropia ideal gastaria. O decoder
só precisa dos dois códigos para reconstruir a imagem, então a taxa medida inclui
tudo o que precisaria ser transmitido.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .config import CANAIS, PIXELS, TAMANHO

FILTROS = (64, 128, 192)
MULTIPLICADORES_FILTROS = (1, 2, 3)
FATOR_REDUCAO = 2 ** len(FILTROS)     # 96 / 8 = 12
LADO_CODIGO = TAMANHO // FATOR_REDUCAO
CANAIS_HIPER = 32
FILTROS_HIPER = 128
ESCALA_MINIMA = 0.11
PESO_L1 = 1.0


def _bloco_residual(x, filtros: int):
    y = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
    y = layers.Conv2D(filtros, 3, padding="same")(y)
    return layers.ReLU()(layers.Add()([x, y]))


def _filtros_por_escala(filtros_base: int) -> tuple:
    return tuple(int(filtros_base * fator) for fator in MULTIPLICADORES_FILTROS)


def _analise(canais: int, filtros_base: int = FILTROS[0]) -> tf.keras.Model:
    """Imagem -> código principal (12x12xN)."""
    entrada = tf.keras.Input((TAMANHO, TAMANHO, CANAIS))
    x = entrada
    for filtros in _filtros_por_escala(filtros_base):
        x = layers.Conv2D(filtros, 5, strides=2, padding="same", activation="relu")(x)
        x = _bloco_residual(x, filtros)
    return tf.keras.Model(entrada, layers.Conv2D(canais, 3, padding="same")(x), name="analise")


def _sintese(canais: int, filtros_base: int = FILTROS[0]) -> tf.keras.Model:
    """Código principal -> imagem em [0, 1]."""
    por_escala = _filtros_por_escala(filtros_base)
    entrada = tf.keras.Input((LADO_CODIGO, LADO_CODIGO, canais))
    x = layers.Conv2D(por_escala[-1], 3, padding="same", activation="relu")(entrada)
    atuais = por_escala[::-1]
    proximos = atuais[1:] + (por_escala[0],)
    for filtros, seguintes in zip(atuais, proximos):
        x = _bloco_residual(x, filtros)
        x = layers.UpSampling2D()(x)
        x = layers.Conv2D(seguintes, 5, padding="same", activation="relu")(x)
    saida = layers.Conv2D(CANAIS, 3, padding="same", activation="sigmoid")(x)
    return tf.keras.Model(entrada, saida, name="sintese")


def _hiper_analise(canais: int) -> tf.keras.Model:
    """Código principal -> hipercódigo (3x3)."""
    entrada = tf.keras.Input((LADO_CODIGO, LADO_CODIGO, canais))
    x = layers.Conv2D(FILTROS_HIPER, 3, padding="same", activation="relu")(entrada)
    x = layers.Conv2D(FILTROS_HIPER, 5, strides=2, padding="same", activation="relu")(x)
    saida = layers.Conv2D(CANAIS_HIPER, 5, strides=2, padding="same")(x)
    return tf.keras.Model(entrada, saida, name="hiper_analise")


def _hiper_sintese(canais: int) -> tf.keras.Model:
    """Hipercódigo -> média e escala (bruta) de cada posição do código principal."""
    entrada = tf.keras.Input((LADO_CODIGO // 4, LADO_CODIGO // 4, CANAIS_HIPER))
    x = layers.Conv2DTranspose(FILTROS_HIPER, 5, strides=2, padding="same", activation="relu")(entrada)
    x = layers.Conv2DTranspose(FILTROS_HIPER, 5, strides=2, padding="same", activation="relu")(x)
    saida = layers.Conv2D(2 * canais, 3, padding="same")(x)
    return tf.keras.Model(entrada, saida, name="hiper_sintese")


class PriorFatorado(layers.Layer):
    """Média e escala aprendidas por canal, usadas para codificar o hipercódigo."""

    def build(self, _forma):
        self.media = self.add_weight(name="media", shape=(CANAIS_HIPER,), initializer="zeros")
        self.escala_bruta = self.add_weight(name="escala_bruta", shape=(CANAIS_HIPER,),
                                            initializer="zeros")

    def call(self, z):
        return self.media, tf.nn.softplus(self.escala_bruta) + ESCALA_MINIMA


def bits_logistica(valores, media, escala):
    """Bits de cada inteiro (deslocado pela média) sob uma distribuição logística."""
    distancia = tf.abs(valores - media)
    probabilidade = (tf.sigmoid((0.5 - distancia) / escala)
                     - tf.sigmoid((-0.5 - distancia) / escala))
    return -tf.math.log(tf.maximum(probabilidade, 1e-9)) / tf.math.log(2.0)


def _discretizar(valores, media, training: bool):
    if training:
        return valores + tf.random.uniform(tf.shape(valores), -0.5, 0.5)
    return tf.round(valores - media) + media


def _mascara_xadrez(canais: int) -> tf.Tensor:
    """1 nas posições codificadas primeiro (âncoras) e 0 nas demais, em padrão de xadrez."""
    linhas, colunas = tf.meshgrid(tf.range(LADO_CODIGO), tf.range(LADO_CODIGO), indexing="ij")
    mascara = tf.cast((linhas + colunas) % 2 == 0, tf.float32)
    return tf.tile(mascara[tf.newaxis, :, :, tf.newaxis], [1, 1, 1, canais])


def _separar_parametros(parametros):
    media, escala_bruta = tf.split(parametros, 2, axis=-1)
    return media, tf.nn.softplus(escala_bruta) + ESCALA_MINIMA


class CompressorRD(tf.keras.Model):
    """Codifica e reconstrói imagens, medindo os bits gastos por imagem.

    ``contexto=True`` codifica o código principal em duas passadas: as âncoras do
    xadrez usam só o hipercódigo, e as demais posições usam também as âncoras
    vizinhas, já conhecidas pelo decodificador. Isso reduz os bits sem mudar a
    informação que precisa ser transmitida.
    """

    def __init__(self, canais: int = 64, contexto: bool = False, filtros_base: int = FILTROS[0]):
        super().__init__(name="compressor_rd")
        self.usa_contexto = contexto
        self.analise = _analise(canais, filtros_base)
        self.sintese = _sintese(canais, filtros_base)
        self.hiper_analise = _hiper_analise(canais)
        self.hiper_sintese = _hiper_sintese(canais)
        self.prior = PriorFatorado()
        if contexto:
            self.mascara_ancoras = _mascara_xadrez(canais)
            self.contexto = layers.Conv2D(2 * canais, 5, padding="same")
            self.parametros = tf.keras.Sequential([
                layers.Conv2D(4 * canais, 1, activation="relu"),
                layers.Conv2D(3 * canais, 1, activation="relu"),
                layers.Conv2D(2 * canais, 1),
            ], name="parametros_entropia")
        self(tf.zeros((1, TAMANHO, TAMANHO, CANAIS)), training=False)   # cria os pesos

    def _bits_com_contexto(self, y, hiper, training):
        """Código discretizado e seus bits, em duas passadas (âncoras e demais posições)."""
        ancoras = self.mascara_ancoras
        sem_contexto = tf.zeros_like(hiper)
        media_a, escala_a = _separar_parametros(
            self.parametros(tf.concat([hiper, sem_contexto], -1), training=training))
        y_a = _discretizar(y, media_a, training) * ancoras

        contexto = self.contexto(y_a, training=training)
        media_b, escala_b = _separar_parametros(
            self.parametros(tf.concat([hiper, contexto], -1), training=training))
        y_b = _discretizar(y, media_b, training) * (1.0 - ancoras)

        y_q = y_a + y_b
        media = media_a * ancoras + media_b * (1.0 - ancoras)
        escala = escala_a * ancoras + escala_b * (1.0 - ancoras)
        return y_q, bits_logistica(y_q, media, escala)

    def call(self, x, training=False):
        y = self.analise(x, training=training)
        z = self.hiper_analise(y, training=training)

        media_z, escala_z = self.prior(z)
        z_q = _discretizar(z, media_z, training)
        bits_z = tf.reduce_sum(bits_logistica(z_q, media_z, escala_z), axis=[1, 2, 3])

        hiper = self.hiper_sintese(z_q, training=training)
        if self.usa_contexto:
            y_q, bits_por_posicao = self._bits_com_contexto(y, hiper, training)
        else:
            media_y, escala_y = _separar_parametros(hiper)
            y_q = _discretizar(y, media_y, training)
            bits_por_posicao = bits_logistica(y_q, media_y, escala_y)
        bits_y = tf.reduce_sum(bits_por_posicao, axis=[1, 2, 3])

        return self.sintese(y_q, training=training), bits_y + bits_z


def perda_rd(x, reconstrucao, bits, lambda_taxa: float, lpips=None, peso_lpips: float = 0.0) -> dict:
    """Distorção (1 - SSIM + L1 + LPIPS) + λ · bpp, com os componentes separados.

    Quanto maior ``lambda_taxa``, menos bits e menos qualidade. ``lpips`` é uma
    função (a, b em [0, 1]) -> distância, e reduz o embaçamento da reconstrução.
    """
    ssim = tf.reduce_mean(tf.image.ssim(x, reconstrucao, max_val=1.0))
    l1 = tf.reduce_mean(tf.abs(x - reconstrucao))
    bpp = tf.reduce_mean(bits) / PIXELS
    perdas = {"l_rec": l1, "ssim": ssim, "bpp": bpp}
    total = (1.0 - ssim) + PESO_L1 * l1 + lambda_taxa * bpp
    if peso_lpips:
        perdas["lpips"] = tf.reduce_mean(lpips(x, reconstrucao))
        total += peso_lpips * perdas["lpips"]
    perdas["l_total"] = total
    return perdas

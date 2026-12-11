"""Arquitetura inicial: encoder, decoder e discriminador PatchGAN.

TCC: Arquitetura dos Modelos Propostos; Redes Adversariais Generativas (GAN) e
Discriminador PatchGAN; Cálculo do Campo Receptivo do Discriminador.

O encoder leva uma imagem (96, 96, 3) a um vetor latente de dimensão d em [0, 1],
e o decoder faz o caminho inverso. O discriminador PatchGAN produz um mapa de
logits cujo campo receptivo define o tamanho do bloco avaliado como real ou
reconstruído. Executar ``python -m tcc.modelos`` imprime o campo receptivo e o
número de parâmetros de cada variante.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .config import CAMPOS_RECEPTIVOS, CANAIS, TAMANHO

FILTROS_ENCODER = (32, 64, 128, 256)
FILTROS_DECODER = (128, 64, 32)
FILTROS_DISCRIMINADOR = (64, 128, 256, 512)   # a última camada sempre tem 1 filtro
KERNEL = 4
LADO_GARGALO = TAMANHO // 2 ** len(FILTROS_ENCODER)   # 96 / 16 = 6


def construir_encoder(latente: int) -> tf.keras.Model:
    """4 convoluções com stride 2 (96 -> 6 pixels) e uma camada densa até o código latente.

    A saída usa sigmoide, então cada componente de z fica em [0, 1] e pode ser
    quantizada diretamente em 8 bits.
    """
    entrada = tf.keras.Input((TAMANHO, TAMANHO, CANAIS), name="imagem")
    x = entrada
    for filtros in FILTROS_ENCODER:
        x = layers.Conv2D(filtros, KERNEL, strides=2, padding="same")(x)
        x = layers.LeakyReLU(0.2)(x)
    x = layers.Flatten()(x)
    z = layers.Dense(latente, activation="sigmoid", name="z")(x)
    return tf.keras.Model(entrada, z, name="encoder")


def construir_decoder(latente: int) -> tf.keras.Model:
    """Camada densa até 6x6x256 e 4 convoluções transpostas com stride 2 (6 -> 96 pixels)."""
    entrada = tf.keras.Input((latente,), name="z")
    x = layers.Dense(LADO_GARGALO * LADO_GARGALO * FILTROS_ENCODER[-1])(entrada)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Reshape((LADO_GARGALO, LADO_GARGALO, FILTROS_ENCODER[-1]))(x)
    for filtros in FILTROS_DECODER:
        x = layers.Conv2DTranspose(filtros, KERNEL, strides=2, padding="same")(x)
        x = layers.LeakyReLU(0.2)(x)
    saida = layers.Conv2DTranspose(CANAIS, KERNEL, strides=2, padding="same",
                                   activation="sigmoid", name="reconstrucao")(x)
    return tf.keras.Model(entrada, saida, name="decoder")


def construir_patchgan(campo: str = "46", batchnorm: bool = True) -> tf.keras.Model:
    """Discriminador que classifica cada patch da imagem como real ou falso.

    ``campo`` escolhe a variante em ``CAMPOS_RECEPTIVOS`` (tamanho do patch em
    pixels). A saída é um mapa de logits, sem sigmoide, e requer entropia
    cruzada binária com ``from_logits=True``. A primeira camada não tem BatchNorm;
    ``batchnorm=False`` tira das demais também (treino adversarial mais estável).
    """
    strides = CAMPOS_RECEPTIVOS[campo]
    entrada = tf.keras.Input((TAMANHO, TAMANHO, CANAIS), name="imagem")
    x = entrada
    for i, stride in enumerate(strides[:-1]):
        x = layers.Conv2D(FILTROS_DISCRIMINADOR[i], KERNEL, strides=stride, padding="same")(x)
        if i > 0 and batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
    logits = layers.Conv2D(1, KERNEL, strides=strides[-1], padding="same", name="logits")(x)
    return tf.keras.Model(entrada, logits, name=f"patchgan_rf{campo}")


def campo_receptivo(strides, kernel: int = KERNEL) -> int:
    """Calcula o campo receptivo percorrendo as camadas da saída para a entrada.

    Começa em 1 pixel na saída e, para cada camada, aplica r = (r - 1) * stride + kernel.
    """
    r = 1
    for stride in reversed(strides):
        r = (r - 1) * stride + kernel
    return r


if __name__ == "__main__":
    for chave, strides in CAMPOS_RECEPTIVOS.items():
        d = construir_patchgan(chave)
        print(f"PatchGAN {chave}: strides={strides} campo receptivo={campo_receptivo(strides)} px "
              f"mapa de saída={d.output_shape[1:3]} parâmetros={d.count_params():,}")
    for latente in (1024, 3072):
        e, d = construir_encoder(latente), construir_decoder(latente)
        print(f"latente {latente}: encoder={e.count_params():,} decoder={d.count_params():,} parâmetros")

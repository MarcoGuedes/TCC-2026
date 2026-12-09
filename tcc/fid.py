"""FID (Fréchet Inception Distance) com a InceptionV3 do Keras.

Uso:
    fid = FID()
    ref = fid.estatisticas(originais_u8)          # média e covariância das imagens reais
    valor = fid.distancia(ref, fid.estatisticas(reconstrucoes_u8))

O FID compara a distribuição de dois conjuntos de imagens (não pares): cada
imagem é redimensionada para 299x299 e vira um vetor de 2048 características
da InceptionV3 treinada no ImageNet. Os conjuntos são resumidos por média e
covariância e comparados pela distância de Fréchet. Quanto menor, mais as
reconstruções se parecem, em conjunto, com as imagens reais.

O FID depende do número de imagens; compare sempre conjuntos do mesmo tamanho.
Os valores absolutos podem diferir um pouco de outras implementações (que usam
outra cópia dos pesos da Inception), mas a comparação entre métodos aqui é
consistente porque todos usam a mesma rede.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


class FID:
    def __init__(self):
        self.rede = tf.keras.applications.InceptionV3(include_top=False, pooling="avg",
                                                      weights="imagenet", input_shape=(299, 299, 3))
        self._extrair = tf.function(self._extrair_lote)

    def _extrair_lote(self, imagens_u8):
        x = tf.image.resize(tf.cast(imagens_u8, tf.float32), (299, 299), method="bilinear")
        x = tf.keras.applications.inception_v3.preprocess_input(x)
        return self.rede(x, training=False)

    def caracteristicas(self, imagens_u8: np.ndarray, lote: int = 100) -> np.ndarray:
        """Vetores de 2048 características, um por imagem."""
        return np.concatenate([self._extrair(imagens_u8[i:i + lote]).numpy()
                               for i in range(0, len(imagens_u8), lote)]).astype(np.float64)

    def estatisticas(self, imagens_u8: np.ndarray) -> dict:
        """Média e covariância das características do conjunto."""
        f = self.caracteristicas(imagens_u8)
        return {"media": f.mean(axis=0), "covariancia": np.cov(f, rowvar=False), "n": len(f)}

    @staticmethod
    def distancia(a: dict, b: dict) -> float:
        """||μa - μb||² + Tr(Σa) + Tr(Σb) - 2·Tr((Σa·Σb)^½).

        O traço da raiz é a soma das raízes dos autovalores de Σa·Σb, que são os
        mesmos da matriz simétrica Σa^½·Σb·Σa^½. Assim o cálculo usa só
        decomposições simétricas, mais rápidas e estáveis que a raiz da matriz.
        """
        diferenca = a["media"] - b["media"]
        w, v = np.linalg.eigh(a["covariancia"])
        raiz_a = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        autovalores = np.linalg.eigvalsh(raiz_a @ b["covariancia"] @ raiz_a)
        traco_raiz = np.sqrt(np.clip(autovalores, 0, None)).sum()
        return float(diferenca @ diferenca + np.trace(a["covariancia"]) + np.trace(b["covariancia"])
                     - 2 * traco_raiz)

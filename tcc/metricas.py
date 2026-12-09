"""Métricas de fidelidade pixel a pixel: PSNR e SSIM, uma por imagem.

Uso:
    psnr, ssim = psnr_ssim_por_imagem(originais_u8, reconstrucoes_u8)

PSNR = 10·log10(255² / MSE), em dB; maior é melhor.
SSIM compara luminância, contraste e estrutura em janelas 11x11; 1 = idênticas.
As métricas perceptuais estão em ``lpips.py`` (LPIPS) e ``fid.py`` (FID).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


@tf.function
def _psnr_ssim(a, b):
    a, b = tf.cast(a, tf.float32), tf.cast(b, tf.float32)
    return tf.image.psnr(a, b, max_val=255.0), tf.image.ssim(a, b, max_val=255.0)


def psnr_ssim_por_imagem(originais_u8: np.ndarray, reconstrucoes_u8: np.ndarray,
                         lote: int = 500) -> tuple[np.ndarray, np.ndarray]:
    psnrs, ssims = [], []
    for i in range(0, len(originais_u8), lote):
        p, s = _psnr_ssim(originais_u8[i:i + lote], reconstrucoes_u8[i:i + lote])
        psnrs.append(p.numpy())
        ssims.append(s.numpy())
    return np.concatenate(psnrs), np.concatenate(ssims)

"""Comparação com o JPEG por decis de complexidade das imagens de teste.

TCC: Resultados -- dependência da complexidade da imagem.

As imagens são ordenadas pelo bpp do JPEG com qualidade 50, que cresce com a
quantidade de detalhes, e separadas em 10 grupos de mesmo tamanho. Em cada grupo
o JPEG é interpolado no bpp de cada modelo, de modo que todos são comparados nas
mesmas imagens e com os mesmos bits. O FID fica de fora por medir um conjunto, e
não imagens isoladas.

Gera resultados/decis_complexidade.csv, com uma linha por decil e ponto de cada
modelo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import QUALIDADES_JPEG, RESULTADOS_DIR

QUALIDADE_REFERENCIA = 50
N_DECIS = 10
METRICAS = ("psnr", "ssim", "lpips")
METODOS = {"RD": "CAE", "RD-GAN": "AE-GAN"}
FILTROS_FINAIS = 128
CAMPO_PADRAO, ADV_PADRAO = 46, 0.01


def separar_em_decis(valores: np.ndarray, n_decis: int = N_DECIS) -> np.ndarray:
    """Número do grupo de cada imagem, de 0 (menor valor) a ``n_decis - 1``."""
    ordem = np.argsort(valores, kind="stable")
    grupos = np.empty(len(valores), dtype=int)
    grupos[ordem] = np.arange(len(valores)) * n_decis // len(valores)
    return grupos


def comparar_com_jpeg(modelo: dict, jpeg: list[dict], grupos: np.ndarray) -> list[dict]:
    """Médias do modelo em cada grupo e o JPEG interpolado no mesmo bpp.

    Se o modelo gasta menos ou mais bits que toda a curva do JPEG no grupo, os valores
    do JPEG ficam vazios, sem extrapolação.
    """
    linhas = []
    for decil in range(grupos.max() + 1):
        grupo = grupos == decil
        bpp = modelo["bpp"][grupo].mean()
        curva_bpp = [ponto["bpp"][grupo].mean() for ponto in jpeg]
        dentro = curva_bpp[0] <= bpp <= curva_bpp[-1]
        linha = dict(decil=decil + 1, bpp=float(bpp))
        for m in METRICAS:
            valor = modelo[m][grupo].mean()
            referencia = (np.interp(bpp, curva_bpp, [ponto[m][grupo].mean() for ponto in jpeg])
                          if dentro else np.nan)
            linha.update({m: float(valor), f"jpeg_{m}": float(referencia),
                          f"dif_{m}": float(valor - referencia)})
        linhas.append(linha)
    return linhas


def _pontos_finais(metricas: pd.DataFrame) -> pd.DataFrame:
    """CAE e AE-GAN da configuração final, com incentivo de taxa e o discriminador padrão."""
    final = (metricas["metodo"].isin(METODOS) & (metricas["filtros_base"] == FILTROS_FINAIS)
             & (metricas["contexto"].astype(str) == "True") & (metricas["lambda_taxa"] > 0))
    padrao = (metricas["metodo"] == "RD") | (metricas["campo"].fillna(CAMPO_PADRAO).eq(CAMPO_PADRAO)
                                             & metricas["lambda_adv"].eq(ADV_PADRAO))
    return metricas[final & padrao]


def executar(pasta: Path = RESULTADOS_DIR) -> pd.DataFrame:
    def ler(nome: str) -> dict:
        return dict(np.load(pasta / "por_imagem" / f"{nome}.npz"))

    jpeg = [ler(f"jpeg_q{q:02d}") for q in QUALIDADES_JPEG]
    grupos = separar_em_decis(ler(f"jpeg_q{QUALIDADE_REFERENCIA:02d}")["bpp"])

    linhas = []
    for _, ponto in _pontos_finais(pd.read_csv(pasta / "metricas.csv")).iterrows():
        for linha in comparar_com_jpeg(ler(ponto["nome"]), jpeg, grupos):
            linhas.append(dict(metodo=METODOS[ponto["metodo"]], lambda_taxa=ponto["lambda_taxa"], **linha))
    tabela = pd.DataFrame(linhas).sort_values(["metodo", "lambda_taxa", "decil"], ascending=[True, False, True])
    tabela.to_csv(pasta / "decis_complexidade.csv", index=False)
    print(f"Resultados em {pasta / 'decis_complexidade.csv'}")
    return tabela

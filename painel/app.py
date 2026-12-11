"""Painel local para analisar os resultados do experimento.

TCC: Resultados -- inspeção das curvas taxa-distorção e das reconstruções.

Aberto por ``python -m tcc painel``, ou ``streamlit run painel/app.py``. Executa
somente em localhost (http://localhost:8501), lendo as pastas ``resultados/`` e
``execucoes/``. O botão "Recarregar" atualiza a tela após novas avaliações.

Abas:
    Resumo               tabela com todos os pontos avaliados e o significado de cada métrica
    Taxa x qualidade     curva de uma métrica em função do bpp, para o JPEG e os modelos finais
    Comparação visual    imagem original (referência) ao lado das reconstruções
    Por faixa de bpp     qual método vence cada métrica nos intervalos com dados de todos os métodos
    Variações            efeito do campo receptivo, do peso adversarial e do incentivo de taxa
    Treinamento          todos os treinos, identificados por como foram feitos
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcc.config import EXECUCOES_DIR, LIMITES_FAIXAS_BPP, RESULTADOS_DIR  # noqa: E402

METODOS = ["JPEG", "CAE", "AE-GAN"]
NOMES_NO_PAINEL = {"RD": "CAE", "RD-GAN": "AE-GAN"}   # as abas de comparação mostram só os modelos finais
QUALIDADE_MINIMA_JPEG = 10   # abaixo disso a perda é grande demais para interessar à comparação
CORES = {"JPEG": "#2a78d6", "CAE": "#eb6834", "AE-GAN": "#1baf7a"}
SIMBOLOS = {"JPEG": "circle", "CAE": "square", "AE-GAN": "diamond"}
METRICAS = {
    "psnr": dict(rotulo="PSNR (dB)", maior_melhor=True, formato="{:.2f}",
                 descricao="Fidelidade pixel a pixel, derivada do erro quadrático médio."),
    "ssim": dict(rotulo="SSIM", maior_melhor=True, formato="{:.4f}",
                 descricao="Semelhança de estrutura, contraste e luminância (1 = idêntica)."),
    "lpips": dict(rotulo="LPIPS", maior_melhor=False, formato="{:.4f}",
                  descricao="Distância perceptual entre pares de imagens, medida por uma rede "
                            "neural (0 = idêntica)."),
    "fid": dict(rotulo="FID", maior_melhor=False, formato="{:.2f}",
                descricao="Distância entre as distribuições das reconstruções e das imagens "
                          "reais (avalia o conjunto, não pares)."),
}
EIXO_BPP = "Taxa (bpp)"
FILTROS_FINAIS = 128      # filtros da configuração final dos modelos
CAMPO_PADRAO, ADV_PADRAO = 46, 0.01   # discriminador usado na curva do AE-GAN
SSIM_META = 0.90          # qualidade mínima procurada no melhor treinado
BPP_COLAPSO = 0.05        # abaixo disso o código é quase constante: treino que falhou


# ====================================================================== leitura de dados
def _assinatura(*arquivos: Path) -> tuple:
    """Data de modificação dos arquivos: muda o cache quando há resultados novos."""
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in arquivos)


@st.cache_data
def carregar_metricas(assinatura) -> pd.DataFrame:
    arquivo = RESULTADOS_DIR / "metricas.csv"
    if not arquivo.exists():
        return pd.DataFrame()
    tabela = pd.read_csv(arquivo)
    tabela = tabela[manter_na_comparacao(tabela)]
    tabela["metodo"] = tabela["metodo"].replace(NOMES_NO_PAINEL)
    tabela["treino"] = tabela.apply(descrever_treino, axis=1)
    tabela["config"] = tabela.apply(descrever_ponto, axis=1)
    return tabela.sort_values(["metodo", "bpp"]).reset_index(drop=True)


def _configuracao_final(tabela: pd.DataFrame) -> pd.Series:
    return (tabela["metodo"].isin(NOMES_NO_PAINEL) & (tabela["contexto"].astype(str) == "True")
            & (tabela["filtros_base"] == FILTROS_FINAIS))


def manter_na_comparacao(tabela: pd.DataFrame) -> pd.Series:
    """JPEG a partir da qualidade mínima e a configuração final dos modelos."""
    jpeg = (tabela["metodo"] == "JPEG") & (tabela["qualidade"] >= QUALIDADE_MINIMA_JPEG)
    discriminador_padrao = (tabela["metodo"] == "RD") | (
        tabela["campo"].fillna(CAMPO_PADRAO).eq(CAMPO_PADRAO) & tabela["lambda_adv"].eq(ADV_PADRAO))
    finais = _configuracao_final(tabela) & (tabela["lambda_taxa"] > 0) & discriminador_padrao
    return jpeg | finais


def descrever_ponto(linha) -> str:
    """Texto curto que identifica um ponto: 'q=50', 'λ 0.1' ou 'λ 0.1 · λ adv 0.01'."""
    if linha["metodo"] == "JPEG":
        return f"q={int(linha['qualidade'])}"
    texto = f"λ {linha['lambda_taxa']:g}"
    if linha["metodo"] == "AE-GAN":
        texto += f" · λ adv {linha['lambda_adv']:g}"
    return texto


def descrever_treino(linha) -> str | None:
    """Variante do treino de um modelo: 'original', 'com aumento', '+20000 não rotuladas'..."""
    if linha["metodo"] == "JPEG":
        return None
    partes = []
    if str(linha.get("aumento", False)).lower() == "true":
        partes.append("com aumento de dados")
    if pd.notna(linha.get("nao_rotuladas")) and linha.get("nao_rotuladas"):
        partes.append(f"+{int(linha['nao_rotuladas'])} não rotuladas")
    if str(linha.get("contexto", False)).lower() == "true":
        partes.append("contexto")
    if pd.notna(linha.get("filtros_base")) and linha.get("filtros_base") != 64:
        partes.append(f"{int(linha['filtros_base'])} filtros")
    if pd.notna(linha.get("peso_lpips")) and linha.get("peso_lpips"):
        partes.append(f"LPIPS {linha['peso_lpips']:g}")
    return ", ".join(partes) or "original"


@st.cache_data
def carregar_por_imagem(nome: str, assinatura) -> dict:
    with np.load(RESULTADOS_DIR / "por_imagem" / f"{nome}.npz") as dados:
        return {k: dados[k] for k in dados.files}


@st.cache_data
def carregar_amostras(nome: str, assinatura) -> np.ndarray:
    return np.load(RESULTADOS_DIR / "amostras" / f"{nome}.npy")


def imagens_de_treino(cfg: dict) -> int:
    return round((5000 + cfg.get("nao_rotuladas", 0)) * (1 - cfg.get("fracao_validacao", 0.1)))


def descrever_execucao(cfg: dict) -> str:
    """Como o modelo foi treinado, por extenso: 'CAE denso · d=1024 · 22.500 imagens'."""
    modelo = cfg["modelo"]
    if modelo in ("cae", "aegan"):
        partes = [f"{'CAE' if modelo == 'cae' else 'AE-GAN'} denso", f"d={cfg['latente']}"]
    else:
        partes = [f"{'CAE' if modelo == 'rd' else 'AE-GAN'} convolucional", f"λ={cfg['lambda_taxa']:g}"]
    if modelo == "aegan":
        partes += [f"RF {cfg['campo']}", f"λ_rec={cfg['lambda_rec']:g}"]
        partes += [] if cfg.get("batchnorm_disc", True) else ["sem BatchNorm"]
        partes += ["início do CAE"] if cfg.get("iniciar_do_cae") else []
    if modelo == "rdgan":
        partes.append(f"λ_adv={cfg['lambda_adv']:g}")
    partes.append(f"{imagens_de_treino(cfg):,} imagens".replace(",", "."))
    partes += ["com aumento de dados"] if cfg.get("aumento") else []
    if modelo in ("rd", "rdgan"):
        partes += ["contexto"] if cfg.get("contexto") else []
        partes += [f"{cfg['filtros_base']} filtros"] if cfg.get("filtros_base", 64) != 64 else []
        partes += [f"LPIPS {cfg['peso_lpips']:g}"] if cfg.get("peso_lpips") else []
    return " · ".join(partes)


@st.cache_data
def carregar_historicos(assinatura) -> pd.DataFrame:
    tabelas = []
    for arquivo in sorted(EXECUCOES_DIR.glob("*/historico.csv")):
        config = arquivo.parent / "config.json"
        if not config.exists():
            continue
        tabela = pd.read_csv(arquivo)
        tabela["pasta"] = arquivo.parent.name
        tabela["execucao"] = descrever_execucao(json.loads(config.read_text()))
        tabelas.append(tabela)
    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()


def classificar_faixa(bpp: float, limites: tuple[float, float]) -> str:
    if bpp < limites[0]:
        return "baixa"
    return "média" if bpp < limites[1] else "alta"


def intervalos_comuns(tabela: pd.DataFrame) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Percorre os pontos em ordem de bpp e fecha um intervalo quando todos os métodos apareceram.

    Retorna os intervalos e os pontos que sobraram sem todos os métodos por perto.
    """
    metodos = set(tabela["metodo"])
    intervalos, atual = [], []
    for _, ponto in tabela.sort_values("bpp").iterrows():
        atual.append(ponto)
        if {p["metodo"] for p in atual} == metodos:
            intervalos.append(pd.DataFrame(atual))
            atual = []
    return intervalos, pd.DataFrame(atual)


def taxa_comum(tabela: pd.DataFrame, inicio: float, fim: float) -> float:
    """Centro do intervalo, ajustado para o trecho medido por todos os métodos."""
    bpp = tabela.groupby("metodo")["bpp"]
    return float(np.clip((inicio + fim) / 2, bpp.min().max(), bpp.max().min()))


def valor_na_taxa(tabela: pd.DataFrame, metodo: str, metrica: str, bpp: float) -> float:
    """Valor interpolado na curva do método. Fora do trecho medido não há valor."""
    curva = tabela[tabela["metodo"] == metodo].sort_values("bpp")
    if curva.empty or not curva["bpp"].min() <= bpp <= curva["bpp"].max():
        return np.nan
    return float(np.interp(bpp, curva["bpp"], curva[metrica]))


def melhor_indice(valores: pd.Series, metrica: str):
    return valores.idxmax() if METRICAS[metrica]["maior_melhor"] else valores.idxmin()


def seta(metrica: str) -> str:
    return "↑ maior é melhor" if METRICAS[metrica]["maior_melhor"] else "↓ menor é melhor"


# ====================================================================== componentes
def grafico_base(titulo_y: str, titulo_x: str = EIXO_BPP) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10), hovermode="closest",
                      legend=dict(orientation="h", y=1.08, x=0),
                      xaxis=dict(title=titulo_x, gridcolor="rgba(128,128,128,0.15)", zeroline=False),
                      yaxis=dict(title=titulo_y, gridcolor="rgba(128,128,128,0.15)", zeroline=False))
    return fig


def sombrear_faixas(fig: go.Figure, limites: tuple[float, float], x_max: float):
    for inicio, fim, nome in [(0, limites[0], "baixa"), (limites[0], limites[1], "média"),
                              (limites[1], max(x_max, limites[1]) * 1.05, "alta")]:
        fig.add_vrect(x0=inicio, x1=fim, line_width=0, layer="below",
                      fillcolor="rgba(128,128,128,0.07)" if nome == "média" else "rgba(0,0,0,0)",
                      annotation_text=f"taxa {nome}", annotation_position="top left",
                      annotation_font_size=11, annotation_font_color="gray")
    for limite in limites:
        fig.add_vline(x=limite, line_width=1, line_dash="dot", line_color="gray")


def imagem_ampliada(imagem: np.ndarray, fator: int) -> np.ndarray:
    """Amplia sem suavizar (vizinho mais próximo), para os artefatos ficarem visíveis."""
    return np.repeat(np.repeat(imagem, fator, axis=0), fator, axis=1)


def mapa_diferenca(original: np.ndarray, reconstrucao: np.ndarray, ganho: float) -> np.ndarray:
    """Erro absoluto por pixel, ampliado pelo ganho (preto = sem erro)."""
    erro = np.abs(original.astype(np.int16) - reconstrucao.astype(np.int16)).mean(axis=-1)
    return np.clip(erro * ganho, 0, 255).astype(np.uint8)


# ====================================================================== abas
def aba_resumo(tabela: pd.DataFrame, limites):
    colunas = st.columns(1 + len(METODOS))
    colunas[0].metric("Pontos avaliados", len(tabela))
    for coluna, metodo in zip(colunas[1:], METODOS):
        coluna.metric(metodo, int((tabela["metodo"] == metodo).sum()))

    st.markdown("##### Como ler as métricas")
    referencia = pd.DataFrame([{"Métrica": m["rotulo"], "Melhor quando": seta(k).split(" ", 1)[1],
                                "O que mede": m["descricao"]} for k, m in METRICAS.items()])
    referencia.loc[len(referencia)] = {
        "Métrica": "bpp", "Melhor quando": "menor (mais compressão)",
        "O que mede": "Bits por pixel. JPEG: só os dados codificados (bpp total inclui o cabeçalho). "
                      "Modelos: bits estimados pelo modelo de entropia aprendido, sem gerar um arquivo real."}
    st.dataframe(referencia, hide_index=True, width="stretch")

    st.markdown("##### Todos os pontos")
    exibir = tabela.assign(faixa=tabela["bpp"].apply(lambda b: classificar_faixa(b, limites)))
    colunas = ["metodo", "config", "faixa", "bpp", "bpp_total", "psnr", "ssim",
               "lpips", "fid", "epocas", "n_imagens", "nome"]
    st.dataframe(exibir[colunas], hide_index=True, width="stretch", column_config={
        "metodo": "Método", "config": "Configuração", "faixa": "Faixa",
        "bpp": st.column_config.NumberColumn("bpp", format="%.3f"),
        "bpp_total": st.column_config.NumberColumn("bpp total", format="%.3f"),
        "psnr": st.column_config.NumberColumn("PSNR ↑", format="%.2f"),
        "ssim": st.column_config.NumberColumn("SSIM ↑", format="%.4f"),
        "lpips": st.column_config.NumberColumn("LPIPS ↓", format="%.4f"),
        "fid": st.column_config.NumberColumn("FID ↓", format="%.2f"),
        "epocas": "Épocas", "n_imagens": "Imagens", "nome": "Execução"})
    st.download_button("Baixar tabela (CSV)", exibir[colunas].to_csv(index=False).encode("utf-8"),
                       "metricas.csv", "text/csv")


def aba_curvas(tabela: pd.DataFrame, limites):
    c1, c3 = st.columns([2, 1])
    metrica = c1.radio("Métrica", list(METRICAS), horizontal=True,
                       format_func=lambda k: METRICAS[k]["rotulo"])
    bpp_jpeg = c3.radio("bpp do JPEG", ["só dados (comparável)", "arquivo inteiro"])
    coluna_x_jpeg = "bpp" if bpp_jpeg.startswith("só") else "bpp_total"
    st.caption(f"{METRICAS[metrica]['rotulo']}: {seta(metrica)}. "
               "Passe o mouse sobre um ponto para ver a configuração.")

    fig = grafico_base(METRICAS[metrica]["rotulo"])
    for metodo in METODOS:
        dados = tabela[tabela["metodo"] == metodo]
        if dados.empty:
            continue
        x = coluna_x_jpeg if metodo == "JPEG" else "bpp"
        fig.add_trace(_curva(dados, x, metrica, metodo, metodo, "solid"))
    sombrear_faixas(fig, limites, tabela["bpp"].max())
    st.plotly_chart(fig, width="stretch")


def _curva(dados, x, metrica, metodo, nome, traco) -> go.Scatter:
    dados = dados.sort_values(x)
    return go.Scatter(
        x=dados[x], y=dados[metrica], name=nome, mode="lines+markers",
        line=dict(color=CORES[metodo], width=2, dash=traco),
        marker=dict(symbol=SIMBOLOS[metodo], size=9, color=CORES[metodo],
                    line=dict(width=2, color="white")),
        customdata=np.stack([dados["config"], dados["bpp"]], axis=-1),
        hovertemplate=f"<b>{metodo}</b> %{{customdata[0]}}<br>bpp %{{x:.3f}}<br>"
                      f"{METRICAS[metrica]['rotulo']} %{{y:.4f}}<extra></extra>")


def melhor_treinado(dados: pd.DataFrame) -> int:
    """Índice do menor bpp com SSIM >= SSIM_META; se nenhum atingir, o de maior SSIM."""
    validos = dados[dados["bpp"] >= BPP_COLAPSO]
    atingem = validos[validos["ssim"] >= SSIM_META]
    return atingem["bpp"].idxmin() if not atingem.empty else validos["ssim"].idxmax()


def aba_visual(tabela: pd.DataFrame):
    arquivo_original = RESULTADOS_DIR / "amostras" / "original.npy"
    if not arquivo_original.exists():
        st.info("Ainda não há amostras. Rode `python -m tcc avaliar`.")
        return
    assinatura = _assinatura(arquivo_original)
    originais = carregar_amostras("original", assinatura)
    indices = np.load(RESULTADOS_DIR / "amostras" / "indices.npy")
    arquivo_posicoes = RESULTADOS_DIR / "posicoes_teste.npy"
    posicoes_oficiais = np.load(arquivo_posicoes) if arquivo_posicoes.exists() else None

    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    posicao = c1.slider("Imagem de teste", 0, len(originais) - 1, 0,
                        help="Imagens fixas, sorteadas do conjunto de teste.")
    bpp_alvo = c2.slider("bpp desejado", 0.05, float(max(2.0, tabela["bpp"].max())), 0.7, 0.05,
                         help="O JPEG usa o ponto com bpp médio mais próximo. Os modelos também, "
                              "se a opção de melhor treinado estiver desligada.")
    fator = c3.select_slider("Zoom", [1, 2, 3, 4], 3)
    diferenca = c4.toggle("Mapa de erro", help="Mostra |original - reconstrução| ampliado 4x.")

    melhores = st.toggle(
        "Melhor treinado de cada modelo", True,
        help=f"Menor bpp com SSIM de pelo menos {SSIM_META:.2f}; se nenhum atingir, o de maior SSIM. "
             "Treinos que colapsaram ficam de fora.")

    def descrever_opcao(i) -> str:
        linha = tabela.loc[i]
        variante = "" if pd.isna(linha["treino"]) or linha["treino"] == "original" else f" · {linha['treino']}"
        return f"{linha['config']}{variante}  ({linha['bpp']:.3f} bpp)"

    # Ponto de cada método: o melhor treinado ou o mais próximo do bpp desejado, ajustável à mão.
    escolhidos = {}
    presentes = [m for m in METODOS if (tabela["metodo"] == m).any()]
    for coluna, metodo in zip(st.columns(1 + len(presentes))[1:], presentes):
        dados = tabela[tabela["metodo"] == metodo]
        opcoes = list(dados.index)
        if melhores and metodo != "JPEG":
            padrao = melhor_treinado(dados)
        else:
            padrao = (dados["bpp"] - bpp_alvo).abs().idxmin()
        escolhidos[metodo] = coluna.selectbox(
            metodo, opcoes, index=opcoes.index(padrao), key=f"sel_{metodo}_{bpp_alvo}_{melhores}",
            format_func=descrever_opcao)

    original = originais[posicao]
    paineis = st.columns(1 + len(escolhidos))
    with paineis[0]:
        st.markdown("**Original (referência)**")
        st.image(imagem_ampliada(original, fator), width="stretch")
        oficial = indices[posicao] if posicoes_oficiais is None else posicoes_oficiais[indices[posicao]]
        st.caption(f"índice no teste oficial do STL-10: {int(oficial)} · 24 bpp sem compressão")

    for painel, (metodo, i) in zip(paineis[1:], escolhidos.items()):
        linha = tabela.loc[i]
        reconstrucao = carregar_amostras(linha["nome"], assinatura)[posicao]
        medidas = carregar_por_imagem(linha["nome"], assinatura)
        k = int(indices[posicao])
        with painel:
            st.markdown(f"**{metodo}** · {linha['config']}")
            imagem = mapa_diferenca(original, reconstrucao, 4) if diferenca else reconstrucao
            st.image(imagem_ampliada(imagem, fator), width="stretch")
            st.caption(
                f"bpp **{medidas['bpp'][k]:.3f}** · PSNR **{medidas['psnr'][k]:.2f}** dB · "
                f"SSIM **{medidas['ssim'][k]:.4f}** · LPIPS **{medidas['lpips'][k]:.4f}**")
            st.caption(f"média no teste: {linha['bpp']:.3f} bpp · PSNR {linha['psnr']:.2f} · "
                       f"LPIPS {linha['lpips']:.4f} · FID {linha['fid']:.2f}")

    st.markdown("##### Todos os métodos lado a lado")
    n = st.select_slider("Imagens por linha", [4, 6, 8, 12, 16], 8, key="grade_n")
    st.caption("Cada linha é um método, e cada coluna é a mesma imagem de teste.")

    def linha_da_grade(rotulo: str, detalhe: str, imagens: np.ndarray):
        texto, figura = st.columns([1, 7], vertical_alignment="center")
        texto.markdown(f"**{rotulo}**")
        texto.caption(detalhe)
        figura.image(np.concatenate(list(imagens), axis=1), width="stretch")

    linha_da_grade("Original", "referência", originais[:n])
    for metodo, i in escolhidos.items():
        linha = tabela.loc[i]
        recs = carregar_amostras(linha["nome"], assinatura)[:n]
        if diferenca:
            recs = np.stack([mapa_diferenca(o, r, 4) for o, r in zip(originais[:n], recs)])
        linha_da_grade(metodo, f"{linha['config']} · {linha['bpp']:.3f} bpp · SSIM {linha['ssim']:.3f}", recs)


def _comparar_intervalo(tabela: pd.DataFrame, pontos: pd.DataFrame, bpp: float) -> pd.DataFrame:
    """Uma linha por método, com os pontos medidos no intervalo e as métricas no mesmo bpp."""
    linhas = []
    for metodo in METODOS:
        medidos = pontos[pontos["metodo"] == metodo]
        if medidos.empty:
            continue
        linha = {"Método": metodo, "Pontos medidos": ", ".join(
            f"{p['config']} ({p['bpp']:.2f} bpp)" for _, p in medidos.iterrows())}
        linha.update({m: valor_na_taxa(tabela, metodo, m, bpp) for m in METRICAS})
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _mostrar_intervalo(comparacao: pd.DataFrame, vencedores: dict):
    def destacar(coluna):
        chave = next(k for k, m in METRICAS.items() if m["rotulo"] == coluna.name)
        return ["font-weight: bold; background-color: rgba(27,175,122,0.18)"
                if metodo == vencedores[chave] else "" for metodo in comparacao["Método"]]

    visivel = comparacao.copy()
    for m, info in METRICAS.items():
        visivel[info["rotulo"]] = visivel.pop(m).map(info["formato"].format)
    rotulos = [info["rotulo"] for info in METRICAS.values()]
    st.dataframe(visivel.style.apply(destacar, subset=rotulos), hide_index=True, width="stretch")


def aba_faixas(tabela: pd.DataFrame):
    st.markdown("Cada intervalo tem pelo menos um ponto medido de cada método. Para a comparação ser "
                "justa, os métodos são comparados **no mesmo bpp**, com os valores interpolados nas "
                "suas curvas, porque um ponto com mais bits tende a ter mais qualidade.")
    if tabela["metodo"].nunique() < 2:
        st.caption("Selecione ao menos dois métodos para comparar.")
        return
    intervalos, sobras = intervalos_comuns(tabela)

    resumo, comparacoes = [], []
    for pontos in intervalos:
        inicio, fim = pontos["bpp"].min(), pontos["bpp"].max()
        bpp = taxa_comum(tabela, inicio, fim)
        comparacao = _comparar_intervalo(tabela, pontos, bpp)
        vencedores = {m: comparacao.loc[melhor_indice(comparacao[m], m), "Método"] for m in METRICAS}
        comparacoes.append((inicio, fim, bpp, comparacao, vencedores))
        resumo.append({"Intervalo (bpp)": f"{inicio:.2f} a {fim:.2f}", "Comparado em (bpp)": f"{bpp:.2f}",
                       **{f"{METRICAS[m]['rotulo']} {seta(m)[0]}": v for m, v in vencedores.items()}})

    st.markdown("#### Melhor método em cada intervalo")
    st.dataframe(pd.DataFrame(resumo), hide_index=True, width="stretch")
    vitorias = pd.Series([v for *_, vencedores in comparacoes for v in vencedores.values()]).value_counts()
    total = " · ".join(f"{metodo}: **{vitorias.get(metodo, 0)}**" for metodo in METODOS
                       if metodo in set(tabela["metodo"]))
    st.markdown(f"Vitórias por método e métrica: {total}")
    st.caption("Cada treino foi feito uma única vez, então diferenças muito pequenas entre métodos "
               "não bastam para apontar um vencedor.")
    if not sobras.empty:
        fora = ", ".join(f"{p['metodo']} {p['config']} ({p['bpp']:.2f} bpp)" for _, p in sobras.iterrows())
        st.caption(f"Fora dos intervalos, por não haver dados de todos os métodos: {fora}.")

    for inicio, fim, bpp, comparacao, vencedores in comparacoes:
        st.markdown(f"#### De {inicio:.2f} a {fim:.2f} bpp, comparado em {bpp:.2f} bpp")
        _mostrar_intervalo(comparacao, vencedores)

    st.markdown("#### Comparação em outro bpp")
    st.caption("Valor de cada método no bpp escolhido, interpolado linearmente entre os pontos "
               "da sua curva. Fora do intervalo medido o valor não é extrapolado.")
    bpp = st.slider("bpp", 0.05, float(max(2.0, tabela["bpp"].max())), 0.5, 0.05, key="bpp_interp")
    linhas = [{"Método": metodo, **{METRICAS[m]["rotulo"]: valor_na_taxa(tabela, metodo, m, bpp)
                                    for m in METRICAS}}
              for metodo in METODOS if metodo in set(tabela["metodo"])]
    st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")


@st.cache_data
def carregar_variacoes(assinatura) -> pd.DataFrame:
    tabela = pd.read_csv(RESULTADOS_DIR / "metricas.csv")
    return tabela[_configuracao_final(tabela)]


def aba_variacoes():
    tabela = carregar_variacoes(_assinatura(RESULTADOS_DIR / "metricas.csv"))
    colunas = {"bpp": "bpp", "psnr": "PSNR ↑", "ssim": "SSIM ↑", "lpips": "LPIPS ↓", "fid": "FID ↓"}

    st.markdown("##### AE-GAN: campo receptivo e peso adversarial")
    st.caption("Todos com λ = 0,1. O peso adversarial 0,01 equivale, de forma aproximada, a λ_rec = 100, e 0,1 a λ_rec = 10.")
    gan = tabela[(tabela["metodo"] == "RD-GAN") & (tabela["lambda_taxa"] == 0.1)]
    gan = gan.assign(campo=gan["campo"].fillna(CAMPO_PADRAO).astype(int)).sort_values(["lambda_adv", "campo"])
    st.dataframe(gan[["campo", "lambda_adv", *colunas]].rename(
        columns={"campo": "Campo receptivo", "lambda_adv": "Peso adversarial", **colunas}).round(3),
        hide_index=True, width="stretch")

    st.markdown("##### CAE: efeito do incentivo de taxa")
    st.caption("λ = 0 significa sem incentivo: o modelo só aprende a reconstruir, e os bits são apenas medidos.")
    cae = tabela[tabela["metodo"] == "RD"].sort_values("lambda_taxa")
    st.dataframe(cae[["lambda_taxa", *colunas]].rename(columns={"lambda_taxa": "λ", **colunas}).round(3),
                 hide_index=True, width="stretch")


def aba_treino():
    historicos = carregar_historicos(_assinatura(*EXECUCOES_DIR.glob("*/historico.csv")))
    if historicos.empty:
        st.info("Nenhum treino encontrado em execucoes/.")
        return
    execucoes = sorted(historicos["execucao"].unique())
    c1, c2 = st.columns([3, 1])
    finais = [e for e in execucoes if "convolucional" in e and "contexto" in e]
    escolhidas = c1.multiselect("Treinos", execucoes, finais or execucoes[:4])
    colunas = [c for c in ["val_l1", "val_psnr", "val_ssim", "val_bpp", "l_rec", "l_adv", "l_d",
                           "l_total", "segundos"] if c in historicos.columns]
    nomes = {"val_l1": "L1 de validação", "val_psnr": "PSNR de validação (dB)",
             "val_ssim": "SSIM de validação", "val_bpp": "bpp de validação",
             "l_rec": "L1 de treino", "l_adv": "Perda adversarial", "l_d": "Perda do discriminador",
             "l_total": "Perda total", "segundos": "Segundos por época"}
    coluna = c2.selectbox("Curva", colunas, format_func=nomes.get)

    fig = grafico_base(nomes[coluna], "Época")
    fig.update_layout(hovermode="x unified")
    for execucao in escolhidas:
        dados = historicos[historicos["execucao"] == execucao]
        if dados[coluna].notna().any():
            fig.add_trace(go.Scatter(x=dados["epoca"], y=dados[coluna], name=execucao,
                                     mode="lines", line=dict(width=2)))
    st.plotly_chart(fig, width="stretch")

    resumo = []
    for execucao in execucoes:
        dados = historicos[historicos["execucao"] == execucao]
        fim = EXECUCOES_DIR / dados["pasta"].iloc[0] / "concluido.json"
        resumo.append({"Treino": execucao, "Épocas": int(dados["epoca"].max()),
                       "Melhor L1 val.": dados["val_l1"].min(),
                       "Situação": json.loads(fim.read_text())["motivo"] if fim.exists()
                       else "em andamento",
                       "Tempo total (min)": dados["segundos"].sum() / 60})
    st.dataframe(pd.DataFrame(resumo), hide_index=True, width="stretch", column_config={
        "Melhor L1 val.": st.column_config.NumberColumn(format="%.4f"),
        "Tempo total (min)": st.column_config.NumberColumn(format="%.1f")})


# ====================================================================== página
def main():
    st.set_page_config(page_title="Resultados — JPEG x CAE x AE-GAN", page_icon="🖼️", layout="wide")
    st.title("Compressão de imagens: JPEG × CAE × AE-GAN")

    with st.sidebar:
        st.header("Filtros")
        if st.button("🔄 Recarregar resultados", width="stretch"):
            st.cache_data.clear()
        tabela = carregar_metricas(_assinatura(RESULTADOS_DIR / "metricas.csv"))
        metodos = st.multiselect("Métodos", METODOS, METODOS)
        st.subheader("Faixas de bpp")
        baixa = st.number_input("baixa / média", 0.05, 5.0, float(LIMITES_FAIXAS_BPP[0]), 0.05)
        alta = st.number_input("média / alta", 0.1, 8.0, float(LIMITES_FAIXAS_BPP[1]), 0.05)
        limites = (min(baixa, alta), max(baixa, alta))
        st.caption(f"Dados: `{RESULTADOS_DIR}`")

    if tabela.empty:
        st.info("Ainda não há resultados. Rode `python -m tcc avaliar` (ou `python -m tcc tudo`) "
                "e clique em **Recarregar resultados**.")
        aba_treino()
        return
    tabela = tabela[tabela["metodo"].isin(metodos)]

    abas = st.tabs(["📋 Resumo", "📈 Taxa × qualidade", "🖼️ Comparação visual",
                    "🏁 Por faixa de bpp", "🧪 Variações", "📉 Treinamento"])
    with abas[0]:
        aba_resumo(tabela, limites)
    with abas[1]:
        aba_curvas(tabela, limites)
    with abas[2]:
        aba_visual(tabela)
    with abas[3]:
        aba_faixas(tabela)
    with abas[4]:
        aba_variacoes()
    with abas[5]:
        aba_treino()


main()

"""Configuração central: pastas, hiperparâmetros e grade de experimentos.

Para mudar o experimento, altere os valores deste arquivo. Cada treino grava a
configuração usada em ``execucoes/<nome>/config.json``, então mudanças aqui não
afetam execuções que já terminaram.

Este módulo não importa o TensorFlow, para que o painel também possa usá-lo.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

# ---------------------------------------------------------------- pastas
RAIZ = Path(__file__).resolve().parents[1]
DADOS_DIR = RAIZ / "dados"              # STL-10 e pesos pré-treinados das métricas
PESOS_DIR = DADOS_DIR / "pesos"
EXECUCOES_DIR = RAIZ / "execucoes"      # uma subpasta por treino (checkpoints, histórico)
RESULTADOS_DIR = RAIZ / "resultados"    # métricas e amostras lidas pelo painel

# ---------------------------------------------------------------- imagens
TAMANHO = 96
CANAIS = 3
PIXELS = TAMANHO * TAMANHO

# ---------------------------------------------------------------- grade de experimentos
# Dimensão do código latente. Cada valor gera um ponto diferente de bpp.
DIMENSOES_LATENTES = [1024, 1536, 2048, 3072]

# Variantes do discriminador PatchGAN: stride de cada camada convolucional
# (todas com kernel 4x4). A chave é o campo receptivo resultante, em pixels.
CAMPOS_RECEPTIVOS = {
    "16": (2, 1, 1),
    "46": (2, 2, 2, 2),
    "94": (2, 2, 2, 2, 2),
}

# Pesos da perda de reconstrução testados no AE-GAN (o peso adversarial fica em 1).
LAMBDAS_REC = [100.0, 10.0]

# Pesos da taxa testados no compressor "rd" (cada valor gera um ponto de bpp; maior = menos bits).
# São os da configuração final; as opções dela (--contexto, --filtros-base 128, --peso-lpips 0.1)
# vão na linha de comando, porque os padrões de ConfigTreino também leem execuções antigas.
LAMBDAS_TAXA = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.0005]

# Fatores de qualidade do JPEG (1 = pior, 95 = melhor).
QUALIDADES_JPEG = [10, 20, 35, 50, 70, 85, 95]

# ---------------------------------------------------------------- avaliação
N_AMOSTRAS_PAINEL = 64      # imagens de teste guardadas para a comparação visual no painel
SEMENTE_AMOSTRAS = 0
LIMITES_FAIXAS_BPP = (0.5, 1.0)   # faixas do Resumo e do gráfico do painel (ajustáveis na barra lateral);
                                  # a aba "Por faixa de bpp" calcula as suas a partir dos pontos medidos


@dataclass
class ConfigTreino:
    """Hiperparâmetros de um treino. Os valores padrão são os do experimento."""

    modelo: str = "cae"             # "cae", "aegan", "rd" (tcc/compressor.py) ou "rdgan" (rd + discriminador)
    latente: int = 1024             # dimensão do código latente (cae e aegan)
    lambda_taxa: float = 0.02       # peso da taxa na perda (rd e rdgan)
    canais_codigo: int = 64         # canais do código 12x12 (rd e rdgan)
    contexto: bool = False          # rd e rdgan: modelo de contexto em xadrez (menos bits)
    filtros_base: int = 64          # rd e rdgan: filtros da primeira escala (maior = rede maior)
    peso_lpips: float = 0.0         # rd e rdgan: peso do LPIPS na perda (reduz o embaçamento)
    campo: str = "46"               # campo receptivo do discriminador (aegan e rdgan)
    lambda_rec: float = 100.0       # peso da perda L1 (só aegan)
    lambda_adv: float = 1.0         # peso da perda adversarial (só aegan)
    epocas: int = 100
    lote: int = 32
    taxa_aprendizado: float = 2e-4
    beta_1: float = 0.5
    beta_2: float = 0.999
    decaimento_pesos: float = 1e-4
    paciencia: int = 10             # early stopping pela L1 de validação (só cae; 0 desliga)
    semente: int = 41
    fracao_validacao: float = 0.1
    nao_rotuladas: int = 0          # quantas imagens não rotuladas somar ao treino (0 = nenhuma)
    aumento: bool = False           # espelhamento, recortes, cores e desfoque no treino (tcc/aumento.py)
    iniciar_do_cae: bool = False    # aegan: começa do CAE já treinado com o mesmo d e os mesmos dados
    batchnorm_disc: bool = True     # aegan: BatchNorm no discriminador (False = mais estável)
    dados_sinteticos: bool = False  # usa imagens geradas, para testar sem baixar o STL-10
    passos_por_epoca: int = 0       # 0 = época completa; >0 só para testes rápidos
    nome: str = ""                  # vazio = nome automático

    @property
    def nome_execucao(self) -> str:
        if self.nome:
            return self.nome
        # Variações do treino entram no nome: _aum (aumento de dados), _nr<n> (não rotuladas).
        extra = ("_aum" if self.aumento else "") + (f"_nr{self.nao_rotuladas}"
                                                    if self.nao_rotuladas else "")
        if self.modelo in ("rd", "rdgan"):
            extra += ("_ctx" if self.contexto else "")
            extra += f"_f{self.filtros_base}" if self.filtros_base != 64 else ""
            extra += f"_lp{self.peso_lpips:g}" if self.peso_lpips else ""
            if self.modelo == "rdgan":
                extra += f"_adv{self.lambda_adv:g}_rf{self.campo}"
            return f"{self.modelo}_l{self.lambda_taxa:g}{extra}_s{self.semente}"
        if self.modelo == "cae":
            return f"cae_d{self.latente}{extra}_s{self.semente}"
        if not self.batchnorm_disc:
            extra += "_sembn"
        if self.iniciar_do_cae:
            extra += "_inicae"
        return (f"aegan_d{self.latente}_rf{self.campo}_lrec{self.lambda_rec:g}"
                f"{extra}_s{self.semente}")

    def config_cae(self) -> "ConfigTreino":
        """O CAE equivalente (mesmo d, semente e dados), usado por ``iniciar_do_cae``."""
        return ConfigTreino(modelo="cae", latente=self.latente, semente=self.semente,
                            aumento=self.aumento, nao_rotuladas=self.nao_rotuladas,
                            fracao_validacao=self.fracao_validacao,
                            dados_sinteticos=self.dados_sinteticos)

    def config_rd(self) -> "ConfigTreino":
        """O compressor RD equivalente, de onde o rdgan começa."""
        return replace(self, modelo="rd", nome="")

    def para_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def de_dict(cls, valores: dict) -> "ConfigTreino":
        """Cria a configuração a partir de um dict, ignorando chaves desconhecidas."""
        conhecidas = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in valores.items() if k in conhecidas})

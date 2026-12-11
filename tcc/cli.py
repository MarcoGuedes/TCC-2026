"""Interface de linha de comando do experimento, executada na raiz do projeto.

    python -m tcc baixar                         baixa o STL-10
    python -m tcc treinar --modelo cae --latente 1024
    python -m tcc treinar --modelo aegan --latente 1024 --campo 46 --lambda-rec 100
    python -m tcc grade cae                      treina todos os CAE da grade
    python -m tcc grade aegan                    treina todos os AE-GAN da grade
    python -m tcc grade rd --nao-rotuladas 20000 treina o compressor RD em cada peso da taxa
    python -m tcc avaliar                        avalia JPEG e modelos ainda não avaliados
    python -m tcc teste-extra --conjuntos 96 4k  avalia imagens fora do treino, da validação e do teste
    python -m tcc decis                          compara com o JPEG por decis de complexidade
    python -m tcc tudo                           baixar + grade cae + grade aegan + avaliar
    python -m tcc tudo --aumento                 o mesmo, com aumento de dados no treino
    python -m tcc painel                         abre a tela de resultados no navegador

A opção ``--ajuda`` lista as opções de cada comando. Treinos interrompidos
continuam da última época concluída quando o mesmo comando é repetido.
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys

import pandas as pd

from .config import (CAMPOS_RECEPTIVOS, DIMENSOES_LATENTES, EXECUCOES_DIR, LAMBDAS_REC, LAMBDAS_TAXA,
                     QUALIDADES_JPEG, RAIZ, RESULTADOS_DIR, ConfigTreino)


def _configs_da_grade(modelo: str, latentes, campos, lambdas, lambdas_taxa=LAMBDAS_TAXA,
                      **extras) -> list[ConfigTreino]:
    if modelo in ("rd", "rdgan"):
        return [ConfigTreino(modelo=modelo, lambda_taxa=l, **extras) for l in lambdas_taxa]
    if modelo == "cae":
        return [ConfigTreino(modelo="cae", latente=d, **extras) for d in latentes]
    return [ConfigTreino(modelo="aegan", latente=d, campo=c, lambda_rec=l, **extras)
            for d, c, l in itertools.product(latentes, campos, lambdas)]


def _extras(args) -> dict:
    """Opções de treino comuns a ``treinar`` e ``grade``."""
    extras = dict(semente=args.semente, nao_rotuladas=args.nao_rotuladas, aumento=args.aumento,
                  iniciar_do_cae=args.iniciar_do_cae, batchnorm_disc=not args.sem_batchnorm,
                  contexto=args.contexto, filtros_base=args.filtros_base, peso_lpips=args.peso_lpips)
    opcionais = dict(epocas=args.epocas, lambda_adv=args.lambda_adv, taxa_aprendizado=args.taxa_aprendizado)
    return {**extras, **{chave: valor for chave, valor in opcionais.items() if valor is not None}}


def cmd_baixar(args):
    from .dados import baixar_stl10
    baixar_stl10(incluir_nao_rotuladas=args.nao_rotuladas > 0)


def cmd_treinar(args):
    from .treino import configurar_gpu, treinar
    print("GPUs:", configurar_gpu() or "nenhuma (treino na CPU)")
    treinar(ConfigTreino(modelo=args.modelo, latente=args.latente, campo=args.campo,
                         lambda_rec=args.lambda_rec, lambda_taxa=args.lambda_taxa, **_extras(args)))


def cmd_grade(args):
    from .treino import configurar_gpu, execucao_concluida, treinar
    print("GPUs:", configurar_gpu() or "nenhuma (treino na CPU)")
    configs = _configs_da_grade(args.modelo, args.latentes, args.campos, args.lambdas,
                                args.lambdas_taxa, **_extras(args))
    for i, cfg in enumerate(configs, 1):
        estado = "concluído" if execucao_concluida(cfg) else "a treinar"
        print(f"\n===== [{i}/{len(configs)}] {cfg.nome_execucao} ({estado}) =====")
        treinar(cfg)


def cmd_avaliar(args):
    from .avaliacao import Avaliador, avaliar_execucao, avaliar_jpeg
    from .treino import configurar_gpu
    configurar_gpu()

    arquivo = RESULTADOS_DIR / "metricas.csv"
    avaliados = set() if args.refazer or not arquivo.exists() else set(pd.read_csv(arquivo)["nome"])
    avaliador = Avaliador()

    qualidades = [q for q in QUALIDADES_JPEG if f"jpeg_q{q:02d}" not in avaliados]
    if qualidades and not args.so_modelos:
        avaliar_jpeg(avaliador, qualidades)

    pastas = sorted(p.parent for p in EXECUCOES_DIR.glob("*/concluido.json"))
    if args.execucoes:
        pastas = [p for p in pastas if p.name in args.execucoes]
    for pasta in pastas:
        if pasta.name not in avaliados:
            avaliar_execucao(avaliador, pasta)
    print(f"\nResultados em {arquivo}")


def cmd_teste_extra(args):
    from .teste_extra import executar
    from .treino import configurar_gpu
    configurar_gpu()
    executar(args.conjuntos, args.execucoes)


def cmd_decis(args):
    from .decis import executar
    executar()


def cmd_tudo(args):
    """Baixa os dados, avalia o JPEG e treina/avalia cada grade em sequência.

    A avaliação roda após cada grade, então o painel já mostra resultados parciais.
    """
    cmd_baixar(args)
    args.refazer, args.so_modelos, args.execucoes = False, False, None
    cmd_avaliar(args)
    for modelo in ("cae", "aegan"):
        args.modelo = modelo
        cmd_grade(args)
        cmd_avaliar(args)


def cmd_painel(args):
    """Abre o painel (Streamlit) no navegador. Usa o ambiente .venv-painel se existir."""
    python_painel = RAIZ / ".venv-painel" / "Scripts" / "python.exe"
    if not python_painel.exists():
        python_painel = RAIZ / ".venv-painel" / "bin" / "python"
    executavel = str(python_painel) if python_painel.exists() else sys.executable
    subprocess.run([executavel, "-m", "streamlit", "run", str(RAIZ / "painel" / "app.py"),
                    "--server.port", str(args.porta)], cwd=RAIZ)


def criar_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tcc", add_help=False,
                                description="Compressão de imagens: JPEG x CAE x AE-GAN")
    p.add_argument("--ajuda", action="help", help="mostra esta ajuda")
    sub = p.add_subparsers(dest="comando", required=True)

    def novo(nome, funcao, ajuda):
        s = sub.add_parser(nome, help=ajuda, description=ajuda, add_help=False)
        s.add_argument("--ajuda", action="help", help="mostra esta ajuda")
        s.set_defaults(funcao=funcao)
        return s

    def opcoes_treino(s):
        s.add_argument("--epocas", type=int, help="número de épocas (padrão: 100)")
        s.add_argument("--semente", type=int, default=ConfigTreino.semente)
        s.add_argument("--nao-rotuladas", type=int, default=0,
                       help="quantas imagens não rotuladas somar ao treino")
        s.add_argument("--aumento", action="store_true",
                       help="espelhamento, recortes, cores e desfoque leve nas imagens de treino")
        s.add_argument("--iniciar-do-cae", action="store_true",
                       help="aegan: começa do CAE já treinado com o mesmo d (treine o CAE antes)")
        s.add_argument("--sem-batchnorm", action="store_true",
                       help="aegan: discriminador sem BatchNorm (evita o colapso do treino)")
        s.add_argument("--contexto", action="store_true",
                       help="rd e rdgan: modelo de contexto em xadrez (menos bits)")
        s.add_argument("--filtros-base", type=int, default=ConfigTreino.filtros_base,
                       help="rd e rdgan: filtros da primeira escala (maior = rede maior e mais lenta)")
        s.add_argument("--peso-lpips", type=float, default=ConfigTreino.peso_lpips,
                       help="rd e rdgan: peso do LPIPS na perda (reduz o embaçamento)")
        s.add_argument("--lambda-adv", type=float, help="aegan e rdgan: peso da perda adversarial")
        s.add_argument("--taxa-aprendizado", type=float, help="taxa de aprendizado inicial")

    def opcoes_grade(s):
        s.add_argument("--latentes", type=int, nargs="+", default=DIMENSOES_LATENTES)
        s.add_argument("--campos", nargs="+", default=list(CAMPOS_RECEPTIVOS),
                       choices=list(CAMPOS_RECEPTIVOS))
        s.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS_REC)
        s.add_argument("--lambdas-taxa", type=float, nargs="+", default=LAMBDAS_TAXA,
                       help="rd: pesos da taxa (cada um gera um ponto de bpp)")

    s = novo("baixar", cmd_baixar, "baixa e extrai o STL-10")
    s.add_argument("--nao-rotuladas", type=int, default=0,
                   help="se > 0, extrai também as imagens não rotuladas")

    s = novo("treinar", cmd_treinar, "treina um modelo")
    s.add_argument("--modelo", choices=["cae", "aegan", "rd", "rdgan"], required=True)
    s.add_argument("--latente", type=int, default=ConfigTreino.latente,
                   help="dimensão do código latente (cae e aegan)")
    s.add_argument("--lambda-taxa", type=float, default=ConfigTreino.lambda_taxa,
                   help="peso da taxa na perda (rd)")
    s.add_argument("--campo", default="46", choices=list(CAMPOS_RECEPTIVOS),
                   help="campo receptivo do discriminador (aegan)")
    s.add_argument("--lambda-rec", type=float, default=100.0, help="peso da perda L1 (aegan)")
    opcoes_treino(s)

    s = novo("grade", cmd_grade, "treina todas as combinações da grade de um modelo")
    s.add_argument("modelo", choices=["cae", "aegan", "rd", "rdgan"])
    opcoes_grade(s)
    opcoes_treino(s)

    s = novo("avaliar", cmd_avaliar, "avalia JPEG e modelos treinados no conjunto de teste")
    s.add_argument("--execucoes", nargs="+", help="nomes das execuções (padrão: todas)")
    s.add_argument("--so-modelos", action="store_true", help="não avalia o JPEG")
    s.add_argument("--refazer", action="store_true", help="reavalia mesmo o que já foi avaliado")

    s = novo("teste-extra", cmd_teste_extra, "testa imagens fora do treino, da validação e do teste")
    s.add_argument("--conjuntos", nargs="+", default=["96"], choices=["96", "4k"])
    s.add_argument("--execucoes", nargs="+", help="nomes das execuções (padrão: as avaliadas com +20000 imagens)")

    novo("decis", cmd_decis, "compara os modelos com o JPEG por decis de complexidade das imagens")

    s = novo("tudo", cmd_tudo, "executa o experimento completo")
    opcoes_grade(s)
    opcoes_treino(s)

    s = novo("painel", cmd_painel, "abre a tela de resultados")
    s.add_argument("--porta", type=int, default=8501)
    return p


def main(argv=None):
    args = criar_parser().parse_args(argv)
    args.funcao(args)


if __name__ == "__main__":
    main()

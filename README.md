# Compressão de imagens: JPEG × CAE × AE-GAN

Código do Trabalho de Conclusão de Curso **"Avaliação comparativa de método de compressão
de imagem baseado em *autoencoder* com treinamento adversarial em relação ao JPEG"**,
de Marco Antonio de Oliveira Guedes, orientado pelo Prof. Me. Kleber Marcio de Souza
(Bacharelado em Ciência da Computação, Universidade Estadual do Paraná, campus Apucarana, 2026).

Treina um autoencoder convolucional (CAE) e sua versão com treinamento adversarial
(AE-GAN, discriminador PatchGAN) no STL-10 e compara ambos com o JPEG em bits por pixel
(bpp), PSNR, SSIM, LPIPS e FID. Os resultados são analisados num painel local no navegador.

O repositório contém as duas arquiteturas do trabalho:

| Arquitetura | Onde | Modelos | No TCC |
|---|---|---|---|
| Inicial (gargalo denso) | `tcc/modelos.py` | `cae`, `aegan` | primeira trajetória experimental |
| Final (convolucional, hiperprior e contexto) | `tcc/compressor.py` | `rd`, `rdgan` | resultados principais, apresentados como CAE e AE-GAN |

Tudo roda no seu computador: Python + TensorFlow com GPU NVIDIA no Windows.

## 1. Instalação (uma vez)

Requisitos: Windows, GPU NVIDIA com driver atualizado, Python 3.10 (`py -3.10`) e outro
Python ≥ 3.10 para o painel.

```powershell
powershell -ExecutionPolicy Bypass -File instalar.ps1
```

O script cria dois ambientes:

| Ambiente | Para quê | Principais pacotes |
|---|---|---|
| `.venv` | treino e avaliação | TensorFlow 2.10.1, CUDA 11 e cuDNN 8 (via pip) |
| `.venv-painel` | painel de resultados | Streamlit, Plotly |

O TensorFlow 2.10 é a última versão que usa a GPU no Windows sem WSL. O painel tem um
ambiente próprio porque o Streamlit exige uma versão do `protobuf` incompatível com ele.

Conferir: `.\.venv\Scripts\python.exe -m pytest -q` (cerca de 2 min, dados sintéticos).

## 2. Reproduzir os resultados do TCC

Há dois caminhos: avaliar os modelos já treinados (rápido) ou treinar tudo de novo.
Em ambos, os comandos rodam na raiz do projeto com o `.venv` ativo
(`.\.venv\Scripts\Activate.ps1`).

### 2.1 Com os pesos publicados (sem treinar)

Os pesos dos 18 modelos finais estão na página
[Releases](https://github.com/MarcoGuedes/TCC-2026/releases) deste repositório:

| Arquivo | Conteúdo |
|---|---|
| `pesos_cae_final.zip` | 8 execuções `rd`: os 7 pontos de taxa do CAE final e o controle com λ_taxa = 0 |
| `pesos_aegan_final.zip` | 10 execuções `rdgan`: os 7 pontos de taxa do AE-GAN final e as variações de campo receptivo (16 e 94 px) e de peso adversarial (0,1) |

Cada execução traz só o que a avaliação usa: os pesos (`melhor_*` no CAE, `final_*` no AE-GAN),
`config.json`, `concluido.json` e `historico.csv`. Os *checkpoints* de retomada do treino não
foram publicados.

```powershell
python -m tcc baixar --nao-rotuladas 1    # STL-10 e imagens não rotuladas (~2,6 GB + extração)
# baixe os dois .zip da página Releases e extraia na raiz do projeto;
# eles criam as pastas execucoes\<nome>\
python -m tcc avaliar                     # avalia o JPEG e os 18 modelos no conjunto de teste
python -m tcc decis                       # comparação por decis de complexidade
python -m tcc teste-extra --conjuntos 96 4k
python -m tcc painel                      # abre os resultados em http://localhost:8501
```

As imagens não rotuladas são necessárias mesmo sem treinar: a avaliação exclui as imagens de
teste que têm cópia idêntica entre as não rotuladas usadas no treino (ver Seção 6).

### 2.2 Treinando do zero

**Arquitetura final** (resultados principais do TCC). O AE-GAN parte do CAE com o mesmo
λ_taxa, então a grade do CAE vem primeiro:

```powershell
python -m tcc baixar --nao-rotuladas 1
python -m tcc avaliar                     # JPEG

# CAE final: 7 pontos de taxa (λ_taxa = 0,2; 0,1; 0,05; 0,02; 0,01; 0,005; 0,0005)
python -m tcc grade rd --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1

# AE-GAN final: os mesmos 7 pontos, discriminador PatchGAN de 46 px
python -m tcc grade rdgan --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1

python -m tcc avaliar --so-modelos
```

Variações discutidas no TCC (controle sem incentivo de taxa, campo receptivo e peso adversarial):

```powershell
python -m tcc treinar --modelo rd --lambda-taxa 0 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --campo 16 --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --campo 94 --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --lambda-adv 0.1 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc avaliar --so-modelos
python -m tcc decis
python -m tcc teste-extra --conjuntos 96 4k
```

**Arquitetura inicial** (gargalo denso), com 4.500 e com 22.500 imagens de treino:

```powershell
python -m tcc grade cae                         # 4 CAE (d = 1024, 1536, 2048, 3072)
python -m tcc grade cae --nao-rotuladas 20000
python -m tcc grade aegan                       # 24 AE-GAN (4 d × 3 campos × 2 λ_rec)
python -m tcc avaliar --so-modelos
```

Todos os treinos usam a semente 41. Por não determinismo da GPU, valores retreinados podem
diferir ligeiramente dos publicados no TCC; os pesos da Seção 2.1 reproduzem a avaliação.

## 3. Uso

Todos os comandos rodam na raiz do projeto com o Python do `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1          # depois disso, "python" é o do .venv

python -m tcc tudo                    # experimento completo (baixa, treina e avalia tudo)
python -m tcc painel                  # abre http://localhost:8501
```

Ou passo a passo:

```powershell
python -m tcc baixar                                     # STL-10 (~2,6 GB)
python -m tcc avaliar                                    # avalia o JPEG (7 qualidades, de 10 a 95)
python -m tcc grade cae                                  # 4 CAE (d = 1024, 1536, 2048, 3072)
python -m tcc grade aegan                                # 24 AE-GAN (4 d × 3 campos × 2 λ_rec)
python -m tcc avaliar                                    # avalia o que ainda não foi avaliado
```

Um único modelo, ou uma grade reduzida:

```powershell
python -m tcc treinar --modelo cae --latente 1024
python -m tcc treinar --modelo aegan --latente 2048 --campo 16 --lambda-rec 10
python -m tcc grade aegan --latentes 1024 2048 --campos 46 --lambdas 100
python -m tcc avaliar --execucoes cae_d1024_s41 --refazer
```

`python -m tcc <comando> --ajuda` mostra todas as opções.

**Variações do treino** (cada uma ganha um sufixo no nome da execução, então não
sobrescreve as anteriores; no painel, escolha a variante na barra lateral):

| Opção | Sufixo | O que faz |
|---|---|---|
| `--aumento` | `_aum` | espelhamento, recortes, variação leve de cores e desfoque leve nas imagens de treino (`tcc/aumento.py`). Validação e teste nunca são alterados nem usados no treino |
| `--sem-batchnorm` | `_sembn` | AE-GAN: discriminador sem BatchNorm. Com BatchNorm, os AE-GAN com campo receptivo 94 (e 46 com λ_rec 10) colapsam: o discriminador vence e as reconstruções se degradam |
| `--iniciar-do-cae` | `_inicae` | AE-GAN: começa do CAE já treinado com o mesmo d e os mesmos dados (treine o CAE antes) |
| `--nao-rotuladas N` | `_nrN` | soma N das 100.000 imagens não rotuladas do STL-10 ao treino |

Rodada recomendada com essas correções:

```powershell
python -m tcc grade cae --aumento
python -m tcc grade aegan --aumento --sem-batchnorm --iniciar-do-cae
python -m tcc avaliar --so-modelos
```

**Compressor RD** (`tcc/compressor.py`): modelo totalmente convolucional, com hiperprior, que
otimiza qualidade e taxa ao mesmo tempo. Cada `λ_taxa` gera um ponto de bpp (maior = menos bits).
O modelo `rd` é o CAE final e o `rdgan`, o AE-GAN final; os comandos exatos do TCC estão na
Seção 2.2. Um ponto isolado:

```powershell
python -m tcc treinar --modelo rd --lambda-taxa 0.1 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc avaliar --so-modelos
```

Análises complementares, depois da avaliação:

```powershell
python -m tcc decis                                      # compara com o JPEG por decis de complexidade
python -m tcc teste-extra --conjuntos 96 4k              # imagens fora do treino, da validação e do teste
```

**Teste 4K:** rode na GPU. Na CPU, o SSIM de uma foto 4K conferida saiu diferente do valor da GPU e de uma
conta independente em float64 (0,841 contra 0,829). Nas imagens de 96x96 conferidas, a CPU deu o mesmo resultado.

**Interrupções:** cada época salva um checkpoint. Se o treino parar (Ctrl+C, queda de
energia), rode o mesmo comando de novo e ele continua da última época. Execuções concluídas
são puladas.

**Desempenho:** feche jogos e outros programas que usem a GPU durante o treino; eles
dividem a placa com o TensorFlow e deixam tudo várias vezes mais lento.

## 4. O painel

`python -m tcc painel` abre a tela no navegador (só em `localhost`, sem envio de dados).
Depois de novas avaliações, clique em **Recarregar resultados**.

| Aba | O que mostra |
|---|---|
| Resumo | todos os pontos avaliados numa tabela, e o significado de cada métrica |
| Taxa × qualidade | uma métrica escolhida em função do bpp, com as faixas da barra lateral |
| Comparação visual | a imagem original (referência) ao lado de JPEG, CAE e AE-GAN no bpp escolhido, com as métricas daquela imagem, zoom e mapa de erro |
| Por faixa de bpp | intervalos com pontos medidos de todos os métodos e o vencedor de cada métrica, comparado no mesmo bpp |
| Variações | efeito do campo receptivo, do peso adversarial e do incentivo de taxa |
| Treinamento | curvas de perda e validação por época de todos os treinos |

A barra lateral filtra os métodos e ajusta os limites das faixas do Resumo e do gráfico.

## 5. Organização

```
tcc/
  config.py     pastas, hiperparâmetros e grade de experimentos (edite aqui)
  dados.py      download e leitura do STL-10, divisão treino/validação/teste
  modelos.py    encoder, decoder e discriminador PatchGAN
  compressor.py arquitetura final: compressor convolucional com modelo de entropia
  aumento.py    aumento de dados (espelhamento, recortes, cores, desfoque)
  treino.py     laço de treino do CAE e do AE-GAN, com checkpoints
  taxa.py       bpp: JPEG (tamanho em bytes) e modelos (quantização + entropia)
  metricas.py   PSNR e SSIM
  lpips.py      LPIPS (AlexNet) em TensorFlow, com os pesos oficiais
  fid.py        FID com a InceptionV3
  pth.py        leitor de pesos do PyTorch (sem precisar do PyTorch)
  avaliacao.py  mede tudo no conjunto de teste e grava em resultados/
  decis.py      comparação com o JPEG por decis de complexidade das imagens
  teste_extra.py teste com imagens inéditas de 96x96 e fotos 4K
  cli.py        comandos "python -m tcc ..."
painel/app.py   painel Streamlit
tests/          testes rápidos
```

| Pasta gerada | Conteúdo |
|---|---|
| `dados/` | STL-10 e pesos pré-treinados das métricas |
| `execucoes/<nome>/` | `config.json`, `historico.csv`, pesos `melhor_*` e `final_*`, `ckpt/` |
| `resultados/metricas.csv` | uma linha por ponto: método, configuração, bpp e métricas médias |
| `resultados/por_imagem/` | métricas de cada imagem de teste |
| `resultados/posicoes_teste.npy` | posições, no teste oficial, das imagens avaliadas |
| `resultados/amostras/` | imagens originais sorteadas (as 64 de antes, menos as com cópia no treino) e suas reconstruções, para o painel |

## 6. Detalhes da medição

- **Dados:** as 5.000 imagens de treino do STL-10 são embaralhadas (semente 41) e divididas
  em 90% treino e 10% validação. O STL-10 tem cópias idênticas de imagens de teste entre as
  não rotuladas; as 1.503 que aparecem entre as 20.000 usadas no treino ficam fora da avaliação,
  que usa as 6.497 restantes (`teste_sem_copias`, em `tcc/dados.py`).
- **Treino:** AdamW (lr 2·10⁻⁴, β₁ 0,5, β₂ 0,999, decaimento 10⁻⁴), lotes de 32, até 100 épocas.
  O CAE denso para quando a L1 de validação não melhora por 10 épocas e usa a melhor época; o
  AE-GAN denso treina as 100 épocas e usa a última. Na configuração final, o compressor usa
  decaimento em cosseno até 10% da taxa inicial e limite de 1,0 na norma do gradiente, sem parada
  antecipada; o CAE usa a melhor época de validação e o AE-GAN (30 épocas, lr 10⁻⁴), a última.
- **bpp do JPEG:** tamanho do segmento de dados codificados (sem cabeçalho e tabelas),
  subamostragem 4:2:0. O tamanho do arquivo inteiro aparece como `bpp_total`.
- **bpp da arquitetura final (`rd`, `rdgan`):** o código principal (mapa 12×12) e o do hiperprior
  (3×3) são arredondados para inteiros na avaliação; o custo é a entropia sob o modelo de
  probabilidade aprendido, isto é, o que um codificador de entropia ideal gastaria para transmitir
  os dois códigos.
- **bpp da arquitetura inicial (`cae`, `aegan`):** o código latente (sigmoide, em [0, 1]) é quantizado em 8 bits; o custo
  é a entropia sob um histograma por componente, ajustado no treino e aplicado ao teste. É o
  tamanho que um codificador de entropia ideal atingiria. As reconstruções são feitas a partir
  do código quantizado. `bpp_max` é o custo sem codificação de entropia (8 bits por componente).
- **LPIPS:** versão 0.1 com AlexNet, mesmos pesos da implementação de referência (diferença
  < 10⁻⁴ em relação a ela).
- **FID:** InceptionV3 do Keras, 2048 características, entre as 6.497 reconstruções e as 6.497
  originais. Os valores absolutos podem diferir de outras implementações; a comparação entre
  métodos é consistente porque todos usam a mesma rede e o mesmo número de imagens.

## 7. Limitações

As mesmas registradas na seção "Limitações" do TCC, que devem acompanhar qualquer leitura dos
resultados:

1. O bpp das redes neurais é uma estimativa teórica de entropia, não o tamanho de um arquivo
   binário gravado em disco.
2. O cálculo de entropia mudou entre as duas arquiteturas: histogramas independentes por
   coordenada na densa, modelo aprendido com hiperprior e contexto na final.
3. A arquitetura final inclui SSIM e LPIPS na função de perda, o que a favorece nesses dois
   indicadores, ainda que avaliados em imagens inéditas.
4. Cada configuração foi treinada com uma única semente (41), sem repetições para estimar a
   variação entre inicializações.
5. As comparações na mesma taxa usam interpolação linear entre pontos discretos, e as sete faixas
   dependem dos valores de λ e de qualidade do JPEG escolhidos.
6. Não há modelos treinados entre cerca de 2,9 e 4,4 bpp, então os pontos em que o JPEG
   ultrapassa o CAE em PSNR e FID são aproximados.
7. Pesos e épocas vieram sempre da validação, mas medições intermediárias no teste orientaram
   escolhas de planejamento, e a remoção das 1.503 cópias ocorreu depois dos treinos.
8. O JPEG usa a configuração padrão: tabelas psicovisuais, subamostragem 4:2:0 e PSNR medido em
   RGB, escolhas que penalizam seu PSNR frente a tabelas uniformes ou à medição só na luminância.
9. Na arquitetura densa, o arredondamento fixo em 8 bits por coordenada também desperdiçava taxa,
   fator não isolado no diagnóstico.
10. O AE-GAN recebeu 30 épocas extras de ajuste a partir do CAE, sem um treino de controle
    equivalente só com perdas de reconstrução.
11. A grade de 24 combinações adversariais da arquitetura densa só foi executada com 4.500
    imagens, e as variações de campo receptivo e de peso adversarial da arquitetura final
    concentraram-se numa única taxa (λ_taxa = 0,1).
12. A inspeção visual e os dois testes extras usam amostras pequenas, de 6 a 10 imagens.

## 8. Licença

O código é distribuído sob a [licença MIT](LICENSE). O conjunto STL-10, os pesos pré-treinados
do LPIPS e da InceptionV3 e os artigos citados no TCC pertencem aos respectivos autores e não
estão incluídos neste repositório.

## 9. Como citar

> GUEDES, Marco Antonio de Oliveira. **Avaliação comparativa de método de compressão de imagem
> baseado em *autoencoder* com treinamento adversarial em relação ao JPEG**. 2026. Trabalho de
> Conclusão de Curso (Bacharelado em Ciência da Computação) – Universidade Estadual do Paraná,
> Apucarana, 2026.

```bibtex
@misc{guedes2026compressao,
  author       = {Guedes, Marco Antonio de Oliveira},
  title        = {Avaliação comparativa de método de compressão de imagem baseado em
                  autoencoder com treinamento adversarial em relação ao {JPEG}},
  year         = {2026},
  howpublished = {Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação),
                  Universidade Estadual do Paraná, Apucarana},
  url          = {https://github.com/MarcoGuedes/TCC-2026}
}
```

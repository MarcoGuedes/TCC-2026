# Compressão de imagens: JPEG × CAE × AE-GAN

Código-fonte do Trabalho de Conclusão de Curso **"Avaliação comparativa de método de
compressão de imagem baseado em *autoencoder* com treinamento adversarial em relação ao
JPEG"**, de Marco Antonio de Oliveira Guedes, orientado pelo Prof. Me. Kleber Marcio de
Souza (Bacharelado em Ciência da Computação, Universidade Estadual do Paraná, campus
Apucarana, 2026).

O repositório treina um autoencoder convolucional (CAE) e sua versão com treinamento
adversarial (AE-GAN, discriminador PatchGAN) sobre o conjunto STL-10 e os compara ao JPEG
em bits por pixel (bpp), PSNR, SSIM, LPIPS e FID. Os resultados são inspecionados em um
painel local.

Duas arquiteturas foram desenvolvidas ao longo do trabalho e ambas permanecem no código:

| Arquitetura | Módulo | Modelos | Papel no TCC |
|---|---|---|---|
| Inicial, com gargalo denso | `tcc/modelos.py` | `cae`, `aegan` | primeira trajetória experimental, descartada na validação |
| Final, totalmente convolucional, com hiperprior e modelo de contexto | `tcc/compressor.py` | `rd`, `rdgan` | resultados principais, apresentados no texto como CAE e AE-GAN |

## 1. Correspondência com o TCC

As remissões abaixo usam os **títulos** das seções, e não a numeração, que ainda varia
entre versões do texto.

| Módulo | Seção correspondente do TCC |
|---|---|
| `tcc/dados.py` | Procedimentos Metodológicos — conjunto de dados e divisão treino/validação/teste |
| `tcc/modelos.py` | Arquitetura dos Modelos Propostos; Redes Adversariais Generativas (GAN) e Discriminador PatchGAN; Cálculo do Campo Receptivo do Discriminador |
| `tcc/compressor.py` | Arquitetura dos Modelos Propostos — arquitetura final, com modelo de entropia |
| `tcc/treino.py` | Procedimentos Metodológicos — protocolo de treinamento; AE-GAN (perda combinada) |
| `tcc/taxa.py` | Padrão JPEG; Bits por Pixel (bpp); Estimativa de Bits por Pixel (bpp) para os Modelos Neurais |
| `tcc/metricas.py` | Métricas de Avaliação — PSNR e SSIM |
| `tcc/lpips.py` | Métricas de Avaliação — LPIPS |
| `tcc/fid.py` | Métricas de Avaliação — FID |
| `tcc/avaliacao.py` | Protocolo de Avaliação por Faixas de Compressão |
| `tcc/decis.py` | Resultados — dependência da complexidade da imagem |
| `tcc/teste_extra.py` | Resultados — imagens inéditas de 96×96 e em 4K |
| `tcc/aumento.py` | Procedimentos Metodológicos — aumento de dados |
| `tcc/config.py`, `tcc/cli.py`, `tcc/pth.py`, `tcc/__init__.py` | infraestrutura, sem seção correspondente |

## 2. Requisitos e instalação

Windows, GPU NVIDIA com driver atualizado, Python 3.10 (`py -3.10`) e um segundo
Python ≥ 3.10 para o painel.

```powershell
powershell -ExecutionPolicy Bypass -File instalar.ps1
```

O script cria dois ambientes:

| Ambiente | Finalidade | Principais pacotes |
|---|---|---|
| `.venv` | treino e avaliação | TensorFlow 2.10.1, CUDA 11 e cuDNN 8 (via pip) |
| `.venv-painel` | painel de resultados | Streamlit, Plotly |

O TensorFlow 2.10 é a última versão que utiliza a GPU no Windows sem WSL. O painel tem
ambiente próprio porque o Streamlit exige uma versão do `protobuf` incompatível com ele.

A instalação é verificada por `.\.venv\Scripts\python.exe -m pytest -q`, que roda em cerca
de dois minutos sobre dados sintéticos.

## 3. Reprodução dos resultados

Há dois caminhos: avaliar os modelos já treinados ou treinar tudo novamente. Em ambos, os
comandos são executados na raiz do projeto com o `.venv` ativo
(`.\.venv\Scripts\Activate.ps1`).

### 3.1 A partir dos pesos publicados

Os pesos dos 18 modelos finais estão na página
[Releases](https://github.com/MarcoGuedes/autoencoder-adversarial-vs-jpeg/releases):

| Arquivo | Conteúdo |
|---|---|
| `pesos_cae_final.zip` | 8 execuções `rd`: os 7 pontos de taxa do CAE final e o controle com λ_taxa = 0 |
| `pesos_aegan_final.zip` | 10 execuções `rdgan`: os 7 pontos de taxa do AE-GAN final e as variações de campo receptivo (16 e 94 px) e de peso adversarial (0,1) |

Cada execução contém apenas o que a avaliação utiliza: os pesos (`melhor_*` no CAE,
`final_*` no AE-GAN), `config.json`, `concluido.json` e `historico.csv`. Os *checkpoints*
de retomada do treino não foram publicados.

```powershell
python -m tcc baixar --nao-rotuladas 1    # STL-10 e imagens não rotuladas
# os dois .zip da página Releases são extraídos na raiz, criando execucoes\<nome>\
python -m tcc avaliar                     # JPEG e os 18 modelos no conjunto de teste
python -m tcc decis                       # comparação por decis de complexidade
python -m tcc teste-extra --conjuntos 96 4k
python -m tcc painel                      # resultados em http://localhost:8501
```

As imagens não rotuladas são necessárias mesmo sem treinar: a avaliação exclui as imagens
de teste que possuem cópia idêntica entre as não rotuladas usadas no treino (Seção 7).

### 3.2 Treinando do início

**Arquitetura final**, que origina os resultados principais. O AE-GAN parte do CAE com o
mesmo λ_taxa, de modo que a grade do CAE precede a do AE-GAN:

```powershell
python -m tcc baixar --nao-rotuladas 1
python -m tcc avaliar                     # JPEG

# CAE final: 7 pontos de taxa (λ_taxa = 0,2; 0,1; 0,05; 0,02; 0,01; 0,005; 0,0005)
python -m tcc grade rd --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1

# AE-GAN final: os mesmos 7 pontos, discriminador PatchGAN de 46 px
python -m tcc grade rdgan --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1

python -m tcc avaliar --so-modelos
```

Variações discutidas no TCC — controle sem incentivo de taxa, campo receptivo e peso
adversarial:

```powershell
python -m tcc treinar --modelo rd --lambda-taxa 0 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --campo 16 --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --campo 94 --lambda-adv 0.01 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc treinar --modelo rdgan --lambda-taxa 0.1 --lambda-adv 0.1 --epocas 30 --taxa-aprendizado 0.0001 --nao-rotuladas 20000 --contexto --filtros-base 128 --peso-lpips 0.1
python -m tcc avaliar --so-modelos
python -m tcc decis
python -m tcc teste-extra --conjuntos 96 4k
```

**Arquitetura inicial**, com gargalo denso, treinada com 4.500 e com 22.500 imagens:

```powershell
python -m tcc grade cae                         # 4 CAE (d = 1024, 1536, 2048, 3072)
python -m tcc grade cae --nao-rotuladas 20000
python -m tcc grade aegan                       # 24 AE-GAN (4 d × 3 campos × 2 λ_rec)
python -m tcc avaliar --so-modelos
```

Todos os treinos utilizam a semente 41. Por não determinismo da GPU, valores retreinados
podem diferir ligeiramente dos publicados no TCC; os pesos da Seção 3.1 reproduzem a
avaliação.

## 4. Comandos

```powershell
python -m tcc tudo                    # experimento completo
python -m tcc painel                  # http://localhost:8501
```

Ou por etapas:

```powershell
python -m tcc baixar                                     # STL-10
python -m tcc avaliar                                    # JPEG (7 qualidades, de 10 a 95)
python -m tcc grade cae                                  # 4 CAE
python -m tcc grade aegan                                # 24 AE-GAN
python -m tcc avaliar                                    # o que ainda não foi avaliado
```

Modelo isolado ou grade reduzida:

```powershell
python -m tcc treinar --modelo cae --latente 1024
python -m tcc treinar --modelo aegan --latente 2048 --campo 16 --lambda-rec 10
python -m tcc grade aegan --latentes 1024 2048 --campos 46 --lambdas 100
python -m tcc avaliar --execucoes cae_d1024_s41 --refazer
```

A opção `--ajuda` lista as opções de cada comando.

**Variações do treino.** Cada uma recebe um sufixo no nome da execução e não sobrescreve
as anteriores:

| Opção | Sufixo | Efeito |
|---|---|---|
| `--aumento` | `_aum` | espelhamento, recortes, variação leve de cores e desfoque nas imagens de treino (`tcc/aumento.py`); validação e teste não são alterados |
| `--sem-batchnorm` | `_sembn` | AE-GAN: discriminador sem BatchNorm. Com BatchNorm, os AE-GAN de campo receptivo 94 (e 46 com λ_rec 10) colapsam — o discriminador vence e as reconstruções se degradam |
| `--iniciar-do-cae` | `_inicae` | AE-GAN: parte do CAE já treinado com o mesmo d e os mesmos dados |
| `--nao-rotuladas N` | `_nrN` | acrescenta N das 100.000 imagens não rotuladas do STL-10 ao treino |

**Compressor RD** (`tcc/compressor.py`): modelo totalmente convolucional com hiperprior,
que otimiza qualidade e taxa simultaneamente. Cada `λ_taxa` gera um ponto de bpp. O modelo
`rd` corresponde ao CAE final e o `rdgan`, ao AE-GAN final; os comandos do TCC estão na
Seção 3.2.

Análises complementares, posteriores à avaliação:

```powershell
python -m tcc decis                                      # decis de complexidade
python -m tcc teste-extra --conjuntos 96 4k              # imagens inéditas
```

O teste em 4K deve ser executado na GPU. Em uma foto 4K verificada na CPU, o SSIM divergiu
do valor obtido na GPU e de um cálculo independente em float64 (0,841 contra 0,829); nas
imagens de 96×96 verificadas, CPU e GPU coincidiram.

**Interrupções.** Cada época grava um checkpoint; repetir o mesmo comando retoma da última
época concluída. Execuções já finalizadas são puladas.

## 5. O painel

`python -m tcc painel` abre a interface no navegador, apenas em `localhost` e sem envio de
dados.

| Aba | Conteúdo |
|---|---|
| Resumo | todos os pontos avaliados em uma tabela, com o significado de cada métrica |
| Taxa × qualidade | uma métrica em função do bpp, nas faixas selecionadas |
| Comparação visual | imagem original ao lado de JPEG, CAE e AE-GAN no bpp escolhido, com as métricas da imagem, zoom e mapa de erro |
| Por faixa de bpp | intervalos com pontos medidos de todos os métodos e o vencedor de cada métrica no mesmo bpp |
| Variações | efeito do campo receptivo, do peso adversarial e do incentivo de taxa |
| Treinamento | curvas de perda e de validação por época |

## 6. Organização

```
tcc/
  config.py      pastas, hiperparâmetros e grade de experimentos
  dados.py       download e leitura do STL-10, divisão treino/validação/teste
  modelos.py     encoder, decoder e discriminador PatchGAN
  compressor.py  arquitetura final: compressor convolucional com modelo de entropia
  aumento.py     aumento de dados
  treino.py      laço de treino do CAE e do AE-GAN, com checkpoints
  taxa.py        bpp do JPEG e dos modelos neurais
  metricas.py    PSNR e SSIM
  lpips.py       LPIPS (AlexNet) em TensorFlow, com os pesos de referência
  fid.py         FID com a InceptionV3
  pth.py         leitor de pesos do PyTorch, sem dependência do PyTorch
  avaliacao.py   medição no conjunto de teste, gravada em resultados/
  decis.py       comparação com o JPEG por decis de complexidade
  teste_extra.py imagens inéditas de 96×96 e fotos em 4K
  cli.py         comandos "python -m tcc ..."
painel/app.py    painel Streamlit
tests/           testes automatizados
```

| Pasta gerada | Conteúdo |
|---|---|
| `dados/` | STL-10 e pesos pré-treinados das métricas |
| `execucoes/<nome>/` | `config.json`, `historico.csv`, pesos `melhor_*` e `final_*`, `ckpt/` |
| `resultados/metricas.csv` | uma linha por ponto: método, configuração, bpp e métricas médias |
| `resultados/por_imagem/` | métricas de cada imagem de teste |
| `resultados/posicoes_teste.npy` | posições, no teste oficial, das imagens avaliadas |
| `resultados/amostras/` | originais sorteadas e suas reconstruções, para o painel |

## 7. Detalhes da medição

Correspondem ao Protocolo de Avaliação por Faixas de Compressão e à Estimativa de Bits por
Pixel (bpp) para os Modelos Neurais, no TCC.

- **Dados.** As 5.000 imagens de treino do STL-10 são embaralhadas (semente 41) e divididas
  em 90% treino e 10% validação. O STL-10 contém cópias idênticas de imagens de teste entre
  as não rotuladas; as 1.503 que aparecem entre as 20.000 usadas no treino ficam fora da
  avaliação, que utiliza as 6.497 restantes (`teste_sem_copias`, em `tcc/dados.py`).
- **Treino.** AdamW (lr 2·10⁻⁴, β₁ 0,5, β₂ 0,999, decaimento 10⁻⁴), lotes de 32, até 100
  épocas. O CAE denso para quando a L1 de validação não melhora por 10 épocas e usa a melhor
  época; o AE-GAN denso treina as 100 épocas e usa a última. Na configuração final, o
  compressor usa decaimento em cosseno até 10% da taxa inicial e limite de 1,0 na norma do
  gradiente, sem parada antecipada; o CAE usa a melhor época de validação e o AE-GAN
  (30 épocas, lr 10⁻⁴), a última.
- **bpp do JPEG.** Tamanho do segmento de dados codificados, sem cabeçalho e tabelas, com
  subamostragem 4:2:0. O tamanho do arquivo inteiro é registrado como `bpp_total`.
- **bpp da arquitetura final (`rd`, `rdgan`).** O código principal (mapa 12×12) e o do
  hiperprior (3×3) são arredondados para inteiros na avaliação; o custo é a entropia sob o
  modelo de probabilidade aprendido, isto é, o que um codificador de entropia ideal gastaria
  para transmitir os dois códigos.
- **bpp da arquitetura inicial (`cae`, `aegan`).** O código latente (sigmoide, em [0, 1]) é
  quantizado em 8 bits; o custo é a entropia sob um histograma por componente, ajustado no
  treino e aplicado ao teste. As reconstruções partem do código quantizado. `bpp_max` é o
  custo sem codificação de entropia, de 8 bits por componente.
- **LPIPS.** Versão 0.1 com AlexNet, mesmos pesos da implementação de referência, com
  diferença inferior a 10⁻⁴ em relação a ela.
- **FID.** InceptionV3 do Keras, 2048 características, entre as 6.497 reconstruções e as
  6.497 originais. Os valores absolutos podem diferir de outras implementações; a comparação
  entre métodos é consistente porque todos usam a mesma rede e o mesmo número de imagens.

## 8. Limitações

As mesmas registradas na seção Limitações do TCC, que devem acompanhar qualquer leitura dos
resultados:

1. O bpp das redes neurais é uma estimativa teórica de entropia, não o tamanho de um arquivo
   binário gravado em disco.
2. O cálculo de entropia mudou entre as duas arquiteturas: histogramas independentes por
   coordenada na densa, modelo aprendido com hiperprior e contexto na final.
3. A arquitetura final inclui SSIM e LPIPS na função de perda, o que a favorece nesses dois
   indicadores, ainda que avaliados em imagens inéditas.
4. Cada configuração foi treinada com uma única semente (41), sem repetições para estimar a
   variação entre inicializações.
5. As comparações na mesma taxa usam interpolação linear entre pontos discretos, e as sete
   faixas dependem dos valores de λ e de qualidade do JPEG escolhidos.
6. Não há modelos treinados entre cerca de 2,9 e 4,4 bpp, então os pontos em que o JPEG
   ultrapassa o CAE em PSNR e FID são aproximados.
7. Pesos e épocas vieram sempre da validação, mas medições intermediárias no teste
   orientaram escolhas de planejamento, e a remoção das 1.503 cópias ocorreu depois dos
   treinos.
8. O JPEG usa a configuração padrão: tabelas psicovisuais, subamostragem 4:2:0 e PSNR medido
   em RGB, escolhas que penalizam seu PSNR frente a tabelas uniformes ou à medição apenas na
   luminância.
9. Na arquitetura densa, o arredondamento fixo em 8 bits por coordenada também desperdiçava
   taxa, fator não isolado no diagnóstico.
10. O AE-GAN recebeu 30 épocas extras de ajuste a partir do CAE, sem um treino de controle
    equivalente apenas com perdas de reconstrução.
11. A grade de 24 combinações adversariais da arquitetura densa foi executada somente com
    4.500 imagens, e as variações de campo receptivo e de peso adversarial da arquitetura
    final concentraram-se em uma única taxa (λ_taxa = 0,1).
12. A inspeção visual e os dois testes extras usam amostras pequenas, de 6 a 10 imagens.

## 9. Procedência das implementações

Os componentes abaixo são **adaptações** de estruturas propostas em outros trabalhos, aos
quais pertencem os créditos pela elaboração. A adaptação consistiu em reimplementar cada
estrutura em TensorFlow e ajustá-la às imagens de 96×96 do STL-10 e ao orçamento
computacional disponível. A contribuição deste trabalho está no protocolo comparativo e na
análise dos resultados, não nas arquiteturas.

| Componente | Módulo | Adaptado de |
|---|---|---|
| Autoencoder compressivo com quantização e estimativa de bits por entropia | `tcc/compressor.py`, `tcc/taxa.py` | Ballé, Laparra e Simoncelli (2017); Theis et al. (2017) |
| Ruído uniforme no treino para substituir o arredondamento | `tcc/compressor.py` | Ballé, Laparra e Simoncelli (2017) |
| Hiperprior de escala | `tcc/compressor.py` | Ballé et al. (2018) |
| Parametrização do código por média e escala | `tcc/compressor.py` | Minnen, Ballé e Toderici (2018) |
| Modelo de contexto em xadrez, em duas passadas | `tcc/compressor.py` | He et al. (2021) |
| Discriminador PatchGAN e perda combinada de reconstrução e adversarial | `tcc/modelos.py`, `tcc/treino.py` | Isola et al. (2017) |
| Jogo minimax e forma não saturante da perda adversarial | `tcc/treino.py` | Goodfellow et al. (2014) |
| Convoluções com stride no lugar de camadas de pooling | `tcc/modelos.py` | Radford, Metz e Chintala (2016) |
| Conjunto STL-10 | `tcc/dados.py` | Coates, Ng e Lee (2011) |
| JPEG: DCT por blocos de 8×8 e quantização | `tcc/taxa.py` | Wallace (1991) |
| SSIM | `tcc/metricas.py` | Wang et al. (2004) |
| LPIPS versão 0.1, com AlexNet | `tcc/lpips.py` | Zhang et al. (2018) |
| FID | `tcc/fid.py` | Heusel et al. (2017) |
| Otimizador AdamW | `tcc/treino.py` | Loshchilov e Hutter (2019) |

Os pesos pré-treinados utilizados — AlexNet e camadas lineares do LPIPS, InceptionV3 do
FID — são os das implementações de referência e pertencem aos seus autores; não estão
incluídos neste repositório e são baixados na primeira execução.

### Referências

- BALLÉ, J.; LAPARRA, V.; SIMONCELLI, E. P. End-to-end optimized image compression. In: ICLR, 2017. Disponível em: https://arxiv.org/abs/1611.01704
- BALLÉ, J. et al. Variational image compression with a scale hyperprior. In: ICLR, 2018. Disponível em: https://arxiv.org/abs/1802.01436
- COATES, A.; NG, A. Y.; LEE, H. An analysis of single-layer networks in unsupervised feature learning. In: AISTATS, 2011. p. 215–223.
- GOODFELLOW, I. et al. Generative adversarial nets. In: NeurIPS, 2014. v. 27. Disponível em: https://arxiv.org/abs/1406.2661
- HE, D. et al. Checkerboard context model for efficient learned image compression. In: CVPR, 2021. Disponível em: https://arxiv.org/abs/2103.15306
- HEUSEL, M. et al. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. In: NeurIPS, 2017. v. 30. Disponível em: https://arxiv.org/abs/1706.08500
- ISOLA, P. et al. Image-to-image translation with conditional adversarial networks. In: CVPR, 2017. p. 1125–1134. Disponível em: https://arxiv.org/abs/1611.07004
- LOSHCHILOV, I.; HUTTER, F. Decoupled weight decay regularization. In: ICLR, 2019. Disponível em: https://arxiv.org/abs/1711.05101
- MINNEN, D.; BALLÉ, J.; TODERICI, G. Joint autoregressive and hierarchical priors for learned image compression. In: NeurIPS, 2018. v. 31. Disponível em: https://arxiv.org/abs/1809.02736
- RADFORD, A.; METZ, L.; CHINTALA, S. Unsupervised representation learning with deep convolutional generative adversarial networks. In: ICLR, 2016. Disponível em: https://arxiv.org/abs/1511.06434
- THEIS, L. et al. Lossy image compression with compressive autoencoders. In: ICLR, 2017. Disponível em: https://arxiv.org/abs/1703.00395
- WALLACE, G. K. The JPEG still picture compression standard. Communications of the ACM, v. 34, n. 4, p. 30–44, 1991.
- WANG, Z. et al. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing, v. 13, n. 4, p. 600–612, 2004.
- ZHANG, R. et al. The unreasonable effectiveness of deep features as a perceptual metric. In: CVPR, 2018. p. 586–595. Disponível em: https://arxiv.org/abs/1801.03924

## 10. Licença

O código é distribuído sob a [licença MIT](LICENSE). O conjunto STL-10, os pesos
pré-treinados do LPIPS e da InceptionV3 e os artigos citados no TCC pertencem aos
respectivos autores e não estão incluídos neste repositório.

## 11. Como citar

> GUEDES, Marco Antonio de Oliveira. **Avaliação comparativa de método de compressão de
> imagem baseado em *autoencoder* com treinamento adversarial em relação ao JPEG**. 2026.
> Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação) – Universidade
> Estadual do Paraná, Apucarana, 2026.

```bibtex
@misc{guedes2026compressao,
  author       = {Guedes, Marco Antonio de Oliveira},
  title        = {Avaliação comparativa de método de compressão de imagem baseado em
                  autoencoder com treinamento adversarial em relação ao {JPEG}},
  year         = {2026},
  howpublished = {Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação),
                  Universidade Estadual do Paraná, Apucarana},
  url          = {https://github.com/MarcoGuedes/autoencoder-adversarial-vs-jpeg}
}
```

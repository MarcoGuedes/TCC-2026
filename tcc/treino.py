"""Treino do CAE e do AE-GAN com retomada automática.

Uso:
    from tcc.config import ConfigTreino
    from tcc.treino import treinar
    treinar(ConfigTreino(modelo="cae", latente=1024))
    treinar(ConfigTreino(modelo="aegan", latente=1024, campo="46", lambda_rec=100))
    treinar(ConfigTreino(modelo="rd", lambda_taxa=0.02))

Ao fim de cada época é salvo um checkpoint (pesos, otimizadores, época e
contador do early stopping). Se o processo for interrompido (Ctrl+C, queda de
energia), rodar o mesmo comando continua da última época salva.

Perdas:
    CAE     L = L1(x, x̂)
    AE-GAN  discriminador:      L_D = BCE(D(x), 1) + BCE(D(x̂), 0)
            encoder + decoder:  L_G = λ_rec · L1(x, x̂) + λ_adv · BCE(D(x̂), 1)
    RD      L = 1 - SSIM(x, x̂) + L1(x, x̂) + λ_lpips · LPIPS(x, x̂) + λ_taxa · bpp (tcc/compressor.py)
    RD-GAN  L = L_RD + λ_adv · BCE(D(x̂), 1), começando do RD já treinado

Arquivos gerados em ``execucoes/<nome>/``:
    config.json            configuração usada
    historico.csv          perdas e métricas de validação por época
    melhor_*.weights.h5    pesos da época com menor L1 de validação (rd: menor perda de validação)
    final_*.weights.h5     pesos da última época
    concluido.json         presente quando o treino terminou
    ckpt/                  checkpoints para retomada
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .compressor import PESO_L1, CompressorRD, perda_rd
from .config import EXECUCOES_DIR, PIXELS, ConfigTreino
from .dados import criar_dataset, separar_dados
from .lpips import LPIPS
from .modelos import construir_decoder, construir_encoder, construir_patchgan

bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
LOTE_VALIDACAO = 64   # as medidas são por imagem; o lote só afeta a memória usada


def configurar_gpu() -> list:
    """Faz o TensorFlow alocar memória da GPU aos poucos, e não toda de uma vez.

    Com a variável de ambiente TCC_LIMITE_GPU_MB, o processo usa no máximo essa
    memória, o que permite vários treinos simultâneos na mesma placa.
    """
    gpus = tf.config.list_physical_devices("GPU")
    limite = os.environ.get("TCC_LIMITE_GPU_MB")
    for gpu in gpus:
        if limite:
            tf.config.set_logical_device_configuration(
                gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=int(limite))])
        else:
            tf.config.experimental.set_memory_growth(gpu, True)
    return gpus


def criar_otimizador(cfg: ConfigTreino, **extras):
    """AdamW com os hiperparâmetros da configuração (compatível com TF 2.10 e versões novas)."""
    adamw = getattr(tf.keras.optimizers, "AdamW", None) or tf.keras.optimizers.experimental.AdamW
    opcoes = dict(learning_rate=cfg.taxa_aprendizado, weight_decay=cfg.decaimento_pesos,
                  beta_1=cfg.beta_1, beta_2=cfg.beta_2, jit_compile=False)
    return adamw(**{**opcoes, **extras})


def criar_otimizador_rd(cfg: ConfigTreino):
    """Taxa de aprendizado com decaimento em cosseno até 10% do valor inicial e gradiente limitado."""
    n_treino = 5000 + cfg.nao_rotuladas
    passos_por_epoca = cfg.passos_por_epoca or int(n_treino * (1 - cfg.fracao_validacao)) // cfg.lote
    agenda = tf.keras.optimizers.schedules.CosineDecay(cfg.taxa_aprendizado,
                                                       cfg.epocas * passos_por_epoca, alpha=0.1)
    return criar_otimizador(cfg, learning_rate=agenda, global_clipnorm=1.0)


class Treinador:
    """Monta os modelos de uma configuração e executa o laço de treino."""

    def __init__(self, cfg: ConfigTreino, pasta_base: Path = EXECUCOES_DIR):
        self.cfg = cfg
        self.pasta = Path(pasta_base) / cfg.nome_execucao
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.adversarial = cfg.modelo == "aegan"
        self.rdgan = cfg.modelo == "rdgan"
        self.rd = cfg.modelo == "rd" or self.rdgan
        tf.keras.utils.set_random_seed(cfg.semente)

        if self.rd:
            self.compressor = CompressorRD(cfg.canais_codigo, cfg.contexto, cfg.filtros_base)
            self.otim_g = criar_otimizador_rd(cfg)
            self.lpips = LPIPS().distancia if cfg.peso_lpips else None
        else:
            self.encoder = construir_encoder(cfg.latente)
            self.decoder = construir_decoder(cfg.latente)
            self.otim_g = criar_otimizador(cfg)
        if self.adversarial:
            self.disc = construir_patchgan(cfg.campo, cfg.batchnorm_disc)
            self.otim_d = criar_otimizador(cfg)
        if self.rdgan:
            self.disc = construir_patchgan(cfg.campo, batchnorm=False)
            self.otim_d = criar_otimizador(cfg)

        # Estado do treino que também vai para o checkpoint.
        self.epoca = tf.Variable(0, dtype=tf.int64, trainable=False)
        self.melhor_val = tf.Variable(np.inf, dtype=tf.float64, trainable=False)
        self.epocas_sem_melhora = tf.Variable(0, dtype=tf.int64, trainable=False)

        objetos = dict(otim_g=self.otim_g, epoca=self.epoca, melhor_val=self.melhor_val,
                       epocas_sem_melhora=self.epocas_sem_melhora)
        if self.rd:
            objetos.update(compressor=self.compressor)
        else:
            objetos.update(encoder=self.encoder, decoder=self.decoder)
        if self.adversarial or self.rdgan:
            objetos.update(disc=self.disc, otim_d=self.otim_d)
        self.checkpoint = tf.train.Checkpoint(**objetos)
        self.gerente = tf.train.CheckpointManager(self.checkpoint, str(self.pasta / "ckpt"),
                                                  max_to_keep=2)

        passo = (self._passo_rdgan if self.rdgan else self._passo_rd if self.rd
                 else self._passo_aegan if self.adversarial else self._passo_cae)
        self._passo = tf.function(passo)
        self._validar = tf.function(self._validacao_rd if self.rd else self._passo_validacao)

    # ---------------------------------------------------------------- passos de treino
    def _vars_autoencoder(self):
        return self.encoder.trainable_variables + self.decoder.trainable_variables

    def _passo_cae(self, x):
        with tf.GradientTape() as fita:
            x_rec = self.decoder(self.encoder(x, training=True), training=True)
            l_rec = tf.reduce_mean(tf.abs(x - x_rec))
        variaveis = self._vars_autoencoder()
        self.otim_g.apply_gradients(zip(fita.gradient(l_rec, variaveis), variaveis))
        return {"l_rec": l_rec}

    def _passo_aegan(self, x):
        cfg = self.cfg
        # 1) discriminador aprende a separar imagens reais (1) de reconstruções (0)
        x_rec = self.decoder(self.encoder(x, training=True), training=True)
        with tf.GradientTape() as fita_d:
            d_real = self.disc(x, training=True)
            d_falso = self.disc(tf.stop_gradient(x_rec), training=True)
            l_d = bce(tf.ones_like(d_real), d_real) + bce(tf.zeros_like(d_falso), d_falso)
        vars_d = self.disc.trainable_variables
        self.otim_d.apply_gradients(zip(fita_d.gradient(l_d, vars_d), vars_d))

        # 2) encoder + decoder: reconstruir bem e enganar o discriminador atualizado
        with tf.GradientTape() as fita_g:
            x_rec = self.decoder(self.encoder(x, training=True), training=True)
            d_falso = self.disc(x_rec, training=True)
            l_rec = tf.reduce_mean(tf.abs(x - x_rec))
            l_adv = bce(tf.ones_like(d_falso), d_falso)
            l_total = cfg.lambda_rec * l_rec + cfg.lambda_adv * l_adv
        vars_g = self._vars_autoencoder()
        self.otim_g.apply_gradients(zip(fita_g.gradient(l_total, vars_g), vars_g))
        return {"l_rec": l_rec, "l_adv": l_adv, "l_d": l_d, "l_total": l_total}

    def _passo_rd(self, x):
        cfg = self.cfg
        with tf.GradientTape(persistent=not cfg.lambda_taxa) as fita:
            perdas = perda_rd(x, *self.compressor(x, training=True), cfg.lambda_taxa,
                              self.lpips, cfg.peso_lpips)
        variaveis = self.compressor.trainable_variables
        if cfg.lambda_taxa:
            gradientes = fita.gradient(perdas["l_total"], variaveis)
        else:
            # Sem incentivo de taxa, codificador e decoder aprendem só a reconstruir. O modelo de
            # entropia ainda aprende a prever o código, senão os bits medidos não teriam sentido.
            transformacao = (self.compressor.analise.trainable_variables
                             + self.compressor.sintese.trainable_variables)
            ids = {id(v) for v in transformacao}
            entropia = [v for v in variaveis if id(v) not in ids]
            gradientes = (fita.gradient(perdas["l_total"], transformacao)
                          + fita.gradient(perdas["bpp"], entropia))
            variaveis = transformacao + entropia
            del fita
        self.otim_g.apply_gradients(zip(gradientes, variaveis))
        return perdas

    def _passo_rdgan(self, x):
        cfg = self.cfg
        x_rec, _ = self.compressor(x, training=True)
        with tf.GradientTape() as fita_d:
            d_real = self.disc(x, training=True)
            d_falso = self.disc(tf.stop_gradient(x_rec), training=True)
            l_d = bce(tf.ones_like(d_real), d_real) + bce(tf.zeros_like(d_falso), d_falso)
        vars_d = self.disc.trainable_variables
        self.otim_d.apply_gradients(zip(fita_d.gradient(l_d, vars_d), vars_d))

        with tf.GradientTape() as fita_g:
            x_rec, bits = self.compressor(x, training=True)
            perdas = perda_rd(x, x_rec, bits, cfg.lambda_taxa, self.lpips, cfg.peso_lpips)
            d_falso = self.disc(x_rec, training=True)
            l_adv = bce(tf.ones_like(d_falso), d_falso)
            l_total = perdas["l_total"] + cfg.lambda_adv * l_adv
        variaveis = self.compressor.trainable_variables
        self.otim_g.apply_gradients(zip(fita_g.gradient(l_total, variaveis), variaveis))
        return {**perdas, "l_total": l_total, "l_adv": l_adv, "l_d": l_d}

    def _passo_validacao(self, x):
        x_rec = self.decoder(self.encoder(x, training=False), training=False)
        l1 = tf.reduce_mean(tf.abs(x - x_rec), axis=[1, 2, 3])
        psnr = tf.image.psnr(x, x_rec, max_val=1.0)
        return {"val_l1": l1, "val_psnr": psnr}

    def _validacao_rd(self, x):
        """Mede com os códigos arredondados, como na compressão real."""
        x_rec, bits = self.compressor(x, training=False)
        l1 = tf.reduce_mean(tf.abs(x - x_rec), axis=[1, 2, 3])
        ssim = tf.image.ssim(x, x_rec, max_val=1.0)
        bpp = bits / PIXELS
        perda = (1.0 - ssim) + PESO_L1 * l1 + self.cfg.lambda_taxa * bpp
        medidas = {"val_l1": l1, "val_psnr": tf.image.psnr(x, x_rec, max_val=1.0), "val_ssim": ssim,
                   "val_bpp": bpp}
        if self.cfg.peso_lpips:
            medidas["val_lpips"] = self.lpips(x, x_rec)
            perda += self.cfg.peso_lpips * medidas["val_lpips"]
        return {**medidas, "val_perda": perda}

    # ---------------------------------------------------------------- utilidades
    def _salvar_pesos(self, prefixo: str):
        if self.rd:
            self.compressor.save_weights(str(self.pasta / f"{prefixo}_compressor.weights.h5"))
            return
        self.encoder.save_weights(str(self.pasta / f"{prefixo}_encoder.weights.h5"))
        self.decoder.save_weights(str(self.pasta / f"{prefixo}_decoder.weights.h5"))
        if self.adversarial:
            self.disc.save_weights(str(self.pasta / f"{prefixo}_disc.weights.h5"))

    def _registrar_historico(self, linha: dict):
        caminho = self.pasta / "historico.csv"
        novo = not caminho.exists()
        with open(caminho, "a", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=list(linha))
            if novo:
                escritor.writeheader()
            escritor.writerow(linha)

    def _cortar_historico(self, ultima_epoca: int):
        """Remove do histórico épocas posteriores ao checkpoint (interrompidas antes de salvar)."""
        caminho = self.pasta / "historico.csv"
        if not caminho.exists():
            return
        with open(caminho, newline="") as f:
            linhas = list(csv.DictReader(f))
        validas = [l for l in linhas if int(l["epoca"]) <= ultima_epoca]
        if len(validas) < len(linhas):
            with open(caminho, "w", newline="") as f:
                escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
                escritor.writeheader()
                escritor.writerows(validas)

    def _carregar_cae(self):
        """Copia para o encoder/decoder os melhores pesos do CAE equivalente (já treinado)."""
        pasta_cae = self.pasta.parent / self.cfg.config_cae().nome_execucao
        if not (pasta_cae / "concluido.json").exists():
            raise FileNotFoundError(f"Treine antes o CAE {pasta_cae.name} (iniciar_do_cae=True).")
        self.encoder.load_weights(str(pasta_cae / "melhor_encoder.weights.h5"))
        self.decoder.load_weights(str(pasta_cae / "melhor_decoder.weights.h5"))
        print(f"[início] encoder e decoder copiados de {pasta_cae.name}")

    def _carregar_rd(self):
        """Copia para o compressor os melhores pesos do RD equivalente (já treinado)."""
        pasta_rd = self.pasta.parent / self.cfg.config_rd().nome_execucao
        if not (pasta_rd / "concluido.json").exists():
            raise FileNotFoundError(f"Treine antes o compressor {pasta_rd.name}.")
        self.compressor.load_weights(str(pasta_rd / "melhor_compressor.weights.h5"))
        print(f"[início] compressor copiado de {pasta_rd.name}")

    def _media_validacao(self, ds_val) -> dict:
        """Média por imagem de cada medida de validação."""
        valores = {}
        for x in ds_val:
            for chave, valor in self._validar(x).items():
                valores.setdefault(chave, []).append(valor.numpy())
        return {chave: float(np.concatenate(v).mean()) for chave, v in valores.items()}

    # ---------------------------------------------------------------- laço principal
    def treinar(self) -> Path:
        cfg = self.cfg
        arquivo_fim = self.pasta / "concluido.json"
        if self.gerente.latest_checkpoint:
            self.checkpoint.restore(self.gerente.latest_checkpoint)
            print(f"[retomando] {cfg.nome_execucao} a partir da época {int(self.epoca)}")
            self._cortar_historico(int(self.epoca))
        elif self.adversarial and cfg.iniciar_do_cae:
            self._carregar_cae()
        elif self.rdgan:
            self._carregar_rd()
        if arquivo_fim.exists():
            fim = json.loads(arquivo_fim.read_text())
            if fim["motivo"] != "epocas" or int(self.epoca) >= cfg.epocas:
                print(f"[ok] {cfg.nome_execucao} já concluído ({fim['motivo']}).")
                return self.pasta
            arquivo_fim.unlink()  # foram pedidas mais épocas: continua de onde parou

        (self.pasta / "config.json").write_text(json.dumps(cfg.para_dict(), indent=2))
        treino, validacao, _ = separar_dados(cfg)
        # O aumento de dados vale só para o treino; a validação usa as imagens originais.
        ds_treino = criar_dataset(treino, cfg.lote, embaralhar=True, semente=cfg.semente,
                                  aumentar=cfg.aumento)
        ds_val = criar_dataset(validacao, LOTE_VALIDACAO, embaralhar=False)
        print(f"[treino] {cfg.nome_execucao}: {len(treino)} imagens de treino"
              f"{' com aumento de dados' if cfg.aumento else ''}, {len(validacao)} de validação")

        motivo = "epocas"
        try:
            while int(self.epoca) < cfg.epocas:
                epoca = int(self.epoca) + 1
                inicio, somas, n = time.time(), {}, 0
                for passo, x in enumerate(ds_treino):
                    if cfg.passos_por_epoca and passo >= cfg.passos_por_epoca:
                        break
                    for chave, valor in self._passo(x).items():
                        somas[chave] = somas.get(chave, 0.0) + float(valor)
                    n += 1
                perdas = {k: v / max(n, 1) for k, v in somas.items()}
                validacao_epoca = self._media_validacao(ds_val)
                criterio = validacao_epoca["val_perda" if self.rd else "val_l1"]

                linha = dict(epoca=epoca, segundos=round(time.time() - inicio, 1), **perdas,
                             **validacao_epoca)
                self._registrar_historico(linha)
                print(f"época {epoca:3d}/{cfg.epocas}  " + "  ".join(
                    f"{k}={v:.4f}" for k, v in linha.items() if k not in ("epoca", "segundos"))
                      + f"  ({linha['segundos']} s)")

                if criterio < float(self.melhor_val):
                    self.melhor_val.assign(criterio)
                    self.epocas_sem_melhora.assign(0)
                    self._salvar_pesos("melhor")
                else:
                    self.epocas_sem_melhora.assign_add(1)
                self.epoca.assign(epoca)
                self.gerente.save()

                # O early stopping vale só para o CAE: no AE-GAN a L1 pode subir de
                # propósito, em troca de qualidade perceptual. O RD segue a agenda de
                # decaimento da taxa de aprendizado até o fim.
                if (cfg.modelo == "cae" and cfg.paciencia
                        and int(self.epocas_sem_melhora) >= cfg.paciencia):
                    motivo = f"early stopping (paciência {cfg.paciencia})"
                    break
        except KeyboardInterrupt:
            self.gerente.save()
            print(f"\n[interrompido] checkpoint salvo na época {int(self.epoca)}. "
                  "Rode o mesmo comando para continuar.")
            raise

        self._salvar_pesos("final")
        nome_criterio = "melhor_val_perda" if self.rd else "melhor_val_l1"
        arquivo_fim.write_text(json.dumps({"motivo": motivo, "epocas": int(self.epoca),
                                           nome_criterio: float(self.melhor_val)}, indent=2))
        print(f"[fim] {cfg.nome_execucao}: {motivo}, {nome_criterio} = "
              f"{float(self.melhor_val):.4f}")
        return self.pasta


def treinar(cfg: ConfigTreino, pasta_base: Path = EXECUCOES_DIR) -> Path:
    """Treina (ou retoma) uma configuração e devolve a pasta da execução."""
    return Treinador(cfg, pasta_base).treinar()


def execucao_concluida(cfg: ConfigTreino, pasta_base: Path = EXECUCOES_DIR) -> bool:
    return (Path(pasta_base) / cfg.nome_execucao / "concluido.json").exists()

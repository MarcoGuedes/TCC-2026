"""Download, leitura e divisão do conjunto STL-10.

TCC: Procedimentos Metodológicos -- conjunto de dados e divisão
treino/validação/teste.

As 5.000 imagens rotuladas de treino, somadas às não rotuladas solicitadas na
configuração, são embaralhadas pela semente e divididas em treino e validação. O
teste é o conjunto oficial de 8.000 imagens, do qual ``teste_sem_copias`` remove
as que aparecem, idênticas, entre as não rotuladas usadas no treino.
"""
from __future__ import annotations

import hashlib
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .config import CANAIS, DADOS_DIR, TAMANHO

LIMITE_DATASET_EMBUTIDO = 1 << 30   # 1 GB; acima disso o dataset busca os lotes por índice
STL10_URL = "http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"
ARQUIVOS = {"treino": "train_X.bin", "teste": "test_X.bin", "nao_rotuladas": "unlabeled_X.bin"}


def _pasta_binarios(destino: Path) -> Path:
    return Path(destino) / "stl10_binary"


def baixar_stl10(destino: Path = DADOS_DIR, incluir_nao_rotuladas: bool = False) -> Path:
    """Baixa o STL-10 e extrai os arquivos de imagem. Retoma downloads interrompidos.

    Só ``train_X.bin`` e ``test_X.bin`` são extraídos; as 100.000 imagens não
    rotuladas (2,7 GB descompactadas) só se ``incluir_nao_rotuladas=True``.
    """
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    pasta = _pasta_binarios(destino)
    desejados = ["treino", "teste"] + (["nao_rotuladas"] if incluir_nao_rotuladas else [])
    if all((pasta / ARQUIVOS[c]).exists() for c in desejados):
        print(f"STL-10 já disponível em {pasta}")
        return pasta

    arquivo_tar = destino / "stl10_binary.tar.gz"
    baixados = arquivo_tar.stat().st_size if arquivo_tar.exists() else 0
    cabecalho = {"Range": f"bytes={baixados}-"} if baixados else {}
    try:
        pedido = urllib.request.Request(STL10_URL, headers=cabecalho)
        with urllib.request.urlopen(pedido) as resposta, open(arquivo_tar, "ab") as saida:
            total = baixados + int(resposta.headers.get("Content-Length", 0))
            while bloco := resposta.read(1 << 20):
                saida.write(bloco)
                baixados += len(bloco)
                print(f"\rBaixando STL-10: {baixados / 1e9:.2f} / {total / 1e9:.2f} GB", end="")
        print()
    except urllib.error.HTTPError as erro:
        if erro.code != 416:  # 416 = o arquivo já está completo
            raise

    nomes = {f"stl10_binary/{ARQUIVOS[c]}" for c in desejados}
    print("Extraindo", ", ".join(sorted(nomes)))
    with tarfile.open(arquivo_tar) as tar:
        membros = [m for m in tar.getmembers() if m.name in nomes]
        tar.extractall(destino, members=membros)
    return pasta


def carregar_imagens(conjunto: str, limite: int | None = None, destino: Path = DADOS_DIR) -> np.ndarray:
    """Lê um conjunto do STL-10 ("treino", "teste" ou "nao_rotuladas").

    Retorna um array uint8 com forma (N, 96, 96, 3). O arquivo binário guarda
    cada imagem canal a canal em ordem de coluna, daí a transposição (0, 3, 2, 1).
    """
    caminho = _pasta_binarios(destino) / ARQUIVOS[conjunto]
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado. Rode: python -m tcc baixar")
    bruto = np.memmap(caminho, dtype=np.uint8, mode="r")
    imagens = bruto.reshape(-1, CANAIS, TAMANHO, TAMANHO)
    if limite is not None:
        imagens = imagens[:limite]
    return np.ascontiguousarray(imagens.transpose(0, 3, 2, 1))


def teste_sem_copias(teste: np.ndarray, nao_rotuladas: np.ndarray) -> np.ndarray:
    """Posições das imagens de teste que não aparecem, idênticas, entre as não rotuladas.

    O STL-10 tem cópias exatas de imagens de teste no conjunto não rotulado. Como parte
    dele entra no treino, essas imagens de teste ficam fora da avaliação.
    """
    resumo = lambda imagem: hashlib.sha1(imagem.tobytes()).digest()
    usadas = {resumo(imagem) for imagem in nao_rotuladas}
    return np.array([i for i, imagem in enumerate(teste) if resumo(imagem) not in usadas], dtype=int)


def imagens_sinteticas(n: int, semente: int = 0) -> np.ndarray:
    """Gera imagens simples (gradientes com um círculo) para testar o código sem o STL-10."""
    rng = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:TAMANHO, 0:TAMANHO] / TAMANHO
    saida = np.empty((n, TAMANHO, TAMANHO, CANAIS), np.uint8)
    for i in range(n):
        a, b, c = rng.uniform(-1, 1, 3)
        img = np.stack([a * xx + b * yy, b * xx - c * yy, c * xx + a * yy], axis=-1)
        cx, cy, raio = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.1, 0.3)
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < raio ** 2] += rng.uniform(-1, 1, 3)
        img = (img - img.min()) / (np.ptp(img) + 1e-8)
        saida[i] = (img * 255).astype(np.uint8)
    return saida


def separar_dados(cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (treino, validação, teste) em uint8.

    As imagens de treino do STL-10 são embaralhadas com a semente da configuração
    e divididas em treino/validação. O teste é o conjunto oficial de 8.000 imagens.
    """
    if cfg.dados_sinteticos:
        base, teste = imagens_sinteticas(600, cfg.semente), imagens_sinteticas(100, cfg.semente + 1)
    else:
        base, teste = carregar_imagens("treino"), carregar_imagens("teste")
        if cfg.nao_rotuladas:
            base = np.concatenate([base, carregar_imagens("nao_rotuladas", cfg.nao_rotuladas)])

    ordem = np.random.default_rng(cfg.semente).permutation(len(base))
    n_val = int(round(cfg.fracao_validacao * len(base)))
    return base[ordem[n_val:]], base[ordem[:n_val]], teste


def para_float(imagens_u8: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [0, 1]."""
    return imagens_u8.astype(np.float32) / 255.0


def para_uint8(imagens: np.ndarray) -> np.ndarray:
    """float [0, 1] -> uint8 [0, 255], com arredondamento."""
    return np.clip(np.round(np.asarray(imagens) * 255.0), 0, 255).astype(np.uint8)


def criar_dataset(imagens_u8: np.ndarray, lote: int, embaralhar: bool, semente: int = 0,
                  aumentar: bool = False):
    """Cria um ``tf.data.Dataset`` que entrega lotes float32 em [0, 1].

    ``aumentar=True`` aplica ``tcc.aumento.aumentar_lote``, apenas no treino.

    Conjuntos pequenos são copiados para dentro do dataset. Os grandes (com as
    imagens não rotuladas passam de 2 GB, o limite do TensorFlow) ficam na
    memória do Python e o dataset embaralha só os índices, buscando cada lote.
    """
    import tensorflow as tf

    if imagens_u8.nbytes < LIMITE_DATASET_EMBUTIDO:
        ds = tf.data.Dataset.from_tensor_slices(imagens_u8)
    else:
        ds = tf.data.Dataset.range(len(imagens_u8))
    if embaralhar:
        ds = ds.shuffle(len(imagens_u8), seed=semente, reshuffle_each_iteration=True)
    ds = ds.batch(lote, drop_remainder=embaralhar)
    if imagens_u8.nbytes >= LIMITE_DATASET_EMBUTIDO:
        def buscar(indices):
            lote_u8 = tf.numpy_function(lambda i: imagens_u8[np.sort(i)], [indices], tf.uint8)
            return tf.ensure_shape(lote_u8, (None, TAMANHO, TAMANHO, CANAIS))
        ds = ds.map(buscar, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x: tf.cast(x, tf.float32) / 255.0, num_parallel_calls=tf.data.AUTOTUNE)
    if aumentar:
        from .aumento import aumentar_lote
        ds = ds.map(aumentar_lote, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

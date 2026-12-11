"""Leitura de pesos salvos pelo PyTorch (``.pth``) sem instalar o PyTorch.

Infraestrutura para carregar os pesos de referência do LPIPS.

São aceitos os dois formatos do ``torch.save``: o atual, em arquivo zip, e o
antigo, com pickles em sequência, utilizado até o PyTorch 1.5. Apenas tensores
float32 são lidos, o que basta para as redes pré-treinadas empregadas.
"""
from __future__ import annotations

import collections
import pickle
import zipfile
from pathlib import Path

import numpy as np


class _Armazenamento:
    """Bloco de dados de um tensor, preenchido depois de lido do arquivo."""

    def __init__(self, chave: str):
        self.chave = chave
        self.dados: np.ndarray | None = None


class _TensorPendente:
    """Tensor cujo bloco de dados ainda não foi lido."""

    def __init__(self, armazenamento, deslocamento, forma, passos):
        self.armazenamento, self.deslocamento = armazenamento, deslocamento
        self.forma, self.passos = tuple(forma), tuple(passos)

    def materializar(self) -> np.ndarray:
        base = self.armazenamento.dados[self.deslocamento:]
        bytes_por_item = base.itemsize
        return np.lib.stride_tricks.as_strided(
            base, shape=self.forma, strides=[p * bytes_por_item for p in self.passos]).copy()


def _reconstruir_tensor(armazenamento, deslocamento, forma, passos, *_):
    return _TensorPendente(armazenamento, deslocamento, forma, passos)


def _reconstruir_parametro(tensor, *_):
    return tensor


class _Leitor(pickle.Unpickler):
    """Unpickler que troca as classes do PyTorch por equivalentes simples."""

    def __init__(self, arquivo):
        super().__init__(arquivo)
        self.armazenamentos: dict[str, _Armazenamento] = {}

    def find_class(self, modulo, nome):
        if modulo == "torch._utils" and nome in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _reconstruir_tensor
        if modulo == "torch._utils" and nome == "_rebuild_parameter":
            return _reconstruir_parametro
        if modulo == "torch" and nome.endswith("Storage"):
            return nome
        if modulo == "collections" and nome == "OrderedDict":
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"classe não suportada: {modulo}.{nome}")

    def persistent_load(self, identificador):
        # ("storage", tipo, chave, dispositivo, tamanho[, view_metadata])
        tipo, chave = identificador[1], str(identificador[2])
        if tipo != "FloatStorage":
            raise pickle.UnpicklingError(f"tipo de dado não suportado: {tipo}")
        return self.armazenamentos.setdefault(chave, _Armazenamento(chave))


def _resolver(objeto):
    if isinstance(objeto, _TensorPendente):
        return objeto.materializar()
    if isinstance(objeto, dict):
        return {k: _resolver(v) for k, v in objeto.items()}
    return objeto


def ler_pth(caminho: Path) -> dict:
    caminho = Path(caminho)
    if zipfile.is_zipfile(caminho):
        with zipfile.ZipFile(caminho) as z:
            arquivo_pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
            prefixo = arquivo_pkl[: -len("data.pkl")]
            with z.open(arquivo_pkl) as f:
                leitor = _Leitor(f)
                objeto = leitor.load()
            for chave, arm in leitor.armazenamentos.items():
                arm.dados = np.frombuffer(z.read(f"{prefixo}data/{chave}"), dtype="<f4")
        return _resolver(objeto)

    # Formato antigo: número mágico, versão, info do sistema, objeto, lista de
    # chaves e, por fim, cada bloco de dados (8 bytes de tamanho + valores).
    with open(caminho, "rb") as f:
        for _ in range(3):
            pickle.load(f)
        leitor = _Leitor(f)
        objeto = leitor.load()
        chaves = pickle.load(f)
        for chave in chaves:
            n = int.from_bytes(f.read(8), "little")
            dados = np.frombuffer(f.read(4 * n), dtype="<f4")
            if chave in leitor.armazenamentos:
                leitor.armazenamentos[chave].dados = dados
    return _resolver(objeto)

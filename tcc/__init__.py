"""Compressão de imagens: JPEG x CAE x AE-GAN.

Ao importar o pacote, as DLLs do CUDA instaladas pelo pip (pacotes ``nvidia-*``)
são registradas para que o TensorFlow encontre a GPU no Windows. Isso precisa
acontecer antes de qualquer ``import tensorflow``, por isso fica aqui.
"""
import glob
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # esconde as mensagens informativas do TF

if sys.platform == "win32":
    _nvidia = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia")
    for _pasta in glob.glob(os.path.join(_nvidia, "*", "bin")):
        os.add_dll_directory(_pasta)
        os.environ["PATH"] = _pasta + os.pathsep + os.environ["PATH"]

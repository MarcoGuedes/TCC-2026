# Cria os dois ambientes Python do projeto. Rode uma vez, no PowerShell, na raiz do projeto:
#     powershell -ExecutionPolicy Bypass -File instalar.ps1
$ErrorActionPreference = "Stop"

Write-Host "== Ambiente de treino (.venv, Python 3.10) =="
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-treino.txt

Write-Host "== Ambiente do painel (.venv-painel) =="
py -3 -m venv .venv-painel
.\.venv-painel\Scripts\python.exe -m pip install --upgrade pip
.\.venv-painel\Scripts\python.exe -m pip install -r requirements-painel.txt

Write-Host "== Verificando a GPU =="
.\.venv\Scripts\python.exe -c "import tcc, tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"

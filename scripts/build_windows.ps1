$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $RootDir

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python nao encontrado no PATH."
}

python -m venv .venv-build
. .\.venv-build\Scripts\Activate.ps1

python -m pip install -U pip
pip install -r requirements.txt
pip install -e .
pip install pyinstaller==6.16.0

pyinstaller `
  --noconfirm `
  --clean `
  --onefile `
  --name etw-prototype `
  --collect-all mediapipe `
  --hidden-import mediapipe.python.solutions.face_mesh `
  --hidden-import mediapipe.python.solutions.face_mesh_connections `
  src/emotions_to_work/__main__.py

Write-Host "Build concluido: $RootDir\dist\etw-prototype.exe"

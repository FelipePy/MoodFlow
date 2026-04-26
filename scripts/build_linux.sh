#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Erro: $PYTHON_BIN nao encontrado."
  exit 1
fi

if [ -d .venv-build ]; then
  rm -rf .venv-build
fi

if ! "$PYTHON_BIN" -m venv .venv-build; then
  PYTHON_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")')"
  echo "Erro ao criar .venv-build com $PYTHON_BIN (falha em ensurepip)."
  echo "No Ubuntu/Debian, instale o pacote de venv:"
  echo "  sudo apt-get update && sudo apt-get install -y python${PYTHON_VERSION}-venv"
  echo "Ou fallback generico:"
  echo "  sudo apt-get install -y python3-venv"
  exit 1
fi

source .venv-build/bin/activate

python -m pip install -U pip
pip install -r requirements.txt
pip install -e .
pip install pyinstaller==6.16.0

pyinstaller \
  --noconfirm \
  --clean \
  --onefile \
  --name etw-prototype \
  --collect-all mediapipe \
  --hidden-import mediapipe.python.solutions.face_mesh \
  --hidden-import mediapipe.python.solutions.face_mesh_connections \
  src/emotions_to_work/__main__.py

echo "Build concluido: $ROOT_DIR/dist/etw-prototype"

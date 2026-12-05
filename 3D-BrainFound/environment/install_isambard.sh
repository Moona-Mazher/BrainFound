#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

module load cray-python/3.11.7

/opt/cray/pe/python/3.11.7/bin/python3.11 \
    -m venv .venv-reproduction

PY="$PWD/.venv-reproduction/bin/python"

"$PY" -m pip install --upgrade pip

"$PY" -m pip install \
    torch==2.5.1 \
    torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124

"$PY" -m pip install \
    -r environment/requirements-verified.txt \
    torch==2.5.1 \
    torchvision==0.20.1

"$PY" -m pip install -e . --no-deps

"$PY" -m pip check

"$PY" tests/check_imports.py

echo "3D-BrainFound installation completed."
echo "Activate with: source .venv-reproduction/bin/activate"

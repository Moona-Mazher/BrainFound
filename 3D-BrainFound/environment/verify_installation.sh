#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PYTHON:-$PWD/.venv-reproduction/bin/python}"

export PYTHONDONTWRITEBYTECODE=1

for NAME in best final
do
    FILE="weights/brainfound_vit3d_medium_${NAME}.pth"

    if [[ ! -f "$FILE" ]]; then
        echo "Missing pretrained checkpoint: $FILE"
        exit 1
    fi
done

"$PY" -m pip check
"$PY" tests/check_imports.py
"$PY" tests/check_pretrained.py
"$PY" tests/check_gpu_inference.py
"$PY" tests/check_mri_preprocessing.py

echo "3D-BrainFound verification completed."

#!/usr/bin/env bash
set -euo pipefail

# One-command installer for qwen-image-21-lowvram (Linux x86_64, NVIDIA Ampere+ sm_80+)
# Usage:
#   ./install.sh                  # defaults to CUDA 13.4 (cu134) + .venv
#   CUDA_TAG=cu128 ./install.sh   # use CUDA 12.8 wheel for older drivers
#   PYTHON_BIN=python3.12 ./install.sh

CUDA_TAG="${CUDA_TAG:-cu134}"
VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Checking NVIDIA GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found. A CUDA-capable NVIDIA Ampere+ GPU (sm_80+) is required."
fi

echo "==> Checking Python (>=3.11)..."
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 11), f"Python 3.11+ required, found {sys.version}"'

if [ ! -d "$VENV_DIR" ]; then
  echo "==> Creating virtual environment at $VENV_DIR..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"

if command -v uv >/dev/null 2>&1; then
  echo "==> Installing PyTorch ($CUDA_TAG) via uv..."
  uv pip install --python "$VENV_PY" \
    --index-strategy unsafe-best-match \
    --index-url "$TORCH_INDEX" \
    --extra-index-url https://pypi.org/simple \
    torch
  echo "==> Installing qwen-image-21-lowvram via uv..."
  uv pip install --python "$VENV_PY" --no-build-isolation -e ".[dev]"
else
  echo "==> Installing PyTorch ($CUDA_TAG) via pip..."
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple torch
  echo "==> Installing qwen-image-21-lowvram via pip..."
  "$VENV_PY" -m pip install --no-build-isolation -e ".[dev]"
fi

echo "==> Running preflight diagnostics (qwen21 doctor)..."
"$VENV_DIR/bin/qwen21" doctor || true

echo ""
echo "Done! Activate with:"
echo "  source $VENV_DIR/bin/activate"
echo "  qwen21 setup --check"
echo "  qwen21 serve --port 7860"

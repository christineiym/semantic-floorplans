#!/usr/bin/env bash
# One-time setup on the GPU machine (Ubuntu 24.04, NVIDIA driver 580 / CUDA 13.0).
# Creates ./.venv with Python 3.12 (the system Python 3.14 is too new for this stack) using uv,
# installs pinned packages, then runs check_env.py. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v gcc >/dev/null 2>&1; then
  echo "gcc not found. Triton (used by the fast linear-attention kernels) needs a C compiler:"
  echo "    sudo apt install -y build-essential"
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv (Python package manager) into ~/.local/bin"
  if command -v curl >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh
  else wget -qO- https://astral.sh/uv/install.sh | sh; fi
fi

echo "== creating .venv with uv's own Python 3.12"
# only-managed: never use the system python3.12, which lacks the C headers (Python.h) that Triton
# compiles against, and installing them (python3.12-dev) needs sudo
[ -d .venv ] || uv venv --python 3.12 --python-preference only-managed .venv
PY=.venv/bin/python

echo "== installing PyTorch 2.14.1 built for CUDA 13.0 (matches driver 580)"
uv pip install --python $PY "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cu130

echo "== installing the rest (pinned)"
uv pip install --python $PY -r requirements.txt

echo "== checking the environment"
$PY check_env.py

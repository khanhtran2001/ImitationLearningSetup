#!/usr/bin/env bash
# 01_install.sh
# Installs LeRobot and its dependencies for the SO-ARM101 pipeline.
#
# BEWARE:
# - If you're on WSL (Windows Subsystem for Linux), you also need `conda install evdev -c conda-forge`
#   or keyboard controls (arrow keys / Esc) during recording will silently not work.
# - TorchCodec (used for video decoding) is NOT available on macOS Intel, Linux ARM, or
#   Windows with PyTorch < 2.8. On those platforms LeRobot falls back to `pyav` automatically —
#   you do not need ffmpeg in that case, but don't be alarmed if torchcodec import warnings appear.
# - If `pip install -e .` fails with a build error, it's almost always a missing system library —
#   see the apt-get line below before assuming something is wrong with LeRobot itself.

set -euo pipefail

ENV_NAME="lerobot"
PYTHON_VERSION="3.12"

echo "== Step 1: miniforge (skip if you already have conda/mamba) =="
if ! command -v conda &> /dev/null; then
  wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b
  echo "Restart your shell (or 'source ~/.bashrc') and re-run this script if 'conda' is still not found."
fi

echo "== Step 2: create environment =="
conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"

echo "== Step 3: ffmpeg (required for video decoding on most platforms) =="
conda run -n "${ENV_NAME}" conda install -y ffmpeg -c conda-forge

echo "== Step 4: install LeRobot from source =="
if [ ! -d "lerobot" ]; then
  git clone https://github.com/huggingface/lerobot.git
fi
cd lerobot
conda run -n "${ENV_NAME}" pip install -e .

echo "== Step 5: motor control support (Feetech servos, used by SO-ARM101) =="
conda run -n "${ENV_NAME}" pip install -e ".[feetech]"

echo ""
echo "Done. Activate with: conda activate ${ENV_NAME}"
echo "If you plan to log training curves, also run: wandb login"
echo "If you plan to push datasets/models to Hugging Face, also run:"
echo "  hf auth login --token \${HUGGINGFACE_TOKEN} --add-to-git-credential"

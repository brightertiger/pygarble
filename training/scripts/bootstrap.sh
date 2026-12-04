#!/bin/bash
# Set up a rented Ubuntu + CUDA box for training, in the checkout this file
# is in. Safe to rerun.
#
#   git clone -b feature/neural-training https://github.com/brightertiger/pygarble.git
#   bash pygarble/training/scripts/bootstrap.sh
#
# Reuses /workspace/venv when it exists (a prepared box), else creates
# training/.venv from requirements.txt; installs the system packages
# (python3-venv, tmux, git) if missing, runs the torch-free tests and
# prints the GPU, memory and disk.
set -euo pipefail
cd "$(dirname "$0")/.."
SUDO=; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
say() { echo "== $(date -u +%T) $*"; }

say "system packages"
if ! command -v tmux >/dev/null || ! command -v git >/dev/null \
   || ! python3 -m venv --help >/dev/null 2>&1; then
  $SUDO apt-get update -qq
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    git tmux curl python3-venv python3-dev >/dev/null
fi

if [ -x /workspace/venv/bin/python ]; then
  say "python environment: reusing /workspace/venv"
  [ -e .venv ] || ln -s /workspace/venv .venv
  .venv/bin/pip install -q pytest
else
  say "python environment (training/.venv)"
  [ -x .venv/bin/python ] || python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt pytest
fi

say "tests"
.venv/bin/python -m pytest -q tests

say "machine"
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
nproc; free -g | head -2; df -h . | tail -1
say "done. Copy the benchmark files to training/data/benchmark, then:"
echo "  cd $(pwd) && tmux new -d -s train 'bash scripts/run_all.sh configs/minilm6_distil.yaml'"
echo "  tail -f runs/minilm6_distil/run.log"

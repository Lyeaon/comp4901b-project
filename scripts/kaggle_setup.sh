#!/usr/bin/env bash
# Kaggle setup for venv + sys.path approach (no kernel restart)
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# --- iverilog v12（保持不变）---
if ! command -v iverilog >/dev/null 2>&1 || ! iverilog -V 2>&1 | grep -q "version 12"; then
  if [ ! -x /opt/iverilog/bin/iverilog ]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp bin/micromamba
    /tmp/bin/micromamba create -y -p /opt/iverilog -c conda-forge iverilog=12
  fi
  export PATH=/opt/iverilog/bin:$PATH
fi
iverilog -V | head -1

# --- 使用 micromamba 创建 Python 3.11 环境 (替代 venv) ---
VENV=/opt/py311env

if [ ! -x "$VENV/bin/python" ]; then
  # 1. 安装 micromamba (如果还没有)
  if [ ! -x /tmp/bin/micromamba ]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp bin/micromamba
  fi
  # 2. 创建 Python 3.11 环境
  /tmp/bin/micromamba create -y -p "$VENV" -c conda-forge python=3.11
fi

# 激活环境
export PATH="$VENV/bin:$PATH"
python --version

python -m pip install --upgrade pip
pip install -q --no-cache-dir unsloth
pip uninstall -y xformers || true
pip install -q --no-cache-dir --upgrade-strategy only-if-needed -r requirements-kaggle.txt
pip install -q -e /kaggle/working/project

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
#!/bin/zsh
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp205
PY=../exp008/.venv/bin/python
export PYTHONUNBUFFERED=1
echo "=== TRANSFORMER (mps) ===" ; $PY train_backbones.py --backbone transformer --epochs 40 --batch 4 --lmax 1536 2>&1 | grep -v -E "Warning|warn|detach|Consider"
echo "=== U2NET (mps) ==="       ; $PY train_backbones.py --backbone u2net       --epochs 40 --batch 8 --lmax 2560 2>&1 | grep -v -E "Warning|warn|detach|Consider"
echo "=== GRU (cpu) ==="         ; $PY train_backbones.py --backbone gru --device cpu --epochs 40 --batch 8 --lmax 1024 2>&1 | grep -v -E "Warning|warn|detach|Consider"
echo "=== ALL REST DONE ==="

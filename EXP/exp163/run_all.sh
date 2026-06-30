#!/bin/bash
set -e
cd "$(dirname "$0")"
source ../exp008/.venv/bin/activate 2>/dev/null || true
export PYTHONUNBUFFERED=1
echo "===== exp163 full sweep start $(date) ====="

# 粒子 sweep (paired: 同一 entropy=12345・S=128, N間の差は seed draw 交絡なし), boot=10 で各Nのseed曲線も取得
for NP in 125 250 500 1000 2000; do
  echo "----- particle run N=$NP S=128 $(date) -----"
  python run_eval.py --np $NP --seeds 128 --entropy 12345 --boot 10
done

# seed 収束 (N=500, S=512): prefix{16..512} + bootstrap誤差棒(各kで20回非復元抽出)
echo "----- seed run N=500 S=512 boot=20 $(date) -----"
python run_eval.py --np 500 --seeds 512 --entropy 12345 --boot 20

echo "===== exp163 full sweep done $(date) ====="

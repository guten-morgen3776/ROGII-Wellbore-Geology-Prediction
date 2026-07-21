#!/bin/zsh
# exp261 Stage 3: ruleA 固定で 1井あたりのカット本数を増やす。
#   井は1本も捨てない(769井)。sub モードなので __len__ 不変 = 学習時間はカット数によらず ~1.6h/本。
# ★n=2 は実行済み(Δraw=+1.5875)。既存 OOF があるものは自動でスキップする。
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
export OMP_NUM_THREADS=1
echo "=== exp261 Stage3 start $(date) ==="
for N in 2 3 5; do
  if [ -f "oof_B1n${N}_raw.npz" ]; then
    echo "--- n_splits=$N : 実行済みのためスキップ ---"
    continue
  fi
  echo "--- n_splits=$N $(date +%H:%M:%S) ---"
  $PY train_aug.py --all-folds --epochs 100 --aug sub --aug-p 0.5 --seed 49 \
      --rule A --n-splits $N --tag "B1n$N" --gate 1 > "train_B1n$N.log" 2>&1
  tail -3 "train_B1n$N.log"
done
echo "=== exp261 Stage3 done $(date) ==="

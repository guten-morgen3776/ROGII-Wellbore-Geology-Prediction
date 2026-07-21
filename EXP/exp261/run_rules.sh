#!/bin/zsh
# exp261 Stage 2: ruleB/C/D を A と同じ手順で回す(seed 49 固定、base は共通の A1)。
#   B1(ruleA, 747井) は実行済み → Δraw=-0.1970
#   ★seed は増やさない(ユーザ判断 2026-07-20「あくまで base との比較なので複数 seed は不要」)
#   1本 ~1.6h × 3 = ~5h
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
export OMP_NUM_THREADS=1

echo "=== exp261 Stage2 start $(date) ==="
for R in B C D; do
  echo "--- rule$R ---"
  $PY train_aug.py --all-folds --epochs 100 --aug sub --aug-p 0.5 --seed 49 \
      --rule $R --tag "B1$R" --gate 1 > "train_B1$R.log" 2>&1
  tail -4 "train_B1$R.log"
done
echo "=== exp261 Stage2 done $(date) ==="

echo; echo "=== 全ルール比較 (base=A1) ==="
$PY compare_rules.py 2>&1 | tail -40

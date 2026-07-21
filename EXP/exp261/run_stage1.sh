#!/bin/zsh
# exp261 Stage 1: seed 49 のみで base(A1) と +aug(B1) の clean A/B。
#   実測 exp207 は 100ep×5fold で 8884s(~2.5h) → 2本で ~5h。
#   MPS 必須(BASE_REF が MPS の数字)。並列実行はしない(device 競合 + 環境ドリフト)。
#
# 判断(事前登録):
#   |Δ| <= 0.10          → WASH。打ち切り。seed 777 は不要
#   |Δ| >= 0.25 かつ 4/5 fold 同符号 → 有望。seed 777 で確認
#   その間              → 曖昧。seed 777 が必要
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
export OMP_NUM_THREADS=1

echo "=== exp261 Stage1 start $(date) ==="
echo "--- A1: base (aug none, seed 49) ---"
$PY train_aug.py --all-folds --epochs 100 --aug none --seed 49 --tag A1 --gate 2 > train_A1.log 2>&1
tail -6 train_A1.log

echo "--- B1: +aug (sub p=0.5, seed 49) ---"
$PY train_aug.py --all-folds --epochs 100 --aug sub --aug-p 0.5 --seed 49 --tag B1 --gate 1 > train_B1.log 2>&1
tail -6 train_B1.log

echo "=== exp261 Stage1 done $(date) ==="
$PY compare_ab.py --a A1 --b B1 2>&1 | tail -30

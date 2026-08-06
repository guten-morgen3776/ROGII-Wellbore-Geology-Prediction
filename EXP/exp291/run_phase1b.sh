#!/bin/bash
# exp291 PHASE1b — Xy.parquet 復旧後の再開。★先頭で再現ゲートを踏み直す。
set -u
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
L=EXP/exp291/logs; mkdir -p $L

run () {
  local v=$1 s=$2 tag=$3; shift 3
  if [ -f "EXP/exp291/artifacts/modelb/${tag}/oof.npy" ]; then echo "[skip] $tag"; return 0; fi
  find EXP/exp291/artifacts/modelb -name "_X.f32.memmap" -delete 2>/dev/null
  echo "=== $(date +%H:%M:%S) $tag  (空き $(df -g . | tail -1 | awk '{print $4}')GB) ==="
  $VENV EXP/exp291/train_m2exp.py --variant "$v" --seed "$s" --tag "$tag" "$@" > "$L/${tag}.log" 2>&1
  local rc=$?
  echo "  rc=$rc  $(grep -E '^\[pooled\]' "$L/${tag}.log" | tail -1)  $(grep -E '^\[gate1\]' "$L/${tag}.log" | tail -1)"
  return $rc
}

# ★復旧した Xy.parquet が元と同一かを OOF の bit 一致で確認する
run none 42 nonechk_s42 || { echo "★再現ゲート失敗 — 以降を回さない"; exit 1; }
run sgn7   42 sgn7_s42
run raw1   42 raw1_s42
run diff14 42 diff14_s42
run raw15  42 raw15_s42
echo "=== $(date +%H:%M:%S) phase1b done ==="

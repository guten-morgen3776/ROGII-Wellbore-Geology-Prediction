#!/bin/bash
# exp291 — 本番学習(順次。RSS 8.2GB / スクラッチ 6.6GB なので並列にしない)
#   ./run_all.sh                 … PHASE1(seed42 ラダー 6本)
#   ./run_all.sh phase2 abs7 raw1 … PHASE2(指定 variant を seed 43/44)
set -u
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
L=EXP/exp291/logs; mkdir -p $L

run () {  # $1=variant $2=seed [$3.. extra]
  local v=$1 s=$2; shift 2
  local tag="${v}_s${s}"
  if [ -f "EXP/exp291/artifacts/modelb/${tag}/oof.npy" ]; then
    echo "[skip] $tag は既にある"; return 0
  fi
  # ★中断で取り残された 6.6GB のスクラッチを毎回掃除する(空きが少ないため)
  find EXP/exp291/artifacts/modelb -name "_X.f32.memmap" -delete 2>/dev/null
  echo "=== $(date +%H:%M:%S) $tag  (空き $(df -g . | tail -1 | awk '{print $4}')GB) ==="
  $VENV EXP/exp291/train_m2exp.py --variant "$v" --seed "$s" "$@" > "$L/${tag}.log" 2>&1
  local rc=$?
  echo "  rc=$rc  $(grep -E '^\[pooled\]' "$L/${tag}.log" | tail -1)"
  return $rc
}

if [ "${1:-phase1}" = "phase2" ]; then
  shift
  for v in "$@"; do
    run "$v" 43
    run "$v" 44
  done
else
  run none   42 || exit 1       # ★再現ゲート。落ちたら以降を回さない
  run abs7   42                 # ★本命(最小露出)
  run sgn7   42                 # 対照(同列数・方向あり)
  run raw1   42                 # 生レベル1列
  run diff14 42                 # 加算性
  run raw15  42                 # 最大露出(≈ exp283 v6arm − penta5)
fi
echo "=== $(date +%H:%M:%S) all done ==="

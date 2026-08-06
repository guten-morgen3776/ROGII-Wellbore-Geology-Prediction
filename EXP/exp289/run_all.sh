#!/bin/bash
# exp289 — 本番学習(順次。RSS 8.5GB なので並列にしない)
set -u
cd "$(dirname "$0")/../.."
VENV=EXP/exp008/.venv/bin/python
L=EXP/exp289/logs; mkdir -p $L

run () {  # $1=variant $2=seed [$3.. extra]
  local v=$1 s=$2; shift 2
  local tag="${v}_s${s}"
  if [ -f "EXP/exp289/artifacts/modelb/${tag}/oof.npy" ]; then
    echo "[skip] $tag は既にある"; return 0
  fi
  # ★中断で取り残された 6.2GB のスクラッチを毎回掃除する(空き 10GB しかないため)
  find EXP/exp289/artifacts/modelb -name "_X.f32.memmap" -delete 2>/dev/null
  echo "=== $(date +%H:%M:%S) $tag  (空き $(df -g . | tail -1 | awk '{print $4}')GB) ==="
  $VENV EXP/exp289/train_upf.py --variant "$v" --seed "$s" "$@" > "$L/${tag}.log" 2>&1
  local rc=$?
  echo "  rc=$rc  $(grep -E '^\[pooled\]' "$L/${tag}.log" | tail -1)"
  return $rc
}

run none   42 || exit 1        # ★再現ゲート。落ちたら以降を回さない
run full17 42                  # ★ユーザ依頼の literal 17
run upf10  42                  # 本命
run path7  42                  # 対照
run full14 42                  # dup 除去版
run upf_path  42               # 帰属分解
run upf_stats 42
run upf10  43                  # seed 反復(MDE 対策)
run upf10  44
run none   43
run none   44
echo "=== $(date +%H:%M:%S) all done ==="

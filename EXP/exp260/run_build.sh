#!/bin/zsh
# exp260 フル特徴生成 (773 orig + 769 cut)。実測: PF ~21分/パス, HMM ~85分/パス → 計 ~3.5h
# PF は prange で全コアを1プロセスが使い、HMM は Pool(8) で 1スレッド固定なので必ず逐次実行する。
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
LOG=build_full.log
: > $LOG
echo "=== exp260 full feature build start $(date) ===" | tee -a $LOG
for tag in orig cut; do
  echo "--- PF $tag $(date +%H:%M:%S) ---" | tee -a $LOG
  $PY build_feats.py --stage pf --tag $tag >> $LOG 2>&1
done
for tag in orig cut; do
  echo "--- HMM $tag $(date +%H:%M:%S) ---" | tee -a $LOG
  $PY build_feats.py --stage hmm --tag $tag --procs 8 >> $LOG 2>&1
done
for tag in orig cut; do
  echo "--- ASM $tag $(date +%H:%M:%S) ---" | tee -a $LOG
  $PY build_feats.py --stage asm --tag $tag >> $LOG 2>&1
done
echo "=== done $(date) ===" | tee -a $LOG
tail -30 $LOG

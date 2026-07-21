#!/bin/zsh
# exp262 Phase3: ablation_no_warpsg を v3base/v4 の後ろに直列で流す。
# 16GB RAM / 空きディスク17GB のため、同時実行は絶対に避ける。
set -u
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262
LOG=artifacts/modelb/ablation_full773.log
V4DIR=artifacts/modelb/v4_full773
V4LOG=artifacts/modelb/v4_full773.log

echo "$(date +%T) queued runner start" > $LOG

idle=0
while true; do
  # 自分自身の pgrep パターンに一致しないようドットをエスケープする
  pids=$(pgrep -f 'train_modelb\.py' | tr '\n' ' ')
  if [[ -n "${pids// /}" ]]; then
    idle=0
    echo "$(date +%T) waiting: train_modelb running (pids: $pids)" >> $LOG
  else
    idle=$((idle+1))
    # v4 が完了(summary.json)しているか、v4 ログが2分以上更新されていない(=落ちた)なら進む
    v4done=0
    [[ -f $V4DIR/summary.json ]] && v4done=1
    if [[ -f $V4LOG ]]; then
      age=$(( $(date +%s) - $(stat -f %m $V4LOG) ))
    else
      age=0
    fi
    echo "$(date +%T) idle=$idle v4done=$v4done v4log_age=${age}s" >> $LOG
    if [[ $idle -ge 3 && ( $v4done -eq 1 || $age -ge 120 ) ]]; then
      break
    fi
  fi
  sleep 30
done

echo "$(date +%T) === starting ablation_no_warpsg ===" >> $LOG
# ★anchor/sidecar は明示指定。既定のままだと full249 アンカーになり v3base と土俵が揃わない。
~/.pyenv/versions/3.13.0/bin/python3 train_modelb.py \
  --features ablation \
  --anchor-label exp249 \
  --sg-sidecar artifacts/sidecars/exp249_sg_path_features.parquet \
  --member-sidecar artifacts/sidecars/exp249_member_path_features.parquet \
  --expect-cols 296 \
  --n-jobs 6 \
  --tag ablation_full773 >> $LOG 2>&1
echo "$(date +%T) exit=$?" >> $LOG

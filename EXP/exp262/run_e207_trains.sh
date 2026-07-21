#!/bin/zsh
# exp262 e207 学習3本を逐次実行（RAM 16GB のため必ず1本ずつ）→ 検定
# anchor/sidecar は e207 で再生成済み。tag は significance_e207.py が拾う標準名に合わせる。
set -e
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262
PY=~/.pyenv/versions/3.13.0/bin/python3
MB=artifacts/modelb

run() {  # $1=features $2=tag
  echo "===== [$(date '+%H:%M')] START $2 (features=$1) ====="
  $PY train_modelb.py --features "$1" --anchor-label exp249 --tag "$2" \
      > "$MB/$2.log" 2>&1
  if [[ ! -f "$MB/$2/summary.json" ]]; then
    echo "!!!! $2 FAILED — no summary.json"; tail -5 "$MB/$2.log"; exit 1
  fi
  echo "===== [$(date '+%H:%M')] DONE $2 -> $(grep -oE 'rmse=[0-9.]+' $MB/$2/summary.json 2>/dev/null | head -1) ====="
}

# v3base(中断していた) / v4(本命) / ablation を逐次。既定 n-estimators=4000 early-stopping=200 = ES版。
run v3base            v3base_full773
run v4                v4_full773
run ablation_no_warpsg ablation_full773

echo "===== [$(date '+%H:%M')] 学習3本完了。検定 ====="
$PY significance_e207.py > artifacts/final/significance_e207_run.log 2>&1 || {
  echo "significance failed"; tail -20 artifacts/final/significance_e207_run.log; exit 1
}
echo "===== [$(date '+%H:%M')] ALL DONE ====="
touch "$MB/.e207_all_done"

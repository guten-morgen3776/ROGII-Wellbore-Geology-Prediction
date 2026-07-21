#!/bin/zsh
# ablation を exp249 sidecar 明示指定で再実行（train_modelb の features=ablation_no_warpsg が
# sg sidecar デフォルトを full249 にするバグを CLI で回避）→ そのまま検定。
set -e
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262
PY=~/.pyenv/versions/3.13.0/bin/python3
MB=artifacts/modelb

echo "===== [$(date '+%H:%M')] START ablation_full773 (exp249 sidecar 明示) ====="
$PY train_modelb.py --features ablation_no_warpsg --anchor-label exp249 \
    --sg-sidecar artifacts/sidecars/exp249_sg_path_features.parquet \
    --member-sidecar artifacts/sidecars/exp249_member_path_features.parquet \
    --tag ablation_full773 > "$MB/ablation_full773.log" 2>&1
[[ -f "$MB/ablation_full773/summary.json" ]] || { echo "ablation FAILED"; tail -8 "$MB/ablation_full773.log"; exit 1; }
echo "===== [$(date '+%H:%M')] DONE ablation -> $(grep -oE 'rmse=[0-9.]+' $MB/ablation_full773/summary.json|head -1) ====="

echo "===== [$(date '+%H:%M')] 検定 significance_e207 ====="
$PY significance_e207.py > artifacts/final/significance_e207_run.log 2>&1 || {
  echo "significance failed"; tail -20 artifacts/final/significance_e207_run.log; exit 1; }
echo "===== [$(date '+%H:%M')] ALL DONE ====="
tail -30 artifacts/final/significance_e207_run.log
touch "$MB/.e207_all_done"

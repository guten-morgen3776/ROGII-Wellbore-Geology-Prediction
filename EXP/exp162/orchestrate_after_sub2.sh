#!/bin/zsh
# Wait for sub_2 (step2) to finish, then run step4 (sp45 full) and the GBDT timing probe.
set -e
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
PY=$HOME/.pyenv/versions/3.13.0/bin/python
SCRATCH=/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad

echo "[orch] waiting for sub_2 npz..."
while [ ! -f "$SCRATCH/sp45_sub2_oof.npz" ]; do sleep 20; done
# make sure the writer finished (no step2 python running)
while pgrep -f step2_sp45 >/dev/null; do sleep 10; done
echo "[orch] sub_2 done. tail:"; tail -4 EXP/exp162/step2.log

echo "[orch] running step4 (sp45 full)..."
$PY -u EXP/exp162/step4_sp45_full.py 2>&1 | tee EXP/exp162/step4.log

echo "[orch] GBDT timing probe (one LGB fold)..."
PROBE=1 $PY -u EXP/exp162/step5_fleongg.py 2>&1 | tee EXP/exp162/step5_probe.log
echo "[orch] DONE"

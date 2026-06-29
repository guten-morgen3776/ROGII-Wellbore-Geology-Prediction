#!/bin/zsh
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
export NSEEDS=64 NCHUNK=8
PY=EXP/exp008/.venv/bin/python
pids=()
for c in 0 1 2 3 4 5 6 7; do
  CHUNK=$c $PY EXP/exp159/blend_run.py > EXP/exp159/log_blend_c$c.log 2>&1 &
  pids+=$!
done
echo "launched blend pids=${pids[@]}"
for p in ${pids[@]}; do wait $p; done
echo "BLEND PRED DONE"

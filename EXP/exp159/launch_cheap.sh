#!/bin/zsh
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
export MOTIONS="baseline,t3,t5,t8,multichan"
export NSEEDS=128 NCHUNK=8
PY=EXP/exp008/.venv/bin/python
pids=()
for c in 0 1 2 3 4 5 6 7; do
  CHUNK=$c $PY EXP/exp159/run_pf_likelihood.py > EXP/exp159/log_cheap_c$c.log 2>&1 &
  pids+=$!
done
echo "launched 8 chunks pids=${pids[@]}"
for p in ${pids[@]}; do wait $p; done
echo "ALL CHUNKS DONE"
$PY EXP/exp159/run_pf_likelihood.py --combine > EXP/exp159/results_cheap.txt 2>&1
echo "COMBINE DONE"
cat EXP/exp159/results_cheap.txt

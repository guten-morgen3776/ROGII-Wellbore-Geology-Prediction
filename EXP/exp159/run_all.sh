#!/bin/zsh
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
PY=EXP/exp008/.venv/bin/python
run_pass () {  # $1=motions $2=nseeds $3=tag
  export MOTIONS="$1" NSEEDS="$2" NCHUNK=8 WIN=20
  rm -f EXP/exp159/pw_part*.csv
  pids=()
  for c in 0 1 2 3 4 5 6 7; do
    CHUNK=$c $PY EXP/exp159/run_pf_likelihood.py > EXP/exp159/log_${3}_c$c.log 2>&1 &
    pids+=$!
  done
  echo "[$3] launched ${1} nseeds=$2 pids=${pids[@]}"
  for p in ${pids[@]}; do wait $p; done
  $PY EXP/exp159/run_pf_likelihood.py --combine > EXP/exp159/results_${3}.txt 2>&1
  cp EXP/exp159/pf_likelihood_per_well.csv EXP/exp159/per_well_${3}.csv
  echo "[$3] DONE"
  cat EXP/exp159/results_${3}.txt
}
echo "==== PASS A: cheap motions, 128 seeds ===="
run_pass "baseline,t3,t5,t8,multichan" 128 cheap
echo "==== PASS B: window (multi-point), 64 seeds ===="
run_pass "baseline,window" 64 window
echo "==== ALL DONE ===="

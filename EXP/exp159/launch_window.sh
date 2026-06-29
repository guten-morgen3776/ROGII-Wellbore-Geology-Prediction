#!/bin/zsh
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
# window motion only, reuse baseline already computed -> include baseline for vsBase in this file too
export MOTIONS="baseline,window" NSEEDS=64 NCHUNK=8 WIN=20
PY=EXP/exp008/.venv/bin/python
# separate part files dir to not clash with cheap pass
mkdir -p EXP/exp159/win_run
for f in EXP/exp159/win_run/pw_part*.csv; do rm -f "$f"; done
# run via a copy that writes into win_run by symlinking HERE? simpler: use a subshell with PWPREFIX via env not supported.
pids=()
for c in 0 1 2 3 4 5 6 7; do
  CHUNK=$c WINRUN=1 $PY EXP/exp159/run_pf_likelihood.py > EXP/exp159/win_run/log_c$c.log 2>&1 &
  pids+=$!
done
echo "launched window pids=${pids[@]}"
for p in ${pids[@]}; do wait $p; done
echo "WINDOW CHUNKS DONE"
$PY EXP/exp159/run_pf_likelihood.py --combine > EXP/exp159/win_run/results_window.txt 2>&1
cat EXP/exp159/win_run/results_window.txt

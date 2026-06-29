#!/bin/zsh
# driver: run N-well honest CV across 6 chunks then combine. usage: NWELLS=50 NSEEDS=32 ./run_cv.sh
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
NCH=${NCHUNK:-6}
for c in $(seq 0 $((NCH-1))); do
  CHUNK=$c NCHUNK=$NCH $PY run_pf_kde.py 2>>cv_run.err &
done
wait
$PY run_pf_kde.py --combine 2>>cv_run.err

#!/bin/zsh
# exp158 driver: run honest 773 CV across N chunks then combine.
# usage:
#   ./run_cv.sh                                  # full 773, default motions, NSEEDS=128
#   NSEEDS=64 ./run_cv.sh                         # cheaper directional pass (still 773 full)
#   NWELLS=40 NSEEDS=32 ./run_cv.sh              # SMOKE only (NOT for adjudication; CLAUDE.md鉄則)
#   MOTIONS=baseline,amcl_force NSEEDS=64 ./run_cv.sh
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
NCH=${NCHUNK:-6}
echo "exp158 AMCL-PF CV | NSEEDS=${NSEEDS:-128} NWELLS=${NWELLS:-0(=all)} MOTIONS=${MOTIONS:-default} chunks=$NCH"
for c in $(seq 0 $((NCH-1))); do
  CHUNK=$c NCHUNK=$NCH $PY run_amcl_cv.py 2>>cv_run.err &
done
wait
$PY run_amcl_cv.py --combine 2>>cv_run.err

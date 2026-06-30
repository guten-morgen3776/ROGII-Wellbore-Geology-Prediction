#!/bin/zsh
# Wait for fleongg (step5b) to finish, then run step6 final blend.
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction
PY=$HOME/.pyenv/versions/3.13.0/bin/python
SCRATCH=/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad
echo "[orch2] waiting for fleongg_oof.npz ..."
while [ ! -f "$SCRATCH/fleongg_oof.npz" ]; do sleep 20; done
while pgrep -f step5b_fleongg >/dev/null; do sleep 10; done
echo "[orch2] fleongg done. tail:"; tail -8 EXP/exp162/step5b.log
echo "[orch2] running step6 final blend..."
$PY -u EXP/exp162/step6_final_blend.py 2>&1 | tee EXP/exp162/step6.log
# persist the fleongg + final results for resume
cp $SCRATCH/fleongg_oof.npz $SCRATCH/final_blend_oof.npz EXP/exp162/results/ 2>/dev/null
echo "[orch2] DONE"

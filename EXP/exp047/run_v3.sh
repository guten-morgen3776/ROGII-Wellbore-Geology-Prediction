#!/bin/zsh
PY=EXP/exp008/.venv/bin/python
S=EXP/exp047/exp047_peer_aug.py
$PY $S --scheme spatial --peer vraw   --policy augment --gate-mult 1 --procs 9
$PY $S --scheme spatial --peer oracle --policy augment --gate-mult 1 --procs 9
$PY $S --scheme random  --peer vraw   --policy augment --gate-mult 1 --procs 9
$PY $S --scheme random  --peer oracle --policy augment --gate-mult 1 --procs 9
echo "[run_v3] done"

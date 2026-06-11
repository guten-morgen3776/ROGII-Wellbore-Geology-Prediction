#!/bin/zsh
PY=EXP/exp008/.venv/bin/python
S=EXP/exp047/exp047_peer_aug.py
$PY $S --scheme none                     --procs 9
$PY $S --scheme spatial --peer none      --procs 9
$PY $S --scheme spatial --peer oracle    --procs 9
$PY $S --scheme spatial --peer levelfree --procs 9
$PY $S --scheme random  --peer none      --procs 9
$PY $S --scheme random  --peer oracle    --procs 9
$PY $S --scheme random  --peer levelfree --procs 9
echo "[run_all] done"

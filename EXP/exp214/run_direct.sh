#!/bin/zsh
# exp214 — main 3本(run_ablations.sh)完了を待ってから direct-delta(cumsum なし)を回す。
# 目的: geom-only の cumsum あり(WARP)/なし(direct)で「積分連続性」の寄与を分離。
# MPS 競合を避けるため main の完了マーカ("ALL DONE")を待つ。
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
echo "[run_direct] waiting for main ablations to finish... $(date)"
while ! grep -q "ALL DONE" run_ablations.out 2>/dev/null; do sleep 60; done
echo "[run_direct] main done, starting direct-delta $(date)"

# geom + direct(cumsum なし, 積分連続性を除去。sequence 文脈のみ)。
# geom-only(cumsum あり)との差 = 「積分連続性」の寄与。geom が cumsum の主対象なので1本で分離十分。
$PY train_ablation.py --channels geom --tag geom_direct --direct --all-folds --epochs 100 > log_geom_direct.log 2>&1
echo "[run_direct] ALL DONE $(date)"

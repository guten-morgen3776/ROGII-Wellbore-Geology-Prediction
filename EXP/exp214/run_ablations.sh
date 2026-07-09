#!/bin/zsh
# exp214 — 純GR WARP の「そこそこ精度」を特徴帰属分解する 3 ablation(各 5-fold 100ep, MPS)。
# 参照(既存, 再学習不要): full = exp207 raw 15ch+ruler = 11.31 / exp204 notw 40ep = 13.58(未収束)。
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
echo "[run_ablations] start $(date)"

# 1) geom: 幾何8chのみ(GR一切なし, ruler自動OFF) — headline
$PY train_ablation.py --channels geom --tag geom --all-folds --epochs 100 > log_geom.log 2>&1
echo "[run_ablations] geom done $(date)"

# 2) gr: GR7chのみ(+ruler ON, 幾何なし) — GR単独の天井
$PY train_ablation.py --channels gr --tag gr --all-folds --epochs 100 > log_gr.log 2>&1
echo "[run_ablations] gr done $(date)"

# 3) all_notw: 15ch, ruler OFF, 100ep収束(=exp204 notw 13.58 の収束版) — 生GRチャネル寄与の分離
$PY train_ablation.py --channels all --tag all_notw --no-typewell --all-folds --epochs 100 > log_all_notw.log 2>&1
echo "[run_ablations] all_notw done $(date)"

echo "[run_ablations] ALL DONE $(date)"

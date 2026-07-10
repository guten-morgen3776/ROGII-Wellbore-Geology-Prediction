#!/bin/zsh
# exp214 — VSCode クラッシュからの再開。geom(=14.15, 完了済)は飛ばし、残り3本を順次。
#   gr(GR+ruler・幾何無) → all_notw(幾何+生GRch・ruler無) → geom_direct(幾何・cumsum無)
# 単一スクリプト順次実行=マーカ協調不要で堅牢。各 ~2.5hr(5-fold 100ep, MPS)。
set -e
cd "$(dirname "$0")"
PY=../exp008/.venv/bin/python
echo "[resume] start $(date)"

$PY train_ablation.py --channels gr  --tag gr       --all-folds --epochs 100 > log_gr.log 2>&1
echo "[resume] gr done $(date)"

$PY train_ablation.py --channels all --tag all_notw --no-typewell --all-folds --epochs 100 > log_all_notw.log 2>&1
echo "[resume] all_notw done $(date)"

$PY train_ablation.py --channels geom --tag geom_direct --direct --all-folds --epochs 100 > log_geom_direct.log 2>&1
echo "[resume] ALL DONE $(date)"

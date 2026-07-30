#!/bin/zsh
# exp276 STEP1 — geo-fold 揃え ModelB 用の sidecar + anchor を全て geo アームで再生成。
# 全アーム(full249=exp270 / WARP=exp271 / SDF=exp264 / HMM=exp223)は同一 geo_kmeans fold。
# 逐次実行(RAM ~6GB)。各 anchor RMSE ゲートを print(exp265=6.8087 / exp249=7.5221 / warp=11.0542 /
# hmm=11.0444 / sdf=8.0830 / persistence=15.9099)。build は --prefix 無し(prefix は train_modelb が付与)。
set -e
PY=~/.pyenv/versions/3.13.0/bin/python3
cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp276
export ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1   # ★honest 固定(setdefault でなく無条件 export も担保)

stamp() { echo "\n########## $(date '+%H:%M:%S')  $1 ##########"; }

stamp "STEP1a  exp265 sidecar (sgmember, 773) [anchor gate 6.8087]"
$PY build_sidecars.py --anchor exp265 --mode sgmember --workers 4 --dump-anchor

stamp "STEP1b  exp249 sidecar (sgmember, 773) [anchor gate 7.5221]"
$PY build_sidecars.py --anchor exp249 --mode sgmember --workers 4 --dump-anchor

stamp "STEP1c  warp sidecar (sg, 773) [anchor gate 11.0542]"
$PY build_sidecars.py --anchor warp --mode sg --workers 4 --dump-anchor

stamp "STEP1d  hmm sidecar (sg, 773) [anchor gate 11.0444]"
$PY build_sidecars.py --anchor hmm --mode sg --workers 4 --dump-anchor

stamp "STEP1e  sdf sidecar (sg, 773) [anchor gate 8.0830]"
$PY build_sidecars.py --anchor sdf --mode sg --workers 4 --dump-anchor

stamp "STEP1f  full249 anchor dump only (--wells 2, 高速) [gate 7.9543]"
$PY build_sidecars.py --anchor full249 --mode sg --wells 2 --workers 4 --dump-anchor
# full249 の smoke sidecar は不要(anchor .npy のみ必要)
rm -f artifacts/sidecars/full249_smoke2_* 2>/dev/null

stamp "STEP1 DONE  — 生成物一覧"
ls -la artifacts/anchors/ artifacts/sidecars/

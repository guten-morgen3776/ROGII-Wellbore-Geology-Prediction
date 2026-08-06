#!/bin/zsh
# exp294 — STEP0→STEP7 の順次実行(README §11)。ログは logs/ に残す。
set -e
cd "$(dirname "$0")"
mkdir -p logs artifacts

python3 -u gates294.py      2>&1 | tee logs/step0_gates.log       # G1/G2/G2b/G3/G3b
python3 -u build_meta.py    2>&1 | tee logs/step1_meta.log        # メタ特徴 64列
python3 -u stack294.py      2>&1 | tee logs/step234_stack.log     # L2 スタッカ(R/G/Gr/L × C/N)
python3 -u blend294.py      2>&1 | tee logs/step5_blend.log       # L3 ラダー(F-A/B/C/D)+ G4/G5/G7
python3 -u nullctl294.py    2>&1 | tee logs/step6_null.log        # G6 負のコントロール
python3 -u plot_stack294.py 2>&1 | tee logs/step7_plot.log        # 作図
echo "[all done]"

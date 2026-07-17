#!/usr/bin/env python3
"""exp248: 提出NB の pf_arms が「学習時の特徴」と一致するかをローカル 3井で検証。

最大のリスク = deploy の pf_arms が作る arm 値が、学習に使った offline OOF(exp213 oof_pf_arms /
exp222 oof_cseg / exp221 exp195_honest_preds)と食い違うこと(scale 取り違え等)。食い違えば
モデルは学習と違う分布の特徴を食い、静かに劣化する。

input/test の3井 = train 先頭3井なので、stored OOF と直接比較できる。
NB の cell0-5(CONFIG/env/engine/stiff/cseg/deploy)だけを exec して pf_arms を呼ぶ
(full249 特徴 build は exp243 test_full249_infer.py で検証済なのでここでは触らない)。
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "EXP/exp248/submission_exp248_e221_nb.ipynb"
LOCAL_INPUT = str(REPO / "input")

nb = json.load(open(NB))
cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
# cell0=CONFIG, 1=env, 2=engine, 3=stiff, 4=cseg, 5=deploy, 6=full249, 7=assemble
src = cells[0].replace("COMP_DIR    = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'",
                       f"COMP_DIR    = {LOCAL_INPUT!r}")
G: dict = {}
exec(compile(src, "config", "exec"), G)
for i in range(1, 6):
    exec(compile(cells[i], f"cell{i}", "exec"), G)
print("[exec] deploy cells ready; pf_arms =", "pf_arms" in G, flush=True)

G["TRAIN_DIR"] = os.path.join(LOCAL_INPUT, "train")
G["TEST_DIR"] = os.path.join(LOCAL_INPUT, "test")
G["setup_globals"]()

# ---- stored OOF(学習に使った値)----
zpf = np.load(REPO / "EXP/exp213/oof_pf_arms.npz", allow_pickle=True)
cw = zpf["well"].astype(str)
S_sel = zpf["selector_decorr"].astype(np.float64); S_uk = zpf["uk"].astype(np.float64)
S_comb = zpf["combined"].astype(np.float64); S_stiff = zpf["stiff"].astype(np.float64)
S_w211 = zpf["winner211"].astype(np.float64)
S_cseg = np.load(REPO / "EXP/exp222/oof_cseg.npz")["cseg"].astype(np.float64)
gmap = dict(zip(zpf["wid"].astype(str), zpf["g_r"].astype(np.float64)))
z195 = np.load(REPO / "EXP/exp221/exp195_honest_preds.npz", allow_pickle=True)
k16map = {w: np.asarray(p, np.float64) for w, p in zip(z195["wells"].astype(str), z195["pred_h"])}

test_wells = [os.path.basename(f).split("__")[0]
              for f in sorted((Path(LOCAL_INPUT) / "test").glob("*__horizontal_well.csv"))]
print("test wells:", test_wells, flush=True)

rows = []
for wid in test_wells:
    hw, tw = G["load_well"](wid, G["TEST_DIR"])
    A = G["pf_arms"](hw, tw, wid)
    assert A is not None, wid
    lt = A["last_tvt"]
    m = cw == wid
    got = {"sel_dc": A["sel_dc"] - lt, "cseg": A["cseg"] - lt, "uk": A["uk"] - lt,
           "exp195": A["k16"] - lt, "combined": A["combined"] - lt, "stiff": A["stiff"] - lt,
           "winner211": A["winner211"] - lt}
    ref = {"sel_dc": S_sel[m], "cseg": S_cseg[m], "uk": S_uk[m], "exp195": k16map[wid],
           "combined": S_comb[m], "stiff": S_stiff[m], "winner211": S_w211[m]}
    for k in got:
        a = np.asarray(got[k], float); b = np.asarray(ref[k], float)
        if len(a) != len(b):
            rows.append({"well": wid, "arm": k, "n_got": len(a), "n_ref": len(b),
                         "maxabs": np.nan, "corr": np.nan, "note": "LEN MISMATCH"})
            continue
        rows.append({"well": wid, "arm": k, "n_got": len(a), "n_ref": len(b),
                     "maxabs": float(np.abs(a - b).max()), "mad": float(np.abs(a - b).mean()),
                     "corr": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan})
    rows.append({"well": wid, "arm": "gate", "n_got": 1, "n_ref": 1,
                 "maxabs": abs(A["gate"] - gmap.get(wid, 0.0)), "mad": abs(A["gate"] - gmap.get(wid, 0.0)),
                 "corr": np.nan})

R = pd.DataFrame(rows)
print("\n=== pf_arms(NB deploy) vs stored OOF(学習に使った値) ===")
print(R.to_string(index=False))
print("\n[判定] maxabs が ~0 なら bit 一致 / corr>0.99 かつ mad 小なら実用一致 / それ以外は要調査")
R.to_csv(REPO / "EXP/exp248/artifacts/smoke_arms.csv", index=False)

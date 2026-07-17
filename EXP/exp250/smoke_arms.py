#!/usr/bin/env python3
"""exp250: 提出NB の **narrow** pf_arms が「学習時の特徴」と一致するかをローカル3井で検証。

exp250 の最大の変更 = **uk/k16 を gate 発火井(g>0)でしか計算しない**(exp248 は全井)。
根拠は `f221=(1−g)·anchor+g·k16` / `winner211=(1−g)·sel_dc+g·uk` で **g=0 なら救済項が恒等的に消える**こと。
これが本当に学習時([[exp248]] build_level_feats.py, 全井 k16/uk から同式で生成)と一致するかを実測で確認する。

input/test の3井 = train 先頭3井なので stored OOF と直接比較できる。
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "EXP/exp250/submission_exp250_e221_nouk_nb.ipynb"
LOCAL_INPUT = str(REPO / "input")

nb = json.load(open(NB))
cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
src = cells[0].replace("COMP_DIR    = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'",
                       f"COMP_DIR    = {LOCAL_INPUT!r}")
G: dict = {}
exec(compile(src, "config", "exec"), G)
for i in range(1, 6):
    exec(compile(cells[i], f"cell{i}", "exec"), G)
print("[exec] deploy ready; pf_arms =", "pf_arms" in G, flush=True)

G["TRAIN_DIR"] = os.path.join(LOCAL_INPUT, "train")
G["TEST_DIR"] = os.path.join(LOCAL_INPUT, "test")
G["setup_globals"]()

# ---- 学習に使った level_feats(exp248 build_level_feats.py の出力)----
LF = pd.read_parquet(REPO / "EXP/exp248/artifacts/level_feats.parquet")
XY_WELL = pd.read_parquet(REPO / "EXP/exp242/artifacts/full/Xy.parquet", columns=["well", "id"])
LF["well"] = XY_WELL["well"].astype(str).to_numpy()
LF["id"] = XY_WELL["id"].astype(str).to_numpy()

KEEP = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "winner211_d",
        "combined_d", "stiff_d", "f221_gate", "f221_level", "anchor_level"]

test_wells = [os.path.basename(f).split("__")[0]
              for f in sorted((Path(LOCAL_INPUT) / "test").glob("*__horizontal_well.csv"))]
print("test wells:", test_wells, flush=True)

rows = []
for wid in test_wells:
    hw, tw = G["load_well"](wid, G["TEST_DIR"])
    A = G["pf_arms"](hw, tw, wid)
    assert A is not None, wid
    lt = A["last_tvt"]; ev = A["ev"]; n = len(ev)
    d = lambda a: np.asarray(a, float) - lt
    f221 = d(A["f221"]); anchor = d(A["anchor"])
    got = pd.DataFrame({
        "f221_d": f221, "f221_anchor_d": anchor, "sel_dc_d": d(A["sel_dc"]), "cseg_d": d(A["cseg"]),
        "winner211_d": d(A["winner211"]), "combined_d": d(A["combined"]), "stiff_d": d(A["stiff"]),
        "f221_gate": np.full(n, A["gate"]),
        "f221_level": np.full(n, f221.mean()), "anchor_level": np.full(n, anchor.mean()),
    })
    ref = LF[LF["well"] == wid].reset_index(drop=True)
    assert len(ref) == n, f"{wid}: len {len(ref)} vs {n}"
    for c in KEEP:
        a = got[c].to_numpy(float); b = ref[c].to_numpy(float)
        rows.append({"well": wid, "feat": c, "gate": round(A["gate"], 4),
                     "maxabs": float(np.abs(a - b).max()), "mad": float(np.abs(a - b).mean())})

R = pd.DataFrame(rows)
print("\n=== narrow pf_arms(NB) vs 学習時の level_feats(exp248) ===")
print(R.pivot_table(index="feat", columns="well", values="maxabs").to_string())
print(f"\n全体 max|Δ| = {R.maxabs.max():.10f}")
print("[判定] 0.0 なら学習時と bit 一致 = narrow 化は数学的に厳密(g=0 で救済項が消える)ことの実証")
print(f"\ngate: {dict(zip(R.well, R.gate))}  ※3井とも g=0 なら narrow 経路(uk/k16 未計算)を検証したことになる")
R.to_csv(REPO / "EXP/exp250/artifacts/smoke_arms.csv", index=False)

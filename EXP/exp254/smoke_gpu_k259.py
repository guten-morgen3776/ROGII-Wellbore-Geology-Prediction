#!/usr/bin/env python3
"""exp254: 提出NB の gpu_pf_arms(numba fallback)が「学習時の e221系10特徴」と一致するか 3井で検証。

学習特徴 = NB-A の e221_feats_gpu.parquet(GPU)。ローカルには無いが、**式が同一**なので
CPU-PF の exp248 level_feats.parquet(= exp250 が LB7.048 で使った特徴)と比較する。
gpu_pf_arms は numba fallback だと exp250 の pf_arms と同一エンジン → 6/7 列 bit 一致、f221 のみ
k16(train=LOO / test=global field)差(exp250 smoke と同じ)を期待。これで **配線の正しさ**を担保。
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "EXP/exp254/submission_exp254_gpu_k259_nb.ipynb"
LOCAL = str(REPO / "input")

nb = json.load(open(NB))
cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
# 0=CONFIG 1=env 2=engine 3=stiff 4=seg 5=vp 6=gpu 7=sel 8=uk+k16 9=gpu_arms_deploy 10=full249 11=assemble
src0 = cells[0].replace("COMP_DIR    = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'",
                        f"COMP_DIR    = {LOCAL!r}")
G: dict = {}
exec(compile(src0, "config", "exec"), G)
for i in range(1, 10):        # env..gpu_arms_deploy(full249/assemble は除く)
    exec(compile(cells[i], f"cell{i}", "exec"), G)
print("[exec] gpu_pf_arms =", "gpu_pf_arms" in G, " GPU_ENGINES =", G.get("GPU_ENGINES"), flush=True)

G["TRAIN_DIR"] = os.path.join(LOCAL, "train"); G["TEST_DIR"] = os.path.join(LOCAL, "test")
G["setup_globals"]()

LF = pd.read_parquet(REPO / "EXP/exp248/artifacts/level_feats.parquet")
WI = pd.read_parquet(REPO / "EXP/exp242/artifacts/full/Xy.parquet", columns=["well", "id"])
LF["well"] = WI["well"].astype(str).to_numpy(); LF["id"] = WI["id"].astype(str).to_numpy()
KEEP = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "winner211_d",
        "combined_d", "stiff_d", "f221_gate", "f221_level", "anchor_level"]

test_wells = [os.path.basename(f).split("__")[0]
              for f in sorted((Path(LOCAL) / "test").glob("*__horizontal_well.csv"))]
print("test wells:", test_wells, flush=True)

# gpu_pf_arms は per-well cache を要る → numba fallback で 1 井ずつ precompute
rows = []
for wid in test_wells:
    hw, tw = G["load_well"](wid, G["TEST_DIR"])
    S = G["prep_well"](hw, tw)
    ev = hw[hw["TVT_input"].isna()]; S["_hw"] = hw; S["_evX"] = ev["X"].values; S["_evY"] = ev["Y"].values
    cache = G["gpu_precompute"]({wid: S}, [wid])
    A = G["gpu_pf_arms"](wid, hw, tw, S, cache[wid])
    n = len(A["ev"]); lt = float(S["last_tvt"])
    got = pd.DataFrame({
        "f221_d": A["f221_d"], "f221_anchor_d": A["f221_anchor_d"], "sel_dc_d": A["sel_dc_d"], "cseg_d": A["cseg_d"],
        "winner211_d": A["winner211_d"], "combined_d": A["combined_d"], "stiff_d": A["stiff_d"],
        "f221_gate": np.full(n, A["gate"]),
        "f221_level": np.full(n, A["f221_d"].mean()), "anchor_level": np.full(n, A["f221_anchor_d"].mean()),
    })
    ref = LF[LF["well"] == wid].reset_index(drop=True)
    assert len(ref) == n, (wid, len(ref), n)
    for c in KEEP:
        a = got[c].to_numpy(float); b = ref[c].to_numpy(float)
        rows.append({"well": wid, "feat": c, "gate": round(A["gate"], 3),
                     "maxabs": float(np.abs(a - b).max())})

R = pd.DataFrame(rows)
print("\n=== gpu_pf_arms(numba fallback) vs 学習特徴(exp248 level_feats, LAM_CSEG=0.35)===")
print(R.pivot_table(index="feat", columns="well", values="maxabs").to_string())
print(f"\ngate: {dict(zip(R.drop_duplicates('well').well, R.drop_duplicates('well').gate))}")
print("[判定] uk/k16 非依存の7列(anchor/sel_dc/cseg/combined/stiff/gate/level系)が ~0 なら配線 OK。")
print("        f221_d/winner211_d は発火井(g>0)で k16/uk の train=LOO vs test=global 差が出る(exp250 と同型・設計どおり)。")

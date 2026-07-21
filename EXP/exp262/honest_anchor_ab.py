#!/usr/bin/env python3
"""honest 同士でのアンカー A/B（gate_lab の欠落セルを埋める）.

背景
----
gate_lab.py --anchor-swap は warp20/35/50 に yiyu の `raw_warp`(OOF RMSE 9.256)を、
exp249_honest に我々の WARP(exp207 raw 11.309 / exp229 ens 10.894)を使っている。
yiyu のテクレポ自身が「WARP/HMM 訓練臂含 ensemble-replay、部分 CV 標記為 quarantined」
と書いており、raw_warp は非厳密 OOF。したがって

    warp35(leaky WARP 入り)  vs  exp249_honest(honest WARP 入り)

の比較は土俵が違う。本スクリプトは欠けていたセル

    warp35_honest = 0.65*full249 + 0.35*(我々の WARP)

を作り、**honest 同士 / leaky 同士**で閉じた比較を行う。

使い方
------
  python honest_anchor_ab.py                 # PairGate + Scheme2 両方
  python honest_anchor_ab.py --gate pair     # 片方だけ
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gate_lab as G
from common import rmse as _rmse
G.rmse = getattr(G, "rmse", _rmse)

OUT = G.ART

# 0.65*full249 + 0.35*WARP / exp249 = 0.60/0.20/0.20
WARP35_W = (0.65, 0.35)


def build_matched_anchors(pk: G.Pack, arms: dict[str, np.ndarray]) -> dict[str, dict]:
    """leaky 族 / honest 族 を、同じ WARP 実体で閉じて構成する."""
    w0, w1, w2 = G.EXP249_W
    a0, a1 = WARP35_W
    f249 = pk.oof["full249"]
    hmm = arms["hmm"]

    warp_leaky = pk.oof["raw_warp"]                       # yiyu, 非厳密 OOF
    warp_e207 = arms["warp_honest"]                       # 我々 exp207 raw (11.309)
    warp_e229 = arms.get("warp_honest_ens", warp_e207)    # 我々 exp229 S=3 ens (10.894)

    out: dict[str, dict] = {
        "full249": dict(vec=f249, key="full249_oof", family="gbdt_anchor", honest=True),
    }
    for tag, warp, honest in [
        ("leaky", warp_leaky, False),
        ("e207", warp_e207, True),
        ("e229", warp_e229, True),
    ]:
        out[f"warp35_{tag}"] = dict(
            vec=a0 * f249 + a1 * warp, key=None, family="warp_anchor", honest=honest
        )
        out[f"exp249_{tag}"] = dict(
            vec=w0 * f249 + w1 * warp + w2 * hmm, key=None, family="blend_anchor", honest=honest
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["pair", "scheme2", "both"], default="both")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pk = G.Pack()
    arms = G.load_our_arms(pk)
    anchors = build_matched_anchors(pk, arms)

    print("=== アンカー単体 RMSE（OOF, 773井 pooled） ===")
    for name, a in anchors.items():
        print(f"  {name:<16}{G.rmse(a['vec'], pk.y):.6f}")
    print()

    cache: dict = {}
    rows = []
    gates = []
    if args.gate in ("pair", "both"):
        gates.append(("PairGate", G.pair_pool, G.LOOSE_PAIR))
    if args.gate in ("scheme2", "both"):
        gates.append(("Scheme2", G.scheme2_pool, G.SCHEME2))

    for gate_name, pool_fn, params in gates:
        for name in anchors:
            pool = pool_fn(pk, anchors, name, "oof")
            r, _, _ = G.run_gate(pk, pool, name, params, cache, f"honest_ab/{gate_name}/{name}")
            r["gate"] = gate_name
            r["anchor"] = name
            r["honest"] = bool(anchors[name]["honest"])
            r["anchor_rmse"] = float(G.rmse(anchors[name]["vec"], pk.y))
            rows.append(r)
            print(f"[{gate_name}] {name:<16} rmse={r['rmse']:.6f} applied={r['applied_wells']}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "honest_anchor_ab.csv", index=False)

    print("\n=== 土俵を揃えた A/B（warp35 → exp249 の差分） ===")
    deltas = []
    for gate_name, _, _ in gates:
        g = df[df["gate"] == gate_name].set_index("anchor")
        for tag, label in [("leaky", "leaky(yiyu raw_warp)"),
                           ("e207", "honest(exp207 raw)"),
                           ("e229", "honest(exp229 ens)")]:
            wk, ek = f"warp35_{tag}", f"exp249_{tag}"
            if wk in g.index and ek in g.index:
                d = float(g.loc[ek, "rmse"] - g.loc[wk, "rmse"])
                deltas.append(dict(gate=gate_name, warp_impl=label,
                                   warp35=float(g.loc[wk, "rmse"]),
                                   exp249=float(g.loc[ek, "rmse"]),
                                   delta=d,
                                   applied_warp35=int(g.loc[wk, "applied_wells"]),
                                   applied_exp249=int(g.loc[ek, "applied_wells"])))
                print(f"  {gate_name:<9}{label:<22} warp35={g.loc[wk,'rmse']:.4f} "
                      f"→ exp249={g.loc[ek,'rmse']:.4f}  Δ={d:+.4f}  "
                      f"(発火 {int(g.loc[wk,'applied_wells'])}→{int(g.loc[ek,'applied_wells'])})")
    dd = pd.DataFrame(deltas)
    dd.to_csv(OUT / "honest_anchor_ab_delta.csv", index=False)
    (OUT / "honest_anchor_ab.json").write_text(
        json.dumps({"anchor_rmse": {k: float(G.rmse(v["vec"], pk.y)) for k, v in anchors.items()},
                    "deltas": deltas}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {OUT/'honest_anchor_ab.csv'} / honest_anchor_ab_delta.csv")


if __name__ == "__main__":
    main()

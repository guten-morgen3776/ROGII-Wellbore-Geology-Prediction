#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 STEP4 — 64セルの結果を集計し、主効果・交互作用・有意性を出す。

出力:
  results_full.csv         全セル(n_features / rmse / level / swing / Δ vs baseline)
  effects.json             主効果・2次交互作用・ノイズ床・bootstrap
  exp282_sweep.png         図1: セル一覧(列数 vs CV, グループ別)
  exp282_effects.png       図2: 主効果 ± CI と 2次交互作用ヒートマップ

★判定の土台:
  - **ノイズ床** = baseline を複数回回した rmse の spread。これを超えない Δ は「差なし」。
  - **主効果** = そのグループを落とした 32セル と 落とさない 32セル の対応ペア 32組の平均Δ。
    要因計画なので他5グループの状態でペアリングされ、交絡しない。
  - **井単位 bootstrap** = 773井を復元抽出して pooled RMSE の差を再計算(n=10000)。
    行単位でなく井単位([[warp-ab-variance-floor]]: 井内は強相関なので行 bootstrap は過小評価)。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
E242 = EXP_DIR.parent / "exp242" / "artifacts" / "full"
OUT_ROOT = EXP_DIR / "artifacts" / "modelb"
BASELINE_RMSE_E276 = 6.7735  # exp276 geo_v5na(参照値)


def load_cells() -> pd.DataFrame:
    meta = json.loads((EXP_DIR / "groups.json").read_text())
    order = meta["group_order_for_disjointness"]
    rows = []
    for d in sorted(OUT_ROOT.glob("cell*")):
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        name = d.name
        mask = name.split("_")[1][:len(order)]
        rows.append({
            "cell": name,
            # ★seed 変種(_seed43/44)と同一 seed 反復(_rep2)は「セル」ではなくノイズ床の測定。
            #   要因計画の解析からは外す。
            "is_repeat": ("_rep" in name) or ("_seed" in name),
            "variant": ("seed" if "_seed" in name else ("rep" if "_rep" in name else "main")),
            "mask": mask,
            "groups": "+".join(g for g, b in zip(order, mask) if b == "1") or "(baseline)",
            "n_drop_groups": mask.count("1"),
            "n_features": s["n_features"],
            "rmse": s["rmse"], "level": s["level_resid"], "swing": s["swing_resid"],
            "best_iters": [f["best_iteration"] for f in s["folds"] if f["fold"] != 0],
            **{f"g_{g}": int(b) for g, b in zip(order, mask)},
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["n_drop_groups", "mask", "cell"]).reset_index(drop=True), order


def well_bootstrap(oof_a: np.ndarray, oof_b: np.ndarray, y: np.ndarray, wi: np.ndarray,
                   n_wells: int, n_boot: int = 10000, seed: int = 20260726) -> dict:
    """井単位ペア bootstrap: pooled RMSE(b) - pooled RMSE(a) の分布。"""
    ea = (oof_a - y) ** 2
    eb = (oof_b - y) ** 2
    sa = np.bincount(wi, weights=ea, minlength=n_wells)
    sb = np.bincount(wi, weights=eb, minlength=n_wells)
    cnt = np.bincount(wi, minlength=n_wells).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_wells, size=(n_boot, n_wells))
    ca, cb, cc = sa[idx].sum(1), sb[idx].sum(1), cnt[idx].sum(1)
    d = np.sqrt(cb / cc) - np.sqrt(ca / cc)
    return {
        "delta_point": float(np.sqrt(sb.sum() / cnt.sum()) - np.sqrt(sa.sum() / cnt.sum())),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "p_improve": float((d < 0).mean()),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--top-k-bootstrap", type=int, default=8,
                   help="baseline との井単位 bootstrap を回すセル数(rmse 昇順)")
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args(argv)

    df, order = load_cells()
    if df.empty:
        print("まだ結果がありません", flush=True)
        return 1

    base = df[(df["mask"] == "000000") & (~df["is_repeat"])]
    if base.empty:
        print("⚠ baseline セルが未完了。Δ は exp276 の 6.7735 を基準にします", flush=True)
        base_rmse = BASELINE_RMSE_E276
        noise = None
    else:
        base_rmse = float(base["rmse"].iloc[0])
        sv = df[(df["mask"] == "000000")]["rmse"].to_numpy()
        noise = {"kind": "seed lottery (baseline を seed 42/43/44 で学習)",
                 "n": len(sv), "rmse": [float(x) for x in sv],
                 "spread": float(sv.max() - sv.min()),
                 "sd": float(sv.std(ddof=1)) if len(sv) > 1 else None}
    df["delta"] = df["rmse"] - base_rmse
    df["vs_e276"] = df["rmse"] - BASELINE_RMSE_E276

    main_ = df[~df["is_repeat"]].copy()
    print(f"\n=== exp282 sweep: {len(main_)}/64 セル完了  baseline={base_rmse:.4f} ===")
    if noise:
        print(f"[noise] seed 42/43/44: {[round(x,4) for x in noise['rmse']]}  spread={noise['spread']:.4f}")
    show = main_.sort_values("rmse")[
        ["cell", "groups", "n_features", "rmse", "delta", "level", "swing"]]
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- 要因計画の主効果・2次交互作用(完了セルのみで、対応ペアが揃う分だけ)
    by_mask = {r["mask"]: r for _, r in main_.iterrows()}
    effects: dict = {"baseline_rmse": base_rmse, "noise_floor": noise,
                     "n_cells_done": int(len(main_)), "main": {}, "interaction": {}}
    for i, g in enumerate(order):
        pairs = []
        for m, r in by_mask.items():
            if m[i] != "1":
                continue
            m0 = m[:i] + "0" + m[i + 1:]
            if m0 in by_mask:
                pairs.append(r["rmse"] - by_mask[m0]["rmse"])
        if pairs:
            arr = np.array(pairs)
            effects["main"][g] = {
                "n_pairs": len(pairs), "mean_delta": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None,
                "min": float(arr.min()), "max": float(arr.max()),
                "n_improved": int((arr < 0).sum()),
            }
    print(f"\n=== 主効果(そのグループを落とすと CV がどれだけ動くか / 対応ペア平均) ===")
    for g, e in sorted(effects["main"].items(), key=lambda kv: kv[1]["mean_delta"]):
        sd = f"±{e['sd']:.4f}" if e["sd"] else "     "
        print(f"  {g:10s} Δ={e['mean_delta']:+.4f} {sd}  "
              f"[{e['min']:+.4f}, {e['max']:+.4f}]  改善 {e['n_improved']}/{e['n_pairs']}")

    # ---- ★colsample ノイズ床: gain=0 のグループ(spread/unused)単独セルの Δ
    gmeta = json.loads((EXP_DIR / "groups.json").read_text())["groups"]
    dead = [g for g in order if gmeta[g]["gain_pct_dropped"] == 0.0]
    floor = {}
    for i, g in enumerate(order):
        mk = "".join("1" if j == i else "0" for j in range(len(order)))
        if mk in by_mask:
            floor[g] = {"n_cols": gmeta[g]["n"], "gain_pct": gmeta[g]["gain_pct_dropped"],
                        "delta": float(by_mask[mk]["rmse"] - base_rmse)}
    effects["singles"] = floor
    dead_deltas = [floor[g]["delta"] for g in dead if g in floor]
    if dead_deltas:
        effects["colsample_noise_floor"] = {
            "groups": dead, "deltas": dead_deltas, "max": float(max(dead_deltas)),
            "note": "gain=0/split<=6 の列だけを落としたときの Δ。情報は失われないので "
                    "これは colsample_bytree=0.6 の列抽選が変わった効果 = ノイズ床"}
        print(f"\n=== ★colsample ノイズ床(情報ゼロの列を落としたときの Δ) ===")
        for g in dead:
            if g in floor:
                print(f"  {g:10s} {floor[g]['n_cols']:3d}列 gain={floor[g]['gain_pct']:.2f}%  "
                      f"Δ={floor[g]['delta']:+.4f}")
        print(f"  → 情報効果と読める最低ライン = |Δ| > {max(dead_deltas):.4f}")
    if len(floor) >= 3:
        nn = np.array([floor[g]["n_cols"] for g in floor], float)
        gg = np.array([floor[g]["gain_pct"] for g in floor], float)
        dd = np.array([floor[g]["delta"] for g in floor], float)
        effects["singles_corr"] = {
            "r_delta_vs_ncols": float(np.corrcoef(nn, dd)[0, 1]),
            "r_delta_vs_gain": float(np.corrcoef(gg, dd)[0, 1])}
        print(f"\n  単独セルの Δ との相関:  列数 r={effects['singles_corr']['r_delta_vs_ncols']:+.3f}   "
              f"gain% r={effects['singles_corr']['r_delta_vs_gain']:+.3f}")

    for i, j in itertools.combinations(range(len(order)), 2):
        vals = []
        for m, r in by_mask.items():
            if m[i] != "1" or m[j] != "1":
                continue
            m10 = m[:j] + "0" + m[j + 1:]
            m01 = m[:i] + "0" + m[i + 1:]
            m00 = list(m); m00[i] = "0"; m00[j] = "0"; m00 = "".join(m00)
            if m10 in by_mask and m01 in by_mask and m00 in by_mask:
                vals.append(r["rmse"] - by_mask[m10]["rmse"] - by_mask[m01]["rmse"] + by_mask[m00]["rmse"])
        if vals:
            effects["interaction"][f"{order[i]}×{order[j]}"] = {
                "n": len(vals), "mean": float(np.mean(vals))}

    # ---- 井単位 bootstrap(上位セル vs baseline)
    if not base.empty:
        xy = pd.read_parquet(E242 / "Xy.parquet", columns=["well", "target"])
        y = xy["target"].to_numpy(np.float64)
        wells, wi = np.unique(xy["well"].astype(str).to_numpy(), return_inverse=True)
        oof_base = np.load(OUT_ROOT / base["cell"].iloc[0] / "oof.npy").astype(np.float64)
        effects["bootstrap_vs_baseline"] = {}
        cand = main_.sort_values("rmse").head(a.top_k_bootstrap)
        print(f"\n=== 井単位 bootstrap (n={a.n_boot}, 773井復元抽出) vs baseline ===")
        for _, r in cand.iterrows():
            if r["mask"] == "000000":
                continue
            o = np.load(OUT_ROOT / r["cell"] / "oof.npy").astype(np.float64)
            bs = well_bootstrap(oof_base, o, y, wi, len(wells), a.n_boot)
            effects["bootstrap_vs_baseline"][r["cell"]] = {"groups": r["groups"], **bs}
            sig = "★有意" if bs["p_improve"] >= 0.95 else ("(改善優勢)" if bs["p_improve"] >= 0.8 else "")
            print(f"  {r['cell']:16s} {r['groups'][:38]:38s} Δ={bs['delta_point']:+.4f} "
                  f"CI[{bs['ci95'][0]:+.4f},{bs['ci95'][1]:+.4f}] P(改善)={bs['p_improve']:.3f} {sig}")
        # baseline 反復どうし(= ノイズ床の bootstrap 表現)
        reps = df[(df["mask"] == "000000") & (df["is_repeat"])]
        for _, r in reps.iterrows():
            o2 = np.load(OUT_ROOT / r["cell"] / "oof.npy").astype(np.float64)
            bs = well_bootstrap(oof_base, o2, y, wi, len(wells), a.n_boot)
            effects.setdefault("bootstrap_noise", {})[r["cell"]] = bs
            print(f"  {'[seed floor]':16s} {r['cell'][:38]:38s} Δ={bs['delta_point']:+.4f} "
                  f"CI[{bs['ci95'][0]:+.4f},{bs['ci95'][1]:+.4f}] P(改善)={bs['p_improve']:.3f}")

    df.to_csv(EXP_DIR / "results_full.csv", index=False)
    (EXP_DIR / "effects.json").write_text(json.dumps(effects, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(f"\n[out] results_full.csv / effects.json")
    if not a.no_plot:
        try:
            import plot_results
            plot_results.main([])
        except Exception as e:  # noqa: BLE001
            print(f"[plot] スキップ: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

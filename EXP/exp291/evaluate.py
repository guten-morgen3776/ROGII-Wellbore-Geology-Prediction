#!/usr/bin/env python3
"""exp291 STEP2 — 学習した variant を単体評価する([exp289/evaluate.py](../exp289/evaluate.py) と同型).

pooled RMSE / level・swing / fold別 RMSE + best_iteration / 井単位 paired bootstrap /
井バケット別 Δ / 他アームとの残差相関 / seed 間 sd / ★M2 露出 w_eff。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
MODELB = ART / "modelb"
E289MB = REPO / "EXP" / "exp289" / "artifacts" / "modelb"

sys.path.insert(0, str(E))
import exposure as EXPO  # noqa: E402

BASE_TAG = "none_s42"
UPF10_REF = 6.691272741535225        # exp289 upf10_s42
V5NA_REF = 6.773527056297426         # exp276 geo_v5na


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def level_swing(well, pred, y):
    d = pd.DataFrame({"w": well, "p": pred, "t": y})
    m = d.groupby("w", sort=False)[["p", "t"]].transform("mean")
    lp, lt = m["p"].to_numpy(), m["t"].to_numpy()
    return (float(np.sqrt(np.mean((lp - lt) ** 2))),
            float(np.sqrt(np.mean(((d.p.to_numpy() - lp) - (d.t.to_numpy() - lt)) ** 2))))


def per_well_sse(codes, n_wells, pred, y):
    e2 = (np.asarray(pred, np.float64) - y) ** 2
    return (np.bincount(codes, weights=e2, minlength=n_wells), np.bincount(codes, minlength=n_wells))


def boot_delta(codes, n_wells, base, var, y, n=2000, seed=0):
    sb, cnt = per_well_sse(codes, n_wells, base, y)
    sv, _ = per_well_sse(codes, n_wells, var, y)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, n_wells, n_wells)
        c = cnt[idx].sum()
        out[i] = np.sqrt(sv[idx].sum() / c) - np.sqrt(sb[idx].sum() / c)
    return {"delta_mean": float(out.mean()),
            "ci95": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))],
            "p_improve": float((out < 0).mean())}


def variant_of(tag: str) -> str:
    return tag.rsplit("_s", 1)[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)

    y = np.load(REPO / "EXP/exp280/artifacts/y.npy").astype(np.float64)
    well = np.load(REPO / "EXP/exp280/artifacts/well.npy", allow_pickle=True).astype(str)
    codes, uniq = pd.factorize(well, sort=False)
    n_wells = len(uniq)
    m2 = np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64)

    tags = sorted(p.name for p in MODELB.iterdir() if (p / "oof.npy").exists())
    if BASE_TAG not in tags:
        raise SystemExit(f"基準 {BASE_TAG} がまだ無い(実行中?)。現在: {tags}")
    base = np.load(MODELB / BASE_TAG / "oof.npy").astype(np.float64)

    # ★基準の seed 違いは exp289 upf10_s43/s44 をそのまま使う(同一構成)
    base_seeds = {42: base}
    for s in (43, 44):
        p = E289MB / f"upf10_s{s}" / "oof.npy"
        if p.exists():
            base_seeds[s] = np.load(p).astype(np.float64)
    noise = float(np.mean([EXPO.rms(base_seeds[a1] - base_seeds[b1])
                           for a1 in base_seeds for b1 in base_seeds if a1 < b1])) if len(base_seeds) > 1 else 0.0
    print(f"[noise] 基準の再学習ゆらぎ床 ||Δ|| = {noise:.4f} ft (seed {sorted(base_seeds)})")

    z284 = np.load(REPO / "EXP/exp284/artifacts/arm284_canonical.npz")
    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    peers = {
        "sdf_e284_argmin_sg": z284["e284_avg_argmin_sg"].astype(np.float64),
        "warp": wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - y),
        "hmm": hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - y),
        "m2": m2,
    }

    f249 = np.load(REPO / "EXP/exp270/artifacts/main/oof_geo.npz", allow_pickle=True)["oof"].astype(np.float64)
    s249, cnt = per_well_sse(codes, n_wells, f249, y)
    wr249 = np.sqrt(s249 / cnt)
    buckets = {"good<=6": wr249 <= 6, "medium6-10": (wr249 > 6) & (wr249 <= 10), "hard>10": wr249 > 10}

    res: dict = {"base_tag": BASE_TAG, "upf10_reference": UPF10_REF, "v5na_reference": V5NA_REF,
                 "noise_floor": noise, "variants": {}}
    print(f"\n{'tag':12s} {'cols':>5s} {'pooled':>8s} {'Δ vs base':>10s} {'level':>7s} {'swing':>7s} "
          f"{'w_row':>7s} {'w_eff帯':>16s}  best_iter")
    print("-" * 122)

    for tag in tags:
        d = MODELB / tag
        oof = np.load(d / "oof.npy").astype(np.float64)
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        folds = sorted([f for f in (summ.get("folds") or []) if int(f.get("fold", 0)) != 0],
                       key=lambda f: int(f["fold"]))
        lv, sw = level_swing(well, oof, y)
        r = rmse(oof, y)
        seed = int(tag.rsplit("_s", 1)[1][:2])
        b = base_seeds.get(seed, base)
        est = EXPO.estimate(b, oof, m2, noise)
        row: dict = {
            "variant": variant_of(tag), "seed": seed,
            "pooled_rmse": r, "delta_vs_base": r - rmse(b, y),
            "level": lv, "swing": sw, "n_features": summ.get("n_features"),
            "fold_rmse": [f.get("rmse") for f in folds],
            "best_iteration": [f.get("best_iteration") for f in folds],
            "exposure": est,
        }
        if tag != BASE_TAG:
            row["bootstrap"] = boot_delta(codes, n_wells, b, oof, y, a.boot)
            sb, _ = per_well_sse(codes, n_wells, b, y)
            sv, _ = per_well_sse(codes, n_wells, oof, y)
            wb, wv = np.sqrt(sb / cnt), np.sqrt(sv / cnt)
            row["buckets"] = {k: {"wells": int(m.sum()),
                                 "delta_mean": float((wv[m] - wb[m]).mean()),
                                 "improved": int((wv[m] < wb[m]).sum())}
                              for k, m in buckets.items()}
        row["resid_corr"] = {k: float(np.corrcoef(oof - y, v - y)[0, 1]) for k, v in peers.items()}
        res["variants"][tag] = row

        bi = "/".join(str(x) for x in row["best_iteration"]) if row["best_iteration"] else "-"
        band = f"[{est['w_row_calib']:.3f},{est['w_mag_net']:.3f}]"
        print(f"{tag:12s} {str(row['n_features']):>5s} {r:8.4f} {row['delta_vs_base']:+10.4f} "
              f"{lv:7.4f} {sw:7.4f} {est['w_row']:7.4f} {band:>16s}  {bi}")

    # seed 間 sd(variant ごと)
    for v in sorted({variant_of(t) for t in tags}):
        ss = [res["variants"][t]["pooled_rmse"] for t in tags if variant_of(t) == v]
        if len(ss) > 1:
            res.setdefault("seed_sigma", {})[v] = {"n": len(ss), "sd": float(np.std(ss, ddof=1)),
                                                   "values": ss}
            print(f"[seed] {v}: n={len(ss)} sd={np.std(ss, ddof=1):.4f}")

    ART.mkdir(exist_ok=True)
    (ART / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[write] {ART/'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

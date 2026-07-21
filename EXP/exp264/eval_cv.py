"""exp264 / STEP 3 — 773 井 pooled CV の集計と検証。

1) ハーネス検算: flat persistence の pooled RMSE が exp001 の 15.9099 と一致するか
   (一致しなければ評価ゾーン定義か集計にバグがある = 以降の数値は信用できない)
2) OOF pooled CV (argmin / viterbi)、井別分布、bootstrap CI
3) --matrix があれば「自分の val fold のモデルが最も悪い」ことを実証的に確認
   → fold 分割再構成が正しく、OOF にリークが無いことの二重確認
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TRAIN = REPO / "input" / "train"


def persistence_baseline() -> tuple[float, int]:
    """評価ゾーンを最後の既知 TVT で横引きした場合の pooled RMSE (exp001: 15.9099)."""
    se, n = 0.0, 0
    for wf in sorted(TRAIN.glob("*__horizontal_well.csv")):
        df = pd.read_csv(wf, usecols=["TVT", "TVT_input"])
        m = df["TVT_input"].isna().values
        if not m.any():
            continue
        last_known = float(df["TVT_input"].dropna().iloc[-1])
        err = last_known - df["TVT"].values[m]
        se += float(np.sum(err ** 2))
        n += int(m.sum())
    return float(np.sqrt(se / n)), n


def pooled(df: pd.DataFrame, se_col: str) -> float:
    return float(np.sqrt(df[se_col].sum() / df["n_eval"].sum()))


def bootstrap_ci(df: pd.DataFrame, se_col: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    se = df[se_col].values
    n = df["n_eval"].values
    idx = rng.integers(0, len(df), size=(n_boot, len(df)))
    vals = np.sqrt(se[idx].sum(axis=1) / n[idx].sum(axis=1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    print("=" * 68)
    cache = EXP_DIR / "persistence_baseline.json"
    if cache.is_file():
        d = json.loads(cache.read_text())
        pers, npts = d["rmse"], d["n"]
        print(f"[gate] flat persistence pooled RMSE = {pers:.4f} ft  (n={npts:,})  [cached]")
    else:
        pers, npts = persistence_baseline()
        cache.write_text(json.dumps({"rmse": pers, "n": npts}))
        print(f"[gate] flat persistence pooled RMSE = {pers:.4f} ft  (n={npts:,})")
    ok = abs(pers - 15.9099) < 0.002
    print(f"[gate] exp001 の 15.9099 と一致: {ok}")
    if not ok:
        print("!! ハーネス不一致。以降の数値は信用しないこと")

    pw = pd.read_csv(EXP_DIR / "oof_per_well.csv")
    n = int(pw["n_eval"].sum())
    print("=" * 68)
    print(f"OOF: {len(pw)} 井 / {n:,} 点")
    res = {}
    for dec in ("argmin", "viterbi"):
        p = pooled(pw, f"se_{dec}")
        lo, hi = bootstrap_ci(pw, f"se_{dec}")
        res[dec] = p
        q = pw[f"rmse_{dec}"].quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(2).to_dict()
        print(f"  [{dec:7s}] pooled = {p:.4f} ft  95%CI [{lo:.3f}, {hi:.3f}]  "
              f"井別 median {q[0.5]} p75 {q[0.75]} p90 {q[0.9]} p95 {q[0.95]} p99 {q[0.99]}  "
              f"max {pw[f'rmse_{dec}'].max():.1f}")
        worst = pw.nlargest(5, f"rmse_{dec}")[["well_id", f"rmse_{dec}"]]
        print("           worst5:", ", ".join(f"{r.well_id}={getattr(r, f'rmse_{dec}'):.1f}" for r in worst.itertuples()))
    # SSE 寄与
    for dec in ("argmin", "viterbi"):
        s = pw.sort_values(f"se_{dec}", ascending=False)
        top5 = int(np.ceil(len(s) * 0.05))
        share = s[f"se_{dec}"].head(top5).sum() / s[f"se_{dec}"].sum()
        print(f"  [{dec:7s}] worst5%({top5}井) が SSE の {share*100:.1f}% を占める")

    mpath = EXP_DIR / "matrix_per_well.csv"
    if mpath.is_file():
        mt = pd.read_csv(mpath)
        print("=" * 68)
        print("fold 分割の実証的検証 (5 モデル × 全井):")
        for dec in ("argmin",):
            piv = mt.pivot_table(index="well_id", columns="fold_model", values=f"rmse_{dec}")
            own = mt[mt.is_oof == 1].set_index("well_id")[f"rmse_{dec}"]
            others = mt[mt.is_oof == 0].groupby("well_id")[f"rmse_{dec}"].mean()
            j = pd.concat({"own(val)": own, "others(train)": others}, axis=1).dropna()
            worse = (j["own(val)"] > j["others(train)"]).mean()
            print(f"  [{dec}] 自分の fold のモデル平均 {j['own(val)'].mean():.3f} ft  "
                  f"vs 他 fold(=その井を学習に使用) 平均 {j['others(train)'].mean():.3f} ft")
            print(f"        自 fold の方が悪い井の割合 = {worse*100:.1f}%  "
                  f"(train/val gap = {j['own(val)'].mean()-j['others(train)'].mean():+.3f} ft)")
            # in-sample 5fold 平均 (参考: これは honest ではない)
            ens = mt.groupby("well_id")[f"se_{dec}"].mean()
            nn = mt.groupby("well_id")["n_eval"].first()
            print(f"        参考: 5 モデル誤差の単純平均 pooled = {np.sqrt(ens.sum()/nn.sum()):.4f} ft "
                  f"(4/5 が in-sample なので honest ではない)")
            print(f"        fold 別 pooled: " + "  ".join(
                f"f{c}={np.sqrt(mt[mt.fold_model==c].groupby('well_id')[f'se_{dec}'].first().sum()/nn.sum()):.2f}"
                for c in sorted(piv.columns)))

    out = EXP_DIR / "cv_summary.json"
    out.write_text(json.dumps({
        "persistence": pers, "persistence_gate_ok": ok,
        "n_wells": len(pw), "n_points": n,
        "oof_pooled_argmin": res["argmin"], "oof_pooled_viterbi": res["viterbi"],
    }, indent=1))
    print("=" * 68)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""exp285 STEP4 — 集計。★終点を pooled RMSE 単独にしない([[exp282]]: RMSE は level/swing の相殺を隠す)。

出力:
  artifacts/eval/eval_exp285.json  … 全数値
  artifacts/eval/runs.csv          … run 単位
  artifacts/eval/contrasts.csv     … 対照ペアごとの Δ / CI / P
  exp285_results.png / exp285_diag.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for _p in [str(Path.home() / "Library/Fonts/ipaexg.ttf"),
           "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
E285 = REPO / "EXP/exp285/artifacts"
MB = E285 / "modelb"
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
OUT = E285 / "eval"
NBOOT = 10000

VARIANTS = {
    "v5na":    ("V0 原点(exp276 geo_v5na)", 411, [42, 43, 44]),
    "t1_avg":  ("T1 SDF→2版マップ平均 ★本命", 411, [42, 43, 44]),
    "c1_v351": ("C1 SDF→v3.51単独(同品質別draw) ★対照", 411, [42, 43, 44]),
    "c0_nosdf": ("C0 SDF43列を削除 ★分母", 368, [42]),
    "h1_half": ("H1 SDF→0.5e264+0.5avg", 411, [42, 43]),
    "u1_conf": ("U1 T1+confidence4列", 415, [42, 43, 44]),
    "u0_ctl":  ("U0 同4列を井内shift ★対照", 415, [42, 43]),
}
# (from, to, 何を測るか)
CONTRASTS = [
    ("v5na", "t1_avg", "★T1−V0 = SDF 品質 swap の純効果"),
    ("v5na", "c1_v351", "C1−V0 = 同品質・別 draw(帰無)"),
    ("c0_nosdf", "v5na", "V0−C0 = SDF 43列の総価値(符号反転して表示)"),
    ("c1_v351", "t1_avg", "T1−C1 = 品質差ぶん(draw 非対称を除いた)"),
    ("t1_avg", "h1_half", "H1−T1 = v3.1 露出を半分残すコスト"),
    ("u0_ctl", "u1_conf", "★U1−U0 = confidence の正味(列数・周辺分布は同一)"),
    ("t1_avg", "u1_conf", "U1−T1 = confidence 4列を足した総効果"),
]


def load_runs() -> pd.DataFrame:
    rows = []
    for tag, (label, cols, seeds) in VARIANTS.items():
        for s in seeds:
            d = MB / f"{tag}_s{s}"
            if not (d / "summary.json").is_file():
                print(f"  [skip] {d.name} 未完了")
                continue
            j = json.loads((d / "summary.json").read_text())
            rows.append({
                "variant": tag, "label": label, "seed": s, "n_features": j["n_features"],
                "rmse": j["rmse"], "level": j["level_resid"], "swing": j["swing_resid"],
                "best_iters": [f["best_iteration"] for f in j["folds"] if "best_iteration" in f],
                "dir": str(d),
            })
    return pd.DataFrame(rows)


def pooled_paired_sd(runs: pd.DataFrame) -> tuple[float, int]:
    """全対照ペアの paired Δ を「各ペアの平均からの偏差」としてプールし sd を得る(df を稼ぐ)。"""
    devs, df = [], 0
    for a, b, _ in CONTRASTS:
        ra = runs[runs.variant == a].set_index("seed")["rmse"]
        rb = runs[runs.variant == b].set_index("seed")["rmse"]
        common = sorted(set(ra.index) & set(rb.index))
        if len(common) < 2:
            continue
        d = np.array([rb[s] - ra[s] for s in common])
        devs.append(d - d.mean())
        df += len(d) - 1
    if not devs:
        return float("nan"), 0
    v = np.concatenate(devs)
    return float(np.sqrt(np.sum(v ** 2) / df)), df


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if runs.empty:
        print("完了した run が無い"); return 1
    runs.to_csv(OUT / "runs.csv", index=False)

    xy = pd.read_parquet(XY, columns=["well", "target"])
    well = xy["well"].to_numpy(str)
    target = xy["target"].to_numpy(np.float64)
    per = float(np.sqrt(np.mean(target ** 2)))
    assert abs(per - 15.9099) < 1e-3, f"[G-5] persistence={per}"
    print(f"[G-5] flat persistence = {per:.4f}\n")
    uw, gidx = np.unique(well, return_inverse=True)
    nw = np.bincount(gidx)

    # ── run 一覧 ─────────────────────────────────────────────────────────────
    print("=== run 単位 ===")
    print(f"{'variant':10s} {'seed':>4s} {'cols':>5s} {'RMSE':>9s} {'level':>7s} {'swing':>7s}  best_iter")
    for _, r in runs.iterrows():
        print(f"{r.variant:10s} {r.seed:4d} {r.n_features:5d} {r.rmse:9.4f} "
              f"{r.level:7.4f} {r.swing:7.4f}  {r.best_iters}")

    agg = runs.groupby("variant").agg(
        label=("label", "first"), cols=("n_features", "first"), n=("seed", "count"),
        rmse=("rmse", "mean"), sd=("rmse", "std"),
        level=("level", "mean"), swing=("swing", "mean")).reset_index()
    print("\n=== variant 集約 ===")
    print(f"{'variant':10s} {'cols':>5s} {'n':>2s} {'RMSE':>9s} {'sd':>7s} {'level':>7s} {'swing':>7s}   説明")
    for _, r in agg.iterrows():
        sd = f"{r.sd:7.4f}" if r.n > 1 else "      -"
        print(f"{r.variant:10s} {r.cols:5d} {r.n:2d} {r.rmse:9.4f} {sd} {r.level:7.4f} {r.swing:7.4f}   {r.label}")

    sd_p, df_p = pooled_paired_sd(runs)
    t95 = stats.t.ppf(0.975, df_p) if df_p else float("nan")
    t80 = stats.t.ppf(0.90, df_p) if df_p else float("nan")
    print(f"\nプール paired sd = {sd_p:.4f} (df={df_p}) → 3seed の MDE95={t95*sd_p/np.sqrt(3):.4f} "
          f"/ MDE80={t80*sd_p/np.sqrt(3):.4f}")

    # ── OOF を読んで井単位 bootstrap ────────────────────────────────────────
    oof: dict[str, np.ndarray] = {}
    for v in agg.variant:
        seeds = runs[runs.variant == v]
        ps = [np.load(Path(d) / "oof.npy").astype(np.float64) for d in seeds["dir"]]
        oof[v] = np.mean(ps, axis=0)          # seed 平均予測(=アンサンブル)

    rng = np.random.default_rng(20260729)
    boot_idx = rng.integers(0, len(uw), size=(NBOOT, len(uw)))
    nb = nw[boot_idx].sum(1)

    def sse_by_well(p):
        return np.bincount(gidx, weights=(p - target) ** 2)

    crows = []
    print("\n=== 対照ペア(★採否は井 bootstrap CI で判断) ===")
    for a, b, what in CONTRASTS:
        if a not in oof or b not in oof:
            continue
        ra = runs[runs.variant == a].set_index("seed")["rmse"]
        rb = runs[runs.variant == b].set_index("seed")["rmse"]
        common = sorted(set(ra.index) & set(rb.index))
        d_seed = np.array([rb[s] - ra[s] for s in common]) if common else np.array([])
        sa, sb = sse_by_well(oof[a]), sse_by_well(oof[b])
        pa = float(np.sqrt(sa.sum() / nw.sum())); pb = float(np.sqrt(sb.sum() / nw.sum()))
        dboot = np.sqrt(sb[boot_idx].sum(1) / nb) - np.sqrt(sa[boot_idx].sum(1) / nb)
        rec = {
            "from": a, "to": b, "what": what,
            "rmse_from": pa, "rmse_to": pb, "delta_ens": pb - pa,
            "delta_seedmean": float(d_seed.mean()) if len(d_seed) else np.nan,
            "n_paired_seeds": len(common),
            "ci_seed_lo": float(d_seed.mean() - t95 * sd_p / np.sqrt(len(d_seed))) if len(d_seed) else np.nan,
            "ci_seed_hi": float(d_seed.mean() + t95 * sd_p / np.sqrt(len(d_seed))) if len(d_seed) else np.nan,
            "ci_well_lo": float(np.percentile(dboot, 2.5)),
            "ci_well_hi": float(np.percentile(dboot, 97.5)),
            "p_improve_well": float((dboot < 0).mean()),
            "d_level": float(agg.set_index("variant").loc[b, "level"] - agg.set_index("variant").loc[a, "level"]),
            "d_swing": float(agg.set_index("variant").loc[b, "swing"] - agg.set_index("variant").loc[a, "swing"]),
        }
        crows.append(rec)
        print(f"\n  {what}")
        print(f"    {a}({pa:.4f}) → {b}({pb:.4f})  Δ_ens={pb-pa:+.4f}  Δ_seed平均={rec['delta_seedmean']:+.4f}")
        print(f"    seed CI95[{rec['ci_seed_lo']:+.4f},{rec['ci_seed_hi']:+.4f}] (プールsd) | "
              f"★井bootstrap CI95[{rec['ci_well_lo']:+.4f},{rec['ci_well_hi']:+.4f}] P(改善)={rec['p_improve_well']:.3f}")
        print(f"    Δlevel={rec['d_level']:+.4f}  Δswing={rec['d_swing']:+.4f}")
    pd.DataFrame(crows).to_csv(OUT / "contrasts.csv", index=False)

    # ── P9 列集合の一致 / P8 死列 ────────────────────────────────────────────
    print("\n=== P9 features.json の一致(swap 設計の前提) ===")
    ref = None
    p9 = {}
    for v in ["v5na", "t1_avg", "c1_v351", "h1_half"]:
        d = runs[runs.variant == v]
        if d.empty:
            continue
        cols = json.loads((Path(d.iloc[0]["dir"]) / "features.json").read_text())
        cols = cols if isinstance(cols, list) else cols["features"]
        if ref is None:
            ref = cols
        p9[v] = (cols == ref)
        print(f"  {v:10s} 順序込み一致={p9[v]}  ({len(cols)}列)")

    print("\n=== P8 死列(split==0)の本数 ===")
    p8 = {}
    for v in agg.variant:
        d = runs[runs.variant == v]
        fi = pd.read_csv(Path(d.iloc[0]["dir"]) / "feature_importances.csv")
        col = "split" if "split" in fi.columns else fi.columns[-1]
        dead = fi[fi[col] == 0]
        p8[v] = int(len(dead))
        print(f"  {v:10s} 死列 {len(dead):3d} / {len(fi)}")

    # ── 難易度分位(絶対 + 相対) ────────────────────────────────────────────
    diff = np.sqrt(np.bincount(gidx, weights=target ** 2) / nw)   # 井別 persistence RMSE
    q = pd.qcut(pd.Series(diff), 5, labels=False)
    quint = []
    if "t1_avg" in oof and "v5na" in oof:
        sa, sb = sse_by_well(oof["v5na"]), sse_by_well(oof["t1_avg"])
        print("\n=== 難易度分位(persistence per-well RMSE)× T1−V0 ===")
        print(f"  {'Q':2s} {'n井':>4s} {'V0':>8s} {'T1':>8s} {'Δ絶対':>8s} {'Δ相対%':>8s}")
        for k in range(5):
            m = (q == k).to_numpy()
            ra_ = float(np.sqrt(sa[m].sum() / nw[m].sum())); rb_ = float(np.sqrt(sb[m].sum() / nw[m].sum()))
            quint.append({"q": k + 1, "n_wells": int(m.sum()), "v0": ra_, "t1": rb_,
                          "delta": rb_ - ra_, "rel_pct": 100 * (rb_ - ra_) / ra_})
            print(f"  Q{k+1} {int(m.sum()):4d} {ra_:8.4f} {rb_:8.4f} {rb_-ra_:+8.4f} {100*(rb_-ra_)/ra_:+8.2f}")

    res = {"persistence": per, "runs": runs.drop(columns=["dir"]).to_dict("records"),
           "agg": agg.to_dict("records"), "pooled_paired_sd": sd_p, "df": df_p,
           "mde95_3seed": float(t95 * sd_p / np.sqrt(3)) if df_p else None,
           "mde80_3seed": float(t80 * sd_p / np.sqrt(3)) if df_p else None,
           "contrasts": crows, "p9_features_identical": p9, "p8_dead_cols": p8,
           "difficulty_quintiles": quint}
    (OUT / "eval_exp285.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print(f"\nwrote {OUT}/eval_exp285.json / runs.csv / contrasts.csv")
    make_figs(agg, pd.DataFrame(crows), quint, runs)
    return 0


def make_figs(agg, cdf, quint, runs):
    E = Path(__file__).resolve().parent
    order = [v for v in ["c0_nosdf", "v5na", "c1_v351", "h1_half", "t1_avg", "u0_ctl", "u1_conf"]
             if v in set(agg.variant)]
    a = agg.set_index("variant").loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    ax = axes[0]
    x = np.arange(len(order))
    cols = ["#868e96" if v.startswith("c") or v.startswith("u0") else
            ("#2b8a3e" if v == "t1_avg" else "#1971c2") for v in order]
    ax.bar(x, a["rmse"], 0.6, color=cols)
    for i, v in enumerate(order):
        sd = a["sd"].iloc[i]
        if np.isfinite(sd):
            ax.errorbar(i, a["rmse"].iloc[i], yerr=sd, color="k", capsize=4, lw=1.2)
        ax.text(i, a["rmse"].iloc[i] + 0.012,
                f"{a['rmse'].iloc[i]:.4f}\n({int(a['cols'].iloc[i])}列,n={int(a['n'].iloc[i])})",
                ha="center", fontsize=8)
    if "v5na" in a.index:
        ax.axhline(a.loc["v5na", "rmse"], color="r", ls="--", lw=1,
                   label=f"V0 原点 {a.loc['v5na','rmse']:.4f}")
    ax.set_xticks(x, [v for v in order], rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("773 geo CV pooled RMSE (ft)")
    lo = float(a["rmse"].min()) - 0.10
    ax.set_ylim(lo, float(a["rmse"].max()) + 0.10)
    ax.set_title("exp285 — SDF 源の差し替え / confidence 追加", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    if len(cdf):
        y = np.arange(len(cdf))[::-1]
        d = cdf["delta_ens"].to_numpy()
        lo_ = d - cdf["ci_well_lo"].to_numpy()
        hi_ = cdf["ci_well_hi"].to_numpy() - d
        c = ["#2b8a3e" if v < 0 else "#c92a2a" for v in d]
        ax.barh(y, d, color=c, alpha=0.85)
        ax.errorbar(d, y, xerr=[lo_, hi_], fmt="none", ecolor="k", capsize=4, lw=1.2)
        ax.set_yticks(y, [f"{r['to']} − {r['from']}" for _, r in cdf.iterrows()], fontsize=9)
        ax.axvline(0, color="k", lw=1)
        sm = cdf[cdf["from"] != "c0_nosdf"]
        m = max(abs(sm["ci_well_lo"].min()), abs(sm["ci_well_hi"].max()))
        xlo, xhi = -m * 2.6, m * 2.2
        for yy, (_, r) in zip(y, cdf.iterrows()):
            pos = r["delta_ens"] > 0
            xx = (r["ci_well_hi"] + 0.006) if pos else (r["ci_well_lo"] - 0.006)
            if xx < xlo:                      # ★軸外に出るラベル(V0−C0)は内側へ寄せる
                xx, pos = xlo + 0.012, True
            ax.text(xx, yy, f"{r['delta_ens']:+.4f} P={r['p_improve_well']:.2f}",
                    va="center", ha="left" if pos else "right", fontsize=8)
        ax.set_xlabel("Δ pooled RMSE (ft) — 負が改善 / 井 out-of-bag bootstrap 95%CI")
        ax.set_title("対照ペア", fontsize=12)
        ax.set_xlim(xlo, xhi)   # ★V0−C0 は桁違いなので他ペアに合わせ、はみ出しは注記で示す
    fig.tight_layout()
    fig.savefig(E / "exp285_results.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    ax = axes[0]
    xx = np.arange(len(order))
    ax.bar(xx - 0.19, a["level"], 0.38, label="level (井別平均誤差)", color="#e8590c")
    ax.bar(xx + 0.19, a["swing"], 0.38, label="swing (井内変動)", color="#1971c2")
    ax.plot(xx, a["rmse"], "k^--", ms=7, label="total")
    ax.set_xticks(xx, order, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0, float(a["rmse"].max()) * 1.35)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_ylabel("RMSE 成分 (ft)")
    ax.set_title("level / swing 分解", fontsize=12)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    if quint:
        qd = pd.DataFrame(quint)
        ax.bar(qd["q"] - 0.19, qd["delta"], 0.38, color="#2b8a3e", label="Δ 絶対 (ft)")
        ax2 = ax.twinx()
        ax2.plot(qd["q"] + 0.19, qd["rel_pct"], "o--", color="#c92a2a", label="Δ 相対 (%)")
        ax2.set_ylabel("Δ 相対 (%)", color="#c92a2a")
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(qd["q"], [f"Q{i}" for i in qd["q"]])
        ax.set_xlabel("難易度分位(persistence per-well RMSE)")
        ax.set_ylabel("Δ 絶対 (ft)")
        ax.set_title("T1 − V0 の難易度分布(絶対と相対の両方)", fontsize=12)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(E / "exp285_diag.png", dpi=140)
    plt.close(fig)
    print(f"wrote {E/'exp285_results.png'} / {E/'exp285_diag.png'}")


if __name__ == "__main__":
    raise SystemExit(main())

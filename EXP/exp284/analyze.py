"""exp284 / STEP 2 — 15セル行列から「何が効いているか」を切り分ける。

やること:
  1. 3(版) × 5(復号) の pooled RMSE 表と、主効果の分解
     (A) far-FP loss = v31 → v351   (版を固定した復号ごとに)
     (B) 2版アンサンブル = 単独 → avg
     (C) 復号 = argmin → {savgol, vit_best, fused}
  2. 井 out-of-bag bootstrap による paired Δ の 95%CI と P(Δ<0)
     (memory: exp282 σ_run=0.0188 / MDE 0.0132 — 単発 A/B の測定限界を意識する)
  3. level / swing 分解 (memory: exp282 RMSEはlevel/swingの相殺を隠す)
  4. アンサンブル利得が「脱相関」で説明できるか:
     等分散なら RMSE_avg = RMSE_single * sqrt((1+ρ)/2)。ρ を実測して予測値と突き合わせる。

出力: artifacts/decomposition.json, artifacts/contrasts.csv, exp284_*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for _p in [str(Path.home() / "Library/Fonts/ipaexg.ttf"),
           "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
ART = EXP / "artifacts"

VERS = ["v31", "v351", "avg"]
DECS = ["argmin", "argmin_sg", "vit_e264", "vit_best", "fused"]
VER_LBL = {"v31": "v3.1", "v351": "v3.51", "avg": "2版平均"}
DEC_LBL = {"argmin": "argmin\n(exp264正準)", "argmin_sg": "argmin+savgol",
           "vit_e264": "viterbi\n(w=1,p=.10)", "vit_best": "vit_best\n(w=0,p=.05)",
           "fused": "fused\n(.5vit_best+.5arg_sg)"}
RNG = np.random.default_rng(2026)
NBOOT = 10000


def pooled(df: pd.DataFrame, cell: str) -> float:
    return float(np.sqrt(df[f"se_{cell}"].sum() / df["n_eval"].sum()))


def level_swing(df: pd.DataFrame, cell: str) -> tuple[float, float]:
    n = df["n_eval"].values.astype(np.float64)
    lv = df[f"level_{cell}"].values.astype(np.float64)
    se = df[f"se_{cell}"].values.astype(np.float64)
    se_level = float(np.sum(n * lv ** 2))
    se_swing = float(np.sum(se - n * lv ** 2))
    N = n.sum()
    return float(np.sqrt(se_level / N)), float(np.sqrt(max(se_swing, 0.0) / N))


def boot_delta(df: pd.DataFrame, a: str, b: str) -> dict:
    """paired well bootstrap: Δ = pooled(b) - pooled(a)。負なら b が改善。"""
    n = df["n_eval"].values.astype(np.float64)
    sa = df[f"se_{a}"].values.astype(np.float64)
    sb = df[f"se_{b}"].values.astype(np.float64)
    idx = RNG.integers(0, len(df), size=(NBOOT, len(df)))
    nn = n[idx].sum(1)
    d = np.sqrt(sb[idx].sum(1) / nn) - np.sqrt(sa[idx].sum(1) / nn)
    obs = pooled(df, b) - pooled(df, a)
    return {
        "from": a, "to": b, "rmse_from": pooled(df, a), "rmse_to": pooled(df, b),
        "delta": obs, "ci_lo": float(np.percentile(d, 2.5)),
        "ci_hi": float(np.percentile(d, 97.5)), "p_improve": float((d < 0).mean()),
    }


def main() -> int:
    import sys
    df = pd.read_csv(ART / "oof_per_well.csv")
    if "--figs-only" in sys.argv:            # 図だけ描き直す(重い相関計算をスキップ)
        r = json.loads((ART / "decomposition.json").read_text())
        tab = pd.DataFrame({v: {d: r["pooled"][f"{v}_{d}"] for d in DECS} for v in VERS})
        ls = {k: (v["level"], v["swing"]) for k, v in r["level_swing"].items()}
        make_figs(df, tab, pd.DataFrame(r["contrasts"]), ls, r["decorrelation"])
        return 0
    N = int(df["n_eval"].sum())
    print(f"wells={len(df)} points={N:,}\n")

    tab = pd.DataFrame({v: {d: pooled(df, f"{v}_{d}") for d in DECS} for v in VERS})
    print("── pooled RMSE (行=復号, 列=版) ──")
    print(tab.to_string(float_format=lambda x: f"{x:.4f}"))

    # ── 主効果 ────────────────────────────────────────────────────────────────
    contrasts = []
    for d in DECS:                                    # (A) far-FP loss
        contrasts.append(("A_farFP", d, boot_delta(df, f"v31_{d}", f"v351_{d}")))
    for d in DECS:                                    # (B) 2版アンサンブル
        best = min(("v31", "v351"), key=lambda v: pooled(df, f"{v}_{d}"))
        contrasts.append(("B_ens_vs_best", d, boot_delta(df, f"{best}_{d}", f"avg_{d}")))
        contrasts.append(("B_ens_vs_v31", d, boot_delta(df, f"v31_{d}", f"avg_{d}")))
    for v in VERS:                                    # (C) 復号
        contrasts.append(("C_savgol", v, boot_delta(df, f"{v}_argmin", f"{v}_argmin_sg")))
        contrasts.append(("C_vitbest_vs_argmin", v, boot_delta(df, f"{v}_argmin", f"{v}_vit_best")))
        contrasts.append(("C_vitbest_vs_vite264", v, boot_delta(df, f"{v}_vit_e264", f"{v}_vit_best")))
        contrasts.append(("C_fused_vs_vitbest", v, boot_delta(df, f"{v}_vit_best", f"{v}_fused")))
        contrasts.append(("C_fused_vs_argmin", v, boot_delta(df, f"{v}_argmin", f"{v}_fused")))
    contrasts.append(("TOTAL", "e264→出荷", boot_delta(df, "v31_argmin", "avg_fused")))
    contrasts.append(("TOTAL_argmin_only", "e264→avg_argmin_sg",
                      boot_delta(df, "v31_argmin", "avg_argmin_sg")))

    crows = [{"effect": e, "at": at, **r} for e, at, r in contrasts]
    cdf = pd.DataFrame(crows)
    cdf.to_csv(ART / "contrasts.csv", index=False)

    print("\n── 主効果 (Δ<0 が改善, 95%CI は井 bootstrap n=10000) ──")
    print(f"{'effect':22s} {'at':22s} {'from→to (ft)':>20s} {'Δ':>8s} {'95%CI':>18s} {'P(改善)':>8s}")
    for r in crows:
        print(f"{r['effect']:22s} {r['at']:22s} "
              f"{r['rmse_from']:8.4f}→{r['rmse_to']:8.4f} {r['delta']:+8.4f} "
              f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] {r['p_improve']:8.3f}")

    # ── level / swing ────────────────────────────────────────────────────────
    ls = {f"{v}_{d}": level_swing(df, f"{v}_{d}") for v in VERS for d in DECS}
    print("\n── level / swing 分解 (RMSE² = level² + swing²) ──")
    print(f"{'cell':20s} {'total':>8s} {'level':>8s} {'swing':>8s} {'level寄与%':>10s}")
    for c, (lv, sw) in ls.items():
        tot = pooled(df, c)
        print(f"{c:20s} {tot:8.4f} {lv:8.4f} {sw:8.4f} {100*lv**2/tot**2:9.1f}%")

    # ── 脱相関で説明できるか ─────────────────────────────────────────────────
    z = np.load(ART / "oof_preds.npz")
    wells = df["well_id"].tolist()
    decorr = {}
    for d in DECS:
        e1, e2, tr = [], [], []
        for wid in wells:
            p1 = z[f"{wid}__v31_{d}"].astype(np.float64)
            p2 = z[f"{wid}__v351_{d}"].astype(np.float64)
            t = pd.read_csv(REPO / "input" / "train" / f"{wid}__horizontal_well.csv",
                            usecols=["TVT", "TVT_input"])
            m = t["TVT_input"].isna().values
            y = t["TVT"].values[m].astype(np.float64)
            e1.append(p1 - y); e2.append(p2 - y); tr.append(y)
        e1 = np.concatenate(e1); e2 = np.concatenate(e2)
        rho = float(np.corrcoef(e1, e2)[0, 1])
        s1, s2 = float(np.sqrt((e1 ** 2).mean())), float(np.sqrt((e2 ** 2).mean()))
        pred_avg = float(np.sqrt(0.25 * (s1 ** 2 + s2 ** 2 + 2 * rho * s1 * s2)))
        decorr[d] = {"rho_perpoint": rho, "rmse_v31": s1, "rmse_v351": s2,
                     "pred_avg": pred_avg, "actual_avg": pooled(df, f"avg_{d}")}
        print(f"\n[{d}] ρ(点)={rho:.4f}  予測 avg={pred_avg:.4f}  実測 avg={pooled(df,f'avg_{d}'):.4f}")

    # 井別 level の相関(縮み成分を抜く前/後は memory exp278 の作法)
    lv1 = df["level_v31_argmin"].values
    lv2 = df["level_v351_argmin"].values
    rho_level = float(np.corrcoef(lv1, lv2)[0, 1])
    print(f"\nρ_level(井別平均誤差, argmin) v3.1 vs v3.51 = {rho_level:.4f}")

    out = {
        "n_wells": len(df), "n_points": N,
        "pooled": {f"{v}_{d}": pooled(df, f"{v}_{d}") for v in VERS for d in DECS},
        "level_swing": {k: {"level": v[0], "swing": v[1]} for k, v in ls.items()},
        "decorrelation": decorr, "rho_level_v31_v351_argmin": rho_level,
        "contrasts": crows,
    }
    (ART / "decomposition.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {ART/'decomposition.json'} / {ART/'contrasts.csv'}")
    make_figs(df, tab, cdf, ls, decorr)
    return 0


def make_figs(df, tab, cdf, ls, decorr):
    # 図1: 15セル heatmap + 主効果 bar
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    ax = axes[0]
    M = tab.loc[DECS, VERS].values
    im = ax.imshow(M, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(VERS)), [VER_LBL[v] for v in VERS])
    ax.set_yticks(range(len(DECS)), [DEC_LBL[d] for d in DECS], fontsize=9)
    lo, hi = M.min(), M.max()
    for i in range(len(DECS)):
        for j in range(len(VERS)):
            frac = (M[i, j] - lo) / (hi - lo)          # 端(濃色)だけ白抜き
            ax.text(j, i, f"{M[i,j]:.4f}", ha="center", va="center",
                    fontsize=11, fontweight="bold" if M[i, j] == lo else "normal",
                    color="white" if (frac < 0.12 or frac > 0.88) else "black")
    ax.set_title("773井 honest OOF pooled RMSE (ft)\n枠=exp264正準 8.0830 / 出荷レシピ 7.4508", fontsize=11)
    plt.colorbar(im, ax=ax, shrink=0.85)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="blue", lw=3))
    ax.add_patch(plt.Rectangle((1.5, 3.5), 1, 1, fill=False, ec="blue", lw=3))

    ax = axes[1]
    eff = [
        ("(B) 2版アンサンブル\n(単独最良→avg, argmin)", cdf.query("effect=='B_ens_vs_best' and at=='argmin'").iloc[0]),
        ("(C) vit_best vs argmin\n(復号ハイパラのみ, v3.1)", cdf.query("effect=='C_vitbest_vs_argmin' and at=='v31'").iloc[0]),
        ("(C) fused vs argmin\n(dual decode, v3.1)", cdf.query("effect=='C_fused_vs_argmin' and at=='v31'").iloc[0]),
        ("(C) savgol のみ\n(v3.1)", cdf.query("effect=='C_savgol' and at=='v31'").iloc[0]),
        ("(A) far-FP loss\n(v3.1→v3.51, argmin)", cdf.query("effect=='A_farFP' and at=='argmin'").iloc[0]),
        ("(A) far-FP loss\n(v3.1→v3.51, vit_best)", cdf.query("effect=='A_farFP' and at=='vit_best'").iloc[0]),
    ]
    y = np.arange(len(eff))[::-1]
    d = [e[1]["delta"] for e in eff]
    lo = [e[1]["delta"] - e[1]["ci_lo"] for e in eff]
    hi = [e[1]["ci_hi"] - e[1]["delta"] for e in eff]
    cols = ["#2b8a3e" if x < 0 else "#c92a2a" for x in d]
    ax.barh(y, d, color=cols, alpha=0.85)
    ax.errorbar(d, y, xerr=[lo, hi], fmt="none", ecolor="k", capsize=4, lw=1.2)
    ax.set_yticks(y, [e[0] for e in eff], fontsize=8.5)
    ax.axvline(0, color="k", lw=1)
    for yy, e in zip(y, eff):                          # ラベルは CI の外側へ
        pos = e[1]["delta"] > 0
        xx = (e[1]["ci_hi"] + 0.015) if pos else (e[1]["ci_lo"] - 0.015)
        ax.text(xx, yy, f"{e[1]['delta']:+.3f}  P={e[1]['p_improve']:.2f}",
                va="center", ha="left" if pos else "right", fontsize=8.5)
    ax.set_xlabel("pooled RMSE の変化 Δ (ft) — 負が改善 / 井bootstrap 95%CI")
    ax.set_title("主効果の切り分け", fontsize=11)
    ax.set_xlim(-1.02, 0.78)
    fig.suptitle("exp284 — CNN-SDF v3.51 + 2版アンサンブルの利得分解", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EXP / "exp284_decomposition.png", dpi=140)
    plt.close(fig)

    # 図2: level/swing + 脱相関
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    ax = axes[0]
    cells = [f"{v}_{d}" for v in VERS for d in ("argmin", "vit_best", "fused")]
    x = np.arange(len(cells))
    lv = [ls[c][0] for c in cells]
    sw = [ls[c][1] for c in cells]
    ax.bar(x - 0.19, lv, 0.38, label="level (井別平均誤差)", color="#e8590c")
    ax.bar(x + 0.19, sw, 0.38, label="swing (井内変動)", color="#1971c2")
    ax.plot(x, [pooled(df, c) for c in cells], "k^--", ms=7, label="total RMSE")
    ax.set_xticks(x, [c.replace("_", "\n", 1) for c in cells], fontsize=8)
    ax.set_ylabel("RMSE 成分 (ft)")
    ax.legend(fontsize=9, loc="lower left", framealpha=0.95)
    ax.set_ylim(0, 9.6)
    ax.set_title("level / swing 分解 — 利得がどちらから来ているか", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # 右: 実測 − 等分散理論予測(σは復号ごとに異なるので線ではなく残差で見る)
    ax = axes[1]
    xs = np.arange(len(DECS))
    resid = [decorr[d]["actual_avg"] - decorr[d]["pred_avg"] for d in DECS]
    cols = ["#2b8a3e" if abs(r) < 0.05 else "#c92a2a" for r in resid]
    ax.bar(xs, resid, 0.55, color=cols)
    ax.axhline(0, color="k", lw=1)
    ax.axhspan(-0.05, 0.05, color="#2b8a3e", alpha=0.10)
    for i, d in enumerate(DECS):
        v = decorr[d]
        ax.text(i, resid[i] + (0.018 if resid[i] >= 0 else -0.030),
                f"{resid[i]:+.3f}", ha="center", fontsize=9,
                fontweight="bold" if abs(resid[i]) > 0.05 else "normal")
        ax.text(i, -0.075, f"ρ={v['rho_perpoint']:.3f}\n理論 {v['pred_avg']:.3f}\n実測 {v['actual_avg']:.3f}",
                ha="center", va="top", fontsize=7.5)
    ax.set_xticks(xs, DECS, fontsize=9)
    ax.set_ylim(-0.30, 0.42)
    ax.set_ylabel("実測 avg − 理論 σ·√((1+ρ)/2)  (ft)")
    ax.set_title("アンサンブル利得は「2 draw の脱相関」で説明できるか\n"
                 "帯 = ±0.05ft(argmin系は全て帯内 / vit_e264 だけ外れる)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP / "exp284_level_swing_decorr.png", dpi=140)
    plt.close(fig)
    print(f"wrote {EXP/'exp284_decomposition.png'} / {EXP/'exp284_level_swing_decorr.png'}")


if __name__ == "__main__":
    raise SystemExit(main())

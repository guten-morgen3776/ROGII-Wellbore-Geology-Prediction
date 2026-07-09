"""
exp210 — EMA(ema) vs raw の A/B と収束図。

- pooled honest CV(773) raw/ema と persistence 検算(15.9099)
- per-well RMSE 差の sign test と well-bootstrap 95%CI(ΔCV=ema-raw)
- history.csv から val_raw vs val_ema の per-fold 収束曲線 → fig_exp210_convergence.png
  (ユーザ観察「val が epoch ごとに不安定」/ undertraining の可視化)

Run: EXP/exp008/.venv/bin/python EXP/exp210/analyze.py            # decay0.999
     EXP210_DECAY=0.9995 EXP/exp008/.venv/bin/python EXP/exp210/analyze.py
"""
import os, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: 日本語文字化け防止
except Exception:
    pass

HERE = Path(__file__).resolve().parent
DECAY = float(os.environ.get("EXP210_DECAY", "0.999"))
SUF = os.environ.get("EXP210_SUF", "")
TAG = f"r31_ema{DECAY:g}{SUF}"
OUT = HERE / "retrain" / TAG
FLAT_REF = 15.9099
EXP176 = 9.2589


def pooled(df, col):
    return float(np.sqrt(np.mean((df["true_tvt"].values - df[col].values) ** 2)))


def per_well_rmse(df, col):
    return df.groupby("wid").apply(
        lambda g: np.sqrt(np.mean((g["true_tvt"].values - g[col].values) ** 2)), include_groups=False)


def main():
    df = pd.read_csv(OUT / "oof.csv")
    persist = float(np.sqrt(np.mean((df["true_tvt"].values - df["last_tvt"].values) ** 2)))
    cv_raw, cv_ema = pooled(df, "pred_raw"), pooled(df, "pred_ema")
    print(f"[exp210 {TAG}] pooled honest CV(773)")
    print(f"  persistence = {persist:.4f}  (集計検算: 15.9099 と一致すべき, diff={persist-FLAT_REF:+.4f})")
    print(f"  raw  = {cv_raw:.4f}  (参照 exp176 r31_pf160 = {EXP176:.4f}, diff={cv_raw-EXP176:+.4f})")
    print(f"  ema  = {cv_ema:.4f}  Δ(ema-raw) = {cv_ema-cv_raw:+.4f} ft")

    # per-well A/B(符号検定: ties 除外して binomtest two-sided vs 0.5)
    rw = per_well_rmse(df, "pred_raw"); ew = per_well_rmse(df, "pred_ema")
    wids = rw.index.values
    diff = (ew - rw).values                 # <0 = ema が良い
    n_ema_better = int((diff < 0).sum()); n_raw_better = int((diff > 0).sum())
    n = len(diff); n_dec = n_ema_better + n_raw_better
    try:
        from scipy.stats import binomtest
        sign_p = float(binomtest(n_ema_better, n_dec, 0.5, alternative="two-sided").pvalue) if n_dec else 1.0
    except Exception:
        # 正規近似フォールバック
        from math import erf, sqrt
        if n_dec:
            z = abs(n_ema_better - n_dec / 2) / sqrt(n_dec / 4)
            sign_p = 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
        else:
            sign_p = 1.0
    print(f"\n  per-well: ema 良化 {n_ema_better}/{n} ({100*n_ema_better/n:.1f}%), "
          f"raw 良化 {n_raw_better} (ties {n-n_dec})  sign-p(two-sided)={sign_p:.3f}")

    # well-bootstrap ΔCV(ema-raw) — 各 well の (n, se_raw, se_ema) を resample
    g = df.groupby("wid")
    n_pts = g.size().reindex(wids).values.astype(float)
    sse_raw = g.apply(lambda x: np.sum((x["true_tvt"] - x["pred_raw"]) ** 2), include_groups=False).reindex(wids).values
    sse_ema = g.apply(lambda x: np.sum((x["true_tvt"] - x["pred_ema"]) ** 2), include_groups=False).reindex(wids).values
    rng = np.random.RandomState(0); B = 5000; deltas = np.empty(B)
    for b in range(B):
        idx = rng.randint(0, n, n)
        tot = n_pts[idx].sum()
        deltas[b] = np.sqrt(sse_ema[idx].sum() / tot) - np.sqrt(sse_raw[idx].sum() / tot)
    lo, hi = np.percentile(deltas, [2.5, 97.5]); p_ema = float((deltas < 0).mean())
    print(f"  well-bootstrap ΔCV(ema-raw) point={cv_ema-cv_raw:+.4f}  95%CI=[{lo:+.4f},{hi:+.4f}]  "
          f"P(ema良)={p_ema:.3f}")

    # ===== 収束図 =====
    hist_path = OUT / "history.csv"
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        folds = sorted(h["fold"].unique())
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes = axes.ravel()
        for i, f in enumerate(folds):
            ax = axes[i]; hf = h[h["fold"] == f]
            ax.plot(hf["epoch"], hf["val_raw"], color="#d62728", lw=1.4, label="val_raw(生重み)")
            ax.plot(hf["epoch"], hf["val_ema"], color="#1f77b4", lw=1.8, label="val_ema(EMA重み)")
            br = hf.loc[hf["val_raw"].idxmin()]; be = hf.loc[hf["val_ema"].idxmin()]
            ax.scatter([br["epoch"]], [br["val_raw"]], color="#d62728", zorder=5, s=45,
                       marker="v", label=f"best_raw {br['val_raw']:.3f}@{int(br['epoch'])}")
            ax.scatter([be["epoch"]], [be["val_ema"]], color="#1f77b4", zorder=5, s=45,
                       marker="^", label=f"best_ema {be['val_ema']:.3f}@{int(be['epoch'])}")
            ax.set_title(f"fold{f}  (raw激振 vs ema平滑)")
            ax.set_xlabel("epoch"); ax.set_ylabel("val RMSE (delta, ft)")
            ax.legend(fontsize=7, loc="upper right"); ax.grid(alpha=0.3)
        # 6枚目: pooled 要約
        ax = axes[len(folds)] if len(folds) < 6 else axes[5]
        if len(folds) < 6:
            ax.axis("off")
            txt = (f"exp210 EMA(decay={DECAY}) on exp176 r31_pf160\n"
                   f"(model/features 不変 = 5段/refined31/exp160-likpf)\n\n"
                   f"pooled honest CV(773):\n"
                   f"  raw = {cv_raw:.4f}  (exp176参照 {EXP176:.4f})\n"
                   f"  ema = {cv_ema:.4f}\n"
                   f"  Δ(ema-raw) = {cv_ema-cv_raw:+.4f} ft\n"
                   f"  95%CI=[{lo:+.3f},{hi:+.3f}]  P(ema良)={p_ema:.2f}\n\n"
                   f"per-well ema良化 {n_ema_better}/{n} ({100*n_ema_better/n:.0f}%)\n"
                   f"persistence={persist:.4f} (検算15.9099)")
            ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=11)
        fig.suptitle(f"exp210: EMA による val 安定化(exp176 に EMA のみ追加)  decay={DECAY}", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        figp = HERE / "fig_exp210_convergence.png"
        fig.savefig(figp, dpi=110); print(f"\nsaved {figp}")

        # undertraining チェック(末尾5epで val_ema がまだ降下中か)
        print("\n[undertraining check] 各 fold の末尾5ep val_ema 傾き(負=まだ降下中):")
        for f in folds:
            hf = h[h["fold"] == f].tail(5)
            if len(hf) >= 2:
                slope = np.polyfit(hf["epoch"], hf["val_ema"], 1)[0]
                flag = " ← まだ降下中(要延長検討)" if slope < -0.01 else ""
                print(f"  fold{f}: slope={slope:+.4f} ft/ep  (best_ema@ep{int(h[h['fold']==f].loc[h[h['fold']==f]['val_ema'].idxmin(),'epoch'])}){flag}")
    else:
        print("\n(history.csv 無し: RESUME run のため収束図はスキップ)")

    json.dump({"cv_raw": cv_raw, "cv_ema": cv_ema, "delta": cv_ema - cv_raw,
               "ci_lo": float(lo), "ci_hi": float(hi), "p_ema_better": p_ema,
               "n_ema_better": n_ema_better, "n_raw_better": n_raw_better, "n": n,
               "sign_p": sign_p, "persistence": persist},
              open(HERE / "ab_result.json", "w"), indent=2)


if __name__ == "__main__":
    main()

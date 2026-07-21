"""exp264 / STEP 5 — level/swing 分解・救済構造・図。

我々の標準語彙(exp228/exp247)に落とす:
  RMSE^2 = level^2 + swing^2   level = 井別平均誤差, swing = 井内残差
参考: full249 = RMSE 7.8770 / level 5.8337 / swing 5.2929
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
from correlate import load_arms, rmse  # noqa: E402


def level_swing(err: np.ndarray, well: np.ndarray) -> tuple[float, float]:
    s = pd.Series(err).groupby(well).transform("mean").to_numpy()
    return float(np.sqrt(np.mean(s ** 2))), float(np.sqrt(np.mean((err - s) ** 2)))


def main() -> int:
    well, target, arms = load_arms()
    z = np.load(EXP_DIR / "arm264_canonical.npz")
    arms["exp264"] = z["exp264_argmin"].astype(np.float64)
    arms["exp264_vit"] = z["exp264_viterbi"].astype(np.float64)
    zw = np.load(REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz", allow_pickle=True)
    arms["warp_ms"] = (zw["ensemble"].astype(np.float64) - zw["true"].astype(np.float64)) + target

    show = ["exp264", "exp264_vit", "full249", "cb", "cnn", "pf", "warp_ms", "hmm", "cseg", "pers"]
    print("=== level / swing 分解 (773 CV) ===")
    print(f"  {'arm':12s} {'RMSE':>8s} {'level':>8s} {'swing':>8s}  level寄与")
    ls = {}
    for k in show:
        e = arms[k] - target
        lv, sw = level_swing(e, well)
        ls[k] = {"rmse": rmse(arms[k], target), "level": lv, "swing": sw}
        print(f"  {k:12s} {ls[k]['rmse']:8.4f} {lv:8.4f} {sw:8.4f}   {lv**2/(lv**2+sw**2)*100:5.1f}%")

    # ── 井別 RMSE と救済構造 ────────────────────────────────────────────────
    df = pd.DataFrame({"well": well, "t": target,
                       **{f"e_{k}": arms[k] - target for k in ["exp264", "full249", "warp_ms", "hmm", "cb"]}})
    g = df.groupby("well")
    pw = pd.DataFrame({k: np.sqrt(g[f"e_{k}"].apply(lambda s: (s ** 2).mean()))
                       for k in ["exp264", "full249", "warp_ms", "hmm", "cb"]})
    pw["n"] = g.size()
    pw.to_csv(EXP_DIR / "per_well_arms.csv")

    print("\n=== full249 が苦手な井を exp264 は救えるか ===")
    pw["se_f249"] = pw["full249"] ** 2 * pw["n"]
    q = pw["full249"].quantile([0.5, 0.9])
    for lo, hi, lbl in [(0, q[0.5], "full249 良好(下位50%)"),
                        (q[0.5], q[0.9], "中位40%"),
                        (q[0.9], np.inf, "full249 苦手(上位10%)")]:
        s = pw[(pw.full249 >= lo) & (pw.full249 < hi)]
        pooled = lambda c: float(np.sqrt((s[c] ** 2 * s["n"]).sum() / s["n"].sum()))  # noqa: E731
        print(f"  {lbl:22s} n={len(s):3d}  full249={pooled('full249'):6.2f}  "
              f"exp264={pooled('exp264'):6.2f}  warp_ms={pooled('warp_ms'):6.2f}  hmm={pooled('hmm'):6.2f}")

    # blend 寄与の井分布 (50:50 で見る簡易版)
    half = 0.5 * (arms["exp264"] + arms["full249"])
    print(f"\n  full249 単体 {rmse(arms['full249'], target):.4f} / exp264 単体 {rmse(arms['exp264'], target):.4f}"
          f" / 50:50 {rmse(half, target):.4f}")

    # ── 図 ──────────────────────────────────────────────────────────────────
    pwo = pd.read_csv(EXP_DIR / "oof_per_well.csv")
    mt = pd.read_csv(EXP_DIR / "matrix_per_well.csv")
    fig, ax = plt.subplots(2, 3, figsize=(19, 10.5))

    # (1) 井別 RMSE の CDF
    for k, c in [("exp264", "crimson"), ("full249", "navy"), ("warp_ms", "green"), ("hmm", "orange")]:
        v = np.sort(pw[k].values)
        ax[0, 0].plot(v, np.arange(1, len(v) + 1) / len(v), label=f"{k} (pooled {ls.get(k, {'rmse': np.nan})['rmse']:.2f})" if k in ls else k, color=c)
    ax[0, 0].set_xlim(0, 40); ax[0, 0].set_xlabel("井別 RMSE [ft]"); ax[0, 0].set_ylabel("累積割合")
    ax[0, 0].set_title("exp264 vs 既存アーム: 井別 RMSE 累積分布"); ax[0, 0].legend(); ax[0, 0].grid(alpha=0.3)

    # (2) SSE 集中度
    for k, c in [("exp264", "crimson"), ("full249", "navy"), ("warp_ms", "green")]:
        se = np.sort((pw[k] ** 2 * pw["n"]).values)[::-1]
        ax[0, 1].plot(np.arange(1, len(se) + 1) / len(se) * 100, np.cumsum(se) / se.sum() * 100, color=c, label=k)
    ax[0, 1].axvline(5, ls=":", color="k"); ax[0, 1].set_xlim(0, 30)
    ax[0, 1].set_xlabel("悪い順の井 [%]"); ax[0, 1].set_ylabel("SSE 累積寄与 [%]")
    ax[0, 1].set_title("重テール構造 (worst5% で SSE の約半分)"); ax[0, 1].legend(); ax[0, 1].grid(alpha=0.3)

    # (3) fold 別 pooled + train/val gap
    own = mt[mt.is_oof == 1]; oth = mt[mt.is_oof == 0]
    fold_p = [np.sqrt(own[own.own_fold == f].se_argmin.sum() / own[own.own_fold == f].n_eval.sum()) for f in range(5)]
    ax[0, 2].bar([str(f) for f in range(5)], fold_p, color="#4C72B0")
    ax[0, 2].axhline(8.0830, color="crimson", ls="--", label="OOF pooled 8.083")
    ax[0, 2].set_xlabel("fold"); ax[0, 2].set_ylabel("pooled RMSE [ft]")
    ax[0, 2].set_title("exp264 fold 別 OOF RMSE"); ax[0, 2].legend(); ax[0, 2].grid(alpha=0.3, axis="y")
    for i, v in enumerate(fold_p):
        ax[0, 2].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)

    # (4) train/val gap = 過学習量
    j = pd.DataFrame({"val(自fold)": own.set_index("well_id").rmse_argmin,
                      "train(他fold平均)": oth.groupby("well_id").rmse_argmin.mean()}).dropna()
    ax[1, 0].scatter(j["train(他fold平均)"], j["val(自fold)"], s=5, alpha=0.35)
    lim = 40
    ax[1, 0].plot([0, lim], [0, lim], "r--", lw=1); ax[1, 0].set_xlim(0, lim); ax[1, 0].set_ylim(0, lim)
    ax[1, 0].set_xlabel("その井を学習に使ったモデルの RMSE [ft]")
    ax[1, 0].set_ylabel("その井を学習に使っていないモデル (OOF) [ft]")
    ax[1, 0].set_title(f"過学習量: train {j['train(他fold平均)'].mean():.2f} → val {j['val(自fold)'].mean():.2f} ft\n"
                       f"({(j['val(自fold)']>j['train(他fold平均)']).mean()*100:.0f}% の井で val が悪い = 分割は正しい)")
    ax[1, 0].grid(alpha=0.3)

    # (5) argmin vs viterbi
    ax[1, 1].scatter(pwo.rmse_argmin, pwo.rmse_viterbi, s=5, alpha=0.35)
    ax[1, 1].plot([0, 50], [0, 50], "r--", lw=1); ax[1, 1].set_xlim(0, 50); ax[1, 1].set_ylim(0, 50)
    ax[1, 1].set_xlabel("argmin 復号 井別 RMSE"); ax[1, 1].set_ylabel("Viterbi 復号 井別 RMSE")
    ax[1, 1].set_title("復号方式: argmin 8.083 vs Viterbi 8.195\n(提出コードの既定は Viterbi = 損)")
    ax[1, 1].grid(alpha=0.3)

    # (6) level/swing 棒
    ks = ["exp264", "full249", "cb", "cnn", "warp_ms", "hmm"]
    x = np.arange(len(ks)); w = 0.38
    ax[1, 2].bar(x - w / 2, [ls[k]["level"] for k in ks], w, label="level (井別offset)")
    ax[1, 2].bar(x + w / 2, [ls[k]["swing"] for k in ks], w, label="swing (井内変動)")
    ax[1, 2].set_xticks(x); ax[1, 2].set_xticklabels(ks, rotation=20)
    ax[1, 2].set_ylabel("RMSE 成分 [ft]"); ax[1, 2].legend(); ax[1, 2].grid(alpha=0.3, axis="y")
    ax[1, 2].set_title("誤差の level / swing 分解")

    plt.tight_layout(); plt.savefig(EXP_DIR / "exp264_cv_overview.png", dpi=130); plt.close()

    json.dump({"level_swing": ls}, open(EXP_DIR / "level_swing.json", "w"), indent=1)
    print(f"\nsaved -> {EXP_DIR}/exp264_cv_overview.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

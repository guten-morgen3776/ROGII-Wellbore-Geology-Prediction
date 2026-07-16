"""exp246: exp234 本線採用手法の誤差を level / swing に分解する。

チームメイト yiyu の EXPERIMENT_SUMMARY_20260715_JA.md では、全手法を
    RMSE^2 = level_resid^2 + swing_resid^2
    level = 井ごとの隠れ平均誤差（水準ズレ）
    swing = 井内の平均除去後の形状誤差
に分解して評価している。同じ分解を **我々の exp234 本線採用手法** に対して計測する。

本線採用手法（[EXP/exp234/README.md]）:
  - private 本命 = exp234 A+B balanced（CB=m23add + geo(M3) arm, α=0.22, +proj）CV 7.1774
  - safe / private 変種、および比較用に exp226 baseline、各アーム単体も分解する。

分解対象は「最終ブレンド予測（projection 後）の per-point 残差」。arm は drift 予測なので
resid = pred_drift - true_drift = pred_TVT - true_TVT（last_tvt が相殺）→ TVT 残差の分解と一致。

  EXP/exp008/.venv/bin/python EXP/exp246/decompose246.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp234"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))   # postproc
import blend234 as B          # noqa: E402  (setup / evalfull / w7 / W226 / ARM7 / IDX / ALPHAS / cvproj)
import postproc               # noqa: E402

CB_M23ADD = os.path.join(ROOT, "EXP", "exp234", "oof_cb__aug_top50_m23add.npz")


def decompose(resid, well):
    """per-point 残差 resid(=pred-truth) を pooled RMSE と level/swing に分解。

    level_point = 井ごとの平均残差(水準)、swing_point = resid - level_point。
    直交性（各井内 Σswing=0）より RMSE^2 = level^2 + swing^2 が厳密に成り立つ。
    """
    df = pd.DataFrame({"wid": well, "r": resid})
    lvl_point = df.groupby("wid", sort=False)["r"].transform("mean").values
    swing_point = resid - lvl_point
    N = len(resid)
    rmse = np.sqrt((resid ** 2).sum() / N)
    level = np.sqrt((lvl_point ** 2).sum() / N)
    swing = np.sqrt((swing_point ** 2).sum() / N)
    return rmse, level, swing


def blend_proj(C, w):
    """projection 後の最終ブレンド per-point 予測(drift)。evalfull と同一だが LB 推定を省く。"""
    arms = C["A"]["arms"]
    blend = sum(w[i] * arms[a] for i, a in enumerate(B.ARM7))
    g = C["geom"]
    blend = postproc.projection(blend, g["well"], g["md_since"], g["dz"], deg=4, raw_w=0.30)
    return blend


# ★実際に提出された NB の deployed α（EXP/exp234/build_submission_nb.py:56, geo=m3_d 固定）。
# README の「7.1774」は finalize の m2_d 行の取り違え表記で、実提出は geo=M3・下記固定 α。
DEPLOYED_ALPHA = dict(safe=0.18, balanced=0.22, private=0.16)


def main():
    rows = []

    # ---- baseline: exp226(元CB, geo=0, +proj) ----
    C0 = B.setup(geo_key="m3_d", cb_path=None)
    well = C0["A"]["well"]
    tgt = C0["A"]["target"]
    N = len(tgt)
    print(f"[data] N={N} points, {len(np.unique(well))} wells\n")

    # 検算: flat persistence の pooled RMSE が exp001 の 15.9099 と一致するか(集計の正しさ)
    r_pers, l_pers, s_pers = decompose(np.zeros(N) - tgt, well)
    print(f"[check] flat persistence pooled RMSE = {r_pers:.4f} "
          f"(want 15.9099)  level={l_pers:.4f} swing={s_pers:.4f}")
    assert abs(r_pers - 15.9099) < 1e-3, "集計バグ: persistence が公式 773 CV と不一致"

    print("\n=== ① exp226 baseline（元CB, geo=0, +proj） ===")
    for nm, wd in B.W226.items():
        w = B.w7(wd, 0.0)
        resid = blend_proj(C0, w) - tgt
        rmse, level, swing = decompose(resid, well)
        cvp = B.cvproj(C0, w)
        print(f"  {nm:9s} RMSE {rmse:7.4f} (cvproj {cvp:.4f}) | level {level:7.4f} | swing {swing:7.4f}")
        rows.append(dict(group="exp226 baseline (+proj)", method=f"exp226_{nm}", alpha=0.0,
                         rmse=rmse, level=level, swing=swing))

    # ---- ★本線: exp234 A+B（CB=m23add + geo(M3) arm, +proj） ----
    Cab = B.setup(geo_key="m3_d", cb_path=CB_M23ADD)
    assert np.array_equal(Cab["A"]["well"], well)
    print("\n=== ② ★本線 exp234 A+B（実提出 NB: CB=m23add + geo(M3) arm, 固定α, +proj） ===")
    for nm, wd in B.W226.items():
        a = DEPLOYED_ALPHA[nm]
        w = B.w7({k: (1 - a) * v for k, v in wd.items()}, geo=a)
        resid = blend_proj(Cab, w) - tgt
        rmse, level, swing = decompose(resid, well)
        cvp = B.cvproj(Cab, w)
        star = " ★private本命(submission_exp234_balanced_nb)" if nm == "balanced" else ""
        print(f"  {nm:9s} α={a:.2f}  RMSE {rmse:7.4f} (cvproj {cvp:.4f}) | "
              f"level {level:7.4f} | swing {swing:7.4f}{star}")
        rows.append(dict(group="exp234 A+B (+proj)", method=f"exp234_{nm}", alpha=a,
                         rmse=rmse, level=level, swing=swing))

    # ---- 各アーム単体（raw, projection なし。README の standalone CV に対応） ----
    print("\n=== ③ 各アーム単体（raw, no proj; geo=M3, hgb=m23add CB） ===")
    arm_disp = {"pf": "pf(PF)", "hgb": "hgb(CB m23add)", "cnn": "cnn(U2Net)",
                "warp": "warp", "pers": "persistence", "hmm": "hmm", "geo": "geo(M3)"}
    for a in B.ARM7:
        pred = Cab["A"]["arms"][a]
        resid = pred - tgt
        rmse, level, swing = decompose(resid, well)
        print(f"  {arm_disp[a]:16s} RMSE {rmse:7.4f} | level {level:7.4f} | swing {swing:7.4f}")
        rows.append(dict(group="arm standalone (raw)", method=arm_disp[a], alpha=np.nan,
                         rmse=rmse, level=level, swing=swing))

    df = pd.DataFrame(rows)
    df["level_frac"] = (df.level ** 2 / df.rmse ** 2)
    df["swing_frac"] = (df.swing ** 2 / df.rmse ** 2)
    out = os.path.join(HERE, "exp246_level_swing.csv")
    df.to_csv(out, index=False)
    print(f"\n[save] {out} ({len(df)} rows)")

    _plot(df)


def _plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # japanize は py3.12 で壊れているため同梱フォントを直接登録
    try:
        from matplotlib import font_manager
        import japanize_matplotlib  # noqa: F401
        ttf = os.path.join(os.path.dirname(japanize_matplotlib.__file__), "fonts", "ipaexg.ttf")
        font_manager.fontManager.addfont(ttf)
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=ttf).get_name()
    except Exception:
        matplotlib.rcParams["font.family"] = "Hiragino Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))

    # (左) 主要手法の level/swing 積み上げ(直交分解: bar 高さ = level^2+swing^2 → sqrt で RMSE)
    main = df[df.group != "arm standalone (raw)"].copy()
    order = ["exp226_safe", "exp226_balanced", "exp226_private",
             "exp234_safe", "exp234_balanced", "exp234_private"]
    main = main.set_index("method").loc[order].reset_index()
    y = np.arange(len(main))
    lv2 = main.level ** 2
    sw2 = main.swing ** 2
    ax[0].barh(y, lv2, color="tab:red", alpha=0.85, label="level² (水準ズレ)")
    ax[0].barh(y, sw2, left=lv2, color="tab:blue", alpha=0.85, label="swing² (形状誤差)")
    for i, r in main.iterrows():
        ax[0].text(r.rmse ** 2 + 0.6, i, f"RMSE {r.rmse:.3f}\nL {r.level:.2f} / S {r.swing:.2f}",
                   va="center", fontsize=8)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([m.replace("exp234_", "exp234 A+B ").replace("exp226_", "exp226 base ")
                           for m in main.method], fontsize=9)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 66)
    ax[0].set_xlabel("誤差² (ft²)  ─ 積み上げ = RMSE²")
    ax[0].set_title("★exp234 本線手法の level / swing 分解\n(赤=level² 水準, 青=swing² 形状)")
    ax[0].legend(fontsize=9, loc="upper right")
    ax[0].grid(alpha=0.3, axis="x")

    # (右) 各アーム単体の level vs swing 散布
    arm = df[df.group == "arm standalone (raw)"].copy()
    arm = arm[arm.method != "persistence"]   # persistence は桁が違うので除外
    ax[1].scatter(arm.level, arm.swing, s=90, color="tab:purple", edgecolor="k", zorder=3)
    for _, r in arm.iterrows():
        ax[1].annotate(r.method, (r.level, r.swing), fontsize=8,
                       xytext=(5, 3), textcoords="offset points")
    lim = [arm.swing.min() - 0.3, max(arm.level.max(), arm.swing.max()) + 0.5]
    ax[1].plot(lim, lim, "k:", lw=1, alpha=0.5, label="level = swing")
    ax[1].set_xlabel("level (ft, 水準ズレ)")
    ax[1].set_ylabel("swing (ft, 形状誤差)")
    ax[1].set_title("各アーム単体（raw）の level vs swing\n(右上ほど誤差大)")
    ax[1].legend(fontsize=9)
    ax[1].grid(alpha=0.3)

    fig.suptitle("exp246 — exp234 本線採用手法の level/swing 分解（yiyu サマリー準拠）", fontsize=13)
    fig.tight_layout()
    p = os.path.join(HERE, "exp246_level_swing.png")
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()

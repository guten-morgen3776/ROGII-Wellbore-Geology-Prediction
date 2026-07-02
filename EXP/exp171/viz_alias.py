"""
exp171 — 「予測が真より GR に合う(alias=非一意誤マッチ)」step を具体的に可視化。

各代表井で最も alias が強い step を選び、3 パネルで示す:
 (a) GRマッチ地形: 型井 GR(TVT) 曲線に観測GRの水平線を引くと **複数の候補TVTで交差**(非一意)。
     候補TVT ごとの尤度 exp(-0.5((gr_obs-eg)/gs)^2) を重ね、真(黒)と予測(赤)を縦線で。
     → 予測は「真でない別ピーク」に乗り、そこで観測GRに真より良く合っている。
 (b) 窓内 along-hole GR: 観測GR vs 型井が予測軌跡で見込むGR(eg_pred) vs 真軌跡のGR(eg_true)。
     → 観測GR系列は eg_pred(赤)に eg_true(黒)より良く追従 = PF が alias を選ぶ理由。
 (c) TVT 軌跡: 真 vs 予測(誤差シェード)。alias step 位置を印。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "exp160")))
from pf_common import prep_well  # noqa: E402

# (wid, band ラベル, パターン説明, 窓半径step)
CASES = [
    ("511e1db0", "A_locked rmse1.6", "一過性alias → 自己回復", 90),
    ("ffefef30", "B_good rmse3.2", "低振幅aliasを確信的に貼付(seed_std0.17)", 140),
    ("d7ba4f9d", "C_moderate rmse4.7", "中程度aliasが持続", 160),
    ("ab112491", "F_catastrophic rmse29", "深い確信的alias → 回復せず", 220),
]


def pick_alias_step(g):
    """|gr_res_true|-|gr_res_pred| が最大(=予測が真より大きくGRに合う)かつ |err|>4 の step。"""
    adv = g["gr_res_true"].abs().values - g["gr_res_pred"].abs().values  # 正=alias
    mask = g["err"].abs().values > 4.0
    score = np.where(mask, adv, -np.inf)
    if not np.isfinite(score).any():
        score = adv
    return int(np.argmax(score))


def main():
    meta = pd.read_csv(os.path.join(_HERE, "wells_meta.csv"))
    w2x = dict(zip(meta["wid"], meta["wix"]))
    cols = ["wix", "i", "dist_ps", "gr", "true", "pred", "err",
            "eg_pred", "eg_true", "gr_res_pred", "gr_res_true", "seed_std_u"]
    wids = [c[0] for c in CASES]
    df = pd.read_parquet(os.path.join(_HERE, "traces_steps.parquet"),
                         columns=cols,
                         filters=[("wix", "in", [w2x[w] for w in wids])])

    fig, axes = plt.subplots(len(CASES), 3, figsize=(16, 3.5 * len(CASES)))
    for r, (wid, blab, patt, W) in enumerate(CASES):
        g = df[df["wix"] == w2x[wid]].sort_values("i").reset_index(drop=True)
        S = prep_well(wid)
        tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
        c = pick_alias_step(g)
        row = g.iloc[c]
        gr_obs = float(row["gr"]); t_true = float(row["true"]); t_pred = float(row["pred"])
        eg_t = float(row["eg_true"]); eg_p = float(row["eg_pred"]); err = float(row["err"])

        # ---- (a) GRマッチ地形 ----
        ax = axes[r][0]
        lo = min(t_true, t_pred) - 55; hi = max(t_true, t_pred) + 55
        xs = np.linspace(lo, hi, 1400)
        eg = np.interp(xs, tw_tvt, tw_gr)
        lik = np.exp(-0.5 * ((gr_obs - eg) / gs) ** 2)
        axl = ax.twinx()                         # 尤度は背面(fill)
        axl.set_zorder(ax.get_zorder() - 1); ax.patch.set_visible(False)
        axl.fill_between(xs, 0, lik, color="#f0a030", alpha=0.25)
        axl.plot(xs, lik, color="#e07b00", lw=0.8, alpha=0.7, label="尤度(候補TVT)")
        axl.set_ylim(0, 1.05); axl.set_yticks([])
        ax.plot(xs, eg, color="#333333", lw=1.5, label="型井 GR(TVT)", zorder=5)
        ax.axhline(gr_obs, color="#1f77b4", ls="--", lw=1.3, label=f"観測GR={gr_obs:.0f}", zorder=4)
        ax.axvline(t_true, color="k", lw=2.0, label=f"真TVT (残差{abs(gr_obs-eg_t):.0f})", zorder=6)
        ax.axvline(t_pred, color="#cc3311", lw=2.0, label=f"予測TVT (残差{abs(gr_obs-eg_p):.0f})", zorder=6)
        cross = xs[:-1][np.diff(np.sign(eg - gr_obs)) != 0]
        ax.plot(cross, np.full_like(cross, gr_obs), "v", color="#2ca02c", ms=5, zorder=7,
                label=f"GR一致候補({len(cross)}箇所)")
        ax.set_xlabel("候補 TVT (ft)"); ax.set_ylabel("GR (API)")
        ax.set_title(f"{blab}  {wid}\n(a) GRマッチ地形: 予測は真より観測GRに合う(残差 {abs(gr_obs-eg_p):.0f}<{abs(gr_obs-eg_t):.0f})",
                     fontsize=9)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = axl.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=6.2, loc="upper left", framealpha=0.88)

        # ---- (b) 窓内 along-hole GR 当てはまり ----
        ax = axes[r][1]
        s0, s1 = max(0, c - W), min(len(g), c + W)
        gw = g.iloc[s0:s1]
        d = gw["dist_ps"].values
        ax.plot(d, gw["gr"], color="k", lw=1.4, label="観測GR")
        ax.plot(d, gw["eg_pred"], color="#cc3311", lw=1.2, label="型井@予測TVT (eg_pred)")
        ax.plot(d, gw["eg_true"], color="#1f77b4", lw=1.2, ls="--", label="型井@真TVT (eg_true)")
        ax.axvline(row["dist_ps"], color="#888", lw=0.8)
        # 窓内で観測GR がどちらに近いか
        mp = float((gw["gr"] - gw["eg_pred"]).abs().mean())
        mt = float((gw["gr"] - gw["eg_true"]).abs().mean())
        ax.set_xlabel("PS距離 (ft)"); ax.set_ylabel("GR (API)")
        ax.set_title(f"(b) 窓内GR: 観測は eg_pred に近い(平均|残差| pred {mp:.1f} < true {mt:.1f})", fontsize=9)
        ax.legend(fontsize=7, loc="best")

        # ---- (c) TVT 軌跡 ----
        ax = axes[r][2]
        ax.plot(d, gw["true"], color="k", lw=1.5, label="真TVT")
        ax.plot(d, gw["pred"], color="#cc3311", lw=1.3, label="予測TVT")
        ax.fill_between(d, gw["true"], gw["pred"], color="#cc3311", alpha=0.15)
        ax.axvline(row["dist_ps"], color="#888", lw=0.8)
        ax.scatter([row["dist_ps"]], [t_pred], color="#cc3311", zorder=5, s=25)
        ax.scatter([row["dist_ps"]], [t_true], color="k", zorder=5, s=25)
        ax.invert_yaxis()
        ax.set_xlabel("PS距離 (ft)"); ax.set_ylabel("TVT (ft, 下向き深)")
        ax.set_title(f"(c) TVT軌跡: alias step で {abs(err):.0f}ft ズレ  [{patt}]", fontsize=9)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("「予測が真より GR に合う(alias=非一意誤マッチ)」step の具体例 — 4パターン", y=1.002, fontsize=13)
    fig.tight_layout()
    out = os.path.join(_HERE, "fig_exp171_alias_examples.png")
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

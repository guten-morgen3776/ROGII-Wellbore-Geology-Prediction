"""
exp052 — PF予測精度とエイリアス性の関係(5図)。
  fig1  相関パノラマ: 各エイリアス指標(静/動/GR適合)・移動量 vs rmse_pf と gain
  fig2  2x2(wander×stable): 平均rmse_pf・平均gain・PF有害率 — 符号反転
  fig3  2D熱図: 機会(net_disp)×ハザード(seed_std) → 平均gain / 平均rmse_pf
  fig4  forward/inverse分離: GR適合(avg_loglik) vs精度 ⊥ / seed_std vs精度 ◎ / 静的alias vs精度
  fig5  per-point: seed-spread(動的非識別) と |err|(exp051 perpoint.npz)
使い方: EXP/exp008/.venv/bin/python EXP/exp052/figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP051 = os.path.join(ROOT, "EXP", "exp051")


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(_rank(x[m]), _rank(y[m]))[0, 1]) if m.sum() > 5 else np.nan


def fig1_panorama():
    m = pd.read_csv(os.path.join(HERE, "metrics_corr.csv"))
    order = ["alias_modes", "alias_frac", "frac_in_zone", "longest_zone_ft", "tw_gr_autocorr",
             "danger_mean", "avg_loglik", "post_std_max", "eff_seeds", "seed_std_mean",
             "tw_grad_band", "move", "net_disp"]
    cat = {"alias_modes": "静", "alias_frac": "静", "frac_in_zone": "静", "longest_zone_ft": "静",
           "tw_gr_autocorr": "静", "danger_mean": "静", "avg_loglik": "GR適合",
           "post_std_max": "動", "eff_seeds": "動", "seed_std_mean": "動",
           "tw_grad_band": "情報量", "move": "移動", "net_disp": "移動"}
    col = {"静": "#9ecae1", "動": "#de2d26", "GR適合": "#756bb1", "情報量": "#bdbdbd", "移動": "#31a354"}
    m = m.set_index("measure").loc[order].reset_index()
    y = np.arange(len(m))
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for a, (c, title) in zip(ax, [("rho_rmse_pf", "vs rmse_pf (PF誤差)"),
                                   ("rho_gain", "vs gain (PF価値加算=pers-pf)")]):
        colors = [col[cat[mm]] for mm in m["measure"]]
        a.barh(y, m[c], color=colors)
        a.axvline(0, color="k", lw=0.8)
        a.set_yticks(y); a.set_yticklabels([f"{mm} [{cat[mm]}]" for mm in m["measure"]], fontsize=9)
        a.set_xlabel("Spearman ρ"); a.set_title(title)
        a.invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in col]
    ax[1].legend(handles, col.keys(), fontsize=8, loc="lower right", title="種別")
    fig.suptitle("fig1 相関パノラマ(773井): 静的エイリアス≈0(僅か負)・動的(seed_std)が精度を支配・移動はgainを駆動・GR適合⊥精度", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig1_panorama.png"), dpi=110); plt.close(fig)
    print("fig1 ok")


def fig2_quad():
    df = pd.read_csv(os.path.join(HERE, "merged_wells.csv"))
    quads = ["wanderLO_stable", "wanderLO_unstable", "wanderHI_stable", "wanderHI_unstable"]
    labels = ["低wander\n×安定", "低wander\n×不安定", "高wander\n×安定", "高wander\n×不安定"]
    rmse = [df.loc[df["quad"] == q, "rmse_pf"].mean() for q in quads]
    gain = [df.loc[df["quad"] == q, "gain"].mean() for q in quads]
    harm = [100 * (df.loc[df["quad"] == q, "gain"] < 0).mean() for q in quads]
    x = np.arange(4)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
    bcol = ["#31a354", "#de2d26", "#31a354", "#de2d26"]
    ax[0].bar(x, rmse, color=bcol, alpha=0.85); ax[0].set_title("平均 rmse_pf (PF誤差)\n最悪=高wander×不安定")
    ax[0].set_ylabel("ft")
    ax[1].bar(x, gain, color=["#31a354" if g > 0 else "#de2d26" for g in gain], alpha=0.85)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("平均 gain (PF価値加算)\n不安定で価値消失/有害化")
    ax[1].set_ylabel("ft (>0=PF有益)")
    ax[2].bar(x, harm, color=bcol, alpha=0.85); ax[2].axhline(50, color="gray", ls=":")
    ax[2].set_title("PF有害率 (gain<0 の井%)\n低wander×不安定=56%(偽の動き捏造)"); ax[2].set_ylabel("%")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(labels, fontsize=8)
    fig.suptitle("fig2 PF精度↔非識別性の本体=2x2の符号反転(exp031 quad): 安定ならPFは価値を出し不安定なら有害。wanderは取れる量を決める", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_quad.png"), dpi=110); plt.close(fig)
    print("fig2 ok")


def fig3_heatmap():
    df = pd.read_csv(os.path.join(HERE, "merged_wells.csv"))
    mv = df["tvt_abs_disp_final"].abs(); ss = df["seed_std_mean"]
    nb = 6
    mb = pd.qcut(mv, nb, labels=False, duplicates="drop")
    sb = pd.qcut(ss, nb, labels=False, duplicates="drop")
    def grid(val):
        G = np.full((nb, nb), np.nan)
        for i in range(nb):
            for j in range(nb):
                m = (sb == i) & (mb == j)
                if m.sum() >= 3:
                    G[i, j] = df.loc[m, val].mean()
        return G
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    for a, (val, title, cmap) in zip(ax, [("gain", "平均 gain (PF価値加算)", "RdYlGn"),
                                          ("rmse_pf", "平均 rmse_pf (PF誤差)", "magma_r")]):
        G = grid(val)
        im = a.imshow(G, origin="lower", aspect="auto", cmap=cmap)
        a.set_xlabel("→ 機会: 正味移動 |終点-anchor| 六分位"); a.set_ylabel("→ ハザード: seed_std 六分位")
        a.set_title(title)
        fig.colorbar(im, ax=a, shrink=0.85, label="ft")
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                if np.isfinite(G[i, j]):
                    a.text(j, i, f"{G[i,j]:.0f}", ha="center", va="center", fontsize=7,
                           color="k")
    fig.suptitle("fig3 2軸の分離: 移動(横=機会)はgainを増やし(右ほど緑)、seed_std(縦=ハザード)はrmse_pfを増やす(上ほど暗)。\n"
                 "左上(動かない×不安定)=PF有害(gain赤)、右下(大移動×安定)=PFの真骨頂(gain最大)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_heatmap.png"), dpi=110); plt.close(fig)
    print("fig3 ok")


def fig4_forward_inverse():
    df = pd.read_csv(os.path.join(HERE, "merged_wells.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    panels = [("avg_loglik", "PFのGR適合度 (forward)", "GR適合↑でも精度↑せず=逆問題エイリアス"),
              ("seed_std_mean", "seed_std (動的非識別)", "ハザードの本体: 強い正相関"),
              ("alias_modes", "alias_modes (静的多値度)", "静的多値はハザードでない(僅か負)")]
    for a, (col, xlab, tag) in zip(ax, panels):
        a.scatter(df[col], df["rmse_pf"], s=10, alpha=0.45, color="steelblue")
        rho = spearman(df[col].values, df["rmse_pf"].values)
        a.set_xlabel(xlab); a.set_ylabel("rmse_pf (PF誤差)")
        a.set_ylim(0, 40); a.set_title(f"{tag}\nSpearman ρ={rho:+.3f}")
    fig.suptitle("fig4 forward/inverse 分離: GR適合(左)は精度と無関係・seed_std(中)が精度を決める・静的alias(右)は無害〜僅か逆", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig4_forward_inverse.png"), dpi=110); plt.close(fig)
    print("fig4 ok")


def fig5_perpoint():
    pp = np.load(os.path.join(EXP051, "perpoint.npz"), allow_pickle=True)
    err, spread = pp["err"], pp["spread"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    hb = ax[0].hexbin(np.clip(spread, 0, np.percentile(spread, 99)),
                      np.clip(err, 0, np.percentile(err, 99)), gridsize=45, bins="log", cmap="viridis")
    ax[0].set_xlabel("seed-spread (点別 動的非識別・真値不要)"); ax[0].set_ylabel("|誤差| [ft]")
    r = spearman(spread, err)
    ax[0].set_title(f"点別: 動的非識別 vs 誤差\nSpearman ρ={r:+.3f} (全体では追える)")
    fig.colorbar(hb, ax=ax[0], label="log 点数")
    # spread 十分位ごとの平均|err|
    dec = np.clip((_rank(spread) / len(spread) * 10).astype(int), 0, 9)
    me = [err[dec == k].mean() for k in range(10)]
    ax[1].bar(range(10), me, color="teal", alpha=0.85)
    ax[1].set_xlabel("seed-spread 十分位"); ax[1].set_ylabel("平均|誤差| [ft]")
    ax[1].set_title("動的非識別が大きい点ほど誤差大\n(但しCBW尾でspread盲目=exp051)")
    fig.suptitle("fig5 点レベルでも『精度↔エイリアス』は動的非識別(seed-spread)が担う(静的GR量でなく)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig5_perpoint.png"), dpi=110); plt.close(fig)
    print("fig5 ok")


def main():
    for fn in (fig1_panorama, fig2_quad, fig3_heatmap, fig4_forward_inverse, fig5_perpoint):
        try:
            fn()
        except Exception as e:
            print(f"{fn.__name__} FAILED: {e}")


if __name__ == "__main__":
    main()

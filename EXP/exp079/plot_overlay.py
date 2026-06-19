"""
exp079 — 水平井(予測 TVT)と垂直参照井(typewell)の TVT-GR 対応を可視化する。

各水平井について、eval zone の TVT を **教師ではなく exp059 ブレンド予測**で置いて
GR を地質的縦位置(TVT)上に並べ、typewell の GR-TVT 曲線に重ねる。
予測 TVT が正しければ、水平井の GR サンプルは typewell の同じ TVT の GR と整合する
(= geosteering の相関チェック)。train データなので真 TVT も参照として重ねる。

描画モード(--mode, 既定 both):
  scatter  : eval 点を散布(密度を見る)              -> fig/{well}_overlay.png
  connect  : **位置的に隣接(MD順)の点を線で連結**     -> fig/{well}_overlay_conn.png
             連続性(TVT は地層に沿いほぼ連続)を反映。GR 欠損は線を切る。MD 跳びも切る。

図(各井 3 パネル):
  [左] GR(x) vs TVT(y, 下向き深) -- typewell 曲線 + 地層トップ線(全体)
  [中] eval 帯にズームした GR-TVT 重ね合わせ(主役)
  [右] TVT(y) vs MD(x) -- known / 真 / 予測 / persistence + PS 点

usage:
  EXP/exp008/.venv/bin/python EXP/exp079/plot_overlay.py                       # 代表井 both
  EXP/exp008/.venv/bin/python EXP/exp079/plot_overlay.py --mode connect        # 連結のみ
  EXP/exp008/.venv/bin/python EXP/exp079/plot_overlay.py 000d7d20 00bbac68     # 指定井 both
"""
import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  (日本語フォント)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")
FIGDIR = os.path.join(HERE, "fig")
os.makedirs(FIGDIR, exist_ok=True)

sys.path.insert(0, HERE)
from reconstruct_pred import reconstruct

MD_GAP = 3.0  # この ft 以上 MD が跳んだら連結線を切る(隣接でない点は繋がない)

# 地層トップの簡易配色(typewell Geology ラベル)
GEO_ORDER = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "LTHL", "LTGT", "LBHL", "MNSS", "BUDA"]
GEO_COLOR = {g: c for g, c in zip(GEO_ORDER, plt.cm.tab10(np.linspace(0, 1, len(GEO_ORDER))))}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_pred_by_well(data):
    """npz 点順の blend_delta を well -> (順序保持)配列に分解。"""
    well = data["well"].astype(str)
    blend = data["blend_delta"]
    tgt = data["target"]
    out = {}
    start = 0
    n = len(well)
    for i in range(1, n + 1):
        if i == n or well[i] != well[start]:
            w = well[start]
            out[w] = (blend[start:i].copy(), tgt[start:i].copy())
            start = i
    return out


def geology_tops(tw):
    """typewell の Geology ラベルが切り替わる TVT(地層トップ)を返す。"""
    g = tw["Geology"].astype("string")
    tops = []
    prev = None
    for tvt, lab in zip(tw["TVT"].to_numpy(), g.to_numpy()):
        if isinstance(lab, str) and lab.strip() and lab != prev:
            tops.append((float(tvt), lab.strip()))
            prev = lab
        elif isinstance(lab, str) and lab.strip():
            prev = lab
    return tops


def _break_on_gap(x, y, md, gap=MD_GAP):
    """MD 順の系列に対し、MD が gap 以上跳ぶ箇所へ NaN を差し込んで線を切る。"""
    x = np.asarray(x, float).copy()
    y = np.asarray(y, float).copy()
    md = np.asarray(md, float)
    if len(md) > 1:
        ins = np.where(np.diff(md) > gap)[0] + 1
        if ins.size:
            x = np.insert(x, ins, np.nan)
            y = np.insert(y, ins, np.nan)
    return x, y


def _overlay(ax, tw, gr, tvt_input, md, kn, gr_ev, tvt_true_ev, tvt_pred, md_ev,
             m_t, tops, show_tops_label, mode):
    """GR(x) vs TVT(y) の重ね合わせ。mode='scatter' or 'connect'(MD隣接を連結)。"""
    ax.plot(tw["GR"], tw["TVT"], "-", color="#1f77b4", lw=1.4, alpha=0.9,
            label="typewell GR (垂直参照井)", zorder=2)
    for tvt0, lab in tops:
        c = GEO_COLOR.get(lab, "0.5")
        ax.axhline(tvt0, color=c, ls="--", lw=0.8, alpha=0.7, zorder=1)
        if show_tops_label:
            ax.text(0.99, tvt0, lab + " ", color=c, fontsize=7, va="center", ha="right",
                    transform=ax.get_yaxis_transform(), zorder=4)

    suffix = " 連結" if mode == "connect" else ""
    if mode == "scatter":
        m_kn = kn & np.isfinite(gr)
        ax.scatter(gr[m_kn], tvt_input[m_kn], s=4, color="0.55", alpha=0.35,
                   label="水平井 known (GR vs 既知TVT)", zorder=3)
        ax.scatter(gr_ev[m_t], tvt_true_ev[m_t], s=12, color="#2ca02c", alpha=0.30,
                   label="水平井 eval (GR vs 真TVT)", zorder=4)
        ax.scatter(gr_ev[m_t], tvt_pred[m_t], s=14, color="#d62728", alpha=0.55,
                   edgecolors="none", label="水平井 eval (GR vs 予測TVT)", zorder=5)
    else:
        # 位置的に隣接(MD順)の点を線で連結。GR 欠損(NaN)/MD跳びで線が切れる。
        xk, yk = _break_on_gap(gr[kn], tvt_input[kn], md[kn])
        ax.plot(xk, yk, "-", marker=".", ms=1.5, lw=0.7, color="0.55", alpha=0.55,
                label="水平井 known (連結)", zorder=3)
        xt, yt = _break_on_gap(gr_ev, tvt_true_ev, md_ev)
        ax.plot(xt, yt, "-", marker=".", ms=1.5, lw=0.8, color="#2ca02c", alpha=0.55,
                label="水平井 eval 真TVT (連結)", zorder=4)
        xp, yp = _break_on_gap(gr_ev, tvt_pred, md_ev)
        ax.plot(xp, yp, "-", marker=".", ms=1.8, lw=1.0, color="#d62728", alpha=0.80,
                label="水平井 eval 予測TVT (連結)", zorder=5)

    ax.invert_yaxis()
    ax.set_xlabel("GR (API)")
    ax.grid(alpha=0.25)
    return suffix


def plot_well(wid, pred_by_well, mode="scatter", save=True):
    hz = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{wid}__typewell.csv"))

    ev = hz["TVT_input"].isna().to_numpy()
    kn = ~ev
    last_known = float(hz.loc[kn, "TVT_input"].iloc[-1])
    blend_delta, tgt = pred_by_well[wid]
    assert int(ev.sum()) == len(blend_delta), f"{wid}: eval count mismatch"

    md = hz["MD"].to_numpy()
    gr = hz["GR"].to_numpy()
    tvt_true = hz["TVT"].to_numpy()
    tvt_input = hz["TVT_input"].to_numpy()
    md_ev = md[ev]
    gr_ev = gr[ev]
    tvt_pred = last_known + blend_delta              # 予測 TVT(eval)
    tvt_true_ev = tvt_true[ev]                       # 真 TVT(eval, 参照)

    rmse = float(np.sqrt(np.mean((tvt_pred - tvt_true_ev) ** 2)))
    rmse_pers = float(np.sqrt(np.mean((last_known - tvt_true_ev) ** 2)))

    m_t = np.isfinite(gr_ev)
    tops = geology_tops(tw)

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.85, 1.0, 1.5], wspace=0.28,
                          left=0.05, right=0.985, top=0.90, bottom=0.08)
    axF = fig.add_subplot(gs[0])   # 全体コンテキスト
    axZ = fig.add_subplot(gs[1])   # ズーム重ね合わせ(主役)
    axR = fig.add_subplot(gs[2])   # TVT vs MD

    # ---------- 全体コンテキスト ----------
    _overlay(axF, tw, gr, tvt_input, md, kn, gr_ev, tvt_true_ev, tvt_pred, md_ev,
             m_t, tops, True, mode)
    axF.set_ylabel("TVT (ft, 地質的縦位置 — 下ほど深)")
    axF.set_title("全体(typewell 全域)")

    # eval zone(予測対象)の TVT 帯に着目帯を描画
    band_lo = float(np.nanmin([np.nanmin(tvt_true_ev), np.nanmin(tvt_pred)]))
    band_hi = float(np.nanmax([np.nanmax(tvt_true_ev), np.nanmax(tvt_pred)]))
    axF.axhspan(band_lo, band_hi, color="orange", alpha=0.15, zorder=0)

    # ---------- ズーム重ね合わせ ----------
    suffix = _overlay(axZ, tw, gr, tvt_input, md, kn, gr_ev, tvt_true_ev, tvt_pred, md_ev,
                      m_t, tops, True, mode)
    pad = max(5.0, 0.15 * (band_hi - band_lo))
    axZ.set_ylim(band_hi + pad, band_lo - pad)   # invert済なので (大, 小)
    twm = (tw["TVT"] >= band_lo - pad) & (tw["TVT"] <= band_hi + pad)
    gr_all = np.concatenate([tw.loc[twm, "GR"].to_numpy(), gr_ev[m_t]])
    if gr_all.size:
        lo, hi = np.nanpercentile(gr_all, [1, 99])
        axZ.set_xlim(lo - 5, hi + 5)
    axZ.set_title(f"ズーム: 水平井 TVT 帯の GR–TVT 対応{suffix}\n"
                  "(予測=赤 が typewell=青 と真=緑 に重なるほど高精度)")
    axZ.legend(loc="lower right", fontsize=8, framealpha=0.9)

    # ---------- TVT vs MD ----------
    axR.plot(md[kn], tvt_input[kn], "-", color="0.4", lw=1.2, label="known TVT_input", zorder=3)
    axR.plot(md_ev, tvt_true_ev, "-", color="#2ca02c", lw=1.6, label="真 TVT (eval)", zorder=4)
    axR.plot(md_ev, tvt_pred, "-", color="#d62728", lw=1.6, label="予測 TVT (exp059 blend)", zorder=5)
    axR.axhline(last_known, color="0.6", ls=":", lw=1.2,
                label=f"persistence (last={last_known:.0f})", zorder=2)
    ps_md = md[kn][-1]
    axR.axvline(ps_md, color="k", ls="--", lw=0.9, alpha=0.6, zorder=1)
    axR.invert_yaxis()
    axR.text(ps_md, axR.get_ylim()[1], " PS", fontsize=8, va="top")
    axR.set_xlabel("MD (ft)")
    axR.set_ylabel("TVT (ft)")
    axR.set_title(f"坑井に沿った TVT(予測 vs 真)\nblend RMSE={rmse:.2f} ft / persistence={rmse_pers:.2f} ft")
    axR.legend(loc="best", fontsize=8, framealpha=0.9)
    axR.grid(alpha=0.25)

    mode_lbl = "連結線(MD隣接)" if mode == "connect" else "散布"
    fig.suptitle(f"well {wid}  —  水平井 × typewell 対応 [{mode_lbl}]"
                 f"(eval={int(ev.sum())}点, GR欠損率={1-m_t.mean():.0%})", fontsize=13)
    if save:
        tag = "_conn" if mode == "connect" else ""
        path = os.path.join(FIGDIR, f"{wid}_overlay{tag}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return path, rmse, rmse_pers
    return fig, rmse, rmse_pers


def per_well_rmse(pred_by_well):
    rows = []
    for w, (bd, tgt) in pred_by_well.items():
        rmse = float(np.sqrt(np.mean((bd - tgt) ** 2)))
        rows.append((w, rmse, len(bd)))
    return pd.DataFrame(rows, columns=["well", "rmse", "n_eval"]).sort_values("rmse").reset_index(drop=True)


def main():
    data = reconstruct()
    pred_by_well = load_pred_by_well(data)
    df = per_well_rmse(pred_by_well)
    df.to_csv(os.path.join(HERE, "per_well_rmse.csv"), index=False)
    log(f"per-well RMSE: best={df.rmse.min():.2f} median={df.rmse.median():.2f} "
        f"worst={df.rmse.max():.2f} (n={len(df)})")

    argv = sys.argv[1:]
    mode_arg = "both"
    if "--mode" in argv:
        i = argv.index("--mode")
        mode_arg = argv[i + 1]
        del argv[i:i + 2]
    modes = ["scatter", "connect"] if mode_arg == "both" else [mode_arg]

    wells = [a for a in argv if not a.startswith("--")]
    if not wells:
        n = len(df)
        med = n // 2
        idx = list(range(3)) + list(range(med - 1, med + 2)) + list(range(n - 3, n))
        wells = [df.well.iloc[i] for i in idx]

    log(f"plotting {len(wells)} wells x modes={modes} ...")
    for w in wells:
        for mode in modes:
            path, rmse, rp = plot_well(w, pred_by_well, mode=mode)
            log(f"  {w} [{mode}]: RMSE={rmse:.2f} (pers {rp:.2f})  -> {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()

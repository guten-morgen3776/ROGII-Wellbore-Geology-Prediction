"""
exp228 — 実坑井の TVT 予測を可視化(raw WARP vs 真値 vs flat persistence vs PF)。

代表井を wells.csv から自動選抜:
  当たり(滑らかに追随) / 大外し(under-warp) / ほぼ平坦(WARP有害) /
  断層井 / WARP>PF(脱相関勝ち) / 中程度。
横軸=アンカーからの MD 距離(ft, feat md_since)、縦軸=TVT(ft, 地質縦位置)。
アンカー(last_tvt)= 予測起点。flat=アンカー水平線。

  ../exp008/.venv/bin/python plot_well_predictions.py
出力: fig5_well_predictions.png, fig6_well_gr_context.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OOF = ROOT / "EXP" / "exp207" / "oof_raw.npz"
CACHE = ROOT / "EXP" / "exp204" / "gr_features_cache.pkl"
PFCACHE = ROOT / "EXP" / "exp201" / "blend_cache.npz"
CH = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
      "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
CI = {c: i for i, c in enumerate(CH)}


def load():
    d = np.load(OOF, allow_pickle=True)
    wid = list(d["wid"]); n = d["n"].astype(int)
    edges = np.concatenate([[0], np.cumsum(n)])
    wells = joblib.load(CACHE)
    pf = np.load(PFCACHE, allow_pickle=True)
    pf_all = pf["base"].astype(np.float64)
    byidx = {}
    for i, w in enumerate(wells):
        s, e = edges[i], edges[i + 1]
        byidx[w["wid"]] = dict(
            i=i, w=w, pred=d["pred"][s:e].astype(np.float64), true=d["true"][s:e].astype(np.float64),
            pf=pf_all[s:e], md=w["features"][:, CI["md_since"]].astype(np.float64),
            gr=w["features"][:, CI["hgr"]].astype(np.float64), last=float(w["last_tvt"]))
    return wid, byidx


def select(df):
    """代表井を1つずつ選抜(wid を返す)。"""
    d = df.copy()
    sel = {}
    # 当たり: 動きが大きい(max_exc>15)のに RMSE 小 = 滑らかに追随
    c = d[(d.max_exc > 15) & (d.n_fault == 0)].nsmallest(1, "rmse")
    sel["当たり(大きく動くが追随, offset≈0)"] = c.wid.iloc[0]
    # 大外し: SSE 最大テール(under-warp)
    sel["大外し(under-warp, 巨大offset)"] = d.nlargest(1, "sse").wid.iloc[0]
    # ほぼ平坦: flat_rmse 最小(WARP は余計に動いて損)
    sel["ほぼ平坦(flatが正解, WARP有害)"] = d[d.flat_rmse < 4].nsmallest(1, "gain_vs_flat").wid.iloc[0]
    # 断層: 最大ステップ大 & 断層数多い
    sel["断層井(不連続ステップ)"] = d[d.n_fault > 0].nlargest(1, "max_step").wid.iloc[0]
    # WARP>PF: 脱相関で PF に勝つ
    sel["WARP>PF(脱相関勝ち)"] = d[d.max_exc > 12].nlargest(1, "gain_vs_pf").wid.iloc[0]
    # 中程度: RMSE 中央付近で大きく動く
    med = d.rmse.median()
    sel["中程度(典型例)"] = d[(d.max_exc > 15)].iloc[(d[(d.max_exc > 15)].rmse - med).abs().argsort()].wid.iloc[0]
    return sel


def plot_grid(df, byidx):
    sel = select(df)
    rows = df.set_index("wid")
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for ax, (title, wid) in zip(axes.ravel(), sel.items()):
        r = byidx[wid]; rec = rows.loc[wid]
        md = r["md"]; true = r["true"]; pred = r["pred"]; pf = r["pf"]; last = r["last"]
        ax.axhline(last, color="#999999", ls="--", lw=1.2, label=f"flat=アンカー ({rec.flat_rmse:.1f})")
        ax.plot(md, true, color="#333333", lw=2.0, label="真 TVT", zorder=5)
        ax.plot(md, pred, color="#C44E52", lw=1.6, label=f"raw WARP ({rec.rmse:.1f})")
        ax.plot(md, pf, color="#4C72B0", lw=1.3, alpha=0.8, label=f"PF ({rec.pf_rmse:.1f})")
        ax.scatter([0], [last], color="black", s=35, zorder=6)   # アンカー点
        ax.invert_yaxis()   # TVT 大=下(地質的に深い側を下に)
        ax.set_title(f"{title}\n{wid}  n={rec.n}  bias={rec.bias:+.1f}", fontsize=10)
        ax.set_xlabel("アンカーからの MD 距離 (ft)"); ax.set_ylabel("TVT (ft)")
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("実坑井の TVT 予測: 真値 / raw WARP / PF / flat(括弧内=per-well RMSE)", fontsize=14)
    plt.tight_layout(); plt.savefig(HERE / "fig5_well_predictions.png", dpi=120); plt.close()
    print("[exp228] fig5 ->", {k: v for k, v in sel.items()})
    return sel


def plot_gr_context(df, byidx, sel):
    """当たり井 と 大外し井 について GR も併記(GR が予測にどう効くか)。"""
    picks = [("当たり(大きく動くが追随, offset≈0)", list(sel.values())[0]),
             ("大外し(under-warp, 巨大offset)", list(sel.values())[1])]
    rows = df.set_index("wid")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    for ax, (title, wid) in zip(axes, picks):
        r = byidx[wid]; rec = rows.loc[wid]
        md = r["md"]; true = r["true"]; pred = r["pred"]; last = r["last"]
        ax.axhline(last, color="#999999", ls="--", lw=1.1)
        ax.plot(md, true, color="#333333", lw=2.0, label="真 TVT")
        ax.plot(md, pred, color="#C44E52", lw=1.6, label=f"raw WARP (RMSE {rec.rmse:.1f}, bias {rec.bias:+.1f})")
        ax.invert_yaxis()
        ax.set_ylabel("TVT (ft)"); ax.set_title(f"{title}  {wid}")
        ax.legend(fontsize=9, loc="upper left")
        axg = ax.twinx()
        axg.plot(md, r["gr"], color="#55A868", lw=0.7, alpha=0.55)
        axg.set_ylabel("GR (API, 緑)", color="#55A868"); axg.tick_params(axis="y", colors="#55A868")
    axes[-1].set_xlabel("アンカーからの MD 距離 (ft)")
    fig.suptitle("GR 文脈つき: 当たり井 vs 大外し井(緑=GR)", fontsize=13)
    plt.tight_layout(); plt.savefig(HERE / "fig6_well_gr_context.png", dpi=120); plt.close()
    print("[exp228] fig6 done")


def main():
    df = pd.read_csv(HERE / "wells.csv")
    _, byidx = load()
    sel = plot_grid(df, byidx)
    plot_gr_context(df, byidx, sel)


if __name__ == "__main__":
    main()

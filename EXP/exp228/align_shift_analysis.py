"""
exp228 — 「大外し井でも形は追えている(平行移動でピッタリ)」の定量化。

各井で raw WARP 予測を剛体移動(縦=定数 TVT offset、横=MD ラグ)して真値に最適整合させ、
整合後の残差 RMSE を測る。offset だけ / offset+lag の2段で「形の正しさ」を切り出す。
狙い: 大外しの正体が per-well level offset(=剛体シフトで消える)であることの直接検証と、
残る shape 誤差(=シフトでも消えない真の形ズレ)の大きさを井別に出す。

  ../exp008/.venv/bin/python align_shift_analysis.py
出力: align_metrics.json, fig7_shift_alignment.png
"""
import os, json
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
CH = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
      "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
CI = {c: i for i, c in enumerate(CH)}
MAX_LAG = 150   # ±150 点(≒ft)まで横ずらしを探索


def best_offset_rmse(pred, true):
    """縦シフトのみ最適: offset*=mean(true-pred), 残差=std。"""
    off = float(np.mean(true - pred))
    res = float(np.sqrt(np.mean((pred + off - true) ** 2)))
    return off, res


def best_shift_rmse(pred, true, max_lag=MAX_LAG):
    """縦offset + 横lag の剛体整合。lag>0 は WARP を右(MD増)へずらす。
    重なり区間のみで最適 offset を解いて残差 RMSE 最小の lag を返す。"""
    n = len(true)
    best = (0, 0.0, best_offset_rmse(pred, true)[1])   # (lag, offset, rmse)  lag0 を初期
    lags = range(-min(max_lag, n - 50), min(max_lag, n - 50) + 1, 2)
    for lag in lags:
        if lag >= 0:
            p = pred[:n - lag] if lag > 0 else pred
            t = true[lag:] if lag > 0 else true
        else:
            p = pred[-lag:]
            t = true[:n + lag]
        if len(t) < 50:
            continue
        off = float(np.mean(t - p))
        rmse = float(np.sqrt(np.mean((p + off - t) ** 2)))
        if rmse < best[2]:
            best = (lag, off, rmse)
    return best


def main():
    d = np.load(OOF, allow_pickle=True)
    wid = list(d["wid"]); n = d["n"].astype(int)
    edges = np.concatenate([[0], np.cumsum(n)])
    wells = joblib.load(CACHE)
    df = pd.read_csv(HERE / "wells.csv").set_index("wid")

    slc = {}
    for i, w in enumerate(wells):
        s, e = edges[i], edges[i + 1]
        slc[w["wid"]] = dict(pred=d["pred"][s:e].astype(np.float64), true=d["true"][s:e].astype(np.float64),
                             md=w["features"][:, CI["md_since"]].astype(np.float64), last=float(w["last_tvt"]))

    rows = []
    for wv in wid:
        p = slc[wv]["pred"]; t = slc[wv]["true"]
        raw = float(np.sqrt(np.mean((p - t) ** 2)))
        off, res_off = best_offset_rmse(p, t)
        lag, off2, res_lag = best_shift_rmse(p, t)
        rows.append(dict(wid=wv, n=len(t), rmse_raw=raw, offset=off, rmse_after_offset=res_off,
                         lag=lag, rmse_after_shift=res_lag,
                         frac_offset=(raw**2 - res_off**2) / max(raw**2, 1e-9)))
    a = pd.DataFrame(rows).set_index("wid")

    # pooled: 全体 / worst decile で raw vs offset整合後 vs offset+lag後
    def pooled(col, sub):
        return float(np.sqrt((a.loc[sub, col] ** 2 * a.loc[sub, "n"]).sum() / a.loc[sub, "n"].sum()))
    allw = a.index.tolist()
    worst = df.sort_values("sse", ascending=False).head(77).index.tolist()   # worst 10%
    big = df[df.max_exc > 25].index.tolist()   # 大変位井
    summary = {}
    for tag, sub in [("全773井", allw), ("worst77井(SSE上位10%)", worst), ("大変位井(max_exc>25)", big)]:
        summary[tag] = dict(
            n_wells=len(sub),
            pooled_raw=round(pooled("rmse_raw", sub), 2),
            pooled_after_offset=round(pooled("rmse_after_offset", sub), 2),
            pooled_after_offset_lag=round(pooled("rmse_after_shift", sub), 2),
            median_frac_offset=round(float(a.loc[sub, "frac_offset"].median()), 3),
            median_lag=float(a.loc[sub, "lag"].median()),
        )
    json.dump(summary, open(HERE / "align_metrics.json", "w"), indent=2, ensure_ascii=False)
    a.reset_index().to_csv(HERE / "align_wells.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---- fig7: 大外し6井の raw vs offset整合後 ----
    picks = df.sort_values("sse", ascending=False).head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for ax, wv in zip(axes.ravel(), picks):
        r = slc[wv]; rr = a.loc[wv]
        md, true, pred, last = r["md"], r["true"], r["pred"], r["last"]
        ax.axhline(last, color="#bbbbbb", ls="--", lw=1.0)
        ax.plot(md, true, color="#333333", lw=2.0, label="真 TVT", zorder=5)
        ax.plot(md, pred, color="#C44E52", lw=1.4, alpha=0.85, label=f"raw WARP ({rr.rmse_raw:.1f})")
        ax.plot(md, pred + rr.offset, color="#DD8452", lw=1.7, ls=(0, (4, 2)),
                label=f"WARP+offset {rr.offset:+.0f}ft ({rr.rmse_after_offset:.1f})", zorder=6)
        ax.invert_yaxis()
        ax.set_title(f"{wv}  n={int(rr.n)}  形の残差={rr.rmse_after_offset:.1f}ft\n"
                     f"(縦シフトで {rr.rmse_raw:.0f}→{rr.rmse_after_offset:.1f}, "
                     f"offsetが誤差の{rr.frac_offset*100:.0f}%)", fontsize=9.5)
        ax.set_xlabel("アンカーからの MD (ft)"); ax.set_ylabel("TVT (ft)")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("大外し井: 縦シフト(定数 offset)だけで形はほぼ一致する\n"
                 "= 大外しの正体は shape でなく per-well レベル offset(井固有 nugget)", fontsize=13)
    plt.tight_layout(); plt.savefig(HERE / "fig7_shift_alignment.png", dpi=120); plt.close()
    print("[exp228] fig7 ->", picks)


if __name__ == "__main__":
    main()

"""
exp151 step1b — 「GRが局在化できない」が発散井固有か全井普遍かを判定(exp097のsaturation trap回避)。
全773井の評価ゾーン中央窓で GRマップ診断(z_true / p_near / sd_post_rel)を data-only 計算し、
big-miss(発散)井 vs 非発散井で比較。普遍ならGR非局在は『背景定数』(発散の判別子でない=許容条件)。
出力: baseline_diag.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf          # noqa: E402
import pf_track as T          # noqa: E402

OUT = Path(__file__).resolve().parent
GRID = 0.5
WIN = 200.0


def window_diag(S, lo_md, hi_md):
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    gr_v, tvt_true, md_v = S["gr_v"], S["tvt_true"], S["md_v"]
    m = (md_v >= lo_md) & (md_v <= hi_md)
    if m.sum() < 5:
        m = np.ones(len(md_v), bool)
    lo, hi = float(tw_tvt[0]), float(tw_tvt[-1])
    cand = np.arange(lo, hi + GRID, GRID)
    g_cand = np.interp(cand, tw_tvt, tw_gr)
    gv = gr_v[m]; tt = tvt_true[m]
    g_true = np.interp(tt, tw_tvt, tw_gr)
    z_true = np.abs(gv - g_true) / gs
    d = (gv[:, None] - g_cand[None, :]) / gs
    L = np.exp(-0.5 * np.minimum(d * d, 600.0))
    P = L / np.clip(L.sum(1, keepdims=True), 1e-300, None)
    mean_post = (P * cand[None, :]).sum(1)
    sd_post = np.sqrt(np.maximum((P * (cand[None, :] - mean_post[:, None]) ** 2).sum(1), 0.0))
    near = np.abs(cand[None, :] - tt[:, None]) <= 10.0
    p_near = (P * near).sum(1)
    return dict(z_true=float(np.nanmean(z_true)),
                p_near=float(np.nanmean(p_near)),
                sd_post_rel=float(np.nanmean(sd_post) / max(hi - lo, 1.0)),
                tw_span=float(hi - lo))


def main():
    big = set(pd.read_csv(OUT / "onset_diag.csv")["wid"])
    fa = pd.read_csv(ROOT / "EXP" / "exp122" / "faults" / "faults.csv")
    eval_fault = set(fa[fa["in_eval"]]["well"].unique())
    rows = []
    wells = pf.list_train_wells()
    for k, wid in enumerate(wells):
        S = T.setup(wid)
        if S is None:
            continue
        md = S["md_v"]
        mid = 0.5 * (md[0] + md[-1])
        dg = window_diag(S, mid - WIN / 2, mid + WIN / 2)
        rows.append(dict(wid=wid, is_bigmiss=wid in big, is_fault=wid in eval_fault, **dg))
        if (k + 1) % 200 == 0:
            print(f"...{k+1}/{len(wells)}", file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "baseline_diag.csv", index=False)
    b = df[df.is_bigmiss]; nb = df[~df.is_bigmiss]
    print("=== GR非局在は発散井固有か普遍か(中央値) ===")
    for c in ["z_true", "p_near", "sd_post_rel"]:
        print(f"  {c:12s} bigmiss {b[c].median():.4f}  vs  非bigmiss {nb[c].median():.4f}")
    print(f"non-localizing(p_near<0.2): bigmiss {(b.p_near<0.2).mean():.3f} / 非 {(nb.p_near<0.2).mean():.3f}")


if __name__ == "__main__":
    main()

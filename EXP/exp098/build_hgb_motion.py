"""
exp098 — 運動モデルを「dip外挿」から「exp075 HGB予測」に置換したPF。

ユーザ提案: HGB(honest ΔTVT予測, RMSE~10.4)を運動モデルに使えば、dip外挿より信頼でき、
GRで修正できるstepが増えるのでは。本exp= HGB軌道を事前に、GRが*残差(slow level/trend)*を補正するPF。
決定的テスト: HGB単体(10.41)を上回れるか(=GRが良い事前に価値を足せるか)。足せなければPF/GRは冗長。

設計(残差PF): state=(b, rate_b)=HGBからの残差オフセットと残差dip。
  rate_b=MOM*rate_b+vn_b*noise ; b=b+rate_b*ΔMD+pn_b*noise ; tvt_p=HGB_TVT[i]+b ; GR尤度→resample。
  pred[i]=HGB_TVT[i]+E_w[b]。 GRオフ/弱いとb≈0→pred=HGB。 GRが効くならHGBを改善。

比較(honest pooled 773): flat15.91 / HGB単体10.41 / 現行PF11.17(exp096) / HGB-motion PF(GR on/off × σ_b)。
HGB予測=exp075 oof_combined_top30 d_sub1(apply_pp後, wpf0.09の小PF成分含む点は注記)。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp098/build_hgb_motion.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa
MOM = 0.998
RP, RR, RESAMP = 0.1, 0.001, 0.5

# config: (name, use_gr, vn_b, pn_b, init_b)
CONFIGS = [
    ("groff_med", False, 0.002, 0.005, 2.0),
    ("gron_tight", True, 0.0005, 0.002, 1.0),
    ("gron_med", True, 0.002, 0.005, 2.0),
    ("gron_loose", True, 0.008, 0.02, 4.0),
]
N_SEEDS, N_PART = 24, 300


def setup(hw, tw):
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    last = kn.iloc[-1]
    last_tvt, last_MD = float(last["TVT_input"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index]
    return dict(tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, md_v=md_v, z_v=z_v, gr_v=gr_v,
                tvt_true=tvt_true, last_tvt=last_tvt, last_MD=last_MD)


def pf_hgb(S, hgb_tvt, cfg, n_seeds=N_SEEDS, N=N_PART, scale=5.0):
    name, use_gr, vn_b, pn_b, init_b = cfg
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    n = len(md_v)
    preds, liks = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        b = init_b * rng.standard_normal(N)
        rate_b = 0.001 * rng.standard_normal(N)
        w = np.ones(N) / N
        out = np.empty(n); ll = 0.0; prev = S["last_MD"]
        for i in range(n):
            dms = max(md_v[i] - prev, 1.0)
            rate_b = MOM * rate_b + vn_b * rng.standard_normal(N)
            b = b + rate_b * dms + pn_b * rng.standard_normal(N)
            tvt_p = np.clip(hgb_tvt[i] + b, tw_tvt[0] - 100, tw_tvt[-1] + 100)
            b = tvt_p - hgb_tvt[i]
            if use_gr:
                d = (gr_v[i] - np.interp(tvt_p, tw_tvt, tw_gr)) / gs
                lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
                ll += np.log(max(float((w * lk).sum()), 1e-300))
                w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
                if 1.0 / (w ** 2).sum() < RESAMP * N:
                    cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                    idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                    b = b[idx] + RP * rng.standard_normal(N); rate_b = rate_b[idx] + RR * rng.standard_normal(N)
                    w = np.ones(N) / N
            out[i] = hgb_tvt[i] + float(np.dot(w, b))
            prev = md_v[i]
        preds.append(out); liks.append(ll)
    preds = np.stack(preds, 0); liks = np.array(liks)
    if use_gr:
        wt = np.exp((liks - liks.max()) / scale); wt /= wt.sum()
        ens = (wt[:, None] * preds).sum(0)
    else:
        ens = preds.mean(0)
    return ens


def worker(args):
    wid, hgb_d = args
    hw, tw = pf.load_well(wid, "train")
    S = setup(hw, tw)
    true = S["tvt_true"]; last = S["last_tvt"]
    if len(hgb_d) != len(true):
        return None
    hgb_tvt = last + hgb_d
    out = {"wid": wid, "n": len(true)}
    # baselines (no PF run)
    out["sse_flat"] = float(np.sum((last - true) ** 2))
    out["sse_hgb"] = float(np.sum((hgb_tvt - true) ** 2))
    for cfg in CONFIGS:
        ens = pf_hgb(S, hgb_tvt, cfg)
        out[f"sse_{cfg[0]}"] = float(np.sum((ens - true) ** 2))
        out[f"rmse_{cfg[0]}"] = float(np.sqrt(np.mean((ens - true) ** 2)))
    out["rmse_hgb"] = float(np.sqrt(np.mean((hgb_tvt - true) ** 2)))
    return out


def main():
    print("loading HGB OOF (exp075 top30) + parquet alignment ...")
    df = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet", columns=["well", "target"]).to_pandas()
    df["hgb"] = np.load(ROOT / "EXP/exp075/oof_combined_top30.npz")["d_sub1"]
    args = [(w, g["hgb"].to_numpy(np.float64)) for w, g in df.groupby("well", sort=False)]
    print(f"running HGB-motion PF on {len(args)} wells, {len(CONFIGS)} configs x {N_SEEDS} seeds ...")
    with Pool(8) as p:
        rows = [r for r in p.map(worker, args) if r is not None]
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "EXP/exp098/hgb_motion_well.csv", index=False)

    def pooled(col):
        return float(np.sqrt(R[col].sum() / R["n"].sum()))
    print(f"\nwells={len(R)}")
    print(f"[SANITY] flat persistence   = {pooled('sse_flat'):.4f}  (=15.9099?)")
    print(f"[SANITY] HGB単体            = {pooled('sse_hgb'):.4f}  (=10.41?)")
    print(f"         現行PF(exp096)     = 11.1690 (参考)")
    for cfg in CONFIGS:
        print(f"  HGB-motion PF [{cfg[0]:11s}] = {pooled('sse_'+cfg[0]):.4f}")
    # per-well: GRはHGB事前の上で助けるか?
    R["hgb_rmse_w"] = np.sqrt(R["sse_hgb"] / R["n"])
    best_gron = min(CONFIGS[1:], key=lambda c: pooled("sse_" + c[0]))[0]
    R["gron_rmse_w"] = np.sqrt(R["sse_" + best_gron] / R["n"])
    d = R["gron_rmse_w"] - R["hgb_rmse_w"]
    print(f"\n best GR-on config = {best_gron}")
    print(f"  GRがHGBを改善した井: {(d<-0.1).sum()} / 悪化: {(d>0.1).sum()} / 中立: {(d.abs()<=0.1).sum()}")
    print(f"  改善井の中央改善={-d[d<-0.1].median():.2f}ft / 悪化井の中央悪化={d[d>0.1].median():.2f}ft")
    print("\nsaved hgb_motion_well.csv")


if __name__ == "__main__":
    main()

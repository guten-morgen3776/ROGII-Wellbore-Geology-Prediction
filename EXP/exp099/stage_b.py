"""
exp099 Stage B — PFにMLを組み込んで逐次予測した「本体の純粋な実力」(standalone honest RMSE, 773)。

ユーザ仕様: PFのGR補正をMLに置換。運動モデル(dip外挿)・粒子散布は流用。逐次予測。
  GR尤度  lk = exp(-0.5((GR - g(tvt))/gs)^2)
  → ML測定 lk = exp(-0.5((tvt - m_tvt_i)/sigma_m)^2)   (m_tvt_i = last_tvt + m_i)
m_i = step毎のML予測(ΔTVT):
  B-geo  : exp075 d_sub1 (幾何のみのHGB, honest OOF, ~10.41)
  B-full : exp099 M1 readout (幾何+PF診断, honest OOF, ~9.42)
sigma_m を [1,3,8] ft でスイープ。sigma_m->0 極限 = m_i そのもの(PF寄与ゼロ)。
canonical GR-PF(11.31) も参考表示。「PFのループがML測定に何を足す/引くか」を見る。

注: m_i は GR-PF軌道で学習した予測を *固定の per-step 測定* として与える(=PFラッパが
  ML予測を上回れるかの検定)。完全な再帰学習フィルタ(自軌道で特徴再計算+DAgger)は別途。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp099/stage_b.py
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
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP
N_SEEDS, N_PART = 8, 200
SIGMAS = [1.0, 3.0, 8.0]


def setup(hw, tw):
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev["MD"].values.astype(float)
    z_v = ev["Z"].values.astype(float)
    tvt_true = hw["TVT"].values.astype(float)[ev.index]
    return dict(md_v=md_v, z_v=z_v, tvt_true=tvt_true, last_tvt=last_tvt, last_Z=last_Z,
                last_MD=last_MD, ir=ir, lo=tvt_true_floor(tvt_true), hi=tvt_true_ceil(tvt_true))


def tvt_true_floor(t):
    return float(np.nanmin(t)) - 200 if np.isfinite(t).any() else -1e4


def tvt_true_ceil(t):
    return float(np.nanmax(t)) + 200 if np.isfinite(t).any() else 1e4


def run_pf(S, m_dtvt, sigma_m):
    """ML測定 m(ΔTVT) で逐次フィルタ。standalone予測(全長)を返す。"""
    md_v, z_v = S["md_v"], S["z_v"]
    last_tvt, last_Z, last_MD, ir = S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"]
    lo, hi = S["lo"], S["hi"]
    n = len(md_v)
    m_tvt = last_tvt + m_dtvt
    preds = np.empty((N_SEEDS, n))
    for s in range(N_SEEDS):
        rng = np.random.default_rng(s)
        N = N_PART
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N)
        w = np.ones(N) / N
        out = np.empty(n)
        prev = last_MD
        for i in range(n):
            dms = max(md_v[i] - prev, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dms + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], lo, hi)
            pos = tvt_p + z_v[i]
            d = (tvt_p - m_tvt[i]) / sigma_m
            lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
            w = w * lk
            ws = w.sum()
            w = w / ws if ws > 0 else np.ones(N) / N
            if 1.0 / (w ** 2).sum() < RESAMP * N:
                cum = np.cumsum(w)
                u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N)
                w = np.ones(N) / N
            out[i] = float(np.dot(w, pos - z_v[i]))
            prev = md_v[i]
        preds[s] = out
    return preds.mean(0)


def worker(args):
    wid, m_geo, m_full = args
    hw, tw = pf.load_well(wid, "train")
    if "TVT" not in hw.columns:
        return None
    S = setup(hw, tw)
    true = S["tvt_true"]
    if len(m_geo) != len(true):
        return None
    ok = np.isfinite(true)
    nok = int(ok.sum())
    if nok < 3:
        return None
    out = {"wid": wid, "n": nok}
    out["sse_flat"] = float(np.sum((S["last_tvt"] - true[ok]) ** 2))
    out["sse_geo0"] = float(np.sum(((S["last_tvt"] + m_geo)[ok] - true[ok]) ** 2))
    out["sse_full0"] = float(np.sum(((S["last_tvt"] + m_full)[ok] - true[ok]) ** 2))
    for src, m in (("geo", m_geo), ("full", m_full)):
        for sg in SIGMAS:
            p = run_pf(S, m, sg)
            out[f"sse_{src}_{sg}"] = float(np.sum((p[ok] - true[ok]) ** 2))
    return out


def main():
    g = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet",
                      columns=["well", "target", "last_known_tvt"]).to_pandas()
    g["d_geo"] = np.load(ROOT / "EXP/exp075/oof_combined_top30.npz")["d_sub1"]
    ro = np.load(ROOT / "EXP/exp099/readout_oof.npz", allow_pickle=True)
    assert np.max(np.abs(g["target"].values - ro["target"])) < 1e-6, "readout alignment!"
    g["d_full"] = ro["d_readout"]
    args = [(w, gg["d_geo"].to_numpy(np.float64), gg["d_full"].to_numpy(np.float64))
            for w, gg in g.groupby("well", sort=False)]
    print(f"Stage B: recursive ML-in-PF on {len(args)} wells, {N_SEEDS}seed x {N_PART}part, "
          f"2 sources x {len(SIGMAS)} sigma, 8 procs ...")
    with Pool(8) as p:
        rows = [r for r in p.map(worker, args) if r is not None]
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "EXP/exp099/stage_b_well.csv", index=False)

    def pooled(c): return float(np.sqrt(R[c].sum() / R["n"].sum()))
    print(f"\nwells={len(R)}")
    print(f"[SANITY] flat = {pooled('sse_flat'):.4f}  (=15.9099?)")
    print(f"\n--- σ_m→0 (PF寄与ゼロ = ML測定そのもの) ---")
    print(f"  B-geo (exp075 d_sub1)  = {pooled('sse_geo0'):.4f}")
    print(f"  B-full (M1 readout)    = {pooled('sse_full0'):.4f}")
    print(f"\n--- recursive ML-in-PF standalone (σ_m スイープ) ---")
    print(f"  {'σ_m':>6} | {'B-geo':>8} | {'B-full':>8}")
    for sg in SIGMAS:
        print(f"  {sg:>6.1f} | {pooled(f'sse_geo_{sg}'):>8.4f} | {pooled(f'sse_full_{sg}'):>8.4f}")
    print(f"\n  参考: 正準GR-PF=11.31, flat=15.91")
    print("saved stage_b_well.csv")


if __name__ == "__main__":
    main()

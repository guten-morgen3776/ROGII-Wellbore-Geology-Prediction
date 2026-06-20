"""
exp095 検証 — PF の GR尤度を ON/OFF で切り替え、GRが PF にどれだけ効いているかを実測。

pf_core の PFループを use_gr フラグ付きで忠実に再実装(clip・粒子ノイズ込み)。
  use_gr=False → 重み均等のまま(尤度なし)= motion-only PF
  use_gr=True  → pf_core と同一

比較(井サブセット, DIRECTION確認用。フルPF絶対値はsubsetで楽観化=exp012, だが
GR on/off の "差" は構造的なので方向は信頼できる):
  flat_persist / dip_decay(前script決定論) / motion_only_PF(GRoff) / full_PF(GRon)

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp095/verify_gr_off.py
"""
from __future__ import annotations

import sys
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402

MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def run_pf(hw, tw, use_gr, n_particles=300, seed=0):
    """pf_core.instrumented_pf を use_gr 付きで再現。eval予測(TVT)と真値を返す。"""
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    if n == 0:
        return None, None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N = n_particles
    rng = np.random.default_rng(seed)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    md_v = ev["MD"].values.astype(float)
    z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index]
    pred = np.empty(n)
    prev_MD = last_MD
    for i in range(n):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        if use_gr:
            eg = np.interp(tvt_p, tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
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
        tvt_now = pos - z_v[i]
        pred[i] = float(np.dot(w, tvt_now))
        prev_MD = md_v[i]
    return pred, tvt_true


def main():
    files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
    # 決定論的に散らした50井サブセット(再現性)
    idx = np.linspace(0, len(files) - 1, 50).astype(int)
    sub = [files[i] for i in idx]
    err = {k: [] for k in ["flat", "motion_off", "full_on"]}
    for f in sub:
        wid = Path(f).name.split("__")[0]
        hw, tw = pf.load_well(wid, "train")
        ev = hw["TVT_input"].isna().values
        if not ev.any():
            continue
        last_tvt = float(hw["TVT_input"].dropna().iloc[-1])
        true = hw["TVT"].values.astype(float)[ev]
        err["flat"].append(np.full_like(true, last_tvt) - true)
        p_off, _ = run_pf(hw, tw, use_gr=False)
        p_on, _ = run_pf(hw, tw, use_gr=True)
        err["motion_off"].append(p_off - true)
        err["full_on"].append(p_on - true)

    def rmse(k):
        e = np.concatenate(err[k])
        return float(np.sqrt(np.mean(e ** 2)))

    print(f"=== 50-well subset (DIRECTION only; full-PF absolute is optimistic on subset, exp012) ===")
    print(f"  flat_persist          = {rmse('flat'):.3f}")
    print(f"  motion_only PF (GRoff)= {rmse('motion_off'):.3f}   <- pos乱歩のみ(尤度なし)")
    print(f"  full PF        (GRon) = {rmse('full_on'):.3f}   <- GR尤度+resampling")
    print(f"  --> GRの寄与(subset) = {rmse('motion_off') - rmse('full_on'):.1f} ft (GRoff→GRon)")
    print(f"  cf. flat→GRon          = {rmse('flat') - rmse('full_on'):.1f} ft (PFがpersistenceを上回る分)")


if __name__ == "__main__":
    main()

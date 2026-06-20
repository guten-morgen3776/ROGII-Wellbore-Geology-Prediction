"""
exp097 A1 — GR尤度の「多峰性/非一意性」を per-well で測り、PF発散と結びつくか検証。

「GRを合わせればTVTも揃う前提が崩れる」を3通りに分解して測る:
  (2) 多峰: 真TVTの近傍窓で、観測GRに一致するTVTが複数あるか
      - dominance = 最良ピーク / 2番目ピーク(=exp074の指標, 1に近い=非一意)
      - n_modes    = 窓内で ℓ>0.5*max の独立ピーク数
  (3) 誤誘導: 広域窓でGR尤度の最良一致が真TVTから外れているか
      - frac_argmax_far = |argmax_τ ℓ − 真TVT| > 5ft の評価点割合

これらを exp096 の frac_seed_div / pf_rmse と相関。
exp096の gr_match_oracle(真TVTでGR合うか=機序1)より、多峰/誤誘導の方が発散を説明するか?

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/ambiguity.py
"""
from __future__ import annotations
import sys, glob
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa

W_LOCAL = 20.0    # 真TVT近傍の多峰窓 ±ft
W_WIDE = 60.0     # 誤誘導をみる広域窓 ±ft
STEP = 0.5
MAXPTS = 400      # 1井あたり評価点をこの数までサブサンプル


def process(wid):
    try:
        hw, tw = pf.load_well(wid, "train")
    except Exception:
        return None
    md = hw["MD"].values.astype(float); z = hw["Z"].values.astype(float)
    tvt = hw["TVT"].values.astype(float); tin = hw["TVT_input"].values.astype(float)
    ev = np.isnan(tin); kn = ~ev & ~np.isnan(tvt); evv = ev & ~np.isnan(tvt)
    if evv.sum() < 3 or kn.sum() < 5:
        return None
    tw_s = tw.sort_values("TVT"); tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    tw_at_k = np.interp(tin[kn], tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(np.nan_to_num(hw["GR"].values[kn]) - tw_at_k), 10.0, 60.0))
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)

    idx = np.where(evv)[0]
    if len(idx) > MAXPTS:
        idx = idx[np.linspace(0, len(idx) - 1, MAXPTS).astype(int)]
    doms, nmodes, argmax_far = [], [], []
    gl = np.arange(-W_LOCAL, W_LOCAL + STEP, STEP)
    gw = np.arange(-W_WIDE, W_WIDE + STEP, STEP)
    for i in idx:
        y = gr_interp[i]; tt = tvt[i]
        # (2) 局所多峰
        tau = tt + gl
        lk = np.exp(-0.5 * ((y - np.interp(tau, tw_tvt, tw_gr)) / gs) ** 2)
        pk, props = find_peaks(lk, height=0.0)
        if len(pk) == 0:
            doms.append(10.0); nmodes.append(1);
        else:
            h = np.sort(props["peak_heights"])[::-1]
            mx = h[0]
            doms.append(float(mx / h[1]) if len(h) > 1 else 10.0)
            nmodes.append(int(np.sum(props["peak_heights"] > 0.5 * mx)))
        # (3) 誤誘導(広域)
        tauw = tt + gw
        lkw = np.exp(-0.5 * ((y - np.interp(tauw, tw_tvt, tw_gr)) / gs) ** 2)
        amax_tau = tauw[np.argmax(lkw)]
        argmax_far.append(abs(amax_tau - tt) > 5.0)
    return dict(wid=wid,
                dominance=float(np.median(doms)),
                dominance_mean=float(np.mean(doms)),
                frac_ambig=float(np.mean(np.array(doms) < 1.3)),
                n_modes=float(np.mean(nmodes)),
                frac_argmax_far=float(np.mean(argmax_far)),
                gs_a=gs)


def main():
    files = sorted(glob.glob(str(ROOT / "input/train/*__horizontal_well.csv")))
    wids = [Path(f).name.split("__")[0] for f in files]
    print(f"computing ambiguity for {len(wids)} wells (8 procs)...")
    with Pool(8) as pool:
        rows = [r for r in pool.map(process, wids) if r is not None]
    amb = pd.DataFrame(rows)
    amb.to_csv(ROOT / "EXP/exp097/ambiguity_metrics.csv", index=False)

    m = pd.read_csv(ROOT / "EXP/exp096/well_metrics.csv").merge(amb, on="wid")
    m.to_csv(ROOT / "EXP/exp097/merged.csv", index=False)
    print(f"merged {len(m)} wells\n")
    print("=== 多峰/誤誘導 指標は frac_seed_div(発散) / pf_rmse を説明するか (Spearman ρ) ===")
    print(f"{'metric':18s} {'ρ(frac_div)':>12s} {'ρ(pf_rmse)':>12s}")
    for p in ["dominance", "frac_ambig", "n_modes", "frac_argmax_far",
              "gr_match_oracle", "gs", "persist_rmse", "pos_range_eval", "pos_lin_resid"]:
        r1 = stats.spearmanr(m[p], m.frac_seed_div).statistic
        r2 = stats.spearmanr(m[p], m.pf_rmse).statistic
        print(f"{p:18s} {r1:>+12.3f} {r2:>+12.3f}")
    # dominance は小さいほど曖昧→発散と負相関のはず。frac_ambig/n_modes/frac_argmax_far は正相関のはず。
    print("\n=== 多峰指標 vs 難易度(交絡): 発散への偏相関(persist制御) ===")
    def partial(a, ctrl, y):
        ra = m[a].values - np.polyval(np.polyfit(m[ctrl], m[a], 1), m[ctrl])
        ry = m[y].values - np.polyval(np.polyfit(m[ctrl], m[y], 1), m[ctrl])
        return stats.spearmanr(ra, ry).statistic
    for p in ["frac_ambig", "n_modes", "frac_argmax_far", "dominance"]:
        print(f"  partial ρ({p} , frac_seed_div | persist_rmse) = {partial(p,'persist_rmse','frac_seed_div'):+.3f}")
    print("\nsaved ambiguity_metrics.csv, merged.csv")


if __name__ == "__main__":
    main()

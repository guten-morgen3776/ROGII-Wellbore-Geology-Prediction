"""
exp097 ミクロ一般性 — micro.pyの機序が2井の偶然でなく一般的かを確認。
 発散: onset直前まで追従(base_err小)→ onsetが resample と一致するか、jump幅。
 過剰移動: 平井で onset 直前にGR急変(excursion)が一致するか、その後 pred が居座る(復元しない)か。
実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/onset_generality.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp097"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
from micro import setup, run, find_onset  # noqa


def div_well(wid):
    try:
        S = setup(wid)
    except Exception:
        return None
    true = S["tvt_true"]; n = len(true)
    best = None
    for s in range(6):
        r = run(S, s, N=400)
        fe = np.abs(r["pred"] - true)[int(0.8 * n):].mean()
        if best is None or fe > best[0]:
            best = (fe, s, r)
    fe, s, r = best
    if fe < 15:  # この井はどのseedも発散せず
        return dict(wid=wid, diverged=0)
    err = np.abs(r["pred"] - true)
    t0, base, thr = find_onset(err)
    # onset直前まで追従?
    tracked = base < 5.0
    # onset±3 に resample?
    resamp_at = r["resamp"][max(0, t0 - 3):t0 + 4].sum() > 0
    # jump幅(onset前30 vs onset後60 の予測差)
    jump = abs(np.mean(r["pred"][t0 + 10:t0 + 70]) - np.mean(r["pred"][max(0, t0 - 40):t0]))
    return dict(wid=wid, diverged=1, tracked_before=int(tracked), resamp_at_onset=int(resamp_at),
                onset_frac=t0 / n, jump=jump, base_err=base)


def over_well(wid):
    try:
        S = setup(wid)
    except Exception:
        return None
    true = S["tvt_true"]; n = len(true); last = S["last_tvt"]
    r = run(S, 0, N=400)
    err = np.abs(r["pred"] - true)
    if err[int(0.5 * n):].mean() < 6:  # 過剰移動してない
        return dict(wid=wid, overmoved=0)
    t0, base, thr = find_onset(err)
    gr = S["gr_v"]
    base_step = np.median(np.abs(np.diff(gr)))  # 典型GR1ステップ変化
    # onset直前窓[t0-30,t0]のGR振れ幅
    a = max(0, t0 - 30)
    gr_exc = (gr[a:t0 + 1].max() - gr[a:t0 + 1].min())
    gr_exc_ratio = gr_exc / (np.std(gr) + 1e-9)
    # onset後 predは居座るか(復元しない): onset+10..50 と +80..150 の|err|比
    after1 = err[t0 + 10:t0 + 50].mean()
    after2 = err[t0 + 80:min(n, t0 + 150)].mean() if t0 + 80 < n else after1
    persists = after2 >= 0.7 * after1
    return dict(wid=wid, overmoved=1, onset_frac=t0 / n, gr_excursion=gr_exc,
                gr_exc_ratio=gr_exc_ratio, persists=int(persists), dev_after=after1)


def main():
    m = pd.read_csv(ROOT / "EXP/exp096/well_metrics.csv")
    dv = m[(m.frac_seed_div >= 0.2) & (m.frac_seed_div <= 0.95)].nlargest(60, "pf_rmse").wid.tolist()
    ez = pd.read_csv(ROOT / "EXP/exp097/easy_overmove.csv")
    ov = ez[(ez.grp == "easy") & (ez.overmove > 1.8)].nlargest(60, "rmse_base").wid.tolist()

    print(f"発散一般性: {len(dv)}井 ...")
    with Pool(8) as p:
        dr = pd.DataFrame([x for x in p.map(div_well, dv) if x is not None])
    d = dr[dr.diverged == 1]
    print(f"  発散seedあり {len(d)}/{len(dr)}井")
    print(f"  onset直前まで追従(base_err<5): {100*d.tracked_before.mean():.0f}%  (median base_err={d.base_err.median():.1f}ft)")
    print(f"  onset±3にresample一致: {100*d.resamp_at_onset.mean():.0f}%  (PF常時resampるので参考)")
    print(f"  onset時のjump幅 median={d.jump.median():.1f}ft  onset位置 median={d.onset_frac.median():.2f}(評価ゾーン相対)")

    print(f"\n過剰移動一般性: {len(ov)}井 ...")
    with Pool(8) as p:
        orr = pd.DataFrame([x for x in p.map(over_well, ov) if x is not None])
    o = orr[orr.overmoved == 1]
    print(f"  過剰移動あり {len(o)}/{len(orr)}井")
    print(f"  onset直前30stepのGR振れ / 全GR std 比 median={o.gr_exc_ratio.median():.2f}  (>1=平均以上のGR急変が先行)")
    print(f"  乖離が居座る(復元しない)割合: {100*o.persists.mean():.0f}%")
    print(f"  onset位置 median={o.onset_frac.median():.2f}")
    dr.to_csv(ROOT / "EXP/exp097/onset_div.csv", index=False)
    orr.to_csv(ROOT / "EXP/exp097/onset_over.csv", index=False)
    print("\nsaved onset_div.csv, onset_over.csv")


if __name__ == "__main__":
    main()

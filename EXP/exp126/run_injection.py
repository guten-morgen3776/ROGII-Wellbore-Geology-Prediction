"""
exp126 step2 — counterfactual oracle injection sweep。

big-miss 井について、onset を基準に複数のstepで「真の pos・真の局所dip」を粒子の一部に注入し
(=ビーム探索で真パスを残した状況の上界)、以降は通常PF(GRのみ・追加チートなし)で追従するか検証。
各 offset×seed で「終端で真へ戻れたか(recover)」を判定し、per-well で
  recover_at_onset / 戻れる最早offset(必要リードMD) / before-PONRで戻れるか / 一度も戻れない
を分類。注入step での mindist も記録(真が雲内なら oracle 注入でなく『既存の近傍モードを残す』だけで足りる)。

CLI: python run_injection.py --wells a,b,c --out path.jsonl
     python run_injection.py --topn 60 --out path.jsonl   (div_wells.csv 上位N)
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_track as T  # noqa: E402

OUT = ROOT / "EXP" / "exp126"
OFFSETS = [-800, -400, -200, -100, 0, 100, 250, 500]   # onset 基準 step offset
SEEDS = [0, 1, 2]
NPART = 1000
FRAC = 0.4
TAIL = 0.10          # 終端 10% で評価
G_RECOVER = 8.0      # 終端平均 gap がこれ以下なら recover


def recovered(r):
    n = r["n"]; t0 = int(n * (1 - TAIL))
    return float(np.mean(r["gap"][t0:])) <= G_RECOVER and r["gap"][-1] <= G_RECOVER + 2


def analyze_well(wid):
    S = T.setup(wid)
    if S is None:
        return None
    base = T.run_track(S, seed=0, n_part=NPART)
    d = T.detect(base)
    if d is None:
        return None
    onset, ponr, n = d["onset"], d["ponr"], d["n"]
    offs = {}
    for off in OFFSETS:
        st = onset + off
        if st < 3 or st >= n - 30:
            continue
        recs = []
        for sd in SEEDS:
            r = T.run_track(S, seed=sd, n_part=NPART, inject_step=st, inject_frac=FRAC)
            recs.append(recovered(r))
        offs[off] = dict(step=st, off_md=float(S["md_v"][st] - S["md_v"][onset]),
                         rec_rate=float(np.mean(recs)),
                         mindist=float(base["mindist"][st]),
                         before_ponr=bool(st <= ponr))
    # 分類
    def rr(o): return offs.get(o, {}).get("rec_rate", np.nan)
    rec_onset = offs.get(0, {}).get("rec_rate", 0.0)
    pre = [o for o in OFFSETS if o <= 0 and o in offs and offs[o]["rec_rate"] >= 0.5]
    btwn = [o for o in OFFSETS if 0 < o and o in offs and offs[o]["before_ponr"] and offs[o]["rec_rate"] >= 0.5]
    any_pre_ponr = [o for o in OFFSETS if o in offs and offs[o]["before_ponr"] and offs[o]["rec_rate"] >= 0.5]
    earliest = min(pre) if pre else None
    return dict(wid=wid, n=n, onset=onset, ponr=ponr, baseline_rmse=d["rmse"],
                lead_md=d["lead_md"], mindist_onset=d["mindist_onset"],
                rec_at_onset=rec_onset,
                rescuable_at_or_before_onset=bool(len(pre) > 0),
                rescuable_before_ponr=bool(len(any_pre_ponr) > 0),
                earliest_recover_off=earliest,
                earliest_recover_lead_md=(float(offs[earliest]["off_md"]) if earliest is not None else None),
                mindist_at_earliest=(float(offs[earliest]["mindist"]) if earliest is not None else None),
                offs=offs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", default="")
    ap.add_argument("--topn", type=int, default=0)
    ap.add_argument("--out", default=str(OUT / "injection_results.jsonl"))
    a = ap.parse_args()
    if a.wells:
        wells = a.wells.split(",")
    else:
        df = pd.read_csv(OUT / "div_wells.csv")
        wells = df.sort_values("rmse", ascending=False).head(a.topn or len(df)).wid.tolist()
    out = Path(a.out)
    with out.open("w") as f:
        for i, wid in enumerate(wells):
            try:
                res = analyze_well(wid)
            except Exception as e:
                res = dict(wid=wid, error=str(e))
            if res:
                f.write(json.dumps(res) + "\n"); f.flush()
            _r = res or {}
            print(f"[{i+1}/{len(wells)}] {wid} "
                  f"rec_onset={_r.get('rec_at_onset')} pre={_r.get('rescuable_at_or_before_onset')}",
                  file=sys.stderr)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

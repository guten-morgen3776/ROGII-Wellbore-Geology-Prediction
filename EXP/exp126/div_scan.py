"""
exp126 step1 — 773井 単一seed PF を回し、大外し(big-miss)坑井と発散 onset/PONR を検出。
各 big-miss 井について「onset で真は雲に在るか(mindist)」「真が雲を離れるのは onset/PONR から見て何ft後か」
= 物理的な到達可能性(戻れなくなる前に正解パスが在ったか)を集計。

出力: EXP/exp126/div_wells.csv (big-miss 井 + 指標) , コンソールに集計。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
import pf_track as T  # noqa: E402

OUT = ROOT / "EXP" / "exp126"
NPART = 800


def main():
    wells = pf.list_train_wells()
    rows = []
    allrmse = []
    for k, wid in enumerate(wells):
        S = T.setup(wid)
        if S is None:
            continue
        r = T.run_track(S, seed=0, n_part=NPART)
        rm = float(np.sqrt(np.mean(r["err"] ** 2)))
        allrmse.append(rm)
        d = T.detect(r)
        if d is None:
            continue
        d["wid"] = wid
        rows.append(d)
        if (k + 1) % 100 == 0:
            print(f"...{k+1}/{len(wells)}  bigmiss so far={len(rows)}", file=sys.stderr)

    df = pd.DataFrame(rows).sort_values("rmse", ascending=False).reset_index(drop=True)
    df.to_csv(OUT / "div_wells.csv", index=False)
    allrmse = np.array(allrmse)
    print(f"\n773井 単一seed(seed0,{NPART}粒子) RMSE: pooled-mean {allrmse.mean():.2f}  "
          f"median {np.median(allrmse):.2f}  >15ft={int((allrmse>15).sum())}井  >25ft={int((allrmse>25).sum())}井")
    print(f"big-miss 検出(maxgap>=20 かつ onset以降平均gap>5) = {len(df)} 井")
    print(f"\n=== 物理的到達可能性の集計(big-miss {len(df)}井) ===")
    print(f"onset の MD位置(評価ゾーン比) 中央 {df.onset_frac.median():.2f}")
    print(f"onset で真が雲内(mindist<=3ft)の井 = {(df.mindist_onset<=3).mean()*100:.0f}%  "
          f"(mindist_onset 中央 {df.mindist_onset.median():.2f}ft)")
    print(f"PONR で真が雲内(mindist<=3ft)の井 = {(df.mindist_ponr<=3).mean()*100:.0f}%  "
          f"(mindist_ponr 中央 {df.mindist_ponr.median():.2f}ft)")
    print(f"onset→PONR の物理リードMD 中央 {df.lead_md.median():.0f}ft  "
          f"(onset→真が雲を離れるMD 中央 {df.leave_minus_onset_md.median():.0f}ft)")
    print(f"\n=== 上位20 big-miss ===")
    cols = ["wid", "n", "rmse", "maxgap", "onset", "onset_frac", "ponr_frac",
            "lead_md", "leave_minus_onset_md", "mindist_onset", "mindist_ponr"]
    print(df[cols].head(20).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

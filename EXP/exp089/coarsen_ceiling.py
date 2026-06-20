#!/usr/bin/env python
"""exp089 — グリッド粗化の天井(モデル非依存)。

真TVTを予測グリッド(stride)に粗化(block-mean)→1ft評価行へ線形補間で戻す。
この『オラクル往復』で残る誤差 = どんなモデルでも回収不能な上限(高周波 wander の損失)。
stride別に pooled RMSE_floor を出し、corr=0.22 の犯人が粗化かを判定する。

判定: RMSE_floor(stride6) が within床(9.04)や signal天井に対して小さければ粗化は無実。
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
import seq_data as SD

TRAIN = SD.ROOT / "input" / "train"


def main(n_stat=350):
    case2grp = SD.load_groups_csv()
    cases = sorted(p.name.replace("__horizontal_well.csv", "")
                   for p in TRAIN.glob("*__horizontal_well.csv"))
    cases = [c for c in cases if c in case2grp]
    step = max(1, len(cases) // n_stat)
    cases = cases[::step]

    strides = [1, 2, 4, 6, 8, 12, 20]
    # 1ft 真値(eval) と 井内 wander 分散の基準を先に集める
    base = []
    for c in cases:
        s = SD.load_seq(c, TRAIN, stride=1)
        if s is None:
            continue
        et = s["eval_true"]
        base.append(dict(case=c, et=et, ps=s["tvt_ps"]))
    wander_resid = np.concatenate([b["et"] - b["et"].mean() for b in base])  # 井内wander(平均除去)
    wander_rms = float(np.sqrt(np.mean(wander_resid ** 2)))
    persist_resid = np.concatenate([b["et"] - b["ps"] for b in base])         # persistence誤差
    persist_rms = float(np.sqrt(np.mean(persist_resid ** 2)))
    print(f"[ref] n={len(base)}  within-wander RMS(平均除去)={wander_rms:.3f}ft  "
          f"persistence RMS(PS基準)={persist_rms:.3f}ft  (= flat の理論)")
    print(f"[ref] 参考床: within(真平均flat)=9.04  level+slope=6.70  (memory)")

    print("\nstride | RMSE_floor | %within(9.04) | %wander_RMS | retain wander var | ~受容野ft(8blk)")
    for S in strides:
        recon_resid, ret_num, ret_den = [], 0.0, 0.0
        for c in cases:
            s = SD.load_seq(c, TRAIN, stride=S)
            if s is None:
                continue
            tvt_coarse = s["tvt_rel_c"] * SD.TVT_SCALE + s["tvt_ps"]   # 粗化した真TVT
            recon = np.interp(s["eval_md"], s["md_c"], tvt_coarse)      # 1ftへ補間で戻す
            et = s["eval_true"]
            recon_resid.append(et - recon)                              # 粗化で失った成分
            # 保持された wander 分散: var(recon の井内変動) / var(真の井内変動)
            ret_num += np.sum((recon - recon.mean()) ** 2)
            ret_den += np.sum((et - et.mean()) ** 2)
        r = np.concatenate(recon_resid)
        floor = float(np.sqrt(np.mean(r ** 2)))
        retain = ret_num / ret_den
        print(f"{S:5d}  |   {floor:6.3f}  |    {100*floor/9.04:5.1f}%    |   "
              f"{100*floor/wander_rms:5.1f}%   |      {retain:5.3f}       |   ~{S*1021}ft")


if __name__ == "__main__":
    main()

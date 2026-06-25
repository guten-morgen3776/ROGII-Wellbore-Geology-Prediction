"""
exp128 step1 — 各井で K本のPF候補経路(seed-beam)を生成し、選択価値関数用の素材を保存。

各候補は ΔTVT(PSアンカーからの偏差)空間(arms.npz の target/uk/hgb と同空間)。
保存:
  per-well npz (scratchpad): cand(K,n) float32, gr_ll(K), uk(n), hgb(n), e116(n), target(n)
  feature table parquet: 候補ごと1行 = wid/fold/seed/gr_ll/agree_{uk,hgb,med}/smooth/excursion/
                         persist_dev/width/rmse_truth(label)
価値関数は「経路内尤度でなく独立予測器(uk/hgb)との一致」で真経路を選ぶ、を検証するため。
"""
import sys, glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
SCRATCH = Path("/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/"
               "f7f322c1-b2dc-4df5-a62d-b9a4d8e3cdbf/scratchpad/exp128_cand")
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "EXP" / "exp127"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_track as T  # noqa: E402
import beam as B  # noqa: E402

OUT = ROOT / "EXP" / "exp128"
K, NPART = 16, 200


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    arm = np.load(ROOT / "EXP" / "exp124" / "arms.npz", allow_pickle=True)
    well = arm["well"]
    idx_by_well = {}
    # 連続ブロック前提でなく安全に boolean
    uniq = pd.unique(well)
    armtab = dict(uk=arm["uk"], hgb=arm["hgb"], e116=arm["e116"], target=arm["target"], fold=arm["fold"])
    rows = []
    done = 0
    for wid in uniq:
        m = well == wid
        n_arm = int(m.sum())
        S = T.setup(wid)
        if S is None or S["n"] != n_arm:
            continue
        uk, hgb, e116, tgt = armtab["uk"][m], armtab["hgb"][m], armtab["e116"][m], armtab["target"][m]
        fold = int(armtab["fold"][m][0])
        R = B.run_seeds(S, n_seeds=K, n_part=NPART)
        last = S["last_tvt"]
        cand = (R["pred_s"] - last).astype(np.float32)   # (K,n) ΔTVT
        gr_ll = R["ll"]
        med_ext = np.median(np.stack([uk, hgb]), axis=0)
        np.savez(SCRATCH / f"{wid}.npz", cand=cand, gr_ll=gr_ll.astype(np.float32),
                 uk=uk.astype(np.float32), hgb=hgb.astype(np.float32),
                 e116=e116.astype(np.float32), target=tgt.astype(np.float32), fold=fold)
        f = R["feats"]
        for s in range(K):
            c = cand[s].astype(np.float64)
            rows.append(dict(
                wid=wid, fold=fold, seed=s, gr_ll=float(gr_ll[s]),
                agree_uk=float(np.sqrt(((c - uk) ** 2).mean())),
                agree_hgb=float(np.sqrt(((c - hgb) ** 2).mean())),
                agree_med=float(np.sqrt(((c - med_ext) ** 2).mean())),
                smooth=float(f["smooth"][s]), excursion=float(f["excursion"][s]),
                persist_dev=float(f["persist_dev"][s]), width=float(f["width"][s]),
                rmse_truth=float(np.sqrt(((c - tgt) ** 2).mean())),
            ))
        done += 1
        if done % 100 == 0:
            print(f"...{done}", file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "cand_feats.parquet")
    print(f"wells={done}  candidate rows={len(df)}  saved to {SCRATCH}")


if __name__ == "__main__":
    main()

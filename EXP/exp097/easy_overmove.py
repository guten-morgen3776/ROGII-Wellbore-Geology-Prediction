"""
exp097 A3 — 易しい井での「過剰移動」は GR追従(spurious movement)が原因か momentum か。

易しい井(persist_rmse 下位)で:
  (1) 過剰移動: PF予測の persistence からの移動量 vs 真の移動量(over-move ratio)
  (2) GR追従テスト: GR強度を弱める(gs_mult↑)と易井RMSEが下がるか。
       gs_mult ∞ 相当(use_gr=False)は運動only=破綻なので、gs_mult={1,2,4,8} の sweet spot を見る。
       下がる=GR追従(spurious)が主因 / 変わらない=momentum/dip が主因。
  (3) persistへの縮約 w*: pred*w+persist*(1-w) の最適 w(易井で w<1 なら過剰移動の裏付け+対策)。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/easy_overmove.py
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
import pf_core as pf  # noqa
from pf_variants import ensemble  # noqa

GS_MULTS = [1.0, 2.0, 4.0, 8.0]


def work(wid):
    hw, tw = pf.load_well(wid, "train")
    base = ensemble(hw, tw, 300, 32, gs_mult=1.0)
    if base is None:
        return None
    true = base["true"]; last = base["last_tvt"]
    pred = base["ens"]
    move_pred = float(np.sqrt(np.mean((pred - last) ** 2)))   # PFがpersistから動いた量
    move_true = float(np.sqrt(np.mean((true - last) ** 2)))   # 真の移動量
    out = dict(wid=wid, move_pred=move_pred, move_true=move_true,
               overmove=move_pred / max(move_true, 0.1),
               rmse_base=base["ens_rmse"],
               rmse_persist=float(np.sqrt(np.mean((last - true) ** 2))))
    # GR強度sweep
    for g in GS_MULTS:
        r = ensemble(hw, tw, 300, 32, gs_mult=g)
        out[f"rmse_gs{g:g}"] = r["ens_rmse"]
    # persist縮約の最適w(この井単体, 0..1)
    ws = np.linspace(0, 1, 21)
    errs = [np.sqrt(np.mean(((w * pred + (1 - w) * last) - true) ** 2)) for w in ws]
    out["w_star"] = float(ws[int(np.argmin(errs))])
    return out


def main():
    m = pd.read_csv(ROOT / "EXP/exp096/well_metrics.csv")
    easy = m.nsmallest(155, "persist_rmse")   # 易しい井 ~下位2割
    hard = m.nlargest(155, "persist_rmse")
    sel = pd.concat([easy.assign(grp="easy"), hard.assign(grp="hard")])[["wid", "grp", "persist_rmse"]]
    print(f"running PF (gs sweep) on {len(sel)} wells ...")
    with Pool(8) as pool:
        rows = [r for r in pool.map(work, sel.wid.tolist()) if r is not None]
    df = pd.DataFrame(rows).merge(sel, on="wid")
    df.to_csv(ROOT / "EXP/exp097/easy_overmove.csv", index=False)

    def rms(sub, c):
        return float(np.sqrt(np.mean(sub[c] ** 2)))
    for grp in ["easy", "hard"]:
        s = df[df.grp == grp]
        print(f"\n=== {grp} 井 (N={len(s)}, median persist={s.persist_rmse.median():.1f}) ===")
        print(f"  over-move ratio (move_pred/move_true) median = {s.overmove.median():.2f}")
        print(f"  RMSE: persist={rms(s,'rmse_persist'):.2f}  base(gs1)={rms(s,'rmse_base'):.2f}  "
              + "  ".join([f"gs{g:g}={rms(s,f'rmse_gs{g:g}'):.2f}" for g in GS_MULTS]))
        print(f"  最適縮約 w* median = {s.w_star.median():.2f}  (1=PFそのまま, 0=persist)")
    print("\nsaved easy_overmove.csv")


if __name__ == "__main__":
    main()

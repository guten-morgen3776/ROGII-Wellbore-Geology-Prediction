"""
exp127 — keep/select 可行性の実装非依存な検証 + leak-free 予測可能性の特徴量。

exp126 で rescuable ラベルが付いた big-miss 井について、各井で:
  [Part B-keep]   発散後の各stepで、真TVT近傍(±BAND)のGR尤度局所モードを列挙し
                  「真の rank」(尤度順位)を測る。rank=1=真が最強モード(MAP追従可)、
                  rank=2,3=真は競合モード(beamで残せるが尤度選択は外す)、真が低尤度=GR選好で残せない。
  [Part B-select] seed-ensemble(=各seed が候補経路)で best-of-K(保持の天井) vs 各 leak-free 選択器。
  [Part A]        leak-free 特徴(GR競合のdominance / 雲幅 / loglik 等)を onset で記録 → rescuable 予測用。

出力: EXP/exp127/keepsel.csv
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "EXP" / "exp127"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_track as T  # noqa: E402
import beam as B  # noqa: E402

OUT = ROOT / "EXP" / "exp127"
BAND = 25.0       # 真の近傍でモードを探す帯(ft)
WIN = 400         # onset から見る窓(step)


def labels():
    lab = {}
    for f in glob.glob(str(ROOT / "EXP" / "exp126" / "inj_part_*.jsonl")):
        for ln in open(f):
            ln = ln.strip()
            if not ln:
                continue
            d = json.loads(ln)
            if "error" in d:
                continue
            lab[d["wid"]] = dict(rec_at_onset=d.get("rec_at_onset", 0.0),
                                 rescuable=bool(d.get("rescuable_before_ponr", False)),
                                 baseline_rmse=d.get("baseline_rmse"))
    return lab


def gr_modes(grid, lik):
    """局所最大の index。"""
    m = (lik[1:-1] >= lik[:-2]) & (lik[1:-1] >= lik[2:]) & (lik[1:-1] > 1e-6)
    return np.where(m)[0] + 1


def truth_rank(S, step):
    """真TVT近傍±BANDのGRモードを尤度順に並べ、真モードの rank と dominance を返す。"""
    gr, z, true = S["gr_v"][step], S["z_v"][step], S["tvt_true"][step]
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    grid = np.linspace(true - BAND, true + BAND, 300)
    eg = np.interp(grid, tw_tvt, tw_gr)
    lik = np.exp(-0.5 * ((gr - eg) / gs) ** 2)
    mi = gr_modes(grid, lik)
    if len(mi) == 0:
        return 99, 1.0, 0.0
    mode_tvt = grid[mi]; mode_lik = lik[mi]
    j = np.argmin(np.abs(mode_tvt - true))     # 真に最も近いモード
    lik_true = mode_lik[j]
    rank = int((mode_lik > lik_true + 1e-9).sum() + 1)
    best = mode_lik.max()
    dominance = float(best / max(lik_true, 1e-6))   # 最強モード/真モード(>1=真は劣勢)
    return rank, dominance, float(lik_true)


def main():
    lab = labels()
    wids = list(lab.keys())
    rows = []
    for k, wid in enumerate(wids):
        S = T.setup(wid)
        if S is None:
            continue
        base = T.run_track(S, seed=0, n_part=800)
        d = T.detect(base)
        if d is None:
            continue
        onset, ponr, n = d["onset"], d["ponr"], d["n"]
        # --- Part B-keep: 真の GR-mode rank(onset..onset+WIN, ただし<=ponr) ---
        steps = range(onset, min(onset + WIN, ponr, n))
        ranks, doms = [], []
        for st in steps:
            r, dom, _ = truth_rank(S, st)
            ranks.append(r); doms.append(dom)
        ranks = np.array(ranks) if ranks else np.array([99])
        doms = np.array(doms) if doms else np.array([1.0])
        # --- Part B-select: seed-beam ---
        Rs = B.run_seeds(S, n_seeds=16, n_part=200)
        t = Rs["tvt_true"]
        seed_rmse = np.sqrt(((Rs["pred_s"] - t) ** 2).mean(1))
        sel = B.selectors(Rs)
        sel_rmse = {f"sel_{kk}": B.rmse(v, t) for kk, v in sel.items()}
        row = dict(wid=wid, n=n, onset=onset, ponr=ponr,
                   rescuable=lab[wid]["rescuable"], rec_at_onset=lab[wid]["rec_at_onset"],
                   baseline_rmse=d["rmse"],
                   # keep
                   frac_rank1=float((ranks == 1).mean()), frac_rankle3=float((ranks <= 3).mean()),
                   frac_truth_mode=float((ranks < 99).mean()), med_rank=float(np.median(ranks)),
                   med_dominance=float(np.median(doms)),
                   # select
                   bestK_seed=float(seed_rmse.min()), worstK_seed=float(seed_rmse.max()),
                   med_seed=float(np.median(seed_rmse)),
                   **sel_rmse)
        rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"...{k+1}/{len(wids)}", file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "keepsel.csv", index=False)
    print(f"N={len(df)}  rescuable={df.rescuable.sum()} / not={(~df.rescuable).sum()}")

    # ---- 集計 ----
    def agg(sub, nm):
        print(f"\n[{nm}] N={len(sub)}")
        print(f"  keep: 真がtop-1 GRモードのstep割合 中央={sub.frac_rank1.median():.2f}  "
              f"top-3割合 中央={sub.frac_rankle3.median():.2f}  真モード存在 中央={sub.frac_truth_mode.median():.2f}  "
              f"med_rank 中央={sub.med_rank.median():.1f}")
        sels = [c for c in df.columns if c.startswith("sel_")]
        best_sel = sub[sels].mean().sort_values()
        print(f"  select(pooled mean RMSE): bestK={sub.bestK_seed.mean():.1f}  "
              + "  ".join(f"{s[4:]}={sub[s].mean():.1f}" for s in best_sel.index[:4]))
    agg(df, "ALL big-miss")
    agg(df[df.rescuable], "rescuable")
    agg(df[~df.rescuable], "NOT rescuable (GR-pref)")


if __name__ == "__main__":
    main()

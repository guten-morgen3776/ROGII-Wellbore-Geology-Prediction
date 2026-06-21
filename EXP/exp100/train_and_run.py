"""
exp100 — dip補正HGBを学習し、学習済み補正器で逐次PFを回して standalone honest RMSE を測る。

1) round0_feats.parquet(live特徴+target_dip) を exp075幾何50特徴と[well,step]結合。
2) FULL_FEATS = geom50 + LIVE12 を HGB で target_dip 回帰、well単位GroupKFold(5)。OOF dip R²。
3) 各井=その井を除いたfoldモデルを corrector に run_filter(GRオン/オフ)を再帰実行。pooled standalone RMSE。
   比較: flat15.91 / 正準GR-PF(8seed) / exp075 d_sub1 10.41。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp100/train_and_run.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp100"))
import pf_lib as L  # noqa
N_FOLDS = 5
MODELS_DIR = ROOT / "EXP/exp100/_models"

# worker globals (Pool initializer で読む)
_G = {}


def hgb():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20, random_state=0)


def init_worker(geom_cols):
    _G["models"] = [joblib.load(MODELS_DIR / f"fold{f}.joblib") for f in range(N_FOLDS)]
    _G["geom_cols"] = geom_cols


# dip補正の強さスイープ。(tag, gr_on, alpha)。alpha=0 の GR-PF は round0 の pred_grpf を再利用。
RUN_CFG = [("gron_a01", True, 0.01), ("gron_a05", True, 0.05), ("gron_a2", True, 0.2),
           ("gron_a1", True, 1.0), ("groff_a05", False, 0.05), ("groff_a1", False, 1.0)]


def run_worker(args):
    wid, fold, geom = args                       # geom: (n,50) float in geom_cols order
    S = L.load_setup(wid)
    if S is None or S["n"] != len(geom):
        return None
    model = _G["models"][fold]
    corrector = lambda X2d: float(model.predict(X2d)[0])
    true = S["tvt_true"]; ok = np.isfinite(true)
    out = {"wid": wid, "n": int(ok.sum())}
    out["sse_flat"] = float(np.sum((S["last_tvt"] - true[ok]) ** 2))
    for tag, gr_on, alpha in RUN_CFG:
        p = L.run_filter(S, geom=geom, corrector=corrector, gr_on=gr_on, alpha=alpha)["pred"]
        out[f"sse_{tag}"] = float(np.sum((p[ok] - true[ok]) ** 2))
    return out


def main():
    r0 = pd.read_parquet(ROOT / "EXP/exp100/round0_feats.parquet")
    r0["step"] = r0.groupby("well", sort=False).cumcount()
    g = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet").to_pandas()
    g["step"] = g.groupby("well", sort=False).cumcount()
    geom_cols = [c for c in g.columns if c not in ("well", "id", "target", "last_known_tvt", "step")]
    df = r0.merge(g[["well", "step"] + geom_cols], on=["well", "step"], how="inner")
    print(f"merged rows={len(df)} wells={df['well'].nunique()} geom={len(geom_cols)} live={len(L.LIVE_NAMES)}")

    FULL = geom_cols + L.LIVE_NAMES                 # ★pf_lib の concat(geom, live) と同順
    X = df[FULL].values.astype(np.float32)
    y = df["target_dip"].values.astype(np.float64)
    groups = df["well"].values

    # GroupKFold: foldモデル学習(OOF)+ well->fold
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(df))
    well_fold = {}
    MODELS_DIR.mkdir(exist_ok=True)
    for f, (tr, va) in enumerate(gkf.split(X, y, groups)):
        m = hgb().fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
        joblib.dump(m, MODELS_DIR / f"fold{f}.joblib")
        for w in np.unique(groups[va]):
            well_fold[w] = f
    ss_res = np.sum((y - oof) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
    print(f"[dip補正OOF] R²(target_dip)={1 - ss_res/ss_tot:.4f}  "
          f"corr={np.corrcoef(oof, y)[0,1]:.4f}  (低い=dip補正を当てられない)")

    # 各井: geomマトリクス(FULL順のgeom部) + fold
    geom_by_well = {w: gg[geom_cols].values.astype(np.float32) for w, gg in df.groupby("well", sort=False)}
    args = [(w, well_fold[w], geom_by_well[w]) for w in geom_by_well]
    print(f"running learned-dip PF on {len(args)} wells (GRオン/オフ), 8 procs ...")
    with Pool(8, initializer=init_worker, initargs=(geom_cols,)) as p:
        rows = [r for r in p.map(run_worker, args) if r is not None]
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "EXP/exp100/learned_dip_well.csv", index=False)

    def pooled(c): return float(np.sqrt(R[c].sum() / R["n"].sum()))
    # GR-PF(8seed) 参考は round0 の pred_grpf から
    okm = df["true_tvt"].notna()
    grpf = float(np.sqrt(np.mean((df.loc[okm, "pred_grpf"] - df.loc[okm, "true_tvt"]).values ** 2)))
    print(f"\nwells={len(R)}")
    print(f"[SANITY] flat = {pooled('sse_flat'):.4f} (=15.9099?)")
    print(f"--- standalone honest RMSE (dip補正PF, αスイープ) ---")
    print(f"  flat                          = 15.9099")
    print(f"  正準GR-PF(8seed,=α0 gr_on)     = {grpf:.4f}")
    print(f"  exp075 d_sub1(参考)            = 10.41")
    for tag, gr_on, alpha in RUN_CFG:
        print(f"  GR{'オン' if gr_on else 'オフ'} α={alpha:<5} = {pooled('sse_'+tag):.4f}")
    print("saved learned_dip_well.csv")


if __name__ == "__main__":
    main()

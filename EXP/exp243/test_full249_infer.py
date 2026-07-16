#!/usr/bin/env python3
"""exp243: full249 の TEST 推論セルのロジックをローカル input/test(3井)で検証。
NB に載せる前に「特徴build(is_train=False) + 5モデル平均 drift + tvt 変換」が通ることを確認。
input/test の3井 = train 先頭3井なので、train OOF の drift と近い値になるはず(検算)。"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
FULL249_DIR = REPO / "yiyu_" / "full249"
COMP_DIR = REPO / "input"

# --- manifest と同一の env(import 前に設定) ---
os.environ.update({
    "MODE": "infer", "DATA_DIR": str(COMP_DIR), "N_JOBS": "4",
    "LIKPF_MSEED": "8", "MULTISCALE": "0", "POSTERIOR": "0", "DIPFUSE": "0", "TRAJ": "0",
    "LINMDZ": "0", "GRFEATS2": "0", "PMF": "1", "REPSECTION": "0", "SELFCORR": "0",
    "GEOSPECTRUM": "0", "RATEFEAT": "0", "DETERMINISTIC": "0", "EVALCAL": "0",
    "GLOBALDECODE": "0", "GEOPEARSON": "0", "NMODES": "3", "MODESK": "1", "MODECONF": "1",
    "PNS": "48", "PNP": "400",
})
os.environ.pop("SMOKE_WELLS", None)
sys.path.insert(0, str(FULL249_DIR))
import public_xgb_train19_source as pub  # noqa: E402
import lightgbm as lgb  # noqa: E402

t0 = time.time()
si, dfield = pub._build_imputers(t0)
print(f"[imputers] {time.time()-t0:.1f}s", flush=True)
df_test = pub._build_full(Path(COMP_DIR) / "test", False, si, dfield, t0, "test")   # is_train=False
print(f"[test feats] {df_test.shape}  cols_has_last_tvt={'last_tvt' in df_test.columns}", flush=True)

feats = json.load(open(FULL249_DIR / "feature_columns.json"))
X = df_test[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
boosters = [lgb.Booster(model_file=str(FULL249_DIR / "models" / f"fold{k}.txt")) for k in range(1, 6)]
preds = np.mean([b.predict(X[b.feature_name()].to_numpy(np.float32)) for b in boosters], axis=0)
tvt_full249 = df_test["last_tvt"].to_numpy(np.float64) + preds
full249_df = pd.DataFrame({"id": df_test["id"].values, "tvt_full249": tvt_full249})

print(f"\n[full249_df] {full249_df.shape}")
print(f"  drift mean/std: {preds.mean():+.3f} / {preds.std():.3f}")
print(f"  tvt mean/std:   {tvt_full249.mean():.1f} / {tvt_full249.std():.1f}")
print(f"  all finite: {np.isfinite(tvt_full249).all()}")

# --- 検算: test 3井 = train 先頭3井。train OOF drift と比較 ---
oof = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
owell, oid, odrift = oof["well"].astype(str), oof["id"].astype(str), oof["oof"]
test_wells = df_test["well"].unique()
print(f"\n[検算] test wells = {list(test_wells)}")
id2drift_oof = dict(zip(oid, odrift))
matched = [(i, preds[j], id2drift_oof.get(i, np.nan)) for j, i in enumerate(df_test["id"].values)]
mt = np.array([(a, b) for _, a, b in matched if np.isfinite(b)])
if len(mt):
    corr = np.corrcoef(mt[:, 0], mt[:, 1])[0, 1]
    mad = np.abs(mt[:, 0] - mt[:, 1]).mean()
    print(f"  test(5fold平均) vs train OOF(1fold) drift:  corr={corr:.4f}  MAD={mad:.3f}ft  n={len(mt)}")
    print(f"  (5fold平均 vs 1fold OOF なので完全一致はしないが高相関なら推論パス正常)")

full249_df.to_csv(REPO / "EXP/exp243/full249_df_testsample.csv", index=False)
print(f"\n[saved] full249_df_testsample.csv  elapsed={time.time()-t0:.1f}s")

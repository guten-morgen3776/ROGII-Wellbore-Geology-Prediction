"""
exp127 Part A — 「救済可能(rescuable)か」を leak-free 特徴で事前判定できるか(LOO-CV AUC)。
特徴は真を使わない seed-ensemble 由来: seed間予測spread / 雲幅 / loglik(平均・分散) / 逸脱。
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "EXP" / "exp127"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_track as T  # noqa: E402
import beam as B  # noqa: E402

OUT = ROOT / "EXP" / "exp127"


def labels():
    lab = {}
    for f in glob.glob(str(ROOT / "EXP" / "exp126" / "inj_part_*.jsonl")):
        for ln in open(f):
            ln = ln.strip()
            if ln and '"error"' not in ln:
                d = json.loads(ln)
                lab[d["wid"]] = bool(d.get("rescuable_before_ponr", False))
    return lab


def main():
    lab = labels()
    rows = []
    for k, wid in enumerate(lab):
        S = T.setup(wid)
        if S is None:
            continue
        R = B.run_seeds(S, n_seeds=16, n_part=200)
        P = R["pred_s"]; f = R["feats"]
        sd = P.std(0)                       # seed間 spread (step毎)
        rows.append(dict(
            wid=wid, y=int(lab[wid]),
            sd_mean=float(sd.mean()), sd_max=float(sd.max()), sd_p90=float(np.percentile(sd, 90)),
            width_mean=float(f["width"].mean()), width_max=float(f["width"].max()),
            ll_mean=float(f["ll"].mean()), ll_std=float(f["ll"].std()),
            excursion_med=float(np.median(f["excursion"])),
            persist_dev_med=float(np.median(f["persist_dev"])),
        ))
        if (k + 1) % 20 == 0:
            print(f"...{k+1}", file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part_a_feats.csv", index=False)
    y = df.y.values
    feat_cols = [c for c in df.columns if c not in ("wid", "y")]
    X = df[feat_cols].values
    print(f"N={len(df)}  rescuable={y.sum()} base-rate={y.mean():.2f}")

    # 単体特徴 AUC(in-sample, 方向自由)
    print("\n単体特徴 AUC(in-sample, 方向自由):")
    for c in feat_cols:
        a = roc_auc_score(y, df[c].values)
        print(f"  {c:<16} {max(a,1-a):.3f}")

    # LOO-CV
    loo = LeaveOneOut()
    for name, mk in [("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))),
                     ("gbdt", lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=150, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0))]:
        oof = np.zeros(len(y))
        for tr, te in loo.split(X):
            m = mk(); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        print(f"\n{name} LOO-CV AUC = {roc_auc_score(y, oof):.3f}")


if __name__ == "__main__":
    main()

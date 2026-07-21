"""full249 出荷モデルが honest に学習されたかの実測テスト。

fold k の booster を、gkf fold 1..5 の井に当てて RMSE を出す。
honest なら「自分の fold(=val, 未学習)」が他 fold(=学習済)より明確に悪いはず。
全 fold で同程度なら「全井で学習された(=leak)」を疑う。
"""
import json, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.dataset as ds
import pyarrow.compute as pc, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from pathlib import Path

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
ART = REPO / "EXP/exp242/artifacts/full"
MODELS = REPO / "yiyu_/full249/models"
OUT = REPO / "EXP/exp262/artifacts/leak_audit"

well_all = pq.read_table(ART / "Xy.parquet", columns=["well"]).column("well").to_numpy().astype(str)
gk = GroupKFold(n_splits=5)
fold = np.zeros(len(well_all), int)
for k, (tr, va) in enumerate(gk.split(np.zeros((len(well_all), 1)), np.zeros(len(well_all)), well_all), 1):
    fold[va] = k
w2f = pd.Series(fold, index=well_all).groupby(level=0).first()

rng = np.random.default_rng(0)
sel = []
for k in range(1, 6):
    ws = w2f[w2f == k].index.to_numpy()
    sel.extend(rng.choice(ws, size=25, replace=False).tolist())
sel = sorted(sel)
print("selected wells", len(sel))

feats = json.load(open(ART / "features.json"))
dset = ds.dataset(str(ART / "Xy.parquet"), format="parquet")
tbl = dset.to_table(columns=feats + ["well", "target"],
                    filter=pc.is_in(ds.field("well"), pa_set := __import__("pyarrow").array(sel)))
print("rows", tbl.num_rows)
df = tbl.to_pandas()
y = df["target"].to_numpy(np.float32)
wf = w2f.reindex(df["well"].astype(str).to_numpy()).to_numpy()
X = df[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
del df, tbl

res = {}
for m in range(1, 6):
    b = lgb.Booster(model_file=str(MODELS / f"fold{m}.txt"))
    p = b.predict(X[b.feature_name()].to_numpy(np.float32)).astype(np.float32)
    row = {}
    for k in range(1, 6):
        s = wf == k
        row[f"fold{k}"] = float(np.sqrt(np.mean((y[s] - p[s]) ** 2)))
    res[f"model{m}"] = row
    print(f"model{m}", {k: round(v, 4) for k, v in row.items()}, flush=True)

tab = pd.DataFrame(res).T
diag = np.array([tab.loc[f"model{k}", f"fold{k}"] for k in range(1, 6)])
off = np.array([np.mean([tab.loc[f"model{k}", f"fold{j}"] for j in range(1, 6) if j != k]) for k in range(1, 6)])
summary = dict(matrix=tab.to_dict(), own_fold_rmse=diag.tolist(), other_folds_rmse=off.tolist(),
               mean_own=float(diag.mean()), mean_other=float(off.mean()),
               ratio=float(diag.mean() / off.mean()), n_wells=len(sel), n_rows=int(len(y)))
json.dump(summary, open(OUT / "full249_infold_test.json", "w"), indent=2)
print(json.dumps({k: summary[k] for k in ["mean_own", "mean_other", "ratio"]}, indent=2))

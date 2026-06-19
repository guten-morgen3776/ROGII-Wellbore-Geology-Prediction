"""
exp076 — AutoGluon honest-CV ノートブック生成(Kaggle で実行する用)。
exp076_features.parquet(combined137特徴 + typewell_group, self-contained)を attach し、
外側 typewell 5-fold で AutoGluon を学習→OOF→apply_pp→honest CV + leaderboard を出力。

出力: EXP/exp076/ag_honest_cv_nb.ipynb
注意: AutoGluon の pip install に **インターネット ON** が必要(これは提出でなく CV 探索ラン)。
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ag_honest_cv_nb.ipynb")


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


intro = md("""# exp076 — AutoGluon で「多数モデル → honest CV → 最適アンサンブル探索」

この手法(combined特徴 + GBDT)の **限界** を AutoML(AutoGluon)で測る。

★**honest CV の鉄則**: AutoGluon の内部ランダムCVに採点を任せない。**外側 typewell-group 5-fold**
(exp071/072/075 と同一 = combined特徴の typewell_group 列で group-rank modulo)で held-out fold を完全分離し、
773井プール RMSE を算出 → 単一HGB(exp075 combined_top40=**10.4373** / top50=**10.4059**)と**同一土俵で比較**。
各 fold 内で AutoGluon が bagging+stacking+weighted-ensemble を構築(=多数モデル&最適アンサンブル探索)。
外側 test fold の井は学習に出ない → 外側 OOF は honest。

## ★特徴セット = 既定は pruned top50(HGBで絞った良特徴をAutoGluonにも使う)
exp072/075 で **絞ると単一HGBが良くなった**(195→top50: 11.04→10.41)。AutoGluon にもまず **top50** を使うのが筋。
- 既定 `exp076_top50.parquet`(top50, 単一HGB=**10.4059**)→ 「AutoMLが我々の最良特徴で単一HGBを超えるか」を測る。
- 任意 `exp076_features.parquet`(137全部載せ, 単一HGB=10.6730)→ 「AutoMLに選ばせると更に伸びるか」を比較(CONFIGで切替)。

## アタッチ
- `exp076_top50.parquet`(548MB, 既定)/ 必要なら `exp076_features.parquet`(137, 1.66GB)
- ⚠ **インターネット ON**(AutoGluon の pip install 用; これは CV 探索ランで提出ではない)

## つまみ(下の CONFIG)
- `FEATURE_PARQUET`: top50(既定)/ 137。`STRIDE`: train行のper-井間引き(評価は常に全点)。重い場合 4–8。`TIME_LIMIT`: fold毎秒。`PRESETS`: best_quality / high_quality / good_quality。
""")

cell_pip = code("""import sys, subprocess
# AutoGluon (Tabular) を install。インターネット ON 必須。
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "autogluon.tabular[all]"], check=False)
from autogluon.tabular import TabularPredictor          # import 確認
try:
    from autogluon.version import __version__ as _agv; print("autogluon", _agv)
except Exception:
    print("autogluon imported OK")
""")

cell_lib = code('''import os, glob, time, json, warnings
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 複数OpenMP runtime衝突(libomp)を回避(保険)
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from autogluon.tabular import TabularPredictor

PP = dict(alpha=1.0, tau=85.0, w_pf=0.09); K = 5
NON_FEAT = ("well","typewell_group","target","last_known_tvt","id","fold")

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta*(1-w_pf) + pf_delta*w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since,0.0)/tau))
    return d*alpha

def make_tw_folds(df):
    gpw = df.groupby("well")["typewell_group"].first()
    gmap = dict(zip(gpw.index, gpw.values))
    groups = sorted(set(int(gmap[w]) for w in df["well"].unique()))
    gfold = {g:i%K for i,g in enumerate(groups)}
    fpw = {w:gfold[int(gmap[w])] for w in df["well"].unique()}
    return df["well"].map(fpw).to_numpy(), len(groups)
''')

cell_cfg = code('''# ===== CONFIG =====
# ★既定は pruned top50(単一HGB最良=10.4059)。HGBで絞った良特徴をAutoGluonにも使う。
#   FEATURE_PARQUET を exp076_features.parquet(137,全部載せ)に変えれば「AutoMLに選ばせる」比較も可。
FEATURE_PARQUET = "exp076_top50.parquet"   # or "exp076_features.parquet"(137)
STRIDE = 4              # train行の間引き(評価は全点)。重ければ 6-8
TIME_LIMIT = 3600       # fold毎 AutoGluon 秒(5 fold で ~5h)
PRESETS = "best_quality"

fp = (glob.glob(f"/kaggle/input/**/{FEATURE_PARQUET}", recursive=True)
      + glob.glob(f"EXP/exp076/{FEATURE_PARQUET}"))
assert fp, f"{FEATURE_PARQUET} not found (attach the dataset)"
df = pd.read_parquet(fp[0]); print("using", fp[0])
feats = [c for c in df.columns if c not in NON_FEAT]
tgt = df["target"].to_numpy(np.float64)
well = df["well"].to_numpy().astype(str)
md_since = df["md_since"].to_numpy(np.float64)
pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)
folds, ngroups = make_tw_folds(df)
print(f"rows={len(df):,} feats={len(feats)} groups={ngroups} flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001=15.9099)")
print("fold sizes:", [int((folds==f).sum()) for f in range(K)])
''')

cell_run = code('''# ===== 外側 typewell 5-fold × AutoGluon =====
oof = np.zeros(len(df), np.float64); leaderboards = {}
for f in range(K):
    t0 = time.time()
    te = np.where(folds==f)[0]; tr = np.where(folds!=f)[0]
    tr_sub = tr[::STRIDE] if STRIDE>1 else tr
    print(f"\\nfold{f}: train={len(tr_sub):,}(stride{STRIDE}) test={len(te):,}")
    pred = TabularPredictor(label="target", eval_metric="root_mean_squared_error",
                            path=f"ag_fold{f}", problem_type="regression")
    pred.fit(df.iloc[tr_sub][feats+["target"]], presets=PRESETS, time_limit=TIME_LIMIT,
             num_bag_folds=8, num_stack_levels=1, verbosity=2)
    oof[te] = pred.predict(df.iloc[te][feats]).to_numpy()
    try: lb = pred.leaderboard(silent=True)
    except TypeError: lb = pred.leaderboard(display=False)
    try: best = str(pred.model_best)
    except Exception: best = str(pred.get_model_best())
    cols = [c for c in ("model","score_val") if c in lb.columns]
    leaderboards[f] = {"best_model": best, "leaderboard": lb[cols].to_dict("records")}
    raw_f = np.sqrt(np.mean((oof[te]-tgt[te])**2))
    print(f"  fold{f}: raw RMSE(test)={raw_f:.4f} best={best} ({time.time()-t0:.0f}s)")
''')

cell_res = code('''# ===== honest CV(raw / apply_pp)+ アンサンブル要約 =====
raw = float(np.sqrt(np.mean((oof-tgt)**2)))
d = apply_pp(md_since, oof, pf_delta, **PP)
pp = float(np.sqrt(np.mean((d-tgt)**2)))
print(f"=== AutoGluon honest tw-fold OOF: raw ΔTVT RMSE={raw:.4f} | apply_pp={pp:.4f} ===")
print(f"比較: 単一HGB combined_top40=10.4373 / top50=10.4059 (exp075) / exp041 stack LB系=8.3-8.6")
np.savez_compressed("oof_autogluon.npz", oof=oof, d=d, raw=raw, pp=pp)
json.dump(leaderboards, open("leaderboard_autogluon.json","w"), indent=1, default=str)
print("\\n--- per-fold best model & WeightedEnsemble val ---")
for f in range(K):
    lb = leaderboards[f]["leaderboard"]
    best = leaderboards[f]["best_model"]
    we = [r for r in lb if "WeightedEnsemble" in r["model"]]
    print(f"fold{f}: best={best}  ensemble_val={we[0]['score_val'] if we else 'NA'}  n_models={len(lb)}")
''')

nb = {"cells": [intro, cell_pip, cell_lib, cell_cfg, cell_run, cell_res],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "cells:", len(nb["cells"]))

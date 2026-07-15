"""exp236: model_rmse の楽観バイアス(−0.42)は **定数か、それとも「分散化量」に比例して膨らむか**。

model_rmse は sqrt(w'Σw), Σ_ij = ρ_ij·m_i·m_j。ρ は **train OOF** の残差相関。
public 52井の実相関が train より高ければ、モデルは打ち消しを過大評価 → 楽観。
その楽観量が「分散化利得 = Σw_i·m_i(打ち消しゼロの上界) − model_rmse」に比例するなら、
**hmm を厚くする LB特化候補ほど余計に外す** → min_public は見かけほど良くない。
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp234"))
import blend234 as B
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp222"))
import blend222 as B222
CAL = B222.CAL

CB_M23 = os.path.join(ROOT, "EXP", "exp234", "oof_cb__aug_top50_m23add.npz")
LB_PUB = dict(pf=8.098, hgb=8.011, cnn=9.107, warp=9.422, pers=15.883, hmm=8.604, geo=10.359)
LB_PUB_NEW = dict(LB_PUB, hgb=8.015)

OBS = [   # name, CB, base重み, alpha_geo, 実測LB
    ("exp226 safe",      "old", B.W226["safe"],     0.0,  7.115),
    ("exp226 balanced",  "old", B.W226["balanced"], 0.0,  6.897),
    ("exp226 private",   "old", B.W226["private"],  0.0,  7.160),
    ("exp234a safe",     "new", B.W226["safe"],     0.0,  7.006),
    ("exp234a balanced", "new", B.W226["balanced"], 0.0,  7.037),
    ("exp234 safe",      "new", B.W226["safe"],     0.18, 7.212),
    ("exp234 balanced",  "new", B.W226["balanced"], 0.22, 7.120),
]

C = {"old": B.setup("m3_d", None), "new": B.setup("m3_d", CB_M23)}
tgt = C["old"]["A"]["target"]
RHO = {k: np.corrcoef(np.column_stack([Ck["A"]["arms"][a] - tgt for a in B.ARM7]).T)
       for k, Ck in C.items()}

rows = []
for name, cb, wd, al, lb in OBS:
    w = B.w7({k: (1 - al) * v for k, v in wd.items()}, geo=al)
    m = np.array([(LB_PUB_NEW if cb == "new" else LB_PUB)[a] for a in B.ARM7])
    pred = CAL.model_rmse(w, m, RHO[cb])
    dproj = B.cvproj(C[cb], w) - B.cvraw(C[cb], w)
    pred += dproj
    wavg = float(np.dot(w, m)) + dproj          # 打ち消しゼロ(全ρ=1)の上界
    rows.append(dict(name=name, pred=pred, wavg=wavg, div=wavg - pred, LB=lb, err=pred - lb,
                     w_hmm=w[B.IDX["hmm"]], w_warp=w[B.IDX["warp"]]))
df = pd.DataFrame(rows)
print("=== 実測7点: 分散化利得(div)と model の誤差(err) ===")
print(df.round(3).to_string(index=False))

x, y = df["div"].to_numpy(), df["err"].to_numpy()
r = np.corrcoef(x, y)[0, 1]
a, b = np.polyfit(x, y, 1)
res = y - (a * x + b)
print(f"\n  corr(div, err) = {r:+.3f}   回帰 err = {a:+.3f}·div {b:+.3f}   残差sd = {res.std(ddof=2):.3f}")
print(f"  (定数バイアス仮定の残差sd = {y.std(ddof=1):.3f})")
if r < -0.5:
    print("  ★★ div が大きい(=打ち消しを当て込む)ほど **より楽観** → LB特化候補は見かけほど良くない")
elif r > 0.5:
    print("  ★ div が大きいほど誤差が小さい(=モデルは分散化を過小評価)")
else:
    print("  → 明確な依存なし(定数バイアスでよい)")

# ---- 候補の補正予測 ----
Cn = C["new"]
mn = np.array([LB_PUB_NEW[a] for a in B.ARM7])
CANDS = {
    "exp234a_balanced(提出済 7.037)": dict(pf=.2772, hgb=.3780, cnn=.1008, warp=.2520, hmm=.16, pers=-.168),
    "min_public":                    dict(pf=.2875, hgb=.2875, cnn=.0, warp=.2875, hmm=.2875, pers=-.15),
    "min_public|CV<=0.10":           dict(pf=.2875, hgb=.3450, cnn=.0, warp=.2875, hmm=.2300, pers=-.15),
    "mild(hmm .20/warp .28, cnn残)":  dict(pf=.2600, hgb=.3400, cnn=.0600, warp=.2800, hmm=.2000, pers=-.14),
}
print("\n=== 候補の予測(定数バイアス補正 vs div依存補正)===")
print(f"{'候補':32s} {'CV+proj':>8s} {'pred':>7s} {'div':>6s} {'定数補正':>9s} {'div補正':>8s} {'P(<6.897)':>10s}")
for nm, wd in CANDS.items():
    w = B.w7(wd, 0.0)
    dproj = B.cvproj(Cn, w) - B.cvraw(Cn, w)
    pred = CAL.model_rmse(w, mn, RHO["new"]) + dproj
    wavg = float(np.dot(w, mn)) + dproj
    div = wavg - pred
    const_c = pred - y.mean()                       # err の平均を引く
    div_c = pred - (a * div + b)                    # div 依存の補正
    sd = res.std(ddof=2)
    from math import erf, sqrt
    P = 0.5 * (1 + erf((6.897 - div_c) / (sd * sqrt(2))))
    print(f"{nm:32s} {B.cvproj(Cn, w):8.4f} {pred:7.4f} {div:6.3f} {const_c:9.4f} {div_c:8.4f} {P:9.1%}")
print("\n  ※ P(<6.897) は div補正予測 ± 残差sd の正規近似。exp226_balanced の実測 6.897 を割る確率。")

# ---- LOO 検証(2パラメータ回帰の過信を排除) ----
print("\n=== leave-one-out 検証(div補正モデル) ===")
loo_err = []
for i in range(len(df)):
    m_ = np.ones(len(df), bool); m_[i] = False
    a_, b_ = np.polyfit(x[m_], y[m_], 1)
    pred_i = df.pred.iloc[i] - (a_ * x[i] + b_)
    loo_err.append(pred_i - df.LB.iloc[i])
    print(f"  {df.name.iloc[i]:20s} LOO予測 {pred_i:.3f}  実測 {df.LB.iloc[i]:.3f}  誤差 {loo_err[-1]:+.3f}")
loo = np.array(loo_err)
print(f"\n  LOO: bias={loo.mean():+.3f}  MAE={np.abs(loo).mean():.3f}  sd={loo.std(ddof=1):.3f}")
# 定数バイアスモデルの LOO も比較
loo_c = []
for i in range(len(df)):
    m_ = np.ones(len(df), bool); m_[i] = False
    loo_c.append((df.pred.iloc[i] - y[m_].mean()) - df.LB.iloc[i])
loo_c = np.array(loo_c)
print(f"  [参考] 定数バイアスモデル LOO: MAE={np.abs(loo_c).mean():.3f} sd={loo_c.std(ddof=1):.3f}")

sd_loo = loo.std(ddof=1)
from math import erf, sqrt
print(f"\n=== LOO sd({sd_loo:.3f}) で再計算した P(LB < 6.897) ===")
for nm, wd in CANDS.items():
    w = B.w7(wd, 0.0)
    dproj = B.cvproj(Cn, w) - B.cvraw(Cn, w)
    pred = CAL.model_rmse(w, mn, RHO["new"]) + dproj
    div = float(np.dot(w, mn)) + dproj - pred
    p_ = pred - (a * div + b)
    P = 0.5 * (1 + erf((6.897 - p_) / (sd_loo * sqrt(2))))
    print(f"  {nm:32s} 予測 {p_:.4f}  P(<6.897) = {P:5.1%}   (CV {B.cvproj(Cn, w):.4f})")

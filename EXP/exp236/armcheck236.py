"""exp236: 決定的テスト — est_recon(exp175 public井復元)は、各アーム単体の**実測 public LB**を当てられるか。

public LB は「固定52井」上の値。各アームの standalone LB は実測済み(= その固定集合上の事実)。
est_recon がこれを外すなら、public 寄せの重み探索で est_recon を信じてはいけない。
(model_rmse はアーム単体を anchor にしているので単体では自明に一致 → 単体テストの意味は est_recon 側にある)
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp234"))
import blend234 as B

CB_M23 = os.path.join(ROOT, "EXP", "exp234", "oof_cb__aug_top50_m23add.npz")
OBS = dict(pf=8.098, hgb=8.011, cnn=9.107, warp=9.422, pers=15.883, hmm=8.604, geo=10.359)

C = B.setup("m3_d", None)          # 旧CB(= hgb 8.011 が観測値のアーム構成)
rows = []
for a in B.ARM7:
    w = np.eye(len(B.ARM7))[B.IDX[a]]
    cv = B.cvraw(C, w)
    est = B.est_lb(C, w)
    rows.append(dict(arm=a, honest_CV=cv, obs_LB=OBS[a], est_LB=est,
                     err=est - OBS[a], LB_minus_CV=OBS[a] - cv))
df = pd.DataFrame(rows)
print("=== アーム単体: est_recon は実測 public LB を当てられるか ===")
print(df.round(3).to_string(index=False))
d = df[df.arm != "pers"]
print(f"\n  bias={d.err.mean():+.3f}  MAE={d.err.abs().mean():.3f}  corr(est, obs)={np.corrcoef(d.est_LB, d.obs_LB)[0,1]:+.3f}")
print("\n★ public 有利アーム(LB−CV が大きく負)を est_recon が再現できているか:")
for a in ["hmm", "warp", "pf"]:
    r = df[df.arm == a].iloc[0]
    print(f"  {a:5s}: 実測 LB {r.obs_LB:.3f}(CV {r.honest_CV:.3f} = −{r.honest_CV-r.obs_LB:.2f} の public 優位) "
          f"→ est_recon は {r.est_LB:.3f} と予測 = {'✅再現' if abs(r.err) < 0.3 else f'❌外し({r.err:+.2f})'}")

"""exp236 step0: LB特化探索の前提検証 —
「per-arm の観測 public LB(mpub)+残差相関 ρ から blend の public LB を予測する」モデル
(= exp222/exp226 の balanced を導いた CAL.model_rmse)が、**実測6点をどれだけ当てているか**。

これが当たらないなら LB特化の重み探索はノイズへのフィットになる。
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp234"))
import blend234 as B   # setup(geo_key, cb_path) / cvraw / cvproj / est_lb / W226 / ARM7 / IDX
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp222"))
import blend222 as B222
CAL = B222.CAL

CB_M23 = os.path.join(ROOT, "EXP", "exp234", "oof_cb__aug_top50_m23add.npz")

# per-arm の観測 public LB(standalone 提出実測)
LB_PUB = dict(pf=8.098, hgb=8.011, cnn=9.107, warp=9.422, pers=15.883, hmm=8.604, geo=10.359)

# 実測 LB(今回 + exp226)
OBS = [
    ("exp226 safe",      "old", B.W226["safe"],     0.0, 7.115),
    ("exp226 balanced",  "old", B.W226["balanced"], 0.0, 6.897),
    ("exp226 private",   "old", B.W226["private"],  0.0, 7.160),
    ("exp234a safe",     "new", B.W226["safe"],     0.0, 7.006),
    ("exp234a balanced", "new", B.W226["balanced"], 0.0, 7.037),
    ("exp234 safe",      "new", B.W226["safe"],     0.18, 7.212),
    ("exp234 balanced",  "new", B.W226["balanced"], 0.22, 7.120),
]


def main():
    C = {"old": B.setup("m3_d", None), "new": B.setup("m3_d", CB_M23)}
    tgt = C["old"]["A"]["target"]

    # 各アームの honest CV(=private marginal)と残差相関
    out = {}
    for k, Ck in C.items():
        cv = np.array([B.cvraw(Ck, np.eye(len(B.ARM7))[i]) for i in range(len(B.ARM7))])
        D = np.column_stack([Ck["A"]["arms"][a] - tgt for a in B.ARM7])
        rho = np.corrcoef(D.T)
        out[k] = dict(cv=cv, rho=rho)
    print("arm honest CV:")
    for k in C:
        print(f"  [{k}CB] " + " ".join(f"{a}={v:.3f}" for a, v in zip(B.ARM7, out[k]["cv"])))

    # ★新CB(m23add)の public LB anchor は未観測 → 2通りで推定
    #   (i) exp175 recon の est LB(アーム単体の per-well SSE から)
    #   (ii) 旧CB の観測 8.011 に est LB の差分を足す
    e_old = B.est_lb(C["old"], np.eye(len(B.ARM7))[B.IDX["hgb"]])
    e_new = B.est_lb(C["new"], np.eye(len(B.ARM7))[B.IDX["hgb"]])
    anchor_i = e_new
    anchor_ii = LB_PUB["hgb"] + (e_new - e_old)
    print(f"\n新CB(m23add)の public LB anchor 推定: est直接={anchor_i:.3f} / 旧CB観測+est差分={anchor_ii:.3f} "
          f"(旧CB: est {e_old:.3f} vs 観測 {LB_PUB['hgb']:.3f})")

    for anchor_name, hgb_new in [("est直接", anchor_i), ("観測+差分", anchor_ii)]:
        rows = []
        for name, cb, wd, alpha, lb in OBS:
            w = B.w7({k: (1 - alpha) * v for k, v in wd.items()}, geo=alpha)
            Ck = C[cb]
            mpub = np.array([LB_PUB[a] if not (a == "hgb" and cb == "new") else hgb_new for a in B.ARM7])
            pub_raw = CAL.model_rmse(w, mpub, out[cb]["rho"])
            cvr = B.cvraw(Ck, w); cvp = B.cvproj(Ck, w)
            dproj = cvp - cvr                      # projection の効き(CV で測る)
            pred = pub_raw + dproj                 # = exp222 eval_w の pub_proj
            est = B.est_lb(Ck, w)                  # exp175 recon 版
            rows.append(dict(name=name, cv_proj=cvp, pred_model=pred, est_recon=est,
                             LB=lb, err_model=pred - lb, err_est=est - lb))
        df = pd.DataFrame(rows)
        print(f"\n=== public LB 予測の校正 (anchor={anchor_name}, 新CB={hgb_new:.3f}) ===")
        print(df.round(3).to_string(index=False))
        for c in ["model", "est"]:
            e = df[f"err_{c}"]
            r = np.corrcoef(df["LB"], df[f"pred_{c}" if c == "model" else "est_recon"])[0, 1]
            print(f"  [{c:5s}] bias={e.mean():+.3f}  MAE={e.abs().mean():.3f}  "
                  f"sd={e.std():.3f}  corr(pred, LB)={r:+.3f}  "
                  f"順位一致(Spearman)={pd.Series(df['LB']).corr(df[f'pred_{c}' if c=='model' else 'est_recon'], method='spearman'):+.3f}")


if __name__ == "__main__":
    main()

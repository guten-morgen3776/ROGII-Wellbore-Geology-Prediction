"""exp209 — exp178 balanced をベースに HGB アームを exp170(UK) → exp202(exp195) に差し替えてブレンド。

ユーザ依頼: exp178 balanced base, HGB arm を exp202 に差替。実装 exp209。

- 3アーム: pf(exp169C Blend C)/ ★hgb(exp202 aug_top50, UK→exp195 差替版, LB 8.139)/ cnn(exp176 r31)/ pers。
  pf/cnn/pers は exp178 の arms178.npz、hgb だけ EXP/exp202/oof_aug_top50.npz['d_sub1'] に置換。
- exp178 の Gram(wᵀGw=honest CV)+ projection(exp094 deg4/raw_w0.30)+ anchored-corr LB モデルを再利用。
- ★重要変化: HGB arm の LB が 8.853(exp170 UK, unfavorable +0.43)→ 8.139(exp202 exp195, favorable −0.215)。
  HGB が最良 arm(pf 8.593 より下)かつ favorable になる → 最適ブレンドは HGB 寄りへ、LB は大幅低下見込み。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp178"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
import blend178 as BL
import calib178 as CAL
import postproc  # exp094 projection

ARM = BL.ARM_NAMES   # ['pf','hgb','cnn','pers']
HGB202 = os.path.join(ROOT, "EXP", "exp202", "oof_aug_top50.npz")

# 観測 public LB(★hgb を exp202 の 8.139 に更新; cnn=exp176 treat_r31 実測 9.107)
LB_PUB = dict(pf=8.593, hgb=8.139, cnn=9.107, pers=15.883)
# 2軸 private marginal: pf=CV回帰9.778 / cnn中立9.208 / pers中立 / ★hgb=exp202 favorable は保守的に CV(8.354)へ回帰と仮定
LB_PRIV_CONS = dict(pf=9.778, hgb=8.354, cnn=9.208, pers=15.910)   # 保守(favorable draw 前提)
LB_PRIV_OPT = dict(pf=9.778, hgb=8.139, cnn=9.208, pers=15.910)    # 楽観(genuine transfer 前提)


def main():
    A = BL.assemble_arms()                      # arms178(exp170 hgb)
    tgt = A["target"]
    def rmse(x): return float(np.sqrt(np.mean((x - tgt) ** 2)))
    hgb202 = np.load(HGB202)["d_sub1"].astype(np.float64)
    assert len(hgb202) == len(tgt)
    print("=== arm swap ===")
    print(f"  pf(exp169C)={rmse(A['arms']['pf']):.4f}  cnn(exp176)={rmse(A['arms']['cnn']):.4f}  pers={rmse(A['arms']['pers']):.4f}")
    print(f"  hgb OLD(exp170 UK) ={rmse(A['arms']['hgb']):.4f} (LB 8.853)")
    print(f"  hgb NEW(exp202 exp195)={rmse(hgb202):.4f} (LB 8.139)  corr(old,new)={np.corrcoef(A['arms']['hgb'],hgb202)[0,1]:.4f}")
    A["arms"]["hgb"] = hgb202                    # ★SWAP

    G, n, wid = BL.build_gram(A)
    cvv, rho, C = CAL.corr_and_cv(G, n)
    mpub = np.array([LB_PUB[a] for a in ARM])
    mprc = np.array([LB_PRIV_CONS[a] for a in ARM]); mpro = np.array([LB_PRIV_OPT[a] for a in ARM])
    geom = BL.load_geom(A["well"])

    print("\n=== full-773 arm CV & residual ρ (exp202 hgb) ===")
    print("CV:", {a: round(float(cvv[i]), 3) for i, a in enumerate(ARM)})
    print(pd.DataFrame(rho, index=ARM, columns=ARM).round(3).to_string())
    CAL.validate_exp152()

    def cv_raw(w):
        return BL.cv_of(G, n, w)[0]

    def cv_proj(w):
        return BL.eval_point(A, w, geom=geom, project=True, deg=4, raw_w=0.30, R=None, boot=None)["cv"]

    def report(name, w):
        cr = cv_raw(w); cp = cv_proj(w); dproj = cp - cr
        lpub = CAL.model_rmse(w, mpub, rho); lpub_p = lpub + dproj
        lprc = CAL.model_rmse(w, mprc, rho) + dproj
        lpro = CAL.model_rmse(w, mpro, rho) + dproj
        print(f"  {name:22s} w=({w[0]:.3f}/{w[1]:.3f}/{w[2]:.3f}/{w[3]:+.2f})  "
              f"CV raw={cr:.4f} +proj={cp:.4f} | pubLB raw={lpub:.3f} +proj={lpub_p:.3f} | "
              f"privLB+proj cons={lprc:.3f}/opt={lpro:.3f}")
        return dict(name=name, w=list(w), cv_raw=cr, cv_proj=cp, pub_raw=lpub, pub_proj=lpub_p,
                    priv_cons=lprc, priv_opt=lpro)

    print("\n=== (1) exp178 balanced weights を drop-in(HGB だけ exp202)===")
    rows = [report("balanced(exp178 w)", (0.374, 0.418, 0.308, -0.10))]
    print("     ↑ 比較: exp178 balanced(exp170 hgb)は CV+proj 8.078 / 実LB 8.014")

    # === (2) 重み再最適化(convex pf/hgb/cnn + pers shrink)===
    def grid():
        step = 0.02; ks = int(round(1 / step))
        for pe in [0.0, -0.05, -0.10, -0.15]:
            for i in range(ks + 1):
                for j in range(ks + 1 - i):
                    k = ks - i - j
                    yield (i / ks * (1 - pe), j / ks * (1 - pe), k / ks * (1 - pe), pe)
    gr = []
    for w in grid():
        sse = np.einsum("a,wab,b->w", np.array(w), G, np.array(w))
        gr.append(dict(pf=w[0], hgb=w[1], cnn=w[2], pers=w[3],
                       cv=float(np.sqrt(max(sse.sum(), 0) / n.sum())),
                       pub=CAL.model_rmse(w, mpub, rho), priv=CAL.model_rmse(w, mprc, rho)))
    df = pd.DataFrame(gr); df.to_csv(os.path.join(HERE, "blend209_grid.csv"), index=False)

    print("\n=== (2) 再最適化(raw; projection 前)===")
    for lab, key in [("min public LB", "pub"), ("min 773 CV", "cv"), ("min private LB(cons)", "priv")]:
        r = df.loc[df[key].idxmin()]
        rows.append(report(lab, (r.pf, r.hgb, r.cnn, r.pers)))

    # balanced 再定義(pub と priv-cons のバランス点: 両者の平均を最小化)
    df["bal"] = 0.5 * df["pub"] + 0.5 * df["priv"]
    rb = df.loc[df["bal"].idxmin()]
    rows.append(report("balanced(re-opt)", (rb.pf, rb.hgb, rb.cnn, rb.pers)))

    pd.DataFrame(rows).to_csv(os.path.join(HERE, "blend209_ops.csv"), index=False)
    print("\n=== 参考: exp178 実測(exp170 hgb) balanced LB 8.014 / public_max 8.050 / exp152 8.160 ===")
    print("saved blend209_grid.csv / blend209_ops.csv")


if __name__ == "__main__":
    main()

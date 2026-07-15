"""exp236: exp234a のアーム(CB=m23add, geo なし)で **public LB 特化**の重み探索。

狙い(ユーザ依頼): exp234a は exp226 と同じ重みのままだった。**重みを LB 側に振れば
exp226 balanced(実測 6.897)を割れないか**。

■ 予測モデルと、その信用度(calib236.py で実測7点に対して校正済み)
   pub_pred(w) = CAL.model_rmse(w, mpub, ρ) + dproj      … exp222/exp226 の balanced を導いた式
     mpub = 各アームの**観測 public LB**(standalone 提出実測):
       pf 8.098 / hgb(新CB) ~8.02 / cnn 9.107 / warp 9.422 / hmm 8.604 / pers 15.883 / geo 10.359
     ρ   = per-point 残差相関(773 honest OOF)
   校正: **bias −0.42(系統的に楽観), 残差 sd 0.10**、corr(pred, 実測LB)=+0.77
   → **0.2 以上の予測差は意味があるが 0.05 差はノイズ**。以下 pub_pred には +0.424 の bias 補正値も併記。

■ public 有利度(LB − honest CV): hmm −2.44 / warp −1.89 / pf −1.26 / cnn −0.15 / hgb −0.10 / geo **+1.00**
   → LB特化は hmm/warp/pf を厚く、geo を 0 にするのが理屈。ただし **private(honest CV)は必ず悪化する**
   (= [[exp175]] 2軸のトレードオフを意図的に public 側へ振る操作)。

  EXP/exp008/.venv/bin/python EXP/exp236/search236.py
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp234"))
import blend234 as B            # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp222"))
import blend222 as B222         # noqa: E402
CAL = B222.CAL

CB_M23 = os.path.join(ROOT, "EXP", "exp234", "oof_cb__aug_top50_m23add.npz")
LB_PUB = dict(pf=8.098, hgb=8.015, cnn=9.107, warp=9.422, pers=15.883, hmm=8.604, geo=10.359)
BIAS = 0.424                    # calib236: pub_pred は実測より平均 0.424 楽観
SD = 0.10                       # 校正残差 sd
ARM = B.ARM7                    # pf hgb cnn warp pers hmm geo
IDX = B.IDX
CONV = ["pf", "hgb", "cnn", "warp", "hmm"]     # geo は public 不利なので探索から除外(=0 固定)
LB226_BAL = 6.897               # 破るべき実測値


def main():
    C = B.setup("m3_d", CB_M23)
    tgt = C["A"]["target"]
    D = np.column_stack([C["A"]["arms"][a] - tgt for a in ARM])
    rho = np.corrcoef(D.T)
    mpub = np.array([LB_PUB[a] for a in ARM])
    mpriv = np.array([B.cvraw(C, np.eye(len(ARM))[i]) for i in range(len(ARM))])   # honest CV
    print("arm   pub_LB  honest_CV   LB−CV(public 有利度)")
    for a in ARM:
        i = IDX[a]
        print(f"  {a:5s} {mpub[i]:6.3f}   {mpriv[i]:7.3f}   {mpub[i]-mpriv[i]:+7.3f}")

    # 参照点(exp226 / exp234a の重み)
    def evaluate(w, name):
        cvr = B.cvraw(C, w); cvp = B.cvproj(C, w)
        dproj = cvp - cvr
        pub = CAL.model_rmse(w, mpub, rho) + dproj
        priv = CAL.model_rmse(w, mpriv, rho) + dproj
        return dict(name=name, cv_proj=cvp, pub_pred=pub, pub_cal=pub + BIAS,
                    priv_pred=priv, est_lb=B.est_lb(C, w),
                    **{f"w_{a}": w[IDX[a]] for a in ARM})

    refs = []
    for nm, wd in B.W226.items():
        refs.append(evaluate(B.w7(wd, 0.0), f"exp234a_{nm}(=exp226重み)"))
    R = pd.DataFrame(refs)
    print("\n=== 参照点(exp234a = exp226 の重みのまま) ===")
    print(R[["name", "cv_proj", "pub_pred", "pub_cal", "priv_pred", "est_lb"]]
          .round(4).to_string(index=False))
    base_pub = R.loc[R.name.str.contains("balanced"), "pub_pred"].iloc[0]
    print(f"\n  ★exp234a_balanced の pub_pred = {base_pub:.4f} (実測 7.037) / "
          f"exp226_balanced 実測 = {LB226_BAL}")

    # ---------------- convex grid 探索(pf/hgb/cnn/warp/hmm) + pers ----------------
    STEP = 0.05
    grid = np.arange(0.0, 1.0 + 1e-9, STEP)
    combos = [c for c in itertools.product(grid, repeat=len(CONV)) if abs(sum(c) - 1.0) < 1e-9]
    print(f"\nconvex grid: {len(combos)} 点 × pers 7 段 = {len(combos)*7} 候補を評価(raw)")
    PERS = [0.0, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30]

    W = []
    for c in combos:
        for pe in PERS:
            w = np.zeros(len(ARM))
            for a, cc in zip(CONV, c):
                w[IDX[a]] = cc * (1 - pe)
            w[IDX["pers"]] = pe
            W.append(w)
    W = np.array(W)
    pub = np.array([CAL.model_rmse(w, mpub, rho) for w in W])          # dproj 抜き(高速)
    priv = np.array([CAL.model_rmse(w, mpriv, rho) for w in W])
    cvraw = np.array([B.cvraw(C, w) for w in W])

    # 候補: ①min public ②balanced(0.5/0.5) ③private コスト制約付き min public
    cands = {}
    cands["min_public"] = W[pub.argmin()]
    cands["balanced(0.5pub+0.5priv)"] = W[(0.5 * pub + 0.5 * priv).argmin()]
    base_cv = float(R.loc[R.name.str.contains("balanced"), "cv_proj"].iloc[0])
    for cap in [0.10, 0.20, 0.30]:
        ok = cvraw <= (base_cv + cap) + 0.07    # cvraw ≈ cv_proj + 0.07(projection 分)
        if ok.any():
            cands[f"min_public | CV悪化≤{cap:.2f}"] = W[np.where(ok, pub, np.inf).argmin()]

    rows = [evaluate(w, nm) for nm, w in cands.items()]
    Rc = pd.DataFrame(rows)
    print("\n=== LB特化候補(projection 込みで再評価)===")
    cols = ["name", "cv_proj", "pub_pred", "pub_cal", "priv_pred", "est_lb"] + [f"w_{a}" for a in ARM]
    print(Rc[cols].round(4).to_string(index=False))

    print("\n=== exp234a_balanced(pub_pred {:.4f} / 実測 7.037)との比較 ===".format(base_pub))
    for _, r in Rc.iterrows():
        d = r.pub_pred - base_pub
        sig = "★有意(>2σ)" if d < -2 * SD else ("△(1-2σ)" if d < -SD else "×(ノイズ内)")
        print(f"  {r['name']:28s} Δpub_pred = {d:+.4f}  {sig}   "
              f"(CV は {r.cv_proj - base_cv:+.4f} 悪化)")

    print(f"\n  ※ pub_cal = pub_pred + {BIAS}(校正bias)。exp226_balanced 実測 {LB226_BAL} と比べる目安。")
    allr = pd.concat([R, Rc], ignore_index=True)
    allr.to_csv(os.path.join(HERE, "exp236_candidates.csv"), index=False)
    print(f"[save] exp236_candidates.csv ({len(allr)} rows)")
    _plot(allr, base_pub, base_cv)


def _plot(df, base_pub, base_cv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        matplotlib.rcParams["font.family"] = "Hiragino Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ref = df[df.name.str.startswith("exp234a")]
    new = df[~df.name.str.startswith("exp234a")]
    ax[0].scatter(ref.cv_proj, ref.pub_cal, s=90, c="tab:blue", edgecolor="k", label="exp234a(=exp226重み)")
    ax[0].scatter(new.cv_proj, new.pub_cal, s=90, c="tab:red", marker="s", edgecolor="k", label="LB特化候補")
    for _, r in df.iterrows():
        ax[0].annotate(r["name"][:22], (r.cv_proj, r.pub_cal), fontsize=7,
                       xytext=(4, 4), textcoords="offset points")
    ax[0].axhline(6.897, color="k", ls="--", lw=1)
    ax[0].text(ax[0].get_xlim()[0], 6.897, " exp226 balanced 実測 6.897", fontsize=8, va="bottom")
    ax[0].set_xlabel("honest CV +proj (private 期待) ←良い")
    ax[0].set_ylabel("public LB 予測(bias 校正後) ←良い")
    ax[0].set_title("2軸トレードオフ: public を取ると private を失う")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)

    x = np.arange(len(df))
    aw = [c for c in df.columns if c.startswith("w_")]
    bottom = np.zeros(len(df))
    for c in aw:
        ax[1].bar(x, df[c].clip(lower=0), bottom=bottom, label=c[2:])
        bottom += df[c].clip(lower=0).to_numpy()
    ax[1].set_xticks(x); ax[1].set_xticklabels(df.name, rotation=35, ha="right", fontsize=7)
    ax[1].set_ylabel("重み(正の部分)")
    ax[1].set_title("重み構成(LB特化は hmm/warp/pf が厚くなる)")
    ax[1].legend(fontsize=7, ncol=2)

    fig.suptitle("exp236 — exp234a アーム(CB=m23add)で public LB 特化の重み探索", fontsize=13)
    fig.tight_layout()
    p = os.path.join(HERE, "exp236_search.png")
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()

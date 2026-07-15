"""exp234: exp226(★team 最良 public LB 6.897/7.115/7.160)への exp233 幾何アームの 2つの組み込み方を比較。

  OPTION A: CB(hgb arm)の幾何特徴 exp195_d → m3_d(または m2_d)に差し替えた CB(cb234.py)で hgb アームを置換
  OPTION B: exp233 の予測を **7本目の独立アーム**として追加(比率再最適化)
  OPTION A+B: 両方

★組み込む幾何アームは M3(ユーザ本線)と M2(exp233 honest 最良)の**両方**を測る。

判断軸 = honest 773 CV(raw / +proj[exp094 deg4 raw_w0.30]) = exp222/exp226 と同一。
転移ガード: nested group-5fold(重みを fold 内で再フィット → holdout 評価)。
  ★[[exp222]]/[[exp210]] の教訓「re-tune は anti-transfer」を毎回検算する。

  EXP/exp008/.venv/bin/python EXP/exp234/blend234.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp222"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp213"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp226"))
import blend222 as B222          # noqa: E402
import strategies213 as S        # noqa: E402
import optimize226 as O226       # noqa: E402
BL = B222.BL
LBE = O226.LBE

OOF_M3 = os.path.join(HERE, "oof_m3.npz")
ARM7 = ["pf", "hgb", "cnn", "warp", "pers", "hmm", "geo"]   # geo = exp233 (M3 or M2)
IDX = {a: i for i, a in enumerate(ARM7)}
CONV6 = ("pf", "hgb", "cnn", "warp", "hmm", "geo")
CONV5 = ("pf", "hgb", "cnn", "warp", "hmm")

W226 = {   # exp226 deployed 重み(6アーム)
    "safe":     dict(pf=0.1848, hgb=0.4158, cnn=0.1848, warp=0.1386, pers=-0.084, hmm=0.16),
    "balanced": dict(pf=0.2772, hgb=0.3780, cnn=0.1008, warp=0.2520, pers=-0.168, hmm=0.16),
    "private":  dict(pf=0.1449, hgb=0.4347, cnn=0.1932, warp=0.1932, pers=-0.126, hmm=0.16),
}
CV226_PROJ = dict(safe=7.4325, balanced=7.4179, private=7.3798)   # exp226 実測(参照)
ALPHAS = np.round(np.arange(0.0, 0.5001, 0.02), 2)                # proj 評価は 2.4s/点なので 0.02 刻み
ALPHAS_RAW = np.round(np.arange(0.0, 0.6001, 0.01), 2)            # raw CV は無料なので細かく
# α sweep / 再最適まで回す CB(cb234 の上位)。他は「重み据置 drop-in」だけ測る
CB_FULL = ["aug_top50_m23add", "aug_top50_m2add", "aug_top50_m3add"]


def w7(dd, geo=0.0):
    w = np.zeros(len(ARM7))
    for a, v in dd.items():
        w[IDX[a]] = v
    w[IDX["geo"]] = geo
    return w


def setup(geo_key="m3_d", cb_path=None):
    A = O226.assemble6()
    if cb_path is not None:
        hgb = np.load(cb_path)["d_sub1"].astype(np.float64)
        assert len(hgb) == len(A["target"])
        A["arms"]["hgb"] = hgb
    z = np.load(OOF_M3, allow_pickle=True)
    assert np.array_equal(z["well"].astype(str), A["well"]), "oof_m3 の点順が canonical と不一致"
    A["arms"]["geo"] = z[geo_key].astype(np.float64)
    BL.ARM_NAMES = ARM7
    S.ARM = ARM7; S.IDX = IDX; S.NA = len(ARM7)
    G, n, wid = BL.build_gram(A)
    geom = BL.load_geom(A["well"])
    R, boot = LBE.load_recon()
    return dict(A=A, G=G, n=n, wid=wid, geom=geom, R=R, boot=boot)


def cvraw(C, w):
    return BL.cv_of(C["G"], C["n"], w)[0]


def evalfull(C, w):
    return BL.eval_point(C["A"], w, geom=C["geom"], project=True, deg=4, raw_w=0.30,
                         R=C["R"], boot=C["boot"])


def cvproj(C, w):
    return evalfull(C, w)["cv"]


def est_lb(C, w):
    """exp175 の public 井復元による推定 public LB(lb_mean)。判断軸ではないが参考。"""
    e = evalfull(C, w)["est"]
    return float(e["lb_mean"])


def convex_opt(G, n, convex_arms, lo=0.0, hi=0.9):
    """convex(subset) + pers(負許容)。exp226 convex5_pers_opt の一般化。"""
    wsub = S.affine_box(G, n, list(convex_arms), lo=lo, hi=hi)
    conv = np.array([wsub[IDX[a]] for a in convex_arms])
    best = None
    for pe in np.arange(0.0, -0.301, -0.01):
        c = conv / conv.sum() * (1 - pe)
        w = np.zeros(len(ARM7))
        for a, cc in zip(convex_arms, c):
            w[IDX[a]] = cc
        w[IDX["pers"]] = pe
        cr = BL.cv_of(G, n, w)[0]
        if best is None or cr < best[0]:
            best = (cr, w.copy())
    return best[1]


def oos_transfer(C, fit_fn):
    folds = S.make_folds(C["wid"], kind="group", K=5)
    sse = cnt = 0.0
    for f in range(5):
        tr = np.where(folds != f)[0]; ho = np.where(folds == f)[0]
        w = fit_fn(C["G"][tr], C["n"][tr])
        sse += np.einsum("a,wab,b->w", w, C["G"][ho], w).sum()
        cnt += C["n"][ho].sum()
    return float(np.sqrt(sse / cnt))


def boot_pair(sse_a, sse_b, n, B=2000):
    nf = n.astype(float); W = len(n)
    rng = np.random.RandomState(0)
    d = np.empty(B)
    for b in range(B):
        i = rng.randint(0, W, W)
        d[b] = np.sqrt(sse_b[i].sum() / nf[i].sum()) - np.sqrt(sse_a[i].sum() / nf[i].sum())
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d < 0).mean())


def sse_w(C, w):
    return np.einsum("a,wab,b->w", w, C["G"], w)


def alpha_sweep(C, wd):
    best = (0.0, 1e9, None)
    curve = []
    for a in ALPHAS:
        w = w7({k: (1 - a) * v for k, v in wd.items()}, geo=a)
        c = cvproj(C, w)
        curve.append((float(a), c))
        if c < best[1]:
            best = (float(a), c, w)
    return best, curve


def main():
    CBS = {os.path.basename(p)[len("oof_cb__"):-4]: p
           for p in sorted(glob.glob(os.path.join(HERE, "oof_cb__*.npz")))}
    CBS.pop("aug_top50", None)     # = exp218 baseline(元CB)
    print(f"[cb] 差し替え候補 CB: {list(CBS)}\n")

    rows = []
    curves = {}

    # =================== baseline (元CB, geo weight 0) ===================
    C0 = setup(geo_key="m3_d", cb_path=None)
    tgt = C0["A"]["target"]
    print("=== ① exp226 baseline 再現 / アーム単体 CV / 残差相関 ===")
    base_sse = {}
    for nm, wd in W226.items():
        w = w7(wd, 0.0)
        cr, cp = cvraw(C0, w), cvproj(C0, w)
        base_sse[nm] = sse_w(C0, w)
        print(f"  {nm:9s} raw {cr:.4f}  +proj {cp:.4f}   (exp226 実測 {CV226_PROJ[nm]})")
        rows.append(dict(option="baseline exp226", geo="-", cb="exp218", variant=nm,
                         cv_raw=cr, cv_proj=cp, alpha=0.0,
                         **{f"w_{a}": w[IDX[a]] for a in ARM7}))

    for gk in ["m3_d", "m2_d"]:
        Cg = setup(geo_key=gk, cb_path=None)
        D = np.column_stack([Cg["A"]["arms"][a] - tgt for a in ARM7])
        rho = np.corrcoef(D.T)
        cv_arm = cvraw(Cg, np.eye(len(ARM7))[IDX["geo"]])
        print(f"\n  [{gk}] 単体 honest CV = {cv_arm:.4f}")
        print(f"    残差相関 ρ vs 他アーム: "
              f"{ {a: round(rho[IDX['geo'], IDX[a]], 3) for a in ARM7 if a != 'geo'} }")
    print("\n  他アーム単体 CV:",
          {a: round(cvraw(C0, np.eye(len(ARM7))[IDX[a]]), 3) for a in ARM7 if a != "geo"})

    # =================== ② OPTION B: 独立アームとして追加 ===================
    print("\n=== ② OPTION B: exp233 を7本目のアームとして追加(既存比率固定, 1DOF α sweep) ===")
    wB = {}
    for gk in ["m3_d", "m2_d"]:
        Cg = setup(geo_key=gk, cb_path=None)
        print(f"  --- geo = {gk} ---")
        for nm, wd in W226.items():
            (a, cp, w), curve = alpha_sweep(Cg, wd)
            curves[f"{gk}|{nm}"] = curve
            wB[(gk, nm)] = (w, Cg)
            print(f"    {nm:9s} α={a:.2f}  raw {cvraw(Cg,w):.4f}  +proj {cp:.4f}  "
                  f"(exp226 {CV226_PROJ[nm]} → Δ{cp-CV226_PROJ[nm]:+.4f})")
            rows.append(dict(option="B: geo arm 追加(制約付き)", geo=gk, cb="exp218", variant=nm,
                             cv_raw=cvraw(Cg, w), cv_proj=cp, alpha=a,
                             **{f"w_{x}": w[IDX[x]] for x in ARM7}))
        w_full = convex_opt(Cg["G"], Cg["n"], CONV6)
        print(f"    [full 再最適] raw {cvraw(Cg,w_full):.4f}  +proj {cvproj(Cg,w_full):.4f}  "
              f"w={ {x: round(w_full[IDX[x]],3) for x in ARM7} }")
        rows.append(dict(option="B: full 再最適", geo=gk, cb="exp218", variant="reopt",
                         cv_raw=cvraw(Cg, w_full), cv_proj=cvproj(Cg, w_full), alpha=np.nan,
                         **{f"w_{x}": w_full[IDX[x]] for x in ARM7}))
    w_no = convex_opt(C0["G"], C0["n"], CONV5)
    print(f"  [参考: geo 抜き full 再最適] raw {cvraw(C0,w_no):.4f}  +proj {cvproj(C0,w_no):.4f}")

    # =================== ③ OPTION A / A+B ===================
    print("\n=== ③ OPTION A: hgb アーム(CB)を 幾何特徴版 CB に置換 ===")
    ctxA = {}
    for cbname, cbpath in CBS.items():
        gk = "m2_d" if ("m2" in cbname and "m3" not in cbname) else "m3_d"
        C = setup(geo_key=gk, cb_path=cbpath)
        hgb_cv = cvraw(C, np.eye(len(ARM7))[IDX["hgb"]])
        hgb_cv0 = cvraw(C0, np.eye(len(ARM7))[IDX["hgb"]])
        full = cbname in CB_FULL
        print(f"  --- CB={cbname}  (hgb arm CV {hgb_cv:.4f} vs 元CB {hgb_cv0:.4f}, "
              f"Δ{hgb_cv-hgb_cv0:+.4f}){' [full]' if full else ' [drop-in のみ]'} ---")
        for nm, wd in W226.items():
            w = w7(wd, 0.0)                                     # 重み据置(drop-in)
            cr, cp = cvraw(C, w), cvproj(C, w)
            print(f"    A   {nm:9s} [重み据置] raw {cr:.4f} +proj {cp:.4f} (Δ{cp-CV226_PROJ[nm]:+.4f})")
            rows.append(dict(option=f"A: hgb←CB[{cbname}] 重み据置", geo="-", cb=cbname, variant=nm,
                             cv_raw=cr, cv_proj=cp, alpha=0.0,
                             **{f"w_{x}": w[IDX[x]] for x in ARM7}))
        if not full:
            continue
        ctxA[cbname] = C
        wA = convex_opt(C["G"], C["n"], CONV5)
        print(f"    A   [full 再最適(geo arm 無し)] raw {cvraw(C,wA):.4f} +proj {cvproj(C,wA):.4f}")
        rows.append(dict(option=f"A: hgb←CB[{cbname}] 再最適", geo="-", cb=cbname, variant="reopt",
                         cv_raw=cvraw(C, wA), cv_proj=cvproj(C, wA), alpha=np.nan,
                         **{f"w_{x}": wA[IDX[x]] for x in ARM7}))
        for nm, wd in W226.items():                              # A+B
            (a, cp, w), curve = alpha_sweep(C, wd)
            curves[f"{cbname}|{nm}"] = curve
            print(f"    A+B {nm:9s} α={a:.2f}  +proj {cp:.4f}  (Δ{cp-CV226_PROJ[nm]:+.4f})")
            rows.append(dict(option=f"A+B: CB[{cbname}] + geo arm", geo=gk, cb=cbname, variant=nm,
                             cv_raw=cvraw(C, w), cv_proj=cp, alpha=a,
                             **{f"w_{x}": w[IDX[x]] for x in ARM7}))
        wAB = convex_opt(C["G"], C["n"], CONV6)
        print(f"    A+B [full 再最適] raw {cvraw(C,wAB):.4f} +proj {cvproj(C,wAB):.4f}  "
              f"w={ {x: round(wAB[IDX[x]],3) for x in ARM7} }")
        rows.append(dict(option=f"A+B: CB[{cbname}] 再最適", geo=gk, cb=cbname, variant="reopt",
                         cv_raw=cvraw(C, wAB), cv_proj=cvproj(C, wAB), alpha=np.nan,
                         **{f"w_{x}": wAB[IDX[x]] for x in ARM7}))

    # =================== ④ 転移ガード(nested group-5fold OOS) ===================
    print("\n=== ④ nested group-5fold OOS(重みを fold 内で再フィット → holdout, raw) ===")
    w_safe0 = w7(W226["safe"], 0.0)
    oos_fix = oos_transfer(C0, lambda g, nn: w_safe0)
    oos_no = oos_transfer(C0, lambda g, nn: convex_opt(g, nn, CONV5))
    print(f"  [元CB] exp226_safe 固定 {oos_fix:.4f} | 再最適(geo 抜き) {oos_no:.4f}")
    for gk in ["m3_d", "m2_d"]:
        Cg = setup(geo_key=gk, cb_path=None)
        o_re = oos_transfer(Cg, lambda g, nn: convex_opt(g, nn, CONV6))
        # 制約付き(α を fold 内で選ぶ)= 実運用に近い
        def fit_alpha(g, nn, wd=W226["safe"]):
            best = (1e9, None)
            for a in ALPHAS_RAW:
                w = w7({k: (1 - a) * v for k, v in wd.items()}, geo=a)
                c = BL.cv_of(g, nn, w)[0]
                if c < best[0]:
                    best = (c, w)
            return best[1]
        o_ct = oos_transfer(Cg, fit_alpha)
        print(f"  [geo={gk}] 再最適(geo込み) {o_re:.4f} (Δvs geo抜き {o_re-oos_no:+.4f}) | "
              f"制約付きα(safe) {o_ct:.4f} (Δvs safe固定 {o_ct-oos_fix:+.4f})")
    for cbname, C in ctxA.items():
        o_fix = oos_transfer(C, lambda g, nn: w_safe0)
        o_ab = oos_transfer(C, lambda g, nn: convex_opt(g, nn, CONV6))
        print(f"  [CB {cbname}] safe固定 {o_fix:.4f} (Δvs 元CB {o_fix-oos_fix:+.4f}) | A+B再最適 {o_ab:.4f}")

    # =================== ⑤ bootstrap(raw, vs exp226 safe 固定) ===================
    print("\n=== ⑤ 井単位 bootstrap(raw CV, vs exp226 safe 固定, B=2000) ===")
    n = C0["n"]
    for gk in ["m3_d", "m2_d"]:
        w, Cg = wB[(gk, "safe")]
        m, lo, hi, p = boot_pair(base_sse["safe"], sse_w(Cg, w), n)
        print(f"  B: geo={gk} 追加(safe, 制約付き)  Δ={m:+.4f} 95%CI[{lo:+.4f},{hi:+.4f}] P(改善)={p:.3f}")
    for cbname, C in ctxA.items():
        m, lo, hi, p = boot_pair(base_sse["safe"], sse_w(C, w_safe0), n)
        print(f"  A: hgb←CB[{cbname:16s}] 重み据置   Δ={m:+.4f} 95%CI[{lo:+.4f},{hi:+.4f}] P(改善)={p:.3f}")

    # =================== ⑥ 推定 public LB(exp175 復元。判断軸ではなく参考) ===================
    print("\n=== ⑥ 推定 public LB(exp175 の public 井復元, lb_mean) ===")
    print("  ※判断軸は honest CV(=private 期待)。幾何族は public 罰(+1.0)を持つので LB は伸びにくい想定")
    for nm, wd in W226.items():
        w = w7(wd, 0.0)
        print(f"  baseline exp226 {nm:9s}: CV+proj {cvproj(C0, w):.4f}  est LB {est_lb(C0, w):.4f}"
              f"  (実測 LB {'6.897' if nm=='balanced' else '7.115' if nm=='safe' else '7.160'})")
    for gk in ["m3_d", "m2_d"]:
        for nm in W226:
            w, Cg = wB[(gk, nm)]
            print(f"  B geo={gk} {nm:9s}: CV+proj {cvproj(Cg, w):.4f}  est LB {est_lb(Cg, w):.4f}")
    for cbname, C in ctxA.items():
        w = w7(W226["safe"], 0.0)
        print(f"  A CB={cbname:16s} safe : CV+proj {cvproj(C, w):.4f}  est LB {est_lb(C, w):.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "exp234_blend_results.csv"), index=False)
    print(f"\n[save] exp234_blend_results.csv ({len(res)} rows)")
    _plot(curves, res)


def _plot(curves, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        matplotlib.rcParams["font.family"] = "Hiragino Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    cols = {"safe": "tab:blue", "balanced": "tab:red", "private": "tab:green"}
    for key, curve in curves.items():
        gk, nm = key.split("|")
        if not gk.endswith("_d"):
            continue
        a = [c[0] for c in curve]; c = [c[1] for c in curve]
        ls = "-" if gk == "m3_d" else "--"
        ax[0].plot(a, c, ls, color=cols[nm], label=f"{nm} / {gk}")
        i = int(np.argmin(c)); ax[0].plot(a[i], c[i], "o", color=cols[nm], ms=6)
    for nm, v in CV226_PROJ.items():
        ax[0].axhline(v, color=cols[nm], lw=0.6, alpha=0.5)
    ax[0].set_xlabel("α(exp233 アームの重み。既存6アームは (1−α) 倍)")
    ax[0].set_ylabel("honest CV +proj (ft)")
    ax[0].set_title("OPTION B: exp233 を独立アームとして追加(実線=M3 / 破線=M2)")
    ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=0.3)

    sub = res[res.variant.isin(["safe", "balanced", "private"])]
    piv = sub.pivot_table(index="option", columns="variant", values="cv_proj")[["safe", "balanced", "private"]]
    piv = piv.sort_values("safe", ascending=False)
    piv.plot(kind="barh", ax=ax[1], color=[cols[c] for c in piv.columns])
    ax[1].axvline(7.4179, color="k", ls="--", lw=1)
    ax[1].text(7.4179, -0.6, "exp226 balanced 7.4179", fontsize=7, rotation=90, va="bottom")
    ax[1].set_xlabel("honest CV +proj (ft, 低いほど良い)")
    ax[1].set_xlim(7.05, 7.55)
    ax[1].set_title("組み込み方の比較")
    ax[1].tick_params(axis="y", labelsize=7); ax[1].legend(fontsize=8)

    fig.suptitle("exp234 — exp233 幾何アームの exp226 組み込み: A(CB 特徴差替) vs B(独立アーム追加)", fontsize=13)
    fig.tight_layout()
    p = os.path.join(HERE, "exp234_blend.png")
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()

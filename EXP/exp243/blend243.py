"""exp243: exp234a / exp234 のアーム構成に full249(yiyu, exp242) を追加し、最適ブレンド比率を模索。

ユーザ依頼: arm 構成は exp234a(A のみ = m23add CB, geo なし)/ exp234(A+B = m23add CB + geo M3 arm)の
「状態」に固定し、そこへ **full249 を新アームとして組み込んで最適ブレンド比率を探索**。
full249 の public LB ≈ 7.0-7.1(ユーザ提供)。

判断軸 = honest 773 CV(+exp094 projection deg4/raw_w0.30) = exp222/exp226/exp234 と同一。
比率探索は exp234 と同じ **制約付き β(1DOF: 既存構成を (1-β) 倍 + full249=β)** を本命とし、
full 再最適(全アーム自由)は **nested group-5fold OOS 転移ガード**付きで参考測定([[exp234]]/[[exp222]]:
full 再最適は anti-transfer)。est public LB は exp236 アンカーモデル(mpub に full249=7.05, +0.424 bias 補正)。

  EXP/exp008/.venv/bin/python EXP/exp243/blend243.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in ["exp222", "exp213", "exp226", "exp234"]:
    sys.path.insert(0, os.path.join(ROOT, "EXP", p))
import blend222 as B222       # noqa: E402
import strategies213 as S     # noqa: E402
import optimize226 as O226    # noqa: E402
BL = B222.BL
CAL = B222.CAL
LBE = O226.LBE

CB_M23 = os.path.join(ROOT, "EXP", "exp234", "oof_cb__aug_top50_m23add.npz")
OOF_M3 = os.path.join(ROOT, "EXP", "exp234", "oof_m3.npz")
OOF_F249 = os.path.join(ROOT, "EXP", "exp242", "artifacts", "full", "oof_full249.npz")

ARM8 = ["pf", "hgb", "cnn", "warp", "pers", "hmm", "geo", "full249"]
IDX = {a: i for i, a in enumerate(ARM8)}
# full 再最適の convex 集合(pers は負許容で別枠、full249 を含める)
CONV_A = ("pf", "hgb", "cnn", "warp", "hmm", "full249")            # exp234a base(geo 抜き)+ full249
CONV_AB = ("pf", "hgb", "cnn", "warp", "hmm", "geo", "full249")    # exp234 base + full249

# exp236 検証済み per-arm public LB アンカー + full249=7.05(ユーザ提供 7.0-7.1 の中央)
LB_PUB = dict(pf=8.098, hgb=8.015, cnn=9.107, warp=9.422, pers=15.883, hmm=8.604, geo=10.359, full249=7.05)
BIAS = 0.424   # exp236: pub_pred は実測より平均 0.424 楽観 → +0.424 で bias 補正

# ---- exp234 の deployed 重み(exp234_final_candidates.csv より, m23add CB) ----
W234A = {  # A のみ(geo=0), = exp226 重み据置
    "safe":     dict(pf=0.1848, hgb=0.4158, cnn=0.1848, warp=0.1386, pers=-0.084, hmm=0.16, geo=0.0),
    "balanced": dict(pf=0.2772, hgb=0.3780, cnn=0.1008, warp=0.2520, pers=-0.168, hmm=0.16, geo=0.0),
    "private":  dict(pf=0.1449, hgb=0.4347, cnn=0.1932, warp=0.1932, pers=-0.126, hmm=0.16, geo=0.0),
}
W234 = {   # A+B(geo=m3_d, 制約付き α)
    "safe":     dict(pf=0.158928, hgb=0.357588, cnn=0.158928, warp=0.119196, pers=-0.07224, hmm=0.1376, geo=0.14),
    "balanced": dict(pf=0.221760, hgb=0.302400, cnn=0.080640, warp=0.201600, pers=-0.13440, hmm=0.1280, geo=0.20),
    "private":  dict(pf=0.124614, hgb=0.373842, cnn=0.166152, warp=0.166152, pers=-0.10836, hmm=0.1376, geo=0.14),
}
CV_REF = {  # exp234_final_candidates.csv の cv_proj(検算用)
    ("A", "safe"): 7.3578, ("A", "balanced"): 7.3582, ("A", "private"): 7.3128,
    ("AB", "safe"): 7.2872, ("AB", "balanced"): 7.2184, ("AB", "private"): 7.2448,
}
BETAS = np.round(np.arange(0.0, 0.5001, 0.02), 2)


def w8(dd, full249=0.0):
    w = np.zeros(len(ARM8))
    for a, v in dd.items():
        w[IDX[a]] = v
    w[IDX["full249"]] = full249
    return w


def setup():
    A = O226.assemble6()                                     # pf/hgb/cnn/warp/pers/hmm
    A["arms"]["hgb"] = np.load(CB_M23)["d_sub1"].astype(np.float64)     # → m23add CB(exp234)
    z3 = np.load(OOF_M3, allow_pickle=True)
    assert np.array_equal(z3["well"].astype(str), A["well"]), "oof_m3 点順不一致"
    A["arms"]["geo"] = z3["m3_d"].astype(np.float64)
    zf = np.load(OOF_F249, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), A["well"]), "full249 点順が canonical と不一致"
    A["arms"]["full249"] = zf["oof"].astype(np.float64)
    BL.ARM_NAMES = ARM8
    S.ARM = ARM8; S.IDX = IDX; S.NA = len(ARM8)
    G, n, wid = BL.build_gram(A)
    geom = BL.load_geom(A["well"])
    R, boot = LBE.load_recon()
    tgt = A["target"]
    D = np.column_stack([A["arms"][a] - tgt for a in ARM8])
    rho = np.corrcoef(D.T)
    return dict(A=A, G=G, n=n, wid=wid, geom=geom, R=R, boot=boot, rho=rho, tgt=tgt)


def cvraw(C, w):
    return BL.cv_of(C["G"], C["n"], w)[0]


def cvproj(C, w):
    return BL.eval_point(C["A"], w, geom=C["geom"], project=True, deg=4, raw_w=0.30,
                         R=C["R"], boot=C["boot"])["cv"]


def est_lb(C, w, mpub=None):
    """exp236 アンカーモデル: model_rmse(w, mpub, ρ) + dproj + bias。"""
    if mpub is None:
        mpub = np.array([LB_PUB[a] for a in ARM8])
    pub_raw = CAL.model_rmse(w, mpub, C["rho"])
    dproj = cvproj(C, w) - cvraw(C, w)
    return float(pub_raw + dproj + BIAS)


def sse_w(C, w):
    return np.einsum("a,wab,b->w", w, C["G"], w)


def beta_sweep(C, w_base):
    """既存構成 w_base を (1-β) 倍 + full249=β。honest CV +proj 最小の β。"""
    best = (0.0, 1e9, w_base.copy())
    curve = []
    for b in BETAS:
        w = (1 - b) * w_base
        w[IDX["full249"]] = b
        c = cvproj(C, w)
        curve.append((float(b), c))
        if c < best[1]:
            best = (float(b), c, w.copy())
    return best, curve


def convex_opt(C, convex_arms, lo=0.0, hi=0.9):
    """convex(subset)+pers(負許容)。exp234 convex_opt の一般化。"""
    wsub = S.affine_box(C["G"], C["n"], list(convex_arms), lo=lo, hi=hi)
    conv = np.array([wsub[IDX[a]] for a in convex_arms])
    best = None
    for pe in np.arange(0.0, -0.301, -0.01):
        c = conv / conv.sum() * (1 - pe)
        w = np.zeros(len(ARM8))
        for a, cc in zip(convex_arms, c):
            w[IDX[a]] = cc
        w[IDX["pers"]] = pe
        cr = cvraw(C, w)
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
    nf = n.astype(float); W = len(n); rng = np.random.RandomState(0); d = np.empty(B)
    for b in range(B):
        i = rng.randint(0, W, W)
        d[b] = np.sqrt(sse_b[i].sum() / nf[i].sum()) - np.sqrt(sse_a[i].sum() / nf[i].sum())
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d < 0).mean())


def main():
    C = setup()
    n = C["n"]
    print(f"[setup] arms={ARM8}  N={len(C['tgt']):,} wells={len(n)}")
    print("[arm honest CV]", {a: round(cvraw(C, np.eye(8)[IDX[a]]), 3) for a in ARM8})
    print("[full249 残差相関 ρ]",
          {a: round(C["rho"][IDX["full249"], IDX[a]], 3) for a in ARM8 if a != "full249"})
    print(f"[full249 public 有利度] LB {LB_PUB['full249']} − CV "
          f"{cvraw(C, np.eye(8)[IDX['full249']]):.3f} = {LB_PUB['full249']-cvraw(C, np.eye(8)[IDX['full249']]):+.3f}\n")

    bases = {"A": W234A, "AB": W234}
    rows = []
    curves = {}
    base_sse = {}

    for state, WD in bases.items():
        label = "exp234a(A: m23add CB, geo無)" if state == "A" else "exp234(A+B: m23add CB + geo M3)"
        print(f"===== base = {label} =====")
        for nm, wd in WD.items():
            wb = w8(wd, 0.0)
            cvp0 = cvproj(C, wb)
            ref = CV_REF[(state, nm)]
            base_sse[(state, nm)] = sse_w(C, wb)
            elb0 = est_lb(C, wb)
            print(f"  [{nm:8s}] base 再現 CV+proj {cvp0:.4f} (CSV {ref}, Δ{cvp0-ref:+.4f})  est LB {elb0:.4f}")
            rows.append(dict(base=state, variant=nm, beta=0.0, cv_proj=cvp0, est_lb=elb0,
                             d_vs_base=0.0, **{f"w_{a}": wb[IDX[a]] for a in ARM8}))
            # --- 制約付き β sweep(full249 追加) ---
            (b, cvp, w), curve = beta_sweep(C, wb)
            curves[f"{state}|{nm}"] = curve
            elb = est_lb(C, w)
            m, lo, hi, p = boot_pair(base_sse[(state, nm)], sse_w(C, w), n)
            print(f"           +full249 β={b:.2f}  CV+proj {cvp:.4f} (Δvs base {cvp-cvp0:+.4f})  "
                  f"est LB {elb:.4f} (Δ{elb-elb0:+.4f})  boot P={p:.3f}")
            rows.append(dict(base=state, variant=nm, beta=b, cv_proj=cvp, est_lb=elb,
                             d_vs_base=cvp - cvp0, boot_delta=m, boot_lo=lo, boot_hi=hi, p_improve=p,
                             **{f"w_{a}": w[IDX[a]] for a in ARM8}))
        # --- full 再最適(全アーム自由, 参考) + OOS 転移ガード ---
        conv = CONV_A if state == "A" else CONV_AB
        w_re = convex_opt(C, conv)
        oos_fix = oos_transfer(C, lambda g, nn, wb=w8(WD["safe"], 0.0): wb)
        oos_re = oos_transfer(C, lambda g, nn, cv=conv: convex_opt_g(C, g, nn, cv))
        print(f"  [full 再最適(full249込)] CV+proj {cvproj(C,w_re):.4f}  "
              f"w={ {a: round(w_re[IDX[a]],3) for a in ARM8 if abs(w_re[IDX[a]])>1e-4} }")
        print(f"  [OOS 転移] safe固定 {oos_fix:.4f} | full再最適 {oos_re:.4f} "
              f"(Δ{oos_re-oos_fix:+.4f}, {'🔴anti-transfer' if oos_re>oos_fix else '🟢transfers'})\n")
        rows.append(dict(base=state, variant="full_reopt", beta=np.nan, cv_proj=cvproj(C, w_re),
                         est_lb=est_lb(C, w_re), oos_reopt=oos_re, oos_fix=oos_fix,
                         **{f"w_{a}": w_re[IDX[a]] for a in ARM8}))

    # est LB の full249 anchor 感度(7.0 / 7.05 / 7.1)
    print("===== est public LB: full249 anchor 感度 =====")
    for state, WD in bases.items():
        for nm in WD:
            r = next(x for x in rows if x["base"] == state and x["variant"] == nm and x["beta"] > 0)
            w = np.array([r[f"w_{a}"] for a in ARM8])
            lbs = []
            for anc in [7.0, 7.05, 7.1]:
                mp = np.array([LB_PUB[a] if a != "full249" else anc for a in ARM8])
                lbs.append(est_lb(C, w, mp))
            print(f"  {state:2s} {nm:8s} β={r['beta']:.2f}: est LB @7.0/7.05/7.1 = "
                  f"{lbs[0]:.3f} / {lbs[1]:.3f} / {lbs[2]:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "exp243_results.csv"), index=False)
    print(f"\n[save] exp243_results.csv ({len(res)} rows)")
    _plot(curves, res)


def convex_opt_g(C, G, n, convex_arms, lo=0.0, hi=0.9):
    """convex_opt の Gram/n 差し込み版(OOS 用)。"""
    wsub = S.affine_box(G, n, list(convex_arms), lo=lo, hi=hi)
    conv = np.array([wsub[IDX[a]] for a in convex_arms])
    best = None
    for pe in np.arange(0.0, -0.301, -0.01):
        c = conv / conv.sum() * (1 - pe)
        w = np.zeros(len(ARM8))
        for a, cc in zip(convex_arms, c):
            w[IDX[a]] = cc
        w[IDX["pers"]] = pe
        cr = BL.cv_of(G, n, w)[0]
        if best is None or cr < best[0]:
            best = (cr, w.copy())
    return best[1]


def _plot(curves, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        matplotlib.rcParams["font.family"] = "Hiragino Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    cols = {"safe": "tab:blue", "balanced": "tab:red", "private": "tab:green"}
    for key, curve in curves.items():
        state, nm = key.split("|")
        a = [c[0] for c in curve]; c = [c[1] for c in curve]
        ls = "-" if state == "A" else "--"
        ax[0].plot(a, c, ls, color=cols[nm], label=f"{nm} / {'exp234a' if state=='A' else 'exp234'}")
        i = int(np.argmin(c)); ax[0].plot(a[i], c[i], "o", color=cols[nm], ms=7)
    ax[0].set_xlabel("β (full249 の重み。既存構成は (1−β) 倍)")
    ax[0].set_ylabel("honest CV +proj (ft, 低いほど良い)")
    ax[0].set_title("full249 を追加した制約付き β sweep\n(実線=exp234a base / 破線=exp234 base)")
    ax[0].legend(fontsize=8, ncol=2); ax[0].grid(alpha=0.3)

    sub = res[res.variant.isin(["safe", "balanced", "private"])].copy()
    sub["tag"] = sub["base"].map({"A": "exp234a", "AB": "exp234"}) + "+f249_" + sub["variant"] + \
        sub["beta"].map(lambda b: f"(β{b:.2f})" if b > 0 else "(base)")
    sub = sub.sort_values("cv_proj", ascending=False)
    y = np.arange(len(sub))
    ax[1].barh(y, sub["cv_proj"], color=[cols[v] for v in sub["variant"]])
    ax[1].set_yticks(y); ax[1].set_yticklabels(sub["tag"], fontsize=6)
    for anc, lab in [(7.1774, "exp234 balanced 7.177"), (7.2184, "")]:
        ax[1].axvline(anc, color="k", ls="--", lw=0.8)
    ax[1].text(7.1774, len(sub) - 0.5, "exp234 bal 7.177", fontsize=7, rotation=90, va="top")
    ax[1].set_xlabel("honest CV +proj (ft)")
    ax[1].set_xlim(6.9, 7.45)
    ax[1].set_title("full249 追加の効果(base vs +full249)")

    fig.suptitle("exp243 — exp234a/exp234 に full249(yiyu) を追加, 最適ブレンド比率", fontsize=13)
    fig.tight_layout()
    p = os.path.join(HERE, "exp243_blend.png")
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()

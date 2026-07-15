"""
exp229 案1-A — ★決定軸: 本線6アームブレンド([[exp226]])への drop-in。

[[exp229 idea5]] の教訓:「アームの分散削減 ≠ blend 改善。むしろ有害でありうる」。
standalone が −0.41 有意に良くなったのに本線6アーム drop-in では悪化した(warp のスタック
全体からの脱相関が崩れたため)。よって**採否は standalone でも 2アーム proxy でもなく、
本線6アーム(pf/hgb/cnn/warp/pers/hmm)の deploy 重み固定 drop-in で決める**。
(重み再最適はしない = [[exp222]]/[[exp210]] で anti-transfer 確認済)

  ../../exp008/.venv/bin/python dropin_idea1.py --arm oof_reanchor_both_raw.npz
出力: dropin_{tag}.json, fig_dropin_{tag}.png
"""
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp226"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp222"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp213"))
import blend222 as B222              # noqa
import strategies213 as S            # noqa
import lb_estimate as LBE            # noqa
BL = B222.BL

ARM6 = ["pf", "hgb", "cnn", "warp", "pers", "hmm"]
HMM_OOF = os.path.join(ROOT, "EXP", "exp223", "cv773_hmm.npz")

# exp226 deploy 重み(6アーム, Σ=1)。build_submission_nb.py と一致。ref = warp=exp207 のときの proj CV。
DEPLOY = {
    "safe":     dict(w=(0.1848, 0.4158, 0.1848, 0.1386), pers=-0.084, hmm=0.16, ref=7.4325),
    "private":  dict(w=(0.1449, 0.4347, 0.1932, 0.1932), pers=-0.126, hmm=0.16, ref=7.3798),
    "balanced": dict(w=(0.2772, 0.3780, 0.1008, 0.2520), pers=-0.168, hmm=0.16, ref=7.4179),
}


def w6(d):
    return np.array([d["w"][0], d["w"][1], d["w"][2], d["w"][3], d["pers"], d["hmm"]], float)


def assemble6(warp_delta=None):
    """exp226 assemble6 と同一。warp_delta を渡すと warp アームだけ差し替える。"""
    A5 = B222.assemble()
    well, target = A5["well"], A5["target"]
    z = np.load(HMM_OOF, allow_pickle=True)
    well_h = np.repeat(z["wid"].astype(str), z["n"])
    assert np.array_equal(well_h, well), "HMM well 順不一致"
    hmm = (z["hmm"].astype(np.float64) - z["true"].astype(np.float64)) + target
    arms = dict(A5["arms"]); arms["hmm"] = hmm
    if warp_delta is not None:
        arms["warp"] = warp_delta
    return dict(well=well, target=target, arms=arms, parts=A5["parts"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="oof_reanchor_both_raw.npz", help="案1-A の WARP OOF npz(wid,pred,true,n)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or os.path.splitext(os.path.basename(a.arm))[0].replace("oof_", "")

    BL.ARM_NAMES = ARM6
    S.ARM = ARM6; S.IDX = {x: i for i, x in enumerate(ARM6)}; S.NA = len(ARM6)

    # ---- baseline(warp = exp207 raw)----
    A_base = assemble6()
    well, target = A_base["well"], A_base["target"]

    # ---- 案1-A の warp アーム(同一構成: delta = pred - true + target)----
    z = np.load(os.path.join(HERE, a.arm), allow_pickle=True)
    well_n = np.repeat(z["wid"].astype(str), z["n"].astype(int))
    assert np.array_equal(well_n, well), "案1-A の well 順が exp034 canonical と不一致"
    warp_new = (z["pred"].astype(np.float64) - z["true"].astype(np.float64)) + target
    A_new = assemble6(warp_delta=warp_new)

    geom = BL.load_geom(well)
    R, boot = LBE.load_recon()
    G_b, n, wid = BL.build_gram(A_base)
    G_m, n2, _ = BL.build_gram(A_new)
    assert np.array_equal(n, n2)

    def cvraw(G, w): return BL.cv_of(G, n, w)[0]
    def cvproj(A, w): return BL.eval_point(A, w, geom=geom, project=True, deg=4,
                                           raw_w=0.30, R=R, boot=boot)["cv"]

    # ---- アーム単体 CV と 残差相関(スタック全体からの脱相関が保たれるか)----
    def arm_stats(A, G):
        cv = {x: round(cvraw(G, np.eye(6)[i]), 3) for i, x in enumerate(ARM6)}
        D = np.column_stack([A["arms"][x] - target for x in ARM6])
        return cv, np.corrcoef(D.T)
    cv_b, rho_b = arm_stats(A_base, G_b)
    cv_m, rho_m = arm_stats(A_new, G_m)
    iw = ARM6.index("warp")
    rho_wb = {x: round(float(rho_b[iw, i]), 3) for i, x in enumerate(ARM6) if x != "warp"}
    rho_wm = {x: round(float(rho_m[iw, i]), 3) for i, x in enumerate(ARM6) if x != "warp"}

    print("=== アーム単体 honest CV ===")
    print("  baseline(warp=exp207):", cv_b)
    print(f"  {tag:22s}:", cv_m, " ← warp のみ差替")
    print("\n=== warp の対他アーム残差相関 ρ(スタックからの脱相関が保たれているか)===")
    print("  baseline :", rho_wb)
    print(f"  {tag:9s}:", rho_wm)
    print("  Δρ       :", {x: round(rho_wm[x] - rho_wb[x], 3) for x in rho_wb})

    print("\n=== ★drop-in(exp226 deploy 重み固定, 再最適なし)===")
    rows = {}
    for name, d in DEPLOY.items():
        w = w6(d)
        rb, rm = cvraw(G_b, w), cvraw(G_m, w)
        pb, pm = cvproj(A_base, w), cvproj(A_new, w)
        rows[name] = dict(raw_base=round(rb, 4), raw_new=round(rm, 4), d_raw=round(rm - rb, 4),
                          proj_base=round(pb, 4), proj_new=round(pm, 4), d_proj=round(pm - pb, 4), ref=d["ref"])
        gate = "✅" if abs(pb - d["ref"]) < 0.01 else "⚠"
        print(f"  {name:9s}: proj base={pb:.4f}(ref {d['ref']} {gate}) → new={pm:.4f}  "
              f"**Δ={pm-pb:+.4f}**   | raw {rb:.4f}→{rm:.4f} (Δ{rm-rb:+.4f})")

    # ---- bootstrap(safe 重みでの drop-in Δ)----
    w_safe = w6(DEPLOY["safe"])
    sse_b = np.einsum("a,wab,b->w", w_safe, G_b, w_safe)
    sse_m = np.einsum("a,wab,b->w", w_safe, G_m, w_safe)
    rng = np.random.RandomState(2291); B = 3000; W = len(n); nf = n.astype(float)
    dd = np.empty(B)
    for b in range(B):
        idx = rng.randint(0, W, W)
        dd[b] = np.sqrt(sse_m[idx].sum() / nf[idx].sum()) - np.sqrt(sse_b[idx].sum() / nf[idx].sum())
    ci = dict(mean=round(float(dd.mean()), 4), lo=round(float(np.percentile(dd, 2.5)), 4),
              hi=round(float(np.percentile(dd, 97.5)), 4), p_improve=round(float((dd < 0).mean()), 3))
    print(f"\n=== bootstrap(safe 重み, raw CV, B=3000)===\n  Δ({tag} − baseline) = {ci}")

    out = dict(tag=tag, arm_cv_base=cv_b, arm_cv_new=cv_m, rho_warp_base=rho_wb, rho_warp_new=rho_wm,
               dropin=rows, bootstrap_safe=ci)
    json.dump(out, open(os.path.join(HERE, f"dropin_{tag}.json"), "w"), indent=2, ensure_ascii=False)

    # ---- 図 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    names = list(DEPLOY)
    x = np.arange(len(names)); wd = 0.36
    ax[0].bar(x - wd/2, [rows[k]["proj_base"] for k in names], wd, label="baseline (warp=exp207)", color="#55A868")
    ax[0].bar(x + wd/2, [rows[k]["proj_new"] for k in names], wd, label=f"warp = {tag}", color="#C44E52")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names)
    lo = min(min(rows[k]["proj_base"], rows[k]["proj_new"]) for k in names)
    hi = max(max(rows[k]["proj_base"], rows[k]["proj_new"]) for k in names)
    ax[0].set_ylim(lo - 0.08, hi + 0.08)
    ax[0].set(ylabel="honest CV + proj (ft)", title="(a) ★本線6アーム drop-in(重み固定)")
    ax[0].legend(fontsize=8)
    for i, k in enumerate(names):
        ax[0].text(i, max(rows[k]["proj_base"], rows[k]["proj_new"]) + 0.01,
                   f"Δ{rows[k]['d_proj']:+.3f}", ha="center", fontsize=9)
    keys = [x for x in ARM6 if x != "warp"]
    ax[1].bar(np.arange(len(keys)) - wd/2, [rho_wb[x] for x in keys], wd, label="baseline", color="#55A868")
    ax[1].bar(np.arange(len(keys)) + wd/2, [rho_wm[x] for x in keys], wd, label=tag, color="#C44E52")
    ax[1].set_xticks(np.arange(len(keys))); ax[1].set_xticklabels(keys)
    ax[1].set(ylabel="ρ(warp残差, 他アーム残差)", title="(b) warp のスタックからの脱相関")
    ax[1].legend(fontsize=8)
    ax[2].hist(dd, bins=50, color="#4C72B0", alpha=.8); ax[2].axvline(0, c="k", lw=.8)
    ax[2].set(xlabel="Δ CV (ft, −=改善)", title=f"(c) bootstrap safe: mean={ci['mean']:+.3f}\nP(改善)={ci['p_improve']}")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, f"fig_dropin_{tag}.png"), dpi=120); plt.close()
    print(f"\n[idea1] -> dropin_{tag}.json / fig_dropin_{tag}.png")


if __name__ == "__main__":
    main()

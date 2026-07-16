"""
exp240 敵対検証 V3 / W2 — 独立再検証(probe_W2.py は使わない)。

W2主張:「GR駆動増分は地層面 dEGFDL も絶対レベルも計算していない(両方 corr≈0)。
GR が計算するのは -dZ(既知の縦運動)を幾何ゲートで補正して真の dTVT を復元する増分」。

★核心の独立化:
- IG に一切依存しない model-difference 経路で GR駆動を取り直す:
    moddiff_gr(s) = Δ_s[ pred_all_notw(s) - pred_geom(s) ]  (exp214 独立学習2モデルの差)
    → last_tvt はキャンセル。WARP forward も IG も不要。
  これを compute_dEGFDL / negdZ / dTVT_true / level と per-well & pooled 相関し、
  W2 の IG 由来 corr と一致するか確認。

★スプリアス相関の排除(自己相関で過大化していないか):
  (S1) 円環シフト null: 各井で target を巡回シフト(|lag|≥20)し、FFT で全ラグの
       正規化循環相互相関を厳密計算 → その井固有の null 分布。真値 corr(lag=0)が
       null をどれだけ超えるか(z, percentile)。自己相関・レベルを完全保存した最強の null。
  (S2) 井シャッフル derangement null: moddiff_gr[i] と target[perm(i)] を対にした
       偽ペアの per-well 平均 corr 分布。
  (S3) 非重複ブロック平均: block size B で平均してから相関(高周波自己相関を除去)。
       negdZ 相関が B を上げても残る=真の低周波関係、dEGFDL は 0 のまま=無関係。

★対照:GR駆動 vs 絶対レベル=無相関 を独立確認。

出力: res_W2_verify.json(全数値) / figs/W2verify_*.png
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_lib2 as P2

RNG = np.random.default_rng(20260715)


# ---------- helpers ----------
def pcorr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a = a[m]; b = b[m]
    if len(a) < 5 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0:
        return dict(mean=None, median=None, q25=None, q75=None, n=0)
    return dict(mean=float(np.mean(a)), median=float(np.median(a)),
                q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)),
                sd=float(np.std(a)), n=int(len(a)))


def circular_xcorr_null(a, b, min_lag=20):
    """正規化循環相互相関 c[k]=corr(a, roll(b,k)) を全ラグ FFT で計算。
    return (true_corr=c[0], null_vals=c[|k|>=min_lag])。a,b は同長。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a = a[m]; b = b[m]
    L = len(a)
    if L < 4 * min_lag or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan, np.array([])
    az = (a - a.mean()) / a.std()
    bz = (b - b.mean()) / b.std()
    # c[k] = (1/L) sum_n az[n] bz[n-k]  (roll(b,k) shifts b forward by k)
    fa = np.fft.rfft(az); fb = np.fft.rfft(bz)
    cc = np.fft.irfft(fa * np.conj(fb), n=L) / L      # cc[k]=corr(az, roll(bz,k))? see sign
    true = float(cc[0])
    lags = np.arange(L)
    keep = (lags >= min_lag) & (lags <= L - min_lag)
    return true, cc[keep].astype(float)


def blocks_mean(x, B):
    x = np.asarray(x, float)
    L = (len(x) // B) * B
    if L < B:
        return np.array([])
    return x[:L].reshape(-1, B).mean(axis=1)


# ---------- build per-well model-diff series (IG-free) ----------
def build():
    wells = P2.PL.load_wells()
    wd = {w["wid"]: w for w in wells}
    pr_g, tr_g = P2.load_exp214_ablation("geom")
    pr_a, tr_a = P2.load_exp214_ablation("all_notw")
    # sanity: ablation OOF reproduces exp214 numbers
    def oof(pr, tr):
        sse = sum(float(np.sum((pr[w] - tr[w]) ** 2)) for w in pr)
        nn = sum(len(pr[w]) for w in pr)
        return float(np.sqrt(sse / nn))
    oof_g = oof(pr_g, tr_g); oof_a = oof(pr_a, tr_a)

    recs = []
    for wid in pr_g:
        w = wd[wid]
        D = pr_a[wid].astype(np.float64) - pr_g[wid].astype(np.float64)     # GR-added TVT (absolute contribution, level)
        moddiff = np.concatenate([[D[0]], np.diff(D)])                      # GR increment (IG-free)
        dEGFDL = P2.compute_dEGFDL(w)                                       # dTVT+dZ, s0=0
        tvt = w["target_tvt"].astype(np.float64)
        dTVT = np.concatenate([[0.0], np.diff(tvt)])
        z_rel = w["features"][:, 7].astype(np.float64)
        negdZ = np.concatenate([[0.0], -np.diff(z_rel)])
        recs.append(dict(wid=wid, fold=int(w["fold"]),
                         moddiff=moddiff, cumD=D, pred_a=pr_a[wid].astype(np.float64),
                         dEGFDL=dEGFDL, dTVT=dTVT, negdZ=negdZ,
                         last_tvt=float(w["last_tvt"])))
    return recs, dict(oof_geom=oof_g, oof_all_notw=oof_a)


def main():
    t0 = time.time()
    recs, oof = build()
    n = len(recs)
    print(f"[verifyW2] {n} wells; exp214 OOF geom={oof['oof_geom']:.4f}(exp14.1487) "
          f"all_notw={oof['oof_all_notw']:.4f}(exp11.5705)")

    # ---- (1) model-diff per-well & pooled correlations (drop s=0) ----
    targets = ["dEGFDL", "negdZ", "dTVT"]
    perwell = {t: [] for t in targets}
    perwell_level = []          # moddiff increment vs GR's own cumulative level (cumD)  -> control
    perwell_predlevel = []      # moddiff increment vs predicted absolute level (pred_a) -> control
    for r in recs:
        for t in targets:
            perwell[t].append(pcorr(r["moddiff"][1:], r[t][1:]))
        perwell_level.append(pcorr(r["moddiff"], r["cumD"]))
        perwell_predlevel.append(pcorr(r["moddiff"], r["pred_a"]))
    perwell = {t: np.array(v, float) for t, v in perwell.items()}
    perwell_level = np.array(perwell_level, float)
    perwell_predlevel = np.array(perwell_predlevel, float)

    pooled = {}
    for t in targets:
        A = np.concatenate([r["moddiff"][1:] for r in recs])
        B = np.concatenate([r[t][1:] for r in recs])
        pooled[t] = pcorr(A, B)
    A_all = np.concatenate([r["moddiff"] for r in recs])
    pooled["level_cumD"] = pcorr(A_all, np.concatenate([r["cumD"] for r in recs]))
    pooled["level_pred_a"] = pcorr(A_all, np.concatenate([r["pred_a"] for r in recs]))

    print(f"[verifyW2] model-diff perwell mean: dEGFDL={perwell['dEGFDL'].mean():.4f} "
          f"negdZ={perwell['negdZ'].mean():.4f} dTVT={perwell['dTVT'].mean():.4f} "
          f"level(cumD)={np.nanmean(perwell_level):.4f}")

    # ---- (S1) circular-shift null per well (drop s=0 first) ----
    s1 = {}
    for t in targets + ["cumD_level"]:
        true_list = []; nullmean_list = []; nullsd_list = []; z_list = []; pct_list = []
        for r in recs:
            if t == "cumD_level":
                a = r["moddiff"]; b = r["cumD"]
            else:
                a = r["moddiff"][1:]; b = r[t][1:]
            tr_c, nul = circular_xcorr_null(a, b, min_lag=20)
            if not np.isfinite(tr_c) or len(nul) < 20:
                continue
            true_list.append(tr_c)
            nm = float(np.mean(nul)); nsd = float(np.std(nul))
            nullmean_list.append(nm); nullsd_list.append(nsd)
            z_list.append((tr_c - nm) / (nsd + 1e-12))
            pct_list.append(float(np.mean(nul < tr_c)))   # fraction of null below true
        s1[t] = dict(
            true=summ(true_list), null_mean=summ(nullmean_list), null_sd=summ(nullsd_list),
            z=summ(z_list), pct_true_above_null=summ(pct_list),
            frac_wells_true_gt_null_p95=float(np.mean(np.array(pct_list) > 0.95)),
            frac_wells_true_lt_null_p05=float(np.mean(np.array(pct_list) < 0.05)),
            n=len(true_list))
    print(f"[verifyW2][S1 circ-shift] negdZ: true_mean={s1['negdZ']['true']['mean']:.4f} "
          f"nullmean={s1['negdZ']['null_mean']['mean']:.4f} z_mean={s1['negdZ']['z']['mean']:.3f} "
          f"frac>p95={s1['negdZ']['frac_wells_true_gt_null_p95']:.3f}")
    print(f"[verifyW2][S1 circ-shift] dEGFDL: true_mean={s1['dEGFDL']['true']['mean']:.4f} "
          f"nullmean={s1['dEGFDL']['null_mean']['mean']:.4f} z_mean={s1['dEGFDL']['z']['mean']:.3f} "
          f"frac>p95={s1['dEGFDL']['frac_wells_true_gt_null_p95']:.3f}")

    # ---- (S2) well-shuffle derangement null (per-well mean corr distribution) ----
    R = 300
    s2 = {}
    idx = np.arange(n)
    for t in targets:
        moddiffs = [r["moddiff"][1:] for r in recs]
        tgts = [r[t][1:] for r in recs]
        true_pw = np.array([pcorr(moddiffs[i], tgts[i]) for i in idx], float)
        true_mean = float(np.nanmean(true_pw))
        null_means = []
        for _ in range(R):
            perm = RNG.permutation(n)
            # ensure derangement-ish (avoid identity fixpoints dominance)
            fix = perm == idx
            if fix.any():
                perm[fix] = perm[np.roll(np.where(fix)[0], 1)] if fix.sum() > 1 else (perm[fix] + 1) % n
            cs = []
            for i in idx:
                a = moddiffs[i]; b = tgts[perm[i]]
                L = min(len(a), len(b))
                if L < 30:
                    continue
                cs.append(pcorr(a[:L], b[:L]))
            null_means.append(np.nanmean(cs))
        null_means = np.array(null_means, float)
        s2[t] = dict(true_perwell_mean=true_mean,
                     null_mean=float(np.mean(null_means)), null_sd=float(np.std(null_means)),
                     null_q025=float(np.percentile(null_means, 2.5)),
                     null_q975=float(np.percentile(null_means, 97.5)),
                     z=float((true_mean - np.mean(null_means)) / (np.std(null_means) + 1e-12)),
                     emp_p_true_ge_null=float(np.mean(null_means >= true_mean)), R=R)
    print(f"[verifyW2][S2 shuffle] negdZ: true={s2['negdZ']['true_perwell_mean']:.4f} "
          f"null={s2['negdZ']['null_mean']:.4f}±{s2['negdZ']['null_sd']:.4f} z={s2['negdZ']['z']:.2f}")
    print(f"[verifyW2][S2 shuffle] dEGFDL: true={s2['dEGFDL']['true_perwell_mean']:.4f} "
          f"null={s2['dEGFDL']['null_mean']:.4f}±{s2['dEGFDL']['null_sd']:.4f} z={s2['dEGFDL']['z']:.2f}")

    # ---- (S3) non-overlapping block-average correlation ----
    s3 = {}
    for B in [1, 5, 10, 20, 40]:
        row = {}
        for t in targets:
            pw = []
            Ap = []; Bp = []
            for r in recs:
                a = blocks_mean(r["moddiff"][1:], B); b = blocks_mean(r[t][1:], B)
                if len(a) >= 5:
                    pw.append(pcorr(a, b)); Ap.append(a); Bp.append(b)
            row[t] = dict(perwell_mean=float(np.nanmean(pw)),
                          perwell_median=float(np.nanmedian(pw)),
                          pooled=pcorr(np.concatenate(Ap), np.concatenate(Bp)),
                          n=len(pw))
        s3[f"B{B}"] = row
    print("[verifyW2][S3 block-avg] negdZ pooled by B:",
          {B: round(s3[f'B{B}']['negdZ']['pooled'], 3) for B in [1, 5, 10, 20, 40]})
    print("[verifyW2][S3 block-avg] dEGFDL pooled by B:",
          {B: round(s3[f'B{B}']['dEGFDL']['pooled'], 3) for B in [1, 5, 10, 20, 40]})

    # ---- assemble ----
    out = dict(
        n_wells=n,
        exp214_oof=oof,
        model_diff_perwell={t: summ(perwell[t]) for t in targets},
        model_diff_perwell_level=summ(perwell_level),
        model_diff_perwell_predlevel=summ(perwell_predlevel),
        model_diff_pooled=pooled,
        W2_claimed=dict(  # for side-by-side
            corr_GR_dEGFDL_pooled=0.0021, corr_GR_dEGFDL_modeldiff_pooled=0.0125,
            corr_GR_dEGFDL_modeldiff_perwell=0.054, corr_GR_dEGFDL_perwell_mean=0.036,
            corr_GR_negdZ_perwell_mean=0.331, corr_GR_negdZ_perwell_median=0.375,
            corr_GR_dTVTtrue_perwell=0.275, corr_GR_level_perwell_mean=-0.011),
        spurious_S1_circular_shift=s1,
        spurious_S2_well_shuffle=s2,
        spurious_S3_block_average=s3,
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(HERE, "res_W2_verify.json"), "w") as f:
        json.dump(out, f, indent=2)

    # save arrays for figure
    np.savez(os.path.join(HERE, "_W2v.npz"),
             pw_dEGFDL=perwell["dEGFDL"], pw_negdZ=perwell["negdZ"],
             pw_dTVT=perwell["dTVT"], pw_level=perwell_level)
    print(f"[verifyW2] done in {time.time()-t0:.1f}s -> res_W2_verify.json")
    return out


if __name__ == "__main__":
    main()

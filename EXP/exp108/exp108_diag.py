"""
exp108 diagnostics — WHY averaging neighbor-set krigings fails.
Recompute per-POINT member final predictions on full-773 eval points, then:
 (1) pairwise correlation of member PREDICTIONS and of member ERRORS; nestedness.
 (2) per-member pooled RMSE and per-member BIAS (mean signed error) vs truth on eval.
 (3) error decomposition: member disagreement (var across members) vs shared error.
     - shared error = error of the member-MEAN prediction.
     - decompose pooled MSE(mean) = bias^2 + var(shared residual).
     - "ideal bag" variance reduction = E[per-member-var]/M if disagreement were
       zero-mean & independent of the error (orthogonal). Compare to actual.
     - measure alignment: corr between member-mean-error and member-disagreement-signed,
       and how much disagreement variance lies along the shared-error direction.
Run: EXP/exp008/.venv/bin/python EXP/exp108/exp108_diag.py --procs 8
Reports ONLY printed numbers.
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
sys.path.insert(0, str(HERE))
import exp021_offset_uk as E  # noqa
import exp108_compute as C    # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
MPOOL, NEAR_KS, DIR_KS, N_BAG, BAG_K, BAG_POOL = C.MPOOL, C.NEAR_KS, C.DIR_KS, C.N_BAG, C.BAG_K, C.BAG_POOL

# members used for the "averaging" study (the kmix3456+dir4 family that exp108 averages)
MEMBERS = ["near_3", "near_4", "near_5", "near_6", "dir_4"]


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    aidx = np.where(kn)[0][-1]; anchor = float(df.TVT_input.values[aidx])
    TVT = df.TVT.values
    cx, cy = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - cx, oth.my.values - cy)
    order = np.argsort(dd); names = oth.index.values[order]
    pool = list(names[:MPOOL])
    if len(pool) < max(NEAR_KS):
        return None

    msets = {}
    for k in NEAR_KS:
        msets[f"near_{k}"] = list(names[:k])
    for k in DIR_KS:
        msets[f"dir_{k}"] = C.directional_select(pool, cx, cy, ref, k)

    members = {}
    for key in MEMBERS:
        nm = msets[key]
        fin, kmin = C.member_final(df, nm, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn)
        if fin is not None:
            members[key] = fin[ev]
    if not all(k in members for k in MEMBERS):
        return None

    truth = TVT[ev]
    P = np.stack([members[k] for k in MEMBERS])           # (M, npts)
    Err = P - truth[None, :]                               # (M, npts) signed error
    mean_pred = P.mean(0)                                  # bag-mean prediction
    mean_err = mean_pred - truth                           # shared/mean error
    disag = P - mean_pred[None, :]                         # member deviation from mean (M,npts)

    npts = truth.shape[0]
    rec = {"wid": w, "n": npts}
    # store pooled-sufficient stats (sums over points) so global pooled = exact
    # per-member: sum sq err, sum err
    for i, k in enumerate(MEMBERS):
        rec[f"sse_{k}"] = float(np.sum(Err[i] ** 2))
        rec[f"se_{k}"] = float(np.sum(Err[i]))
    rec["sse_mean"] = float(np.sum(mean_err ** 2))
    rec["se_mean"] = float(np.sum(mean_err))
    # disagreement variance (across members, per point), pooled via sum
    pv = np.var(P, axis=0)                                 # member var per point
    rec["sum_div"] = float(np.sum(pv))                     # sum over points -> pooled mean = /N
    # per-member SSE sum (for E[per-member var] = mean over members of member MSE-ish? use var)
    # cross terms for prediction/error correlation: accumulate pairwise sums
    # we'll accumulate: for each pair (i<j): sum(Pi*Pj), sum(Pi),sum(Pj),sum(Pi^2) etc -> do globally
    # store raw per-member sums needed for global Pearson of PREDICTIONS and ERRORS
    for i, k in enumerate(MEMBERS):
        rec[f"sumP_{k}"] = float(np.sum(P[i]))
        rec[f"sumP2_{k}"] = float(np.sum(P[i] ** 2))
        rec[f"sumE2_{k}"] = float(np.sum(Err[i] ** 2))     # == sse, kept for clarity
    for i in range(len(MEMBERS)):
        for j in range(i + 1, len(MEMBERS)):
            rec[f"sumPP_{i}_{j}"] = float(np.sum(P[i] * P[j]))
            rec[f"sumEE_{i}_{j}"] = float(np.sum(Err[i] * Err[j]))
    # alignment: covariance between mean_err and signed disagreement.
    # Decompose: does disagreement project onto the shared-error direction?
    # For each member: cov(disag_i, mean_err) summed; and the part of member error
    # that is "shared" (mean_err) vs "private" (disag_i).
    # member MSE = mean_err contribution + disag contribution + 2*cross
    # sum over points of mean_err*disag_i (cross term)
    for i, k in enumerate(MEMBERS):
        rec[f"cross_{k}"] = float(np.sum(mean_err * disag[i]))   # E[shared*private]
    rec["sum_mean_err2"] = float(np.sum(mean_err ** 2))
    # per-member private (disagreement) energy
    for i, k in enumerate(MEMBERS):
        rec[f"priv2_{k}"] = float(np.sum(disag[i] ** 2))
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    D = pd.DataFrame(res)
    N = float(D["n"].sum())
    M = len(MEMBERS)
    print(f"\n[diag] wells={len(D)}  eval_points N={int(N)}  members={MEMBERS}")

    def pooled_rmse_from_sse(col): return float(np.sqrt(D[col].sum() / N))
    def pooled_bias(col): return float(D[col].sum() / N)

    print("\n=== (2) per-member pooled RMSE & BIAS (signed mean error) on eval ===")
    for k in MEMBERS:
        print(f"   {k:8} RMSE={pooled_rmse_from_sse('sse_'+k):.4f}   BIAS={pooled_bias('se_'+k):+.4f}")
    print(f"   {'MEAN':8} RMSE={pooled_rmse_from_sse('sse_mean'):.4f}   BIAS={pooled_bias('se_mean'):+.4f}  (member-mean prediction)")

    print("\n=== (1) member diversity & nestedness ===")
    div = float(D["sum_div"].sum() / N)
    print(f"   member disagreement (mean var across members) = {div:.4f} ft^2  (exp108 reported 2.158)")

    # global Pearson correlation of PREDICTIONS between member pairs
    def corr(sumA, sumB, sumAB, sumA2, sumB2):
        cov = sumAB - sumA * sumB / N
        va = sumA2 - sumA ** 2 / N
        vb = sumB2 - sumB ** 2 / N
        return cov / np.sqrt(va * vb)
    print("\n   pairwise Pearson corr of PREDICTIONS (pooled over all eval points):")
    sumP = {k: D[f"sumP_{k}"].sum() for k in MEMBERS}
    sumP2 = {k: D[f"sumP2_{k}"].sum() for k in MEMBERS}
    for i in range(M):
        for j in range(i + 1, M):
            ki, kj = MEMBERS[i], MEMBERS[j]
            r = corr(sumP[ki], sumP[kj], D[f"sumPP_{i}_{j}"].sum(), sumP2[ki], sumP2[kj])
            print(f"      corr(pred {ki:7},{kj:7}) = {r:.5f}")

    print("\n   pairwise Pearson corr of ERRORS (member error vs member error):")
    sumE = {k: D[f"se_{k}"].sum() for k in MEMBERS}
    sumE2 = {k: D[f"sse_{k}"].sum() for k in MEMBERS}
    rs = []
    for i in range(M):
        for j in range(i + 1, M):
            ki, kj = MEMBERS[i], MEMBERS[j]
            r = corr(sumE[ki], sumE[kj], D[f"sumEE_{i}_{j}"].sum(), sumE2[ki], sumE2[kj])
            rs.append(r)
            print(f"      corr(err  {ki:7},{kj:7}) = {r:.5f}")
    print(f"      >> mean pairwise ERROR corr = {np.mean(rs):.5f}  (1.0 => perfectly shared, no bag gain)")

    print("\n=== (3) error decomposition (per-member MSE = shared + private + cross) ===")
    sum_shared = float(D["sum_mean_err2"].sum())          # sum mean_err^2
    print(f"   shared error energy  sum(mean_err^2)/N = {sum_shared/N:.4f} ft^2  (RMSE_shared={np.sqrt(sum_shared/N):.4f})")
    for k in MEMBERS:
        priv = float(D[f"priv2_{k}"].sum()) / N
        cross = float(D[f"cross_{k}"].sum()) / N
        mse = float(D[f"sse_{k}"].sum()) / N
        # check: mse ~= shared + priv + 2*cross
        recon = sum_shared / N + priv + 2 * cross
        print(f"   {k:8} MSE={mse:.4f} = shared({sum_shared/N:.4f}) + private({priv:.4f}) + 2*cross({cross:+.4f})  [recon={recon:.4f}]")
    avg_priv = np.mean([float(D[f"priv2_{k}"].sum()) / N for k in MEMBERS])
    avg_cross = np.mean([float(D[f"cross_{k}"].sum()) / N for k in MEMBERS])
    avg_mse = np.mean([float(D[f"sse_{k}"].sum()) / N for k in MEMBERS])
    print(f"\n   averaged-over-members: MSE={avg_mse:.4f}, shared={sum_shared/N:.4f}, private={avg_priv:.4f}, 2*cross={2*avg_cross:+.4f}")
    print(f"   fraction of avg member MSE that is SHARED (irreducible by averaging) = {sum_shared/N/avg_mse:.3%}")
    print(f"   fraction PRIVATE (in principle reducible) = {avg_priv/avg_mse:.3%}")

    print("\n=== ideal-bag variance reduction vs actual ===")
    # MSE of the mean prediction (exact)
    mse_mean = float(D["sse_mean"].sum()) / N
    # ideal bag: if M errors were equal-mean (=shared) + independent zero-mean private of var avg_priv,
    # then MSE(mean) = shared + avg_priv/M
    ideal_mse_mean = sum_shared / N + avg_priv / M
    print(f"   actual MSE(member-mean) = {mse_mean:.4f}  (RMSE={np.sqrt(mse_mean):.4f})")
    print(f"   ideal-bag MSE(mean) if private were indep = shared + private/M = {ideal_mse_mean:.4f} (RMSE={np.sqrt(ideal_mse_mean):.4f})")
    print(f"   best single member MSE = {min(float(D['sse_'+k].sum())/N for k in MEMBERS):.4f} (RMSE={min(pooled_rmse_from_sse('sse_'+k) for k in MEMBERS):.4f})")
    gain_avail = avg_priv * (1 - 1.0 / M)
    print(f"   max private-variance an IDEAL bag could remove = avg_priv*(1-1/M) = {gain_avail:.4f} ft^2")
    print(f"   => even a perfect bag floors at shared={sum_shared/N:.4f} ft^2 (RMSE {np.sqrt(sum_shared/N):.4f}); cannot beat best single by removing the {sum_shared/N:.1f}-ft^2 shared nugget")

    D.to_csv(HERE / "exp108_diag_well.csv", index=False)
    print("\n[done] exp108_diag_well.csv")


if __name__ == "__main__":
    main()

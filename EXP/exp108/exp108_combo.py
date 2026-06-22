"""
exp108_combo — try HARD to beat single nearest-4 (10.6414) via member combinations.

Phase A (compute, parallel): for each well, build member neighbor-sets (near_K, dir_K, bag_j),
  for each member produce FINAL (post cap/damp/flat) and RAWUK (pre cap/damp, knerr-blended surface)
  predictions at EVERY eval point. Stack across wells. Save to npz.
Phase B (analyze, single proc): on pooled per-point member matrices run:
  (1) ORACLE convex/NNLS global least-squares optimal weights vs truth (LEAKY upper bound).
  (1b) ORACLE per-well best single member (leaky) and per-well convex.
  (2) HONEST learned weights via GroupKFold(tw_group) — ridge / NNLS on members.
  (3) inverse-variance weighting (1/(member spread)^2 and 1/(knerr+1)^2).
  (4) RAWUK-level combination (avg surfaces BEFORE cap/damp, then single cap+damp) vs final-level.
  (5) NEAR-ONLY ensembles (near_3/4/5 only; near_4 + 2nd-nearest-disjoint set).
Report pooled RMSE (n-weighted, per-point pool == per-well n-weight identical).
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
import exp108_compute as C    # reuse directional_select, constants

ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
MPOOL = C.MPOOL
NEAR_KS = [3, 4, 5, 6, 8]
DIR_KS = [4, 6]
N_BAG = 5
BAG_K = 4
BAG_POOL = 8

# member key ordering (fixed) for stacked matrices
MEMBER_KEYS = ([f"near_{k}" for k in NEAR_KS] +
               [f"dir_{k}" for k in DIR_KS] +
               [f"bag_{j}" for j in range(N_BAG)])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def member_final_and_rawuk(df, nbw_names, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn):
    """Return (final_allpts, rawuk_allpts, kmin). rawuk = knerr-blended surface BEFORE cap/damp."""
    nbw = set(nbw_names)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None, None, None
    ax, ay = Xe[aidx], Ye[aidx]
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], df.TVT_input.values[kn]))
    if not preds:
        return None, None, None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)        # pre-cap/damp surface
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    kmin = float(knerr.min())
    damp = float(np.clip(1 - (kmin - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    final = wgt * pcap + (1 - wgt) * anchor
    return final, rawuk, kmin


def finalize_rawuk(rawuk, anchor, Xe, Ye, Ze, aidx, kmin):
    """Apply cap+damp to a (possibly combined) rawuk surface, using a given trust kmin."""
    ax, ay = Xe[aidx], Ye[aidx]
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    damp = float(np.clip(1 - (kmin - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    return wgt * pcap + (1 - wgt) * anchor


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
    rng = np.random.default_rng(abs(hash(w)) % (2**32))

    msets = {}
    for k in NEAR_KS:
        msets[f"near_{k}"] = list(names[:k])
    for k in DIR_KS:
        msets[f"dir_{k}"] = C.directional_select(pool, cx, cy, ref, k)
    for j in range(N_BAG):
        sub = list(rng.choice(BAG_POOL, BAG_K, replace=False))
        msets[f"bag_{j}"] = [pool[i] for i in sub]

    # second-nearest disjoint set: nearest 4 NOT overlapping near_4
    near4 = set(msets["near_4"])
    disjoint = [nm for nm in names if nm not in near4][:4]
    msets["near4_disjoint"] = disjoint

    finals, raws, kmins = {}, {}, {}
    for key, nm in msets.items():
        fin, raw, km = member_final_and_rawuk(df, nm, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn)
        if fin is not None:
            finals[key] = fin; raws[key] = raw; kmins[key] = km

    # require the canonical member keys present; if any missing skip well (keeps matrix rectangular)
    keys_needed = MEMBER_KEYS + ["near4_disjoint"]
    if not all(k in finals for k in keys_needed):
        return None

    evidx = np.where(ev)[0]
    n = len(evidx)
    out = {
        "wid": w, "n": n,
        "truth": TVT[evidx].astype(np.float32),
        "anchor": np.full(n, anchor, np.float32),
        "flat_rmse": rmse(np.full(n, anchor), TVT[evidx]),
        # final-level member preds at eval points: (M, n)
        "final": np.stack([finals[k][evidx] for k in keys_needed]).astype(np.float32),
        "raw":   np.stack([raws[k][evidx] for k in keys_needed]).astype(np.float32),
        "kmin":  np.array([kmins[k] for k in keys_needed], np.float32),
        # for rawuk recombination we also need geometry at eval pts + anchor + aidx-distance
        "Xe": Xe[evidx].astype(np.float32), "Ye": Ye[evidx].astype(np.float32),
        "ax": float(Xe[aidx]), "ay": float(Ye[aidx]),
    }
    return out


def phase_a(procs, limit):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    # concat per-point arrays
    Mn = len(MEMBER_KEYS) + 1  # +disjoint
    truth = np.concatenate([r["truth"] for r in res])
    anchor = np.concatenate([r["anchor"] for r in res])
    final = np.concatenate([r["final"] for r in res], axis=1)   # (M, P)
    raw = np.concatenate([r["raw"] for r in res], axis=1)
    Xe = np.concatenate([r["Xe"] for r in res]); Ye = np.concatenate([r["Ye"] for r in res])
    # per-well kmin/ax/ay broadcast to points
    kmin_pt = np.concatenate([np.repeat(r["kmin"][:, None], r["n"], axis=1) for r in res], axis=1)  # (M,P)
    ax_pt = np.concatenate([np.full(r["n"], r["ax"], np.float32) for r in res])
    ay_pt = np.concatenate([np.full(r["n"], r["ay"], np.float32) for r in res])
    # well index per point + tw group
    widarr = np.concatenate([np.array([r["wid"]] * r["n"]) for r in res])
    nwell = np.array([r["n"] for r in res])
    widlist = np.array([r["wid"] for r in res])
    flatw = np.array([r["flat_rmse"] for r in res])
    np.savez_compressed(HERE / "exp108_combo.npz",
                        keys=np.array(MEMBER_KEYS + ["near4_disjoint"]),
                        truth=truth, anchor=anchor, final=final, raw=raw,
                        Xe=Xe, Ye=Ye, kmin=kmin_pt, ax=ax_pt, ay=ay_pt,
                        wid=widarr, nwell=nwell, widlist=widlist, flatw=flatw)
    # checksums
    flat_pooled = float(np.sqrt(np.sum(flatw**2 * nwell) / nwell.sum()))
    ki = (MEMBER_KEYS + ["near4_disjoint"]).index("near_4")
    base = rmse(final[ki], truth)
    print(f"[A] wells={len(res)} points={len(truth)}  flat_pooled={flat_pooled:.4f} (exp~15.9099)")
    print(f"[A] base near_4 (final) pooled RMSE = {base:.4f} (exp029=10.6414)")
    print("[A] saved exp108_combo.npz")


def phase_b():
    d = np.load(HERE / "exp108_combo.npz", allow_pickle=True)
    keys = list(d["keys"]); truth = d["truth"]; final = d["final"]; raw = d["raw"]
    anchor = d["anchor"]; kmin = d["kmin"]; wid = d["wid"]
    Xe = d["Xe"]; Ye = d["Ye"]; ax = d["ax"]; ay = d["ay"]
    P = len(truth)
    ki = keys.index("near_4")
    base = rmse(final[ki], truth)
    flat_pooled = float(np.sqrt(np.sum(d["flatw"]**2 * d["nwell"]) / d["nwell"].sum()))
    print(f"\n===== Phase B  (points={P}, wells={len(d['widlist'])}) =====")
    print(f"flat pooled = {flat_pooled:.4f}   base near_4 = {base:.4f}")

    # group map
    _gdf = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv").drop_duplicates("case")
    grp = dict(zip(_gdf["case"].astype(str), _gdf["typewell_group"]))
    # canonical members (exclude near4_disjoint from default member matrix; keep available)
    canon = [k for k in keys if k != "near4_disjoint"]
    cidx = [keys.index(k) for k in canon]
    Fc = final[cidx]   # (M, P) final-level canonical
    Rc = raw[cidx]
    Kc = kmin[cidx]

    # ---- single-member RMSEs (sanity) ----
    print("\n-- single member final-level RMSE --")
    sm = sorted([(k, rmse(final[keys.index(k)], truth)) for k in keys], key=lambda t: t[1])
    for k, v in sm:
        print(f"   {k:16} = {v:.4f}  Δ={v-base:+.4f}")

    # ================= (1) ORACLE =================
    from scipy.optimize import nnls
    print("\n== (1) ORACLE (LEAKY upper bounds) ==")
    A = Fc.T  # (P, M)
    # global NNLS
    wnn, _ = nnls(A, truth)
    r_nn = rmse(A @ wnn, truth)
    # convex (renormalize)
    s = wnn.sum(); wcx = wnn / s if s > 0 else wnn
    r_cx = rmse(A @ wcx, truth)
    # unconstrained lstsq with intercept (most leaky)
    Ai = np.column_stack([A, np.ones(P)])
    sol, *_ = np.linalg.lstsq(Ai, truth, rcond=None)
    r_ls = rmse(Ai @ sol, truth)
    print(f"   global NNLS         = {r_nn:.4f}  Δvs_base={r_nn-base:+.4f}")
    print(f"   global convex(sum1) = {r_cx:.4f}  Δvs_base={r_cx-base:+.4f}")
    print(f"   global lstsq+icpt   = {r_ls:.4f}  Δvs_base={r_ls-base:+.4f}")
    # per-well oracle best single member + per-well convex
    pw_best = np.empty(P); pw_cx = np.empty(P)
    for w in np.unique(wid):
        m = wid == w
        Aw = Fc[:, m].T; tw = truth[m]
        errs = [rmse(Fc[j, m], tw) for j in range(len(canon))]
        bj = int(np.argmin(errs)); pw_best[m] = Fc[bj, m]
        ww, _ = nnls(Aw, tw); sw = ww.sum(); ww = ww / sw if sw > 0 else ww
        pw_cx[m] = Aw @ ww
    print(f"   per-well best single= {rmse(pw_best, truth):.4f}  Δvs_base={rmse(pw_best,truth)-base:+.4f}")
    print(f"   per-well convex     = {rmse(pw_cx, truth):.4f}  Δvs_base={rmse(pw_cx,truth)-base:+.4f}")

    # ================= (2) HONEST GroupKFold learned weights =================
    print("\n== (2) HONEST GroupKFold(tw_group) learned weights ==")
    from sklearn.model_selection import GroupKFold
    groups = np.array([grp.get(w, -1) for w in wid])
    valid = groups >= 0
    ngrp = len(np.unique(groups[valid]))
    print(f"   points with group = {valid.sum()}/{P}, groups={ngrp}")
    gkf = GroupKFold(n_splits=min(5, ngrp))
    Xall = Fc.T
    idxall = np.arange(P)[valid]
    for ridge_lam, label in [(0.0, "NNLS"), (1e-2, "ridge1e-2"), (1.0, "ridge1.0")]:
        oof = np.full(P, np.nan)
        for tr, va in gkf.split(idxall, truth[valid], groups[valid]):
            tri = idxall[tr]; vai = idxall[va]
            Atr = Xall[tri]; ttr = truth[tri]
            if label == "NNLS":
                wlearn, _ = nnls(Atr, ttr)
            else:
                # ridge regression closed form (no intercept; weights free sign)
                G = Atr.T @ Atr + ridge_lam * np.eye(Atr.shape[1])
                wlearn = np.linalg.solve(G, Atr.T @ ttr)
            oof[vai] = Xall[vai] @ wlearn
        m = ~np.isnan(oof)
        print(f"   {label:10} OOF RMSE = {rmse(oof[m], truth[m]):.4f}  "
              f"(vs base on same pts={rmse(Fc[ki][m], truth[m]):.4f})")
    # honest constant convex weights: learn one weight vector on all-but-fold, predict fold
    # also single-weight-per-config simple mean as honest baseline
    mean_all = Fc.mean(0)
    print(f"   simple mean(all {len(canon)} canon) = {rmse(mean_all, truth):.4f}  Δvs_base={rmse(mean_all,truth)-base:+.4f}")

    # ================= (3) inverse-variance weighting =================
    print("\n== (3) inverse-variance weighting ==")
    # member spread per point across canon members
    spread = Fc.std(0) + 1e-6  # not per-member; need per-member weights -> use per-well member knerr
    # 3a: weight member m by 1/(kmin_m+1)^2  (per well constant)
    wknerr = 1.0 / (Kc + 1.0) ** 2
    wknerr = wknerr / wknerr.sum(0, keepdims=True)
    iv1 = (Fc * wknerr).sum(0)
    print(f"   1/(knerr+1)^2 weight = {rmse(iv1, truth):.4f}  Δvs_base={rmse(iv1,truth)-base:+.4f}")
    # 3b: weight member by inverse of its dispersion from the member-median (per point)
    med = np.median(Fc, 0)
    devm = np.abs(Fc - med) + 1.0
    wdev = 1.0 / devm ** 2; wdev /= wdev.sum(0, keepdims=True)
    iv2 = (Fc * wdev).sum(0)
    print(f"   1/(|dev_med|+1)^2    = {rmse(iv2, truth):.4f}  Δvs_base={rmse(iv2,truth)-base:+.4f}")
    # 3c: knerr weight on near-only members
    near_keys = [k for k in canon if k.startswith("near_")]
    nidx = [canon.index(k) for k in near_keys]
    wk = 1.0 / (Kc[nidx] + 1.0) ** 2; wk /= wk.sum(0, keepdims=True)
    iv3 = (Fc[nidx] * wk).sum(0)
    print(f"   near-only 1/(kn+1)^2 = {rmse(iv3, truth):.4f}  Δvs_base={rmse(iv3,truth)-base:+.4f}")

    # ================= (4) RAWUK-level combination =================
    print("\n== (4) RAWUK-level combination (avg surfaces BEFORE cap/damp, then single cap+damp) ==")
    # combine raw surfaces (mean over a member set), apply cap+damp with min kmin across set
    def rawuk_combo(member_subset, rule="mean"):
        si = [canon.index(k) for k in member_subset]
        Rs = Rc[si]; Ks = Kc[si]
        if rule == "mean":
            rcomb = Rs.mean(0)
        elif rule == "knerr":
            wk = 1.0 / (Ks + 1.0); wk /= wk.sum(0, keepdims=True)
            rcomb = (Rs * wk).sum(0)
        kmin_comb = Ks.min(0)
        # apply cap
        drift = np.clip(rcomb - anchor, -CAP, CAP); pcap = anchor + drift
        damp = np.clip(1 - (kmin_comb - 3) / 20, 0.2, 1.0)
        dist = np.hypot(Xe - ax, Ye - ay)
        wgt = damp * np.exp(-dist / L)
        return wgt * pcap + (1 - wgt) * anchor
    rawuk_cache = {}
    for nm, subset, rule in [
        ("rawuk near3456 mean", ["near_3", "near_4", "near_5", "near_6"], "mean"),
        ("rawuk near345 mean", ["near_3", "near_4", "near_5"], "mean"),
        ("rawuk near4+dir4 mean", ["near_4", "dir_4"], "mean"),
        ("rawuk near4+dir4 knerr", ["near_4", "dir_4"], "knerr"),
        ("rawuk near4+dir4+dir6", ["near_4", "dir_4", "dir_6"], "mean"),
        ("rawuk near45+dir4", ["near_4", "near_5", "dir_4"], "mean"),
        ("rawuk all-canon mean", canon, "mean"),
        ("rawuk all-canon knerr", canon, "knerr"),
        ("rawuk near-only mean", [k for k in canon if k.startswith("near_")], "mean"),
        ("rawuk dir-only mean", ["dir_4", "dir_6"], "mean"),
        ("rawuk near3456 knerr", ["near_3", "near_4", "near_5", "near_6"], "knerr"),
    ]:
        pr = rawuk_combo(subset, rule)
        rawuk_cache[nm] = pr
        print(f"   {nm:24} = {rmse(pr, truth):.4f}  Δvs_base={rmse(pr,truth)-base:+.4f}")

    # ---- robustness of best rawuk config: per-group leave-one-out sign stability ----
    print("\n== (4b) honest robustness of rawuk near4+dir4 mean (parameter-free) ==")
    bestpr = rawuk_cache["rawuk near4+dir4 mean"]
    base_final = final[ki]
    # per-well delta (rmse_config - rmse_base), n-weighted
    wlist = d["widlist"]; nwell = d["nwell"]
    wpw, dpw = [], []
    for w in wlist:
        m = wid == w
        if m.sum() == 0:
            continue
        dpw.append(rmse(bestpr[m], truth[m]) - rmse(base_final[m], truth[m]))
        wpw.append(m.sum())
    dpw = np.array(dpw); wpw = np.array(wpw)
    print(f"   per-well Δ: wells improved={int((dpw<0).sum())}/{len(dpw)}  "
          f"n-wt mean Δ={np.sum(dpw*wpw)/wpw.sum():+.4f}  median Δ={np.median(dpw):+.4f}")
    # group-level pooled delta: pooled RMSE on each tw_group, count groups where config wins
    gwin = 0; gtot = 0
    for g in np.unique([groups[i] for i in range(len(groups))]):
        mg = groups == g
        if mg.sum() == 0:
            continue
        rb = rmse(base_final[mg], truth[mg]); rc = rmse(bestpr[mg], truth[mg])
        gtot += 1; gwin += int(rc < rb)
    print(f"   groups where rawuk near4+dir4 beats base: {gwin}/{gtot}")

    # ================= (5) NEAR-ONLY ensembles =================
    print("\n== (5) NEAR-ONLY ensembles (final-level) ==")
    def final_mean(member_subset):
        si = [keys.index(k) for k in member_subset]
        return final[si].mean(0)
    for nm, subset in [
        ("near_3/4/5 mean", ["near_3", "near_4", "near_5"]),
        ("near_3/4/5/6 mean", ["near_3", "near_4", "near_5", "near_6"]),
        ("near_4 + disjoint mean", ["near_4", "near4_disjoint"]),
        ("near_4 + disjoint (0.7/0.3)", None),  # special
        ("near_4/5 mean", ["near_4", "near_5"]),
        ("near_3/4 mean", ["near_3", "near_4"]),
    ]:
        if subset is None:
            pr = 0.7 * final[keys.index("near_4")] + 0.3 * final[keys.index("near4_disjoint")]
        else:
            pr = final_mean(subset)
        print(f"   {nm:28} = {rmse(pr, truth):.4f}  Δvs_base={rmse(pr,truth)-base:+.4f}")
    # also near_4 + disjoint weight sweep honest-ish (fixed grid, report best & where)
    best = (None, 1e9)
    for a_ in np.linspace(0.5, 1.0, 11):
        pr = a_ * final[keys.index("near_4")] + (1 - a_) * final[keys.index("near4_disjoint")]
        r = rmse(pr, truth)
        if r < best[1]:
            best = (a_, r)
    print(f"   [sweep] near_4 + disjoint best w={best[0]:.2f} RMSE={best[1]:.4f} Δ={best[1]-base:+.4f} (leaky tune)")

    print(f"\n===== SUMMARY  base near_4 = {base:.4f} =====")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["a", "b", "ab"], default="ab")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.phase in ("a", "ab"):
        phase_a(a.procs, a.limit)
    if a.phase in ("b", "ab"):
        phase_b()


if __name__ == "__main__":
    main()

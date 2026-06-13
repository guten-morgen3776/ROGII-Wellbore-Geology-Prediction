"""
exp049 — False-valley / column-correlation probe on a JOINT-CONTEXT-FREE GR cost volume.

DECISIVE FORK PROBE (mechanism diagnostic, NOT a final CV adoption decision).

Question: In a factorized (bi-encoder-style) GR cost volume C(i,j) that has NO joint
(i,j) coupling, GR aliasing produces MULTIPLE valleys per column. Does Viterbi chain-CRF
continuity ALONE recover the true trajectory, or do we additionally need within-branch
(windowed) 1D context to disambiguate the valleys?

Three fork outcomes:
  (1) Viterbi alone suffices on the crudest pointwise volume.
  (2) Within-branch g(j)/f(i) windowed context is needed (windowed >> pointwise).
  (3) Neither — column-correlated runs (type C) dominate the error and only a spatial
      prior (X,Y) can break them.

TWO COST VOLUMES (both factorized, no joint conv):
  POINTWISE : C_point(i,j) = (t_gr[i]-h_gr[j])**2      (== (heatmap*40)**2)
  WINDOWED  : per-branch z-scored feature vector [GR, grad, win-mean, win-std];
              C_win(i,j) = squared Euclidean distance between feat_t[i], feat_h[j].

DECODE:
  argmin  : per-column argmin over valid typewell rows (exp042-style).
  viterbi : chain-CRF over future columns. Observation = per-column-normalized cost.
            Transition psi = lambda*(tvt[i]-tvt[i'])**2, solved with the
            Felzenszwalb O(T) 1D generalized (quadratic) distance transform.
            lambda=0 reduces to argmin (sanity-checked).

METRIC: map predicted typewell-row -> tvt -> per-1ft eval rows (linear interp over
column centers, exactly like exp042 predict_well_per_ft), pooled per-1ft RMSE vs the
true horizontal TVT in the eval (future) zone. Persistence (last known TVT held flat)
is the anchor (~15.9 pooled over all 773).

Run with the exp042 venv python. Writes valley_probe_metrics.csv and 3 PNGs.
"""

import os
import sys
import glob
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp042")
from cnn_sdf_core import load_one_sample  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import japanize_matplotlib  # noqa: F401,E402

DATA_DIR = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input"
GROUPS_CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EDA/typewell_groups.csv"
OUT_DIR = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp049"

H_H = 64          # history columns; eval/future zone = columns >= H_H
H_S = 12          # MD ft per block column (h_step=48 / NN_SCALE=4)
MD_STEP = 1.0     # horizontal MD step is 1 ft
COL_SIZE_FT = H_S * MD_STEP   # physical MD ft per column = 12
FALSE_VALLEY_FT = 5.0          # |argmin row error| > 5 ft => false-valley column

LAMBDAS = [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 1.0]
WIN = 5           # windowed feature half-context (~5 units)
BAND = 120        # banded Viterbi: +/-120 typewell rows = +/-60 ft TVT step per column
                  # (generous; per-12ft-col dip is a few ft. Vectorized O(T*band)/col.)


# ────────────────────────────────────────────────────────────────────────
# Windowed per-branch features (NO cross-branch info)
# ────────────────────────────────────────────────────────────────────────
def _rolling_mean_std(x, w):
    """Vectorized centered rolling mean & std with edge padding. x:(N,). O(N)."""
    pad = w // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="edge")
    # sliding windows view
    sw = np.lib.stride_tricks.sliding_window_view(xp, w)  # (N, w)
    wmean = sw.mean(1)
    wstd = sw.std(1)
    return wmean, wstd


def branch_features(gr, win=WIN):
    """Per-branch 1D feature stack from the branch's OWN axis only:
    [GR, local gradient, windowed mean, windowed std]. Returns (N,4) raw (unscaled)."""
    gr = np.asarray(gr, float)
    grad = np.gradient(gr)
    wmean, wstd = _rolling_mean_std(gr, win)
    return np.stack([gr, grad, wmean, wstd], axis=1)


# ────────────────────────────────────────────────────────────────────────
# Felzenszwalb 1D generalized distance transform (lower envelope of parabolas)
#   For each q: D[q] = min_p ( f[p] + w*(q-p)^2 )
#   Here cost along typewell-row index; psi uses tvt(i) not raw index. We pass the
#   penalty as lambda*(tvt[q]-tvt[p])^2 with tvt monotonic, by working in a metric
#   space u = tvt values. We implement the general weighted-by-position version.
# ────────────────────────────────────────────────────────────────────────
def dt_1d(f, pos, lam):
    """1D distance transform with arbitrary monotone positions `pos` (the tvt values).
    Returns D, arg where D[q] = min_p f[p] + lam*(pos[q]-pos[p])**2, arg[q]=argmin p.
    pos must be sorted ascending (tvt monotone in i). O(n)."""
    n = len(f)
    D = np.empty(n)
    arg = np.empty(n, dtype=np.int64)
    if lam <= 0:
        # transition-free => every q maps to global argmin of f
        p = int(np.argmin(f))
        D[:] = f[p]
        arg[:] = p
        return D, arg
    # standard envelope with positions pos (z are crossing locations in pos-space)
    v = np.empty(n, dtype=np.int64)   # locations of parabolas in the lower envelope
    z = np.empty(n + 1)               # boundaries between parabolas (in pos units)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    for q in range(1, n):
        pq = pos[q]
        fq = f[q]
        while True:
            p = v[k]
            pp = pos[p]
            # intersection s of parabola from q and parabola from p:
            # lam*(x-pq)^2 + fq = lam*(x-pp)^2 + f[p]  ->
            # s = ( (fq + lam*pq^2) - (f[p] + lam*pp^2) ) / (2*lam*(pq-pp))
            denom = 2.0 * lam * (pq - pp)
            s = ((fq + lam * pq * pq) - (f[p] + lam * pp * pp)) / denom
            if s <= z[k]:
                k -= 1
                if k < 0:
                    k = 0
                    break
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf
    k = 0
    for q in range(n):
        pq = pos[q]
        while z[k + 1] < pq:
            k += 1
        p = v[k]
        D[q] = lam * (pq - pos[p]) ** 2 + f[p]
        arg[q] = p
    return D, arg


def viterbi_decode(C, tvt, valid_rows, eval_cols, lam, band=None):
    """Chain-CRF MAP over eval columns with a BANDED vectorized min-plus.
    C: (T, n_eval) observation cost (eval cols, per-col normalized).
    tvt: (T,) typewell tvt per row. valid_rows: bool (T,) row validity.
    Transition psi(i',i) = lam*(tvt[i]-tvt[i'])**2; restricted to |i-i'|<=band rows
    in tvt-sorted space (the band covers the physically plausible per-column step).
    band=None => full T (exact); given band => O(T*band) per column (fast, vectorized).
    Returns predicted global typewell-row index per eval column (n_eval,)."""
    T, ncol = C.shape
    rows = np.where(valid_rows)[0]
    if len(rows) == 0:
        return np.zeros(ncol, dtype=np.int64)
    pos = tvt[rows].astype(float)
    order = np.argsort(pos, kind="stable")
    rows_s = rows[order]
    pos_s = pos[order]
    n = len(rows_s)
    Cs = C[rows_s, :]   # (n, ncol)

    if lam <= 0:
        # transition-free: each column independently picks global argmin of obs.
        path = Cs.argmin(0)
        return rows_s[path]

    if band is None or band >= n:
        # exact DT path (slow python) — kept for correctness fallback
        back = np.empty((ncol, n), dtype=np.int64)
        Vprev = Cs[:, 0].copy()
        for j in range(1, ncol):
            D, arg = dt_1d(Vprev, pos_s, lam)
            back[j] = arg
            Vprev = D + Cs[:, j]
        path = np.empty(ncol, dtype=np.int64)
        cur = int(np.argmin(Vprev))
        path[ncol - 1] = cur
        for j in range(ncol - 1, 0, -1):
            cur = back[j][cur]
            path[j - 1] = cur
        return rows_s[path]

    # ── banded vectorized forward (offsets d in [-band, band]) ──
    offs = np.arange(-band, band + 1)               # (2B+1,)
    back = np.empty((ncol, n), dtype=np.int64)
    Vprev = Cs[:, 0].copy()
    idx = np.arange(n)
    # precompute neighbor index matrix and transition cost matrix per current row i:
    # for current row i (target), candidate previous row p = i + d (clip to valid range)
    nb_idx = np.clip(idx[:, None] + offs[None, :], 0, n - 1)   # (n, 2B+1)
    # transition cost depends on actual pos difference (after clip)
    for j in range(1, ncol):
        prev_vals = Vprev[nb_idx]                              # (n, 2B+1)
        dpos = pos_s[:, None] - pos_s[nb_idx]                  # (n, 2B+1)
        trans = lam * dpos * dpos
        # mask out-of-range offsets (where clip collapsed to an edge that isn't the true neighbor)
        raw = idx[:, None] + offs[None, :]
        valid_off = (raw >= 0) & (raw < n)
        cand = np.where(valid_off, prev_vals + trans, np.inf)  # (n, 2B+1)
        amin = cand.argmin(1)                                  # (n,)
        Vprev = cand[idx, amin] + Cs[:, j]
        back[j] = nb_idx[idx, amin]
    path = np.empty(ncol, dtype=np.int64)
    cur = int(np.argmin(Vprev))
    path[ncol - 1] = cur
    for j in range(ncol - 1, 0, -1):
        cur = back[j][cur]
        path[j - 1] = cur
    return rows_s[path]


# ────────────────────────────────────────────────────────────────────────
# per-1ft mapping (faithful to exp042 predict_well_per_ft)
# ────────────────────────────────────────────────────────────────────────
def col_pred_to_per_ft(col_pred_tvt_eval, valid_k, h_ps0, h_tvt_raw):
    """col_pred_tvt_eval indexed by eval column k=0..; valid_k = indices of valid eval cols.
    Map to 1ft eval rows via linear interp over column centers, compare to raw h TVT."""
    col_center_row = valid_k * H_S + (H_S - 1) / 2.0
    eval_rows = np.arange(h_ps0 + 1, len(h_tvt_raw))
    n_after = len(eval_rows)
    if len(valid_k) == 0 or n_after == 0:
        return None
    row_pos = np.arange(n_after)
    pred_per_row = np.interp(row_pos, col_center_row, col_pred_tvt_eval[valid_k])
    true = h_tvt_raw[eval_rows].astype(float)
    return true, pred_per_row, eval_rows


# ────────────────────────────────────────────────────────────────────────
# build a well's panel + raw horizontal info
# ────────────────────────────────────────────────────────────────────────
def load_well(well):
    r = load_one_sample(well, offset=0, h_step=48, data_dir=DATA_DIR)
    h = pd.read_csv(os.path.join(DATA_DIR, "train", f"{well}__horizontal_well.csv"))
    notna = h["TVT_input"].notna().values
    if not notna.any():
        return None
    ps0 = int(np.flatnonzero(notna)[-1])
    last_known = float(h["TVT_input"].values[ps0])
    h_tvt_raw = h["TVT"].values.astype(float)
    return dict(r=r, ps0=ps0, last_known=last_known, h_tvt_raw=h_tvt_raw)


def decode_well(well):
    """Compute, for one well, the per-1ft eval arrays for all method combos + valley stats.
    Returns dict or None."""
    L = load_well(well)
    if L is None:
        return None
    r = L["r"]
    heatmap = r["heatmap"]               # (T,H) = (h-t)/40
    t_gr = r["t_gr"]; h_gr = r["h_gr"]
    t_tvt = r["_t_seg_tvt"]              # (T,)
    t_mask = r["t_mask"] > 0.5           # (T,)
    h_mask = r["h_mask"] > 0.5           # (H,)
    hm_mask = r["heatmap_mask"] > 0.5    # (T,H)
    target = r["target"]                 # (H,) true matched typewell row per column
    T, H = heatmap.shape

    # eval columns = future columns (>= H_H) that are valid horizontal
    eval_cols = np.array([j for j in range(H_H, H) if h_mask[j]])
    if len(eval_cols) == 0:
        return None
    # valid typewell rows
    valid_rows = t_mask.copy()
    if valid_rows.sum() < 2:
        return None

    # true per-column tvt (only where matched mask close); use target row -> tvt
    # determine which eval cols have a valid (close) ground-truth match
    diff = np.abs(t_tvt[:, None] - r["_h_seg_tvt"][None, :])
    matched_close = (diff.min(0) < 1.0) & h_mask  # (H,)

    # ── POINTWISE cost volume ────────────────────────────────────────────
    C_point_full = (heatmap * 40.0) ** 2          # (T,H)
    # ── WINDOWED cost volume ─────────────────────────────────────────────
    ft = branch_features(t_gr)                    # (T,4)
    fh = branch_features(h_gr)                    # (H,4)
    # z-score per branch per feature (use valid entries for stats)
    def zscore(F, m):
        mu = F[m].mean(0); sd = F[m].std(0); sd[sd < 1e-8] = 1.0
        return (F - mu) / sd
    ftz = zscore(ft, t_mask)
    fhz = zscore(fh, h_mask)
    # C_win(i,j) = ||ftz[i]-fhz[j]||^2 = |ft|^2 + |fh|^2 - 2 ft.fh
    a = (ftz ** 2).sum(1)[:, None]
    b = (fhz ** 2).sum(1)[None, :]
    C_win_full = a + b - 2.0 * (ftz @ fhz.T)
    C_win_full = np.maximum(C_win_full, 0.0)

    # restrict rows to valid; set invalid rows to +inf for argmin
    INF = 1e18
    rmask = (~valid_rows)[:, None]

    out = {"well": well, "ps0": L["ps0"], "last_known": L["last_known"]}
    per_ft = {}   # method -> (true, pred)

    # ground-truth per-column tvt for the eval cols (for valley error)
    true_col_tvt = t_tvt[target]                  # (H,) tvt at matched row

    for vol_name, Cfull in [("pointwise", C_point_full), ("windowed", C_win_full)]:
        Cm = np.where(rmask, INF, Cfull)          # invalid typewell rows -> inf

        # ----- argmin decode (all columns, then restrict eval) -----
        col_layer = Cm.argmin(0)                  # (H,)
        col_pred_tvt = t_tvt[col_layer]           # (H,)
        valid_k = (eval_cols - H_H)
        # build full-length eval array indexed by k over [0..H-H_H)
        ncol_eval = H - H_H
        col_pred_eval = np.full(ncol_eval, np.nan)
        col_pred_eval[eval_cols - H_H] = col_pred_tvt[eval_cols]
        res = col_pred_to_per_ft(col_pred_eval, eval_cols - H_H, L["ps0"], L["h_tvt_raw"])
        if res is not None:
            true_ft, pred_ft, _ = res
            per_ft[(vol_name, "argmin")] = (true_ft, pred_ft)

        # ----- Viterbi decode over eval cols, sweep lambda -----
        # observation cost: per-column normalized (subtract per-col min) on eval cols only
        Ceval = Cm[:, eval_cols]                  # (T, n_eval), invalid rows = INF
        # clip INF rows for numerical stability in DT (keep them huge but finite)
        Cobs = Ceval.copy()
        finite = Cobs < INF / 2
        colmin = np.where(finite, Cobs, np.inf).min(0)
        Cobs = Cobs - colmin[None, :]
        Cobs = np.where(finite, Cobs, 1e9)        # invalid rows -> large but finite
        for lam in LAMBDAS:
            # EXACT DT (band=None): faithful min-plus, no band clipping of valley-jumps.
            # (A tight band biases the Viterbi conclusion: it forbids legit large
            #  corrections across the typewell — verified band=60 worse than exact.)
            path_rows = viterbi_decode(Cobs, t_tvt, valid_rows, eval_cols, lam, band=None)
            col_pred_eval_v = np.full(ncol_eval, np.nan)
            col_pred_eval_v[eval_cols - H_H] = t_tvt[path_rows]
            res = col_pred_to_per_ft(col_pred_eval_v, eval_cols - H_H, L["ps0"], L["h_tvt_raw"])
            if res is not None:
                true_ft, pred_ft, _ = res
                per_ft[(vol_name, f"viterbi_lam{lam}")] = (true_ft, pred_ft)

        # ----- false-valley analysis (POINTWISE argmin only) -----
        if vol_name == "pointwise":
            # per eval column argmin row error in ft, only where GT match is close
            gt_cols = eval_cols[matched_close[eval_cols]]
            if len(gt_cols) >= 3:
                pred_tvt_arg = col_pred_tvt[gt_cols]
                true_tvt_arg = true_col_tvt[gt_cols]
                e = pred_tvt_arg - true_tvt_arg          # (m,) per-column ft error
                out["valley_e"] = e
                out["valley_cols"] = gt_cols
            else:
                out["valley_e"] = np.array([])
                out["valley_cols"] = np.array([])

    out["per_ft"] = per_ft
    return out


# ────────────────────────────────────────────────────────────────────────
# run-length & autocorr helpers
# ────────────────────────────────────────────────────────────────────────
def run_lengths(false_mask):
    """consecutive-True run lengths in a boolean array (only True runs)."""
    runs = []
    c = 0
    for v in false_mask:
        if v:
            c += 1
        else:
            if c > 0:
                runs.append(c)
            c = 0
    if c > 0:
        runs.append(c)
    return runs


def autocorr(e, maxlag=10):
    e = np.asarray(e, float)
    e = e - e.mean()
    n = len(e)
    denom = np.dot(e, e)
    out = []
    for lag in range(1, maxlag + 1):
        if n - lag < 2 or denom <= 0:
            out.append(np.nan)
        else:
            out.append(np.dot(e[:-lag], e[lag:]) / denom)
    return np.array(out)


# ────────────────────────────────────────────────────────────────────────
# main
# ────────────────────────────────────────────────────────────────────────
def stratified_wells(n_target):
    hw = sorted(glob.glob(os.path.join(DATA_DIR, "train", "*__horizontal_well.csv")))
    all_wells = [os.path.basename(f).split("__")[0] for f in hw]
    g = pd.read_csv(GROUPS_CSV)
    w2g = dict(zip(g.case, g.typewell_group))
    by_group = {}
    for w in all_wells:
        grp = w2g.get(w, -1)
        by_group.setdefault(grp, []).append(w)
    if n_target >= len(all_wells):
        return all_wells, w2g
    # round-robin across groups for stratification
    groups = sorted(by_group)
    sel = []
    rng = np.random.RandomState(0)
    for grp in groups:
        rng.shuffle(by_group[grp])
    idx = {grp: 0 for grp in groups}
    while len(sel) < n_target:
        progressed = False
        for grp in groups:
            if idx[grp] < len(by_group[grp]):
                sel.append(by_group[grp][idx[grp]])
                idx[grp] += 1
                progressed = True
                if len(sel) >= n_target:
                    break
        if not progressed:
            break
    return sel, w2g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    n_target = 10_000 if args.all else args.n
    wells, w2g = stratified_wells(n_target)
    print(f"selected {len(wells)} wells (target {n_target})", flush=True)

    # pooled per-1ft squared errors per method combo
    methods = []
    for vol in ["pointwise", "windowed"]:
        methods.append((vol, "argmin"))
        for lam in LAMBDAS:
            methods.append((vol, f"viterbi_lam{lam}"))
    pooled_sq = {m: [] for m in methods}
    pooled_persist = []

    # valley aggregation
    all_runs = []                 # false-valley run lengths (cols)
    lag_curves = []               # per-well lag1..10 autocorr of e[j]
    well_rows = []
    err_mass_runs_ge3 = 0.0
    err_mass_total = 0.0
    n_false_point = 0             # false-valley column count (pointwise)
    n_cols_point = 0
    lag1_list = []

    n_ok = 0
    for wi, w in enumerate(wells):
        try:
            d = decode_well(w)
        except Exception as ex:
            print(f"  well {w} failed: {ex}", flush=True)
            continue
        if d is None:
            continue
        n_ok += 1
        # pooled per-ft
        per_ft = d["per_ft"]
        # persistence
        if ("pointwise", "argmin") in per_ft:
            true_ft, _ = per_ft[("pointwise", "argmin")]
            persist = np.full(len(true_ft), d["last_known"])
            pooled_persist.append((persist - true_ft) ** 2)
        for m in methods:
            if m in per_ft:
                true_ft, pred_ft = per_ft[m]
                pooled_sq[m].append((pred_ft - true_ft) ** 2)

        # valley stats (pointwise argmin)
        e = d.get("valley_e", np.array([]))
        if len(e) >= 3:
            fmask = np.abs(e) > FALSE_VALLEY_FT
            n_false_point += int(fmask.sum())
            n_cols_point += len(fmask)
            runs = run_lengths(fmask)
            all_runs.extend(runs)
            # error mass in runs >=3 vs isolated (type B = run len 1, type C = run >=3)
            # attribute squared error of false-valley columns to their run
            i = 0
            sq = e ** 2
            err_mass_total += float(sq.sum())
            # iterate runs of consecutive false cols
            k = 0
            while k < len(fmask):
                if fmask[k]:
                    j = k
                    while j < len(fmask) and fmask[j]:
                        j += 1
                    rl = j - k
                    if rl >= 3:
                        err_mass_runs_ge3 += float(sq[k:j].sum())
                    k = j
                else:
                    k += 1
            lc = autocorr(e, 10)
            lag_curves.append(lc)
            if not np.isnan(lc[0]):
                lag1_list.append(lc[0])
            well_rows.append(dict(well=w, group=w2g.get(w, -1),
                                  n_eval_cols=len(e),
                                  n_false=int(fmask.sum()),
                                  false_frac=float(fmask.mean()),
                                  median_run=float(np.median(runs)) if runs else 0.0,
                                  max_run=int(max(runs)) if runs else 0,
                                  lag1=float(lc[0]) if not np.isnan(lc[0]) else np.nan,
                                  ssq_e=float(sq.sum())))
        if (wi + 1) % 50 == 0:
            print(f"  {wi+1}/{len(wells)} done ({n_ok} ok) {time.time()-t0:.0f}s", flush=True)

    runtime = time.time() - t0

    # ── pooled RMSE per method ───────────────────────────────────────────
    def pooled_rmse(lst):
        if not lst:
            return np.nan
        return float(np.sqrt(np.mean(np.concatenate(lst))))

    rmse = {m: pooled_rmse(pooled_sq[m]) for m in methods}
    persist_rmse = pooled_rmse(pooled_persist)

    # best viterbi (min over lambda) per volume
    def best_viterbi(vol):
        best_lam, best_val = None, np.inf
        for lam in LAMBDAS:
            v = rmse[(vol, f"viterbi_lam{lam}")]
            if not np.isnan(v) and v < best_val:
                best_val, best_lam = v, lam
        return best_val, best_lam

    pt_vit_best, pt_vit_lam = best_viterbi("pointwise")
    wn_vit_best, wn_vit_lam = best_viterbi("windowed")

    print("\n=== POOLED per-1ft RMSE (ft) ===", flush=True)
    print(f"  persistence            : {persist_rmse:.4f}", flush=True)
    print(f"  pointwise argmin       : {rmse[('pointwise','argmin')]:.4f}", flush=True)
    for lam in LAMBDAS:
        print(f"  pointwise viterbi l={lam:<6}: {rmse[('pointwise', f'viterbi_lam{lam}')]:.4f}", flush=True)
    print(f"  pointwise viterbi BEST : {pt_vit_best:.4f} (lambda={pt_vit_lam})", flush=True)
    print(f"  windowed argmin        : {rmse[('windowed','argmin')]:.4f}", flush=True)
    for lam in LAMBDAS:
        print(f"  windowed viterbi l={lam:<6}: {rmse[('windowed', f'viterbi_lam{lam}')]:.4f}", flush=True)
    print(f"  windowed viterbi BEST  : {wn_vit_best:.4f} (lambda={wn_vit_lam})", flush=True)

    # sanity: lambda=0 viterbi == argmin
    for vol in ["pointwise", "windowed"]:
        a = rmse[(vol, "argmin")]
        v0 = rmse[(vol, "viterbi_lam0.0")]
        print(f"  SANITY {vol}: argmin={a:.4f} viterbi_lam0={v0:.4f} "
              f"(|diff|={abs(a-v0):.4f})", flush=True)

    # ── false-valley aggregates ──────────────────────────────────────────
    all_runs = np.array(all_runs) if all_runs else np.array([])
    median_run = float(np.median(all_runs)) if len(all_runs) else 0.0
    lag_curves = np.array(lag_curves) if lag_curves else np.zeros((0, 10))
    median_lag = np.nanmedian(lag_curves, axis=0) if len(lag_curves) else np.full(10, np.nan)
    lag1_med = float(np.median(lag1_list)) if lag1_list else float("nan")
    frac_mass_ge3 = (err_mass_runs_ge3 / err_mass_total) if err_mass_total > 0 else float("nan")
    false_frac_point = (n_false_point / n_cols_point) if n_cols_point else float("nan")

    print("\n=== FALSE-VALLEY / COLUMN-CORRELATION (pointwise argmin) ===", flush=True)
    print(f"  col_size_ft                 : {COL_SIZE_FT}", flush=True)
    print(f"  false-valley col fraction   : {false_frac_point:.4f} "
          f"({n_false_point}/{n_cols_point})", flush=True)
    print(f"  median false-run length(cols): {median_run}", flush=True)
    print(f"  run-length dist (counts)    : "
          f"len1={int((all_runs==1).sum())} len2={int((all_runs==2).sum())} "
          f"len>=3={int((all_runs>=3).sum())} max={int(all_runs.max()) if len(all_runs) else 0}",
          flush=True)
    print(f"  lag-1 autocorr of e[j] (med): {lag1_med:.4f}", flush=True)
    print(f"  median lag curve 1..10      : "
          f"{np.array2string(median_lag, precision=3, floatmode='fixed')}", flush=True)
    print(f"  frac err-mass in runs>=3 (C): {frac_mass_ge3:.4f}", flush=True)

    # windowed vs pointwise valley count (re-derive windowed false fraction)
    # we approximate windowed false fraction from pooled windowed argmin per-col,
    # but to keep it cheap we report the pooled RMSE delta as the proxy + recount.
    # Recount windowed false valleys with a second pass-lite is expensive; instead
    # use the already-stored per-ft? Better: report pointwise-vs-windowed argmin RMSE.
    win_vs_point = (
        f"windowed argmin RMSE {rmse[('windowed','argmin')]:.3f} vs "
        f"pointwise argmin RMSE {rmse[('pointwise','argmin')]:.3f} "
        f"(delta {rmse[('windowed','argmin')]-rmse[('pointwise','argmin')]:+.3f} ft)"
    )

    # ── write CSV (per-well + pooled summary rows) ───────────────────────
    df = pd.DataFrame(well_rows)
    summary = pd.DataFrame([{
        "well": "__POOLED__", "group": -1,
        "n_wells": n_ok,
        "persist_rmse": persist_rmse,
        "pointwise_argmin": rmse[("pointwise", "argmin")],
        "pointwise_viterbi_best": pt_vit_best,
        "pointwise_viterbi_best_lambda": pt_vit_lam,
        "windowed_argmin": rmse[("windowed", "argmin")],
        "windowed_viterbi_best": wn_vit_best,
        "windowed_viterbi_best_lambda": wn_vit_lam,
        "col_size_ft": COL_SIZE_FT,
        "median_false_run_cols": median_run,
        "lag1_autocorr": lag1_med,
        "frac_err_mass_runs_ge3": frac_mass_ge3,
        "false_valley_col_frac": false_frac_point,
        "runtime_sec": runtime,
    }])
    # also store all-lambda pooled into summary
    for vol in ["pointwise", "windowed"]:
        for lam in LAMBDAS:
            summary[f"{vol}_viterbi_lam{lam}"] = rmse[(vol, f"viterbi_lam{lam}")]
    csv_path = os.path.join(OUT_DIR, "valley_probe_metrics.csv")
    with open(csv_path, "w") as fh:
        df.to_csv(fh, index=False)
    summary.to_csv(csv_path.replace(".csv", "_pooled.csv"), index=False)
    print(f"\nwrote {csv_path} (+ _pooled.csv)", flush=True)

    # ── PNGs ─────────────────────────────────────────────────────────────
    make_pngs(wells, rmse, pt_vit_best, wn_vit_best, all_runs, median_lag,
              persist_rmse)

    print(f"\nDONE. n_wells={n_ok} runtime={runtime:.1f}s", flush=True)
    return dict(n_ok=n_ok, runtime=runtime, rmse=rmse, persist=persist_rmse,
                pt_vit_best=pt_vit_best, pt_vit_lam=pt_vit_lam,
                wn_vit_best=wn_vit_best, wn_vit_lam=wn_vit_lam,
                median_run=median_run, lag1=lag1_med, frac_mass_ge3=frac_mass_ge3,
                false_frac=false_frac_point, win_vs_point=win_vs_point,
                csv=csv_path)


def pick_aliased_well(wells):
    """find a representative well with multiple valleys & a noticeable false-valley run."""
    best = None
    for w in wells[:80]:
        try:
            d = decode_well(w)
        except Exception:
            continue
        if d is None:
            continue
        e = d.get("valley_e", np.array([]))
        if len(e) >= 10:
            nf = int((np.abs(e) > FALSE_VALLEY_FT).sum())
            score = nf
            if best is None or score > best[0]:
                best = (score, w)
    return best[1] if best else wells[0]


def make_pngs(wells, rmse, pt_vit_best, wn_vit_best, all_runs, median_lag, persist_rmse):
    # (i) example pointwise cost volume w/ true traj + argmin overlay
    aw = pick_aliased_well(wells)
    r = load_one_sample(aw, offset=0, h_step=48, data_dir=DATA_DIR)
    heatmap = r["heatmap"]; t_mask = r["t_mask"] > 0.5
    t_tvt = r["_t_seg_tvt"]; target = r["target"]; h_mask = r["h_mask"] > 0.5
    C = (heatmap * 40.0) ** 2
    INF = 1e18
    Cm = np.where((~t_mask)[:, None], INF, C)
    argmin_row = Cm.argmin(0)
    T, H = C.shape
    fig, ax = plt.subplots(figsize=(11, 6))
    # show -log cost (so valleys are bright)
    disp = np.log1p(C)
    disp = np.where((~t_mask)[:, None], np.nan, disp)
    im = ax.imshow(disp, aspect="auto", origin="lower", cmap="viridis_r")
    cols = np.arange(H)
    ev = cols >= H_H
    ax.plot(cols[h_mask], target[h_mask], "w-", lw=1.3, label="真の軌跡 (target)")
    ax.plot(cols[ev & h_mask], argmin_row[ev & h_mask], "r.", ms=2.5,
            label="argmin (pointwise)")
    ax.axvline(H_H, color="cyan", ls="--", lw=1, label="PS (評価開始 col=64)")
    ax.set_xlabel("水平位置 j (12ft/列)")
    ax.set_ylabel("型井深度 i (0.5ft/行)")
    ax.set_title(f"ポイントワイズGRコストボリューム log(1+C) — 井 {aw}\n"
                 "複数の谷(エイリアス)+ 真軌跡 + argmin")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="log(1+C)")
    fig.tight_layout()
    p1 = os.path.join(OUT_DIR, "fig1_costvolume_aliased.png")
    fig.savefig(p1, dpi=130); plt.close(fig)

    # (ii) bar chart pooled RMSE: {pointwise,windowed} x {argmin, Viterbi-best}
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["pointwise\nargmin", "pointwise\nViterbi-best",
              "windowed\nargmin", "windowed\nViterbi-best"]
    vals = [rmse[("pointwise", "argmin")], pt_vit_best,
            rmse[("windowed", "argmin")], wn_vit_best]
    colors = ["#d95f5f", "#a02020", "#5f8fd9", "#203fa0"]
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(persist_rmse, color="k", ls="--", lw=1.2,
               label=f"persistence {persist_rmse:.2f}")
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.1, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("プール per-1ft RMSE (ft)")
    ax.set_title("コストボリューム × デコード のプールRMSE")
    ax.legend()
    fig.tight_layout()
    p2 = os.path.join(OUT_DIR, "fig2_rmse_bars.png")
    fig.savefig(p2, dpi=130); plt.close(fig)

    # (iii) run-length histogram + lag autocorr curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    if len(all_runs):
        maxr = int(all_runs.max())
        bins = np.arange(0.5, min(maxr, 20) + 1.5)
        ax.hist(all_runs, bins=bins, color="#d9772f", edgecolor="k")
        ax.set_yscale("log")
    ax.set_xlabel("偽谷の連続ラン長 (列, 1列=12ft MD)")
    ax.set_ylabel("頻度 (log)")
    ax.set_title("偽谷ランの列方向相関長 (pointwise argmin)")
    ax = axes[1]
    lags = np.arange(1, 11)
    ax.plot(lags, median_lag, "o-", color="#2f72d9")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("ラグ (列)")
    ax.set_ylabel("e[j] のラグ自己相関 (井中央値)")
    ax.set_title("argmin行誤差 e[j] のラグ自己相関")
    fig.tight_layout()
    p3 = os.path.join(OUT_DIR, "fig3_runlength_autocorr.png")
    fig.savefig(p3, dpi=130); plt.close(fig)

    print(f"wrote PNGs: {p1}\n            {p2}\n            {p3}", flush=True)
    print(f"  (example aliased well = {aw})", flush=True)


if __name__ == "__main__":
    main()

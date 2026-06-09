"""
Adversarial verification: does GR TEMPLATE-MATCH (window slide against typewell GR)
predict the lin2 residual e_lin2 ?

Pointwise mismatch (exp036b) gives per-well corr ~0.11 (sign-scrambled) and leak-free
RMSE ~8.49 (Δ vs base 8.5676 ~ -0.08). The "real" weapon of a sequence model is to slide
an OBSERVED-GR window over the typewell GR curve and find the best TVT offset D* (PF/selector
type). If D* correlates with e_lin2 with consistent sign across wells AND reduces pooled RMSE
clearly past the pointwise floor, sequence models (LSTM/template-match) have headroom.

NO TRUE TVT used as feature. We use: observed GR (horizontal, interpolated over MD),
predicted lin2_abs = last_known_TVT + lin2, typewell TVT/GR. e_lin2 (target) used ONLY as
the regression target / correlation partner, never as a feature.

Method per eval point i:
  - candidate offsets D in [-DMAX, DMAX] ft (grid).
  - window of MD-index radius R around i (eval zone is 1ft MD): indices i-R..i+R.
  - predicted TVT under lin2 at those MD positions = lin2_abs[i-R..i+R].
  - score(D) = match( GR_obs(window) , typewell_GR( lin2_abs(window) + D ) )
    using both SSE-min and NCC-max (de-meaned, scale-normalized => robust to GR offset/gain).
  - D*(i) = argmin SSE  (and argmax NCC).
  Interpretation: if observed GR fits typewell better at lin2_abs+D*, then true TVT ~ lin2_abs+D*,
  i.e. e_lin2 = target - lin2 ~ (residual after lin2) and D* ~ -e_lin2-ish OR +e_lin2-ish.
  We just measure corr(e, D*); sign learned by regression.

We compute D* for several window radii W (in ft). Report:
  (a) per-well corr(e, D*)  : median, med|corr|, +fraction (sign consistency across wells)
  (b) grouped-5fold linear ridge of e on [D*_sse, D*_ncc, confidence] -> pooled leak-free RMSE
  (c) direct use: e_hat = beta * D* (single global beta from grouped-CV) -> RMSE
Compare against pointwise floor (8.49) and base (8.5676).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
CACHE = HERE / "exp036b_implied.npz"

DMAX = 30.0          # search +-30 ft offset (matches idtvt clip)
DSTEP = 0.5          # grid step (ft) = typewell native grid
WS_FT = [25, 75, 150]  # window radius in ft (so 2W+1 samples)


def log(*a):
    print(*a, flush=True)


def pooled(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def main():
    z = np.load(CACHE, allow_pickle=True)
    bounds = [(str(w), int(a), int(b)) for w, a, b in z["bounds"]]
    e = z["e"].astype(np.float64)
    lin2 = z["lin2"].astype(np.float64)
    group = z["group"].astype(int)
    M = len(e)
    base = pooled(e)
    log(f"=== base: lin2 residual RMSE = {base:.4f}  (flat=15.91, pointwise floor ~8.49) ===")

    Dgrid = np.arange(-DMAX, DMAX + 1e-9, DSTEP)
    nD = len(Dgrid)
    log(f"offset grid: {nD} candidates in [{-DMAX},{DMAX}] step {DSTEP}")

    # output buffers per window
    Dstar_sse = {W: np.full(M, np.nan) for W in WS_FT}
    Dstar_ncc = {W: np.full(M, np.nan) for W in WS_FT}
    conf_ncc = {W: np.full(M, np.nan) for W in WS_FT}   # peak NCC value = match confidence
    sharp = {W: np.full(M, np.nan) for W in WS_FT}      # curvature of SSE around min (sharpness)

    for k, (wid, a, b) in enumerate(bounds):
        sz = b - a
        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")
        ev = hw["TVT_input"].isna().values
        kn = ~ev
        assert int(ev.sum()) == sz
        last_known = float(hw["TVT_input"].values[kn][-1])

        tw_s = tw.sort_values("TVT")
        tw_tvt = tw_s["TVT"].values.astype(float)
        tw_gr_raw = tw_s["GR"].values.astype(float)
        tw_gr_mean = np.nanmean(tw_gr_raw)
        tw_gr = np.where(np.isfinite(tw_gr_raw), tw_gr_raw, tw_gr_mean)

        # observed GR over the WHOLE well (need window around eval pts; window can reach into known zone)
        gr_interp = (hw["GR"].interpolate(limit_direction="both")
                     .fillna(tw_gr_mean).values.astype(float))
        # eval indices in the full-well frame
        ev_idx = np.where(ev)[0]            # MD positions (1ft) of eval pts, length sz
        Nfull = len(gr_interp)

        # predicted absolute TVT for eval points (lin2 anchored); for known pts use TVT_input
        tvt_pred_full = hw["TVT_input"].values.astype(float).copy()  # known TVT here
        tvt_pred_full[ev_idx] = last_known + lin2[a:b]               # lin2 prediction in eval

        for W in WS_FT:
            # vectorized over eval points: for each eval pt p (full idx), window full-idx range
            # build for each p the window of observed GR and predicted-TVT
            # We compute SSE/NCC across Dgrid.
            # To keep memory bounded, process eval points in chunks.
            CHUNK = 128
            for c0 in range(0, sz, CHUNK):
                c1 = min(sz, c0 + CHUNK)
                ps = ev_idx[c0:c1]                      # full-frame centers
                # window offsets -W..W (1ft MD spacing in eval; clip to valid full-frame)
                offs = np.arange(-W, W + 1)
                # full-frame window indices (nC, 2W+1)
                widx = ps[:, None] + offs[None, :]
                valid = (widx >= 0) & (widx < Nfull)
                widx_cl = np.clip(widx, 0, Nfull - 1)
                gr_win = gr_interp[widx_cl]             # (nC, L)
                tvt_win = tvt_pred_full[widx_cl]        # predicted TVT along window
                # mask invalid (out of frame) by setting weight 0
                w_mask = valid.astype(np.float64)
                L = gr_win.shape[1]
                nC = gr_win.shape[0]

                # For each D, sample typewell GR at tvt_win + D, compare to gr_win.
                # We de-mean both (per-window, per-D) for NCC; SSE on de-meaned too (robust to GR gain we skip).
                # Pre-center observed window (per row) using mask
                wsum = w_mask.sum(1, keepdims=True)
                wsum[wsum < 1] = 1
                gr_mean = (gr_win * w_mask).sum(1, keepdims=True) / wsum
                gr_c = (gr_win - gr_mean) * w_mask
                gr_norm = np.sqrt((gr_c ** 2).sum(1, keepdims=True))
                gr_norm[gr_norm < 1e-9] = 1e-9

                # VECTORIZED over offsets: sample typewell GR at tvt_win + D for ALL D at once.
                # query points shape (nC, nD, L); single np.interp call.
                q = (tvt_win[:, None, :] + Dgrid[None, :, None])  # (nC, nD, L)
                tg_all = np.interp(q.ravel(), tw_tvt, tw_gr).reshape(nC, nD, L)
                wm3 = w_mask[:, None, :]                          # (nC, 1, L)
                ws3 = wsum[:, None, :]                            # (nC,1,1)
                tg_mean = (tg_all * wm3).sum(2, keepdims=True) / ws3
                tg_c = (tg_all - tg_mean) * wm3                  # (nC, nD, L)
                gr_c3 = gr_c[:, None, :]                          # (nC, 1, L)
                diff = gr_c3 - tg_c
                sse = (diff ** 2 * wm3).sum(2)                   # (nC, nD)
                tg_norm = np.sqrt((tg_c ** 2).sum(2))            # (nC, nD)
                tg_norm[tg_norm < 1e-9] = 1e-9
                ncc = (gr_c3 * tg_c).sum(2) / (gr_norm * tg_norm)  # (nC, nD)

                j_sse = np.argmin(sse, axis=1)
                j_ncc = np.argmax(ncc, axis=1)
                Dstar_sse[W][a + c0:a + c1] = Dgrid[j_sse]
                Dstar_ncc[W][a + c0:a + c1] = Dgrid[j_ncc]
                conf_ncc[W][a + c0:a + c1] = ncc[np.arange(nC), j_ncc]
                # sharpness: 2nd-difference of sse at min (large = confident dip)
                jl = np.clip(j_sse - 1, 0, nD - 1)
                jr = np.clip(j_sse + 1, 0, nD - 1)
                curv = sse[np.arange(nC), jl] + sse[np.arange(nC), jr] - 2 * sse[np.arange(nC), j_sse]
                sm = sse.mean(1)
                sm[sm < 1e-9] = 1e-9
                sharp[W][a + c0:a + c1] = curv / sm

        if (k + 1) % 100 == 0:
            log(f"  ...{k+1}/{len(bounds)} wells")

    # ---------- analysis ----------
    def per_well_corr(x):
        cs = []
        for wid, a, b in bounds:
            if b - a < 50:
                continue
            xa, ea = x[a:b], e[a:b]
            m = np.isfinite(xa)
            if m.sum() < 30 or np.std(xa[m]) < 1e-9 or np.std(ea[m]) < 1e-9:
                continue
            cs.append(np.corrcoef(ea[m], xa[m])[0, 1])
        return np.array([c for c in cs if np.isfinite(c)])

    log("\n=== (a) per-well corr(e, D*) : sign consistency across wells ===")
    log(f"  {'feature':>16} | {'median':>8} | {'med|c|':>7} | {'+well%':>7} | {'-well%':>7}")
    for W in WS_FT:
        for nm, arr in [(f"Dstar_sse W={W}", Dstar_sse[W]), (f"Dstar_ncc W={W}", Dstar_ncc[W])]:
            cs = per_well_corr(arr)
            log(f"  {nm:>16} | {np.median(cs):>+8.3f} | {np.median(np.abs(cs)):>7.3f} | "
                f"{np.mean(cs > 0):>7.1%} | {np.mean(cs < 0):>7.1%}")
    # pointwise mismatch reference from cache
    cs_mm = per_well_corr(z["mm_sgn_soft"].astype(np.float64))
    cs_idt = per_well_corr(z["idtvt"].astype(np.float64))
    log(f"  {'[ref] mm_sgn_soft':>16} | {np.median(cs_mm):>+8.3f} | {np.median(np.abs(cs_mm)):>7.3f} | "
        f"{np.mean(cs_mm > 0):>7.1%} | {np.mean(cs_mm < 0):>7.1%}")
    log(f"  {'[ref] idtvt':>16} | {np.median(cs_idt):>+8.3f} | {np.median(np.abs(cs_idt)):>7.3f} | "
        f"{np.mean(cs_idt > 0):>7.1%} | {np.mean(cs_idt < 0):>7.1%}")

    # ---------- (b) grouped-5fold leak-free RMSE ----------
    log("\n=== (b) grouped-5fold ridge: e ~ template-match features (leak-free pooled RMSE) ===")
    gkf = GroupKFold(n_splits=5)
    CAP = 8.0

    def cv(X):
        X = np.nan_to_num(X.astype(np.float32), nan=0.0)
        pred = np.zeros(M)
        for tr, te in gkf.split(X, e, group):
            sc = StandardScaler().fit(X[tr])
            rg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), e[tr])
            pred[te] = np.clip(rg.predict(sc.transform(X[te])), -CAP, CAP)
        return pooled(e - pred)

    # individual D* and combos
    feats_b = {}
    for W in WS_FT:
        feats_b[f"D*_sse W={W} only"] = Dstar_sse[W][:, None]
        feats_b[f"D*_sse+ncc+conf W={W}"] = np.column_stack(
            [Dstar_sse[W], Dstar_ncc[W], conf_ncc[W], sharp[W]])
    feats_b["ALL W (sse+ncc) 25/75/150"] = np.column_stack(
        [v for W in WS_FT for v in (Dstar_sse[W], Dstar_ncc[W])])
    feats_b["ALL W + conf + sharp"] = np.column_stack(
        [v for W in WS_FT for v in (Dstar_sse[W], Dstar_ncc[W], conf_ncc[W], sharp[W])])
    # ref: pointwise from cache
    feats_b["[ref] idtvt only"] = z["idtvt"].astype(np.float64)[:, None]
    feats_b["[ref] mm_sgn_soft+aslope"] = np.column_stack(
        [z["mm_sgn_soft"].astype(np.float64), z["aslope"].astype(np.float64)])
    # template + pointwise together (does template ADD over pointwise?)
    feats_b["template ALL + idtvt + mm_sgn"] = np.column_stack(
        [v for W in WS_FT for v in (Dstar_sse[W], Dstar_ncc[W])] +
        [z["idtvt"].astype(np.float64), z["mm_sgn_soft"].astype(np.float64),
         z["aslope"].astype(np.float64)])

    for nm, X in feats_b.items():
        r = cv(X)
        log(f"  {nm:<38} : {r:.4f}  (Δ {r - base:+.3f})")

    # ---------- (c) direct global-beta use of best D* (grouped-CV) ----------
    log("\n=== (c) direct e_hat = beta*D* (grouped-CV single scalar, no clip on feat) ===")
    for W in WS_FT:
        for nm, arr in [("sse", Dstar_sse[W]), ("ncc", Dstar_ncc[W])]:
            x = np.nan_to_num(arr, nan=0.0)
            pred = np.zeros(M)
            for tr, te in gkf.split(x[:, None], e, group):
                den = float(np.sum(x[tr] ** 2))
                bsc = float(np.sum(x[tr] * e[tr]) / den) if den > 1e-9 else 0.0
                pred[te] = np.clip(bsc * x[te], -CAP, CAP)
            log(f"  D*_{nm} W={W:>3} : beta-scaled RMSE = {pooled(e - pred):.4f}  (Δ {pooled(e-pred)-base:+.3f})")

    # ---------- save D* for inspection ----------
    np.savez_compressed(HERE / "_verify_tmatch_Dstar.npz",
                        **{f"sse_W{W}": Dstar_sse[W] for W in WS_FT},
                        **{f"ncc_W{W}": Dstar_ncc[W] for W in WS_FT},
                        **{f"conf_W{W}": conf_ncc[W] for W in WS_FT})
    log("\n[saved] _verify_tmatch_Dstar.npz")


if __name__ == "__main__":
    main()

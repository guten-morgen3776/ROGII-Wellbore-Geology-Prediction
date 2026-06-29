"""
exp146 — Effective receptive field (ERF) of the trained exp144 standalone SCA-U2Net.

Question (user): the architecture's THEORETICAL receptive field spans the whole 512-pt window
(5 MaxPool stages 512->16 + RSU internal pooling). Is that long reach actually USED, or is the
geological signal local-to-medium range so the 512 RF is mostly idle? No retraining: we probe the
frozen OOF fold models from EXP/exp144/retrain/full64/.

Methodology (from the exp146 design workflow; occlusion = PRIMARY, gradient = cross-check,
truncation = falsification, attention-freeze = control):

  1. SANITY (leak-free gate): reproduce predict_well_oof on ~20 wells, match full64/oof.csv -> proves
     we measure the deployed function f (the one that scored honest CV 8.60).
  2. GRADIENT (cross-check): |d fuse_t / d x_norm[c,j]| over all 64ch x 512pos in one backward;
     re-center to signed lag k=j-t; per-group MEAN profile -> r90/tau. (abs-grad = structural reach.)
  3. OCCLUSION (PRIMARY): replace a 3-wide patch of channel-group g at lag k with the channel
     neutral (=0 in normalized space) and read |dfuse_t| in ft. Immune to output autocorrelation
     & channel scale. Half-window occlusion for the near-constant PRECOMP channels (DC carriers).
  4. TRUNCATION (FALSIFICATION): zero ALL far-field inputs (|k|>R) for a channel-set and measure
     pooled RMSE of fuse(t) vs the FULL-window fuse(t). R_tol = smallest R with degradation<=0.05ft.
     RF<<512 CONFIRMED iff the LOCAL channel-set saturates well before R=256.
  5. ATTENTION-FREEZE control: recompute gradient ERF with SAM/CAM gates .detach()'d so the gate
     cannot route the perturbation -> isolates conv-stack RF from attention-mediated reach (CAM
     global-pools over the whole length axis and could inject whole-window dependence).

Output point fixed to window center t=256 (occ/trunc) / interior band [128,384) (grad) so the full
+-128ft neighbourhood is real signal (never padding). Each well uses its OOF (never-trained) model.

Run:  EXP/exp008/.venv/bin/python EXP/exp146/measure_erf.py [--quick]
"""
import os, sys, json, time, argparse
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
import joblib
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137"))
import u2net_core as U  # noqa: E402

RT = ROOT / "EXP" / "exp144" / "retrain" / "full64"
CACHE = ROOT / "EXP" / "exp144" / "features_cache_aug.pkl"
NAMES = json.load(open(ROOT / "EXP" / "exp144" / "feature_names_aug.json"))
NAME2IDX = {n: i for i, n in enumerate(NAMES)}
DEV = U.DEVICE
W = 512
RNG = np.random.default_rng(0)

# ----- channel groups, resolved BY NAME (design workflow flagged hardcoded indices were off-by-one) -----
def idx(*names):
    return [NAME2IDX[n] for n in names]

GR = idx("gr", "gr_d1", "gr_env")
GEOM = idx("dz_dmd", "dx_dmd", "dy_dmd")
LOCAL = GR + GEOM
MATCH = idx("beam_cons_d","beam_sm5_d","beam_cons_w_d","beam_mean_d","beam_std_d",
            "pf_ancc_d","pf_ens_d","pf_z_d","pf_std",
            "sc8_d","sc15_d","sc25_d","sc_ens_d","hyb_d",
            "dtw_ens_d","dtw_stoch_mean_d","dtw_r50_d","dtw_r100_d","dtw_stoch_std","dtw_slope_mean",
            "form_mean_d","form_std_d","tvtF_ANCC_d","tvtF_BUDA_d","tvt_dense_d","tvt_densew_d",
            "tdbc_n5","tdbc_0","tdbc_5","tdpf_n5","tdpf_0","tdpf_5","tddtw_n5","tddtw_0","tddtw_5",
            "dtw_vs_beam","dtw_vs_pf","sc_vs_beam","pf_ens_vs_single","sig_std","dtw_stoch_cv")
PRECOMP_STRUCT = idx("uk_dist_d", "tvt116_dip_d", "exp116_bnb")
PRECOMP_PF = idx("likpf_s3_d","likpf_s5_d","likpf_s8_d","likpf_s12_d",
                 "pf_disagree","pf_width","pf_neff","pf_loglik","pf_conf_C")
POS_META = idx("md_since", "frac", "z_rel", "dxy", "azimuth")
ALL = list(range(64))

GROUPS = {  # groups profiled by occlusion (single 3-wide patch) + gradient
    "LOCAL": LOCAL, "LOCAL_GR": GR, "LOCAL_GEOM": GEOM, "MATCH": MATCH,
    "PRECOMP_STRUCT": PRECOMP_STRUCT, "PRECOMP_PF": PRECOMP_PF, "POS_META": POS_META,
}
# sanity: every channel covered exactly by some group union
assert set(GR+GEOM+MATCH+PRECOMP_STRUCT+PRECOMP_PF+POS_META) == set(range(64)), "channel partition incomplete"

POS_MAGS = np.array([0,1,2,4,8,16,32,48,64,96,128,160,192,224,256])  # occlusion lag magnitudes
SIGNED_LAGS = sorted(set([0] + [m for m in POS_MAGS[1:]] + [-m for m in POS_MAGS[1:]]))
TRUNC_R = [16, 32, 64, 96, 128, 160, 192, 224, 256]
DENSE = np.arange(0, 257)  # 0..256 ft magnitude grid for mass metrics


# =====================================================================================
# model loading + attention-freeze
# =====================================================================================
def load_models():
    cfg = U.UNetRegConfig(in_ch=64)
    models = {}
    for f in range(5):
        m = U.SCA_U2Net_Reg(cfg).to(DEV)
        m.load_state_dict(torch.load(RT / f"fold{f}.pt", map_location=DEV, weights_only=True))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models[f] = m
    return models


def _sam_frozen(self, y1):
    max_c = torch.max(y1, dim=1, keepdim=True)[0]
    avg_c = torch.mean(y1, dim=1, keepdim=True)
    attn = self.conv(torch.cat([max_c, avg_c], dim=1))
    return self.sigmoid(attn).detach() * y1  # gate cannot route the perturbation


def _cam_frozen(self, y1):
    max_s = torch.max(y1, dim=2)[0]
    avg_s = torch.mean(y1, dim=2)
    attn = self.mlp(max_s) + self.mlp(avg_s)
    return self.sigmoid(attn).unsqueeze(-1).detach() * y1


@contextmanager
def attention_frozen():
    """Detach SAM/CAM gates: forward VALUE unchanged (gate still multiplies), only the gradient
    path through the gate's input-dependence is cut -> isolates conv-stack RF from attention reach."""
    sam0, cam0 = U.SAM.forward, U.CAM.forward
    U.SAM.forward, U.CAM.forward = _sam_frozen, _cam_frozen
    try:
        yield
    finally:
        U.SAM.forward, U.CAM.forward = sam0, cam0


# =====================================================================================
# data helpers
# =====================================================================================
def norm_window(d, s, mean, std):
    f = ((d["features"] - mean) / std).astype(np.float32).T  # [64, L]
    return f[:, s:s + W].copy()  # [64, 512]


def deployed_starts(L):
    starts = list(range(0, L - W + 1, 256))
    if starts and starts[-1] + W < L:
        starts.append(L - W)
    return starts


def forward_center(model, X, t, bs=32):
    """X: [n,64,512] np.float32 -> fuse[:,t] np.float64."""
    out = np.empty(len(X), np.float64)
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(DEV)
            out[i:i + bs] = model(xb)[0][:, t].cpu().numpy()
    return out


# =====================================================================================
# metric helpers
# =====================================================================================
def to_dense_mag(mags, vals):
    """Interpolate a magnitude-indexed profile (vals at |k|=mags) onto DENSE 0..256."""
    return np.interp(DENSE, mags, vals)


def floor_sub(dense):
    fl = np.median(dense[(DENSE >= 192) & (DENSE <= 256)])
    return np.clip(dense - fl, 0, None), float(fl)


def mass_radius(dense_pos, frac):
    """dense_pos: floor-subtracted magnitude profile on DENSE. Two-sided mass == symmetric, so use
    cumulative over magnitude. Returns smallest R with cum(R) >= frac*total."""
    tot = dense_pos.sum()
    if tot <= 0:
        return float("nan")
    cum = np.cumsum(dense_pos)
    R = np.searchsorted(cum, frac * tot)
    return float(DENSE[min(R, len(DENSE) - 1)])


def tau_1e(dense_pos):
    """LS fit log(P) ~ logA - m/tau over m in [2,128] where P>0."""
    m = DENSE[(DENSE >= 2) & (DENSE <= 128)]
    p = dense_pos[(DENSE >= 2) & (DENSE <= 128)]
    ok = p > 0
    if ok.sum() < 5:
        return float("nan")
    A = np.polyfit(m[ok], np.log(p[ok]), 1)  # slope = -1/tau
    slope = A[0]
    return float(-1.0 / slope) if slope < 0 else float("inf")


def metrics_from_dense(dense_pos):
    tot = dense_pos.sum()
    fmw = {int(R): (float(dense_pos[DENSE <= R].sum() / tot) if tot > 0 else float("nan"))
           for R in (25, 50, 100, 150)}
    return {
        "r90_mass": mass_radius(dense_pos, 0.90),
        "r95_mass": mass_radius(dense_pos, 0.95),
        "tau_1e": tau_1e(dense_pos),
        "frac_mass_within": fmw,
        "tail_mass_beyond_150": float(dense_pos[DENSE > 150].sum() / tot) if tot > 0 else float("nan"),
    }


# =====================================================================================
# main
# =====================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 wells/tertile smoke test")
    args = ap.parse_args()
    t_start = time.time()

    print(f"[load] device={DEV}  cache={CACHE.name}", flush=True)
    cache = joblib.load(CACHE)
    by_wid = {d["wid"]: d for d in cache}
    norm = joblib.load(RT / "norm.pkl")
    mean, std = norm["mean"], norm["std"]

    # ---- OOF fold map: reproduce + assert == well2fold.json ----
    from sklearn.model_selection import GroupKFold
    wids = [d["wid"] for d in cache]
    chk = {}
    for f, (_, va) in enumerate(GroupKFold(5).split(np.arange(len(cache)), groups=wids)):
        for i in va:
            chk[wids[i]] = f
    w2f = {k: int(v) for k, v in json.load(open(HERE / "well2fold.json")).items()}
    assert chk == w2f, "fold map mismatch vs well2fold.json"
    models = load_models()
    print(f"[load] 5 OOF models, {sum(p.numel() for p in models[0].parameters())} params each", flush=True)

    # ---- per-well OOF RMSE -> tertiles -> stratified sample ----
    oof = pd.read_csv(RT / "oof.csv")
    pw = oof.groupby("wid").apply(
        lambda g: float(np.sqrt(np.mean((g.true_tvt - g.pred_tvt) ** 2))), include_groups=False)
    elig = [w for w in wids if by_wid[w]["n_eval"] > W]
    pw = pw.loc[elig].sort_values()
    n_per = 3 if args.quick else 40
    ter = np.array_split(pw.index.values, 3)  # easy, mid, hard
    wells = []
    tert_of = {}
    for name, arr in zip(("easy", "mid", "hard"), ter):
        pick = RNG.choice(arr, min(n_per, len(arr)), replace=False)
        for w in pick:
            tert_of[w] = name
        wells.extend(pick.tolist())
    print(f"[sample] {len(wells)} wells ({n_per}/tertile), eval-len "
          f"median={int(np.median([by_wid[w]['n_eval'] for w in wells]))}", flush=True)

    # ---- SANITY: deployed-path identity vs oof.csv ----
    oof_by_wid = {w: g.sort_values("idx") for w, g in oof.groupby("wid")}
    maxdiff = 0.0
    for w in wells[:20]:
        d = by_wid[w]
        pred = U.predict_well_oof(models[w2f[w]], d, mean, std, DEV, W, 256)
        ref = (oof_by_wid[w].pred_tvt.values - oof_by_wid[w].last_tvt.values)
        maxdiff = max(maxdiff, float(np.max(np.abs(pred - ref))))
    print(f"[sanity] deployed-path identity vs full64/oof.csv: max|diff|={maxdiff:.2e} (expect <1e-3)", flush=True)
    assert maxdiff < 1e-3, "forward path != harness that produced oof.csv"

    n_win = 2 if args.quick else 3
    grad_t = 4 if args.quick else 8

    # =================================================================================
    # PASS 1 — GRADIENT (cross-check) : per-well dense profiles per group + channel heatmap
    # =================================================================================
    print("[grad] backward |J| per group ...", flush=True)
    K0 = 256  # lag axis index for k=0 ; range k in [-256,256] -> 513
    grad_perwell = {g: [] for g in GROUPS}            # list of dense513 (one per well)
    chan_sum = np.zeros((64, 513)); chan_cnt = np.zeros(513)
    t0 = time.time()
    for w in wells:
        m = models[w2f[w]]; d = by_wid[w]; L = len(d["features"])
        starts = deployed_starts(L)
        starts = starts[1:-1] if len(starts) > 2 else starts
        sel = RNG.choice(starts, min(n_win, len(starts)), replace=False)
        gw = {g: np.zeros(513) for g in GROUPS}; cw = np.zeros(513)
        for s in sel:
            x0 = norm_window(d, s, mean, std)
            for t in RNG.choice(np.arange(128, 384), grad_t, replace=False):
                x = torch.tensor(x0[None], device=DEV, requires_grad=True)
                fuse = m(x)[0]
                g = torch.autograd.grad(fuse[0, int(t)], x)[0][0].abs().cpu().numpy()  # [64,512]
                lo, hi = K0 - int(t), K0 - int(t) + 512  # map j in [0,512) -> lag idx
                a, b = max(lo, 0), min(hi, 513)
                js, je = a - lo, b - lo
                for grp, chs in GROUPS.items():
                    gw[grp][a:b] += g[chs, js:je].mean(0)
                chan_sum[:, a:b] += g[:, js:je]
                cw[a:b] += 1.0; chan_cnt[a:b] += 1.0
        for grp in GROUPS:
            grad_perwell[grp].append(np.where(cw > 0, gw[grp] / np.maximum(cw, 1), 0.0))
    print(f"[grad] done {time.time()-t0:.0f}s", flush=True)

    def grad_dense_from_profiles(profiles):
        """profiles: list of dense513. -> two-sided averaged magnitude on DENSE, floor-subbed."""
        P = np.mean(profiles, axis=0)                  # [513], k=-256..256
        sym = 0.5 * (P[K0:K0 + 257] + P[K0 - 256:K0 + 1][::-1])  # average +/- side, m=0..256
        return floor_sub(sym)

    # =================================================================================
    # PASS 2 — OCCLUSION (PRIMARY) : 3-wide neutral patch per (group, signed lag)
    # =================================================================================
    print("[occ] single-point occlusion per group/lag ...", flush=True)
    occ_perwell = {g: [] for g in GROUPS}             # list of dict {signed_lag: mean|delta|}
    half_perwell = {g: [] for g in (("PRECOMP_STRUCT", "PRECOMP_PF"))}  # DC-carrier half-window
    t0 = time.time()
    grp_items = list(GROUPS.items())
    for w in wells:
        m = models[w2f[w]]; d = by_wid[w]; L = len(d["features"])
        starts = deployed_starts(L); starts = starts[1:-1] if len(starts) > 2 else starts
        sel = RNG.choice(starts, min(n_win, len(starts)), replace=False)
        acc = {g: {k: [] for k in SIGNED_LAGS} for g in GROUPS}
        hacc = {g: {"left": [], "right": [], "full": []} for g in half_perwell}
        for s in sel:
            x0 = norm_window(d, s, mean, std); t = 256
            base = forward_center(m, x0[None], t)[0]
            X = []; meta = []
            for grp, chs in grp_items:
                for k in SIGNED_LAGS:
                    p = t + k
                    if 0 <= p < W:
                        xp = x0.copy()
                        xp[np.ix_(chs, np.arange(max(0, p - 1), min(W, p + 2)))] = 0.0
                        X.append(xp); meta.append((grp, k))
            # half-window occlusion for DC carriers
            for grp in half_perwell:
                chs = GROUPS[grp]
                for tag, sl in (("left", slice(0, t)), ("right", slice(t, W)), ("full", slice(0, W))):
                    xp = x0.copy(); xp[chs, sl] = 0.0
                    X.append(xp); meta.append((("HALF", grp, tag)))
            out = forward_center(m, np.stack(X), t)
            for (mk, v) in zip(meta, out):
                if isinstance(mk, tuple) and mk and mk[0] == "HALF":
                    _, grp, tag = mk; hacc[grp][tag].append(abs(v - base))
                else:
                    grp, k = mk; acc[grp][k].append(abs(v - base))
        for grp in GROUPS:
            occ_perwell[grp].append({k: float(np.mean(acc[grp][k])) if acc[grp][k] else 0.0
                                     for k in SIGNED_LAGS})
        for grp in half_perwell:
            half_perwell[grp].append({tag: float(np.mean(hacc[grp][tag])) if hacc[grp][tag] else 0.0
                                      for tag in ("left", "right", "full")})
    print(f"[occ] done {time.time()-t0:.0f}s", flush=True)

    def occ_dense_from_profiles(profiles, side="sym"):
        """profiles: list of {signed_lag: |delta|}. side in sym/up/dn. -> dense floor-subbed."""
        def magvals(sign):
            vals = []
            for m_ in POS_MAGS:
                k = 0 if m_ == 0 else sign * m_
                vals.append(np.mean([pf[k] for pf in profiles]))
            return np.array(vals)
        if side == "up":
            v = magvals(-1)
        elif side == "dn":
            v = magvals(+1)
        else:
            v = 0.5 * (magvals(-1) + magvals(+1))
        return floor_sub(to_dense_mag(POS_MAGS, v))

    # =================================================================================
    # PASS 3 — TRUNCATION (FALSIFICATION) : zero far field, RMSE vs full-window
    # =================================================================================
    print("[trunc] zero |k|>R far field, RMSE vs full ...", flush=True)
    TRUNC_SETS = {"LOCAL": LOCAL, "MATCH": MATCH, "ALL": ALL}
    trunc = {gs: {R: [] for R in TRUNC_R} for gs in TRUNC_SETS}       # vs full-window
    trunc_tgt = {gs: {R: [] for R in TRUNC_R} for gs in TRUNC_SETS}   # vs true target
    t0 = time.time()
    for w in wells:
        m = models[w2f[w]]; d = by_wid[w]; L = len(d["features"]); last = d["last_tvt"]
        starts = deployed_starts(L); starts = starts[1:-1] if len(starts) > 2 else starts
        sel = RNG.choice(starts, min(n_win, len(starts)), replace=False)
        for s in sel:
            x0 = norm_window(d, s, mean, std); t = 256
            full = forward_center(m, x0[None], t)[0]
            true_delta = float(d["target"][s + t])
            far = np.abs(np.arange(W) - t)
            X = []; meta = []
            for gs, chs in TRUNC_SETS.items():
                for R in TRUNC_R:
                    xp = x0.copy()
                    xp[np.ix_(chs, np.where(far > R)[0])] = 0.0
                    X.append(xp); meta.append((gs, R))
            out = forward_center(m, np.stack(X), t)
            for (gs, R), v in zip(meta, out):
                trunc[gs][R].append((v - full) ** 2)
                trunc_tgt[gs][R].append((v - true_delta) ** 2)
    # full-window vs target baseline RMSE (for context)
    full_vs_tgt = []
    for w in wells:
        m = models[w2f[w]]; d = by_wid[w]; L = len(d["features"])
        starts = deployed_starts(L); starts = starts[1:-1] if len(starts) > 2 else starts
        for s in RNG.choice(starts, min(n_win, len(starts)), replace=False):
            x0 = norm_window(d, s, mean, std)
            full_vs_tgt.append((forward_center(m, x0[None], 256)[0] - float(d["target"][s + 256])) ** 2)
    full_rmse_tgt = float(np.sqrt(np.mean(full_vs_tgt)))
    print(f"[trunc] done {time.time()-t0:.0f}s  full-window RMSE vs target(center)={full_rmse_tgt:.3f}", flush=True)

    def trunc_curve(d_):
        return {int(R): float(np.sqrt(np.mean(d_[R]))) for R in TRUNC_R}

    def R_tol(curve, tol=0.05):
        for R in TRUNC_R:
            if curve[R] <= tol:
                return int(R)
        return None  # never within tol up to 256

    # =================================================================================
    # PASS 4 — ATTENTION-FREEZE control (gradient, subset)
    # =================================================================================
    print("[attn] gradient ERF with SAM/CAM gates frozen (subset) ...", flush=True)
    sub = wells[:max(1, len(wells) // 3)]
    af_perwell = {g: [] for g in ("LOCAL", "MATCH", "PRECOMP_STRUCT")}
    with attention_frozen():
        for w in sub:
            m = models[w2f[w]]; d = by_wid[w]; L = len(d["features"])
            starts = deployed_starts(L); starts = starts[1:-1] if len(starts) > 2 else starts
            sel = RNG.choice(starts, min(2, len(starts)), replace=False)
            gw = {g: np.zeros(513) for g in af_perwell}; cw = np.zeros(513)
            for s in sel:
                x0 = norm_window(d, s, mean, std)
                for t in RNG.choice(np.arange(128, 384), grad_t, replace=False):
                    x = torch.tensor(x0[None], device=DEV, requires_grad=True)
                    fuse = m(x)[0]
                    g = torch.autograd.grad(fuse[0, int(t)], x)[0][0].abs().cpu().numpy()
                    lo = K0 - int(t); a, b = max(lo, 0), min(lo + 512, 513); js, je = a - lo, b - lo
                    for grp in af_perwell:
                        gw[grp][a:b] += g[GROUPS[grp], js:je].mean(0)
                    cw[a:b] += 1.0
            for grp in af_perwell:
                af_perwell[grp].append(np.where(cw > 0, gw[grp] / np.maximum(cw, 1), 0.0))

    # =================================================================================
    # METRICS + bootstrap CI over wells
    # =================================================================================
    print("[metrics] aggregate + bootstrap CI ...", flush=True)

    def boot_ci(profiles, dense_fn, stat_fn, nb=500):
        n = len(profiles); vals = []
        for _ in range(nb):
            samp = [profiles[i] for i in RNG.integers(0, n, n)]
            dpos, _ = dense_fn(samp)
            vals.append(stat_fn(dpos))
        vals = np.array([v for v in vals if np.isfinite(v)])
        if len(vals) == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    results = {"meta": {"n_wells": len(wells), "n_win": n_win, "grad_t": grad_t,
                        "quick": args.quick, "full_window_rmse_vs_target_center": full_rmse_tgt,
                        "device": str(DEV)}, "groups": {}}
    for grp in GROUPS:
        occ_pos, occ_floor = occ_dense_from_profiles(occ_perwell[grp])
        occ_up, _ = occ_dense_from_profiles(occ_perwell[grp], "up")
        occ_dn, _ = occ_dense_from_profiles(occ_perwell[grp], "dn")
        grad_pos, grad_floor = grad_dense_from_profiles(grad_perwell[grp])
        mo = metrics_from_dense(occ_pos); mg = metrics_from_dense(grad_pos)
        results["groups"][grp] = {
            "occlusion": {**mo, "floor": occ_floor, "peak_k0_ft": float(occ_pos[0]),
                          "r90_up": mass_radius(occ_up, 0.90), "r90_dn": mass_radius(occ_dn, 0.90),
                          "r90_ci": boot_ci(occ_perwell[grp], occ_dense_from_profiles,
                                            lambda p: mass_radius(p, 0.90)),
                          "tau_ci": boot_ci(occ_perwell[grp], occ_dense_from_profiles, tau_1e)},
            "gradient": {**mg, "floor": grad_floor},
        }
    for grp, prof in half_perwell.items():
        results["groups"][grp]["half_window_occlusion_ft"] = {
            tag: float(np.mean([pf[tag] for pf in prof])) for tag in ("left", "right", "full")}

    def R_tol_rel(curve, frac):
        thr = frac * full_rmse_tgt
        for R in TRUNC_R:
            if curve[R] <= thr:
                return int(R)
        return None

    results["truncation"] = {}
    for gs in TRUNC_SETS:
        cf = trunc_curve(trunc[gs]); ct = trunc_curve(trunc_tgt[gs])
        # far-field contribution as fraction of the full-window prediction error
        frac_of_full = {int(R): float(cf[R] / full_rmse_tgt) for R in TRUNC_R}
        results["truncation"][gs] = {
            "rmse_vs_full": cf, "rmse_vs_target": ct, "rmse_vs_full_frac_of_full": frac_of_full,
            "R_tol_0.05ft": R_tol(cf, 0.05), "R_tol_0.10ft": R_tol(cf, 0.10),
            "R_tol_5pct_of_full": R_tol_rel(cf, 0.05), "R_tol_10pct_of_full": R_tol_rel(cf, 0.10)}

    results["attention_freeze"] = {}
    for grp in af_perwell:
        af_pos, _ = grad_dense_from_profiles(af_perwell[grp])
        resp = results["groups"][grp]["gradient"]["r90_mass"]
        results["attention_freeze"][grp] = {"r90_frozen": mass_radius(af_pos, 0.90),
                                            "r90_responsive": resp}

    # per-tertile r90 (LOCAL, occlusion)
    results["by_tertile_LOCAL_occ_r90"] = {}
    for name in ("easy", "mid", "hard"):
        prof = [occ_perwell["LOCAL"][i] for i, w in enumerate(wells) if tert_of[w] == name]
        if prof:
            dpos, _ = occ_dense_from_profiles(prof)
            results["by_tertile_LOCAL_occ_r90"][name] = mass_radius(dpos, 0.90)

    # ---- headline verdict ----
    Lo = results["groups"]["LOCAL"]["occlusion"]; Lg = results["groups"]["LOCAL"]["gradient"]
    Ltr = results["truncation"]["LOCAL"]
    Rtol_local = Ltr["R_tol_0.05ft"]
    af_local = results["attention_freeze"]["LOCAL"]
    # mass-based RF (occlusion primary) + cross-method agreement + relative truncation falsification
    far128_frac = Ltr["rmse_vs_full_frac_of_full"][128]   # far field beyond +-128 as frac of full err
    mass_local = (Lo["r90_mass"] <= 160 and Lo["frac_mass_within"][150] >= 0.85)
    methods_agree = (Lg["r90_mass"] <= 2.0 * max(Lo["r90_mass"], 1))
    not_falsified = (far128_frac <= 0.12)                 # zeroing far raw-GR/geom costs <12% of full err
    confirmed = bool(mass_local and methods_agree and not_falsified)
    results["verdict"] = {
        "claim": "effective RF << 512 for the local geological signal (GR+geometry)",
        "LOCAL_occ_r90_mass_ft": Lo["r90_mass"], "LOCAL_occ_r90_ci": Lo["r90_ci"], "LOCAL_occ_tau_ft": Lo["tau_1e"],
        "LOCAL_grad_r90_mass_ft": Lg["r90_mass"],
        "LOCAL_frac_mass_within_150": Lo["frac_mass_within"][150],
        "LOCAL_tail_beyond_150": Lo["tail_mass_beyond_150"],
        "LOCAL_trunc_R_tol_0.05ft_abs": Rtol_local,
        "LOCAL_trunc_R_tol_10pct_of_full": Ltr["R_tol_10pct_of_full"],
        "LOCAL_farfield_beyond128_frac_of_full_err": far128_frac,
        "attention_freeze_LOCAL": af_local,
        "criteria": {"mass_local(r90<=160 & frac150>=0.85)": bool(mass_local),
                     "methods_agree(grad<=2x occ)": bool(methods_agree),
                     "not_falsified(far128<=12%full)": bool(not_falsified)},
        "CONFIRMED": confirmed,
    }

    json.dump(results, open(HERE / "erf_numbers.json", "w"), indent=2)
    # stash raw profiles for plotting
    joblib.dump({"occ_perwell": occ_perwell, "grad_perwell": grad_perwell,
                 "af_perwell": af_perwell, "half_perwell": half_perwell,
                 "trunc": {gs: trunc_curve(trunc[gs]) for gs in TRUNC_SETS},
                 "trunc_tgt": {gs: trunc_curve(trunc_tgt[gs]) for gs in TRUNC_SETS},
                 "chan_sum": chan_sum, "chan_cnt": chan_cnt, "wells": wells, "tert_of": tert_of,
                 "POS_MAGS": POS_MAGS, "SIGNED_LAGS": SIGNED_LAGS, "TRUNC_R": TRUNC_R,
                 "K0": K0, "DENSE": DENSE, "NAMES": NAMES, "GROUPS": GROUPS,
                 "full_rmse_tgt": full_rmse_tgt}, HERE / "erf_raw.pkl")

    print("\n" + "=" * 70)
    print(f"  HEADLINE — LOCAL (GR+geom) effective receptive field")
    print(f"  occlusion r90_mass = {Lo['r90_mass']:.0f} ft  (CI {Lo['r90_ci'][0]:.0f}-{Lo['r90_ci'][1]:.0f}),  tau_1e = {Lo['tau_1e']:.0f} ft")
    print(f"  gradient  r90_mass = {Lg['r90_mass']:.0f} ft  (cross-check)")
    print(f"  frac mass within +-150ft = {Lo['frac_mass_within'][150]:.2f},  tail beyond 150ft = {Lo['tail_mass_beyond_150']:.2f}")
    print(f"  truncation R_tol(<=0.05ft vs full) = {Rtol_local} ft  | curve vs full: "
          f"{results['truncation']['LOCAL']['rmse_vs_full']}")
    print(f"  attention-freeze LOCAL r90: responsive={af_local['r90_responsive']:.0f} -> frozen={af_local['r90_frozen']:.0f} ft")
    print(f"  CONFIRMED (RF<<512): {confirmed}")
    print(f"  total wall {time.time()-t_start:.0f}s")
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()

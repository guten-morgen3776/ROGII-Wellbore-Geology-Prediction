"""
exp146 — recompute the floor-honest ERF band + same-subset attention comparison + bulk/tail split,
addressing the verification workflow's mandatory corrections (floor subtraction is circular and
removes a statistically-real heavy tail; attention-freeze was compared across mismatched subsets).
Reads erf_raw.pkl, writes erf_band.json. NO model, NO MPS.
Run: EXP/exp008/.venv/bin/python EXP/exp146/recompute_band.py
"""
import json
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
R = joblib.load(HERE / "erf_raw.pkl")
POS_MAGS = np.asarray(R["POS_MAGS"]); DENSE = np.asarray(R["DENSE"]); K0 = R["K0"]
GROUPS = R["GROUPS"]; full_rmse = R["full_rmse_tgt"]


def occ_two_sided_raw(profs):
    """mean over wells of two-sided-averaged |dfuse| at each magnitude (RAW, no floor)."""
    up = np.array([np.mean([pf[0 if m == 0 else -m] for pf in profs]) for m in POS_MAGS])
    dn = np.array([np.mean([pf[0 if m == 0 else m] for pf in profs]) for m in POS_MAGS])
    return 0.5 * (up + dn)


def occ_z(profs):
    """bootstrap-free z = mean/(std/sqrt(n)) per magnitude: is the far-field point above 0?"""
    out = {}
    for m in POS_MAGS:
        if m == 0:
            continue
        vals = np.array([0.5 * (pf[-m] + pf[m]) for pf in profs])
        out[int(m)] = float(vals.mean() / (vals.std(ddof=1) / np.sqrt(len(vals)) + 1e-12))
    return out


def dense_metrics(mag_vals, floor):
    v = np.interp(DENSE, POS_MAGS, mag_vals)
    if floor:
        fl = np.median(v[(DENSE >= 192) & (DENSE <= 256)]); v = np.clip(v - fl, 0, None)
    tot = v.sum()
    cum = np.cumsum(v)
    r = lambda f: float(DENSE[min(np.searchsorted(cum, f * tot), len(DENSE) - 1)]) if tot > 0 else float("nan")
    # tau over [2,128]
    m = DENSE[(DENSE >= 2) & (DENSE <= 128)]; p = v[(DENSE >= 2) & (DENSE <= 128)]; ok = p > 0
    tau = float("nan")
    if ok.sum() >= 5:
        sl = np.polyfit(m[ok], np.log(p[ok]), 1)[0]; tau = float(-1 / sl) if sl < 0 else float("inf")
    return {"r90": r(0.90), "r95": r(0.95), "tau": tau,
            "frac_within_150": float(v[DENSE <= 150].sum() / tot) if tot > 0 else float("nan"),
            "frac_within_50": float(v[DENSE <= 50].sum() / tot) if tot > 0 else float("nan")}


def grad_two_sided(profiles):
    P = np.mean(profiles, axis=0)
    return 0.5 * (P[K0:K0 + 257] + P[K0 - 256:K0 + 1][::-1])  # m=0..256 dense


out = {"note": "floor vs no-floor band; floor subtraction removes a statistically-real heavy tail "
               "(GR is scale-free power-law, exp090) so r90 floored is the LOW end of the band.",
       "full_rmse_proxy_note": f"{full_rmse:.3f} ft = single-center-point proxy on 120 wells, NO "
                               "overlap-averaging; NOT the 8.60 honest CV.",
       "groups": {}}

for grp in GROUPS:
    mv = occ_two_sided_raw(R["occ_perwell"][grp])
    floored = dense_metrics(mv, floor=True)
    nofloor = dense_metrics(mv, floor=False)
    # bulk-vs-tail on RAW (no floor): share of mass within +-4 ft (the sharp peak)
    vd = np.interp(DENSE, POS_MAGS, mv); tot = vd.sum()
    out["groups"][grp] = {
        "occ_r90_floored": floored["r90"], "occ_r90_nofloor": nofloor["r90"],
        "occ_r95_floored": floored["r95"], "occ_r95_nofloor": nofloor["r95"],
        "occ_tau_floored": floored["tau"], "occ_tau_nofloor": nofloor["tau"],
        "frac_within_150_floored": floored["frac_within_150"], "frac_within_150_nofloor": nofloor["frac_within_150"],
        "bulk_frac_within_4ft_raw": float(vd[DENSE <= 4].sum() / tot),
        "k0_ft": float(mv[0]), "far_field_z": occ_z(R["occ_perwell"][grp]),
    }

# ---- same-subset attention-freeze (verifier correction) ----
# af_perwell wells == wells[:len(wells)//3]; grad_perwell built in `wells` order -> slice same prefix.
n_sub = len(R["af_perwell"]["LOCAL"])
out["attention_freeze_same_subset"] = {}
for grp in R["af_perwell"]:
    af = grad_two_sided(R["af_perwell"][grp])
    resp_sub = grad_two_sided(R["grad_perwell"][grp][:n_sub])   # SAME wells as the frozen run
    def r90(sym):
        fl = np.median(sym[192:]); v = np.clip(sym - fl, 0, None); tot = v.sum()
        return float(DENSE[min(np.searchsorted(np.cumsum(v), 0.9 * tot), 256)]) if tot > 0 else float("nan")
    out["attention_freeze_same_subset"][grp] = {
        "n_wells_subset": n_sub, "r90_responsive_samesubset": r90(resp_sub), "r90_frozen": r90(af)}

# ---- truncation: absolute ft shifts + relative, both denominators ----
out["truncation_abs_ft"] = {gs: {int(k): float(v) for k, v in R["trunc"][gs].items()} for gs in R["trunc"]}
out["truncation_note"] = ("R_tol(0.05ft abs) = 256 for all sets (monotone, NO plateau). Far-field "
                          "reliance is small RELATIVE to the full-window prediction but never zero. "
                          "LOCAL@128=0.59ft, ALL@128=2.57ft, ALL@224=0.81ft.")

json.dump(out, open(HERE / "erf_band.json", "w"), indent=2)

print("=== LOCAL (raw GR+geom) floor-honest band ===")
L = out["groups"]["LOCAL"]
print(f"  occ r90 : {L['occ_r90_floored']:.0f} ft (floored) .. {L['occ_r90_nofloor']:.0f} ft (no-floor)")
print(f"  occ r95 : {L['occ_r95_floored']:.0f} .. {L['occ_r95_nofloor']:.0f} ft   tau: {L['occ_tau_floored']:.0f} .. {L['occ_tau_nofloor']:.0f} ft")
print(f"  frac within 150ft: {L['frac_within_150_floored']:.2f} (floored) .. {L['frac_within_150_nofloor']:.2f} (no-floor)")
print(f"  BULK: {L['bulk_frac_within_4ft_raw']*100:.0f}% of raw mass within +-4 ft (sharp peak), k0={L['k0_ft']:.2f} ft")
print(f"  far-field z (real tail?): " + ", ".join(f"{k}ft:z{v:.0f}" for k, v in L['far_field_z'].items() if k in (96,128,160,192,224)))
print("=== attention-freeze (SAME subset) ===")
for g, v in out["attention_freeze_same_subset"].items():
    print(f"  {g:14s} responsive={v['r90_responsive_samesubset']:.0f} -> frozen={v['r90_frozen']:.0f} ft (n={v['n_wells_subset']})")
print("wrote erf_band.json")

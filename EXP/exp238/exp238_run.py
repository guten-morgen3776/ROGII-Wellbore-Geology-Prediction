"""exp238: 純幾何 drift-integrator(exp233 M2, honest CV 9.3354)への改善案スイープ。

field 側(場 D̂ の推定)と design 側(κ 回帰の列)を分けて、各改善案の honest CV を測る。
baseline は exp233 M2 = 9.3354。すべて同一 nested-LOO κ ハーネス。
"""
import time
import numpy as np
import pandas as pd
import exp238_engine as E

t0 = time.time()
wells, wids, SP = E.load_all()
TH = E.theta_loc_field(wells, SP)
print(f"[setup] wells={len(wells)} ({time.time()-t0:.1f}s)")

# baseline field/design
FBASE = dict(kernel="iso", h=500.0, ll_k=50, ll_alpha=1.0, order="linear", robust=None)
DBASE = dict(gate="hard", gate_thresh=0.35, shrink=["sqrtpos"], kbins=E.KBINS_DEFAULT)

FE_base = E.compute_fields(wells, FBASE)
res_base = E.honest_cv(wells, FE_base, TH, wids, DBASE, models=("M2",), return_perwell=True)
BASE = res_base["rmse"]["M2"]
errs_base = res_base["errs"]["M2"]
print(f"[baseline] M2 = {BASE:.4f}\n")

results = []  # (group, name, cv, delta, field_cfg, design_cfg)


def run(group, name, fcfg, dcfg, keep_errs=False):
    FE = E.compute_fields(wells, fcfg)
    res = E.honest_cv(wells, FE, TH, wids, dcfg, models=("M2",), return_perwell=keep_errs)
    cv = res["rmse"]["M2"]
    d = cv - BASE
    flag = "🟢" if d < -0.01 else ("🔴" if d > 0.01 else "⚪")
    print(f"  {flag} [{group}] {name:38s} M2={cv:.4f}  Δ={d:+.4f}")
    row = dict(group=group, name=name, cv=cv, delta=d)
    results.append(row)
    return res if keep_errs else None


print("=" * 70)
print("DESIGN 側スイープ(baseline field を再利用 = 瞬時)")
print("=" * 70)
# --- D1: soft gate ---
for w in (0.10, 0.15, 0.20):
    run("D1-softgate", f"soft gate width={w}",
        FBASE, dict(DBASE, gate="soft", gate_width=w))
# --- D2: shrinkage transform ---
run("D2-shrink", "pos (linear) instead of √pos", FBASE, dict(DBASE, shrink=["pos"]))
run("D2-shrink", "pos² ", FBASE, dict(DBASE, shrink=["sqrtpos2"]))
run("D2-shrink", "√pos + √pos² (both)", FBASE, dict(DBASE, shrink=["sqrtpos", "sqrtpos2"]))
# --- D3: shrink × far-donor interaction ---
run("D3-shrinkfar", "√pos + (√pos × far-donor)", FBASE, dict(DBASE, shrink=["sqrtpos", "sqrtpos_far"]))
# --- D4: smooth continuous kappa(d) ---
for L in [(600., 2000.), (500., 1500.), (800., 2500.)]:
    run("D4-smoothk", f"smooth κ(d) L={L}", FBASE, dict(DBASE, kbins="smooth", smoothL=L))
# --- D5: rebinned kappa ---
run("D5-rebin", "bins [0,500,1000,1800,3000]", FBASE,
    dict(DBASE, kbins=[0., 500., 1000., 1800., 3000., 1e18]))
run("D5-rebin", "bins [0,800,1600,3000] (coarse)", FBASE,
    dict(DBASE, kbins=[0., 800., 1600., 3000., 1e18]))

print("\n" + "=" * 70)
print("FIELD 側スイープ(場を再計算 ~16s/config)")
print("=" * 70)
# --- F1: isotropic bandwidth ---
for h in (300., 400., 700., 1000.):
    run("F1-bandwidth", f"iso h={h:.0f}", dict(FBASE, h=h), DBASE)
# --- F2: donor count ---
for k in (30, 80, 120):
    run("F2-llk", f"ll_k={k}", dict(FBASE, ll_k=k), DBASE)
# --- F3: slope ridge ---
for a in (0.3, 3.0, 10.0):
    run("F3-alpha", f"ll_alpha={a}", dict(FBASE, ll_alpha=a), DBASE)
# --- F4: anisotropic dip-aligned kernel ---
for hd, hs in [(400., 900.), (350., 1200.), (300., 800.), (500., 1500.), (400., 700.)]:
    run("F4-aniso", f"aniso h_dip={hd:.0f} h_str={hs:.0f}",
        dict(kernel="aniso", h_dip=hd, h_strike=hs, ll_k=50, ll_alpha=1.0, order="linear", robust=None),
        DBASE)
# --- F5: robust huber field ---
run("F5-robust", "huber c=1.5 (2 iter)", dict(FBASE, robust="huber", huber_c=1.5, robust_iter=2), DBASE)
run("F5-robust", "huber c=1.0 (2 iter)", dict(FBASE, robust="huber", huber_c=1.0, robust_iter=2), DBASE)
# --- F6: local quadratic ---
run("F6-quad", "local-quadratic order", dict(FBASE, order="quad"), DBASE)

# ---- summary ----
df = pd.DataFrame(results).sort_values("cv")
df.to_csv(E.OUTDIR / "exp238_sweep_results.csv", index=False)
print("\n" + "=" * 70)
print(f"baseline M2 = {BASE:.4f}")
print("TOP improvements (sorted):")
for _, x in df.head(12).iterrows():
    flag = "🟢" if x["delta"] < -0.01 else ("🔴" if x["delta"] > 0.01 else "⚪")
    print(f"  {flag} {x['cv']:.4f}  Δ={x['delta']:+.4f}  [{x['group']}] {x['name']}")
print(f"\n[done] {time.time()-t0:.1f}s")

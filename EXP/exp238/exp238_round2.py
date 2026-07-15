"""exp238 round2: round1 の勝ち筋(ll_alpha 低下 −0.04)を精緻化 + 組合せ + K(セグ数)スイープ + bootstrap。"""
import time
import numpy as np
import pandas as pd
import exp238_engine as E

t0 = time.time()
wells, wids, SP = E.load_all()
TH = E.theta_loc_field(wells, SP)
FBASE = dict(kernel="iso", h=500.0, ll_k=50, ll_alpha=1.0, order="linear", robust=None)
DBASE = dict(gate="hard", gate_thresh=0.35, shrink=["sqrtpos"], kbins=E.KBINS_DEFAULT)
res_base = E.honest_cv(wells, FE=E.compute_fields(wells, FBASE), TH=TH, wids=wids, dcfg=DBASE,
                       models=("M2",), return_perwell=True)
BASE = res_base["rmse"]["M2"]
errs_base = res_base["errs"]["M2"]
print(f"[baseline] M2 = {BASE:.4f}\n")

results = []


def run(name, fcfg, dcfg, keep=False):
    FE = E.compute_fields(wells, fcfg)
    res = E.honest_cv(wells, FE, TH, wids, dcfg, models=("M2",), return_perwell=True)
    cv = res["rmse"]["M2"]
    d = cv - BASE
    flag = "🟢" if d < -0.01 else ("🔴" if d > 0.01 else "⚪")
    print(f"  {flag} {name:44s} M2={cv:.4f}  Δ={d:+.4f}")
    results.append(dict(name=name, cv=cv, delta=d))
    return res


print("=" * 66)
print("① fine ll_alpha sweep (slope ridge)")
print("=" * 66)
alpha_res = {}
for a in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    r = run(f"ll_alpha={a}", dict(FBASE, ll_alpha=a), DBASE, keep=True)
    alpha_res[a] = r
best_a = min(alpha_res, key=lambda a: alpha_res[a]["rmse"]["M2"])
print(f"  -> best ll_alpha = {best_a}  ({alpha_res[best_a]['rmse']['M2']:.4f})")

print("\n" + "=" * 66)
print("② combos on best alpha")
print("=" * 66)
run(f"alpha={best_a} + √pos+√pos²", dict(FBASE, ll_alpha=best_a),
    dict(DBASE, shrink=["sqrtpos", "sqrtpos2"]))
run(f"alpha={best_a} + ll_k=80", dict(FBASE, ll_alpha=best_a, ll_k=80), DBASE)
run(f"alpha={best_a} + ll_k=30", dict(FBASE, ll_alpha=best_a, ll_k=30), DBASE)
best_combo = run(f"alpha={best_a} + ll_k=80 + √pos+√pos²",
                 dict(FBASE, ll_alpha=best_a, ll_k=80),
                 dict(DBASE, shrink=["sqrtpos", "sqrtpos2"]), keep=True)

print("\n" + "=" * 66)
print("③ aniso 反転(dip 方向を長く)で閉じる")
print("=" * 66)
for hd, hs in [(600., 400.), (700., 400.), (700., 350.)]:
    run(f"aniso h_dip={hd:.0f} h_str={hs:.0f} (dip-longer)",
        dict(kernel="aniso", h_dip=hd, h_strike=hs, ll_k=50, ll_alpha=best_a, order="linear", robust=None),
        DBASE)

# ---- bootstrap winner vs baseline ----
print("\n" + "=" * 66)
print("④ bootstrap (well-level, B=5000): best config vs baseline")
print("=" * 66)


def pooled(errs_list):
    return float(np.sqrt(np.mean(np.concatenate(errs_list) ** 2)))


def boot(errs_a, errs_b, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(errs_a)
    sa = np.array([np.sum(e ** 2) for e in errs_a]); na = np.array([len(e) for e in errs_a])
    sb = np.array([np.sum(e ** 2) for e in errs_b]); nb = np.array([len(e) for e in errs_b])
    d = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        d[b] = np.sqrt(sa[idx].sum() / na[idx].sum()) - np.sqrt(sb[idx].sum() / nb[idx].sum())
    return d


best_errs = best_combo["errs"]["M2"]
best_cv = best_combo["rmse"]["M2"]
d = boot(best_errs, errs_base)
print(f"  best combo CV = {best_cv:.4f}  (baseline {BASE:.4f}, Δ={best_cv-BASE:+.4f})")
print(f"  bootstrap Δ mean = {d.mean():+.4f}  95%CI [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]")
print(f"  P(improve) = {(d < 0).mean():.3f}")

# also bootstrap best-alpha-alone vs baseline
da = boot(alpha_res[best_a]["errs"]["M2"], errs_base)
print(f"\n  alpha={best_a} alone: Δ mean={da.mean():+.4f}  95%CI [{np.percentile(da,2.5):+.4f},"
      f" {np.percentile(da,97.5):+.4f}]  P(improve)={(da<0).mean():.3f}")

# ---- stratified: does low-alpha help far donors? ----
print("\n" + "=" * 66)
print("⑤ ドナー距離ビン別: baseline vs best-alpha (honest)")
print("=" * 66)
eb = np.concatenate(errs_base)
ea = np.concatenate(alpha_res[best_a]["errs"]["M2"])
ddp = np.concatenate([np.median(res_base["per_well"].iloc[i]["median_donor_dist"]) * np.ones(len(errs_base[i]))
                      for i in range(len(errs_base))])
for lo, hi in zip([0, 600, 800, 1200, 2000], [600, 800, 1200, 2000, 1e18]):
    m = (ddp >= lo) & (ddp < hi)
    if m.sum():
        a = float(np.sqrt(np.mean(eb[m] ** 2))); b = float(np.sqrt(np.mean(ea[m] ** 2)))
        print(f"  {lo:>4.0f}-{hi if hi<1e9 else 99999:<6.0f}ft  n={m.sum():>7d}  "
              f"base={a:.3f}  alpha={best_a}={b:.3f}  ({b-a:+.3f})")

pd.DataFrame(results).sort_values("cv").to_csv(E.OUTDIR / "exp238_round2_results.csv", index=False)
print(f"\n[done] {time.time()-t0:.1f}s")

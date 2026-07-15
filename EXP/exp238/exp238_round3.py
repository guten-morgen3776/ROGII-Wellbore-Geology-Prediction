"""exp238 round3: 距離適応推定器。
stratified で「近ドナー(<600)と超遠(>2000)は高α(kernel-mean的), 中距離は低α が良い」と判明。
(a) adaptive-α: cached α=1.0 場と α=0.2 場を donor-dist で segment 単位に選択
(b) fusion   : kernel-mean(knn) と local-linear(lr) を両方 κ 列に(add_knn)
(c) 最終候補 + bootstrap
"""
import time
import copy
import numpy as np
import pandas as pd
import exp238_engine as E

t0 = time.time()
wells, wids, SP = E.load_all()
TH = E.theta_loc_field(wells, SP)
FBASE = dict(kernel="iso", h=500.0, ll_k=50, ll_alpha=1.0, order="linear", robust=None)
DBASE = dict(gate="hard", gate_thresh=0.35, shrink=["sqrtpos"], kbins=E.KBINS_DEFAULT)

FE_a1 = E.compute_fields(wells, dict(FBASE, ll_alpha=1.0))
FE_a02 = E.compute_fields(wells, dict(FBASE, ll_alpha=0.2))
res_base = E.honest_cv(wells, FE_a1, TH, wids, DBASE, models=("M2",), return_perwell=True)
BASE = res_base["rmse"]["M2"]
errs_base = res_base["errs"]["M2"]
print(f"[baseline] M2 = {BASE:.4f}\n")

results = []


def mix_fields(FE_hi, FE_lo, near=600.0, far=2000.0):
    """segment 単位: dd<near or dd>far は FE_hi(α=1.0) の lr, それ以外は FE_lo(α=0.2) の lr。
    knn/dd は共通(αに依らない)なので FE_hi をベースに lr だけ差替。"""
    FE = []
    for wi in range(len(FE_hi)):
        rec = {}
        for R in E.REGIMES:
            hi, lo = FE_hi[wi][R], FE_lo[wi][R]
            dd = hi["dd"]
            use_lo = (dd >= near) & (dd <= far)
            lr = np.where(use_lo, lo["lr"], hi["lr"])
            ls = np.where(use_lo, lo["ls"], hi["ls"])
            rec[R] = dict(knn=hi["knn"], lr=lr, ls=ls, dd=dd)
        FE.append(rec)
    return FE


def run(name, FE, dcfg, keep=False):
    res = E.honest_cv(wells, FE, TH, wids, dcfg, models=("M2",), return_perwell=True)
    cv = res["rmse"]["M2"]
    d = cv - BASE
    flag = "🟢" if d < -0.01 else ("🔴" if d > 0.01 else "⚪")
    print(f"  {flag} {name:46s} M2={cv:.4f}  Δ={d:+.4f}")
    results.append(dict(name=name, cv=cv, delta=d))
    return res


print("=" * 66)
print("(a) adaptive-α: 距離で α=1.0 / α=0.2 を segment 選択")
print("=" * 66)
for near, far in [(600., 2000.), (600., 2500.), (500., 2000.), (700., 1800.), (0., 2000.), (600., 1e18)]:
    run(f"adaptive-α near={near:.0f} far={far:.0f}", mix_fields(FE_a1, FE_a02, near, far), DBASE)

print("\n" + "=" * 66)
print("(b) fusion: kernel-mean + local-linear 両 channel を κ 列に")
print("=" * 66)
run("α=0.2 + add_knn(fusion)", FE_a02, dict(DBASE, add_knn=True))
run("α=1.0 + add_knn(fusion)", FE_a1, dict(DBASE, add_knn=True))

print("\n" + "=" * 66)
print("(c) 最終候補の組合せ")
print("=" * 66)
FE_best = mix_fields(FE_a1, FE_a02, 600., 2000.)
run("adaptive-α + √pos+√pos²", FE_best, dict(DBASE, shrink=["sqrtpos", "sqrtpos2"]))
final = run("α=0.2 + √pos+√pos² (round2 best)", FE_a02, dict(DBASE, shrink=["sqrtpos", "sqrtpos2"]), keep=True)
final_ad = run("adaptive-α + √pos+√pos² + add_knn", FE_best, dict(DBASE, shrink=["sqrtpos", "sqrtpos2"], add_knn=True), keep=True)


# ---- bootstrap ----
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


print("\n" + "=" * 66)
print("(d) bootstrap vs baseline (B=5000)")
print("=" * 66)
for tag, res in [("α=0.2 + √pos+√pos²", final), ("adaptive-α + √pos+√pos² + add_knn", final_ad)]:
    d = boot(res["errs"]["M2"], errs_base)
    print(f"  {tag:38s} CV={res['rmse']['M2']:.4f}  Δmean={d.mean():+.4f}  "
          f"95%CI[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]  P(improve)={(d<0).mean():.3f}")

pd.DataFrame(results).sort_values("cv").to_csv(E.OUTDIR / "exp238_round3_results.csv", index=False)
print(f"\n[done] {time.time()-t0:.1f}s")

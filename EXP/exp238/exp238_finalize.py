"""exp238 finalize: 推奨 M2+ 構成の確定 + 改善 ablation + 図。
M2+ = adaptive-α(600-2000ft は α=0.2, 他は α=1.0) + √pos+√pos²。
crossover(600/2000)は round2 の stratified が独立に示した交差点で、CV最良の cherry-pick(700/1800)は使わない。"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import exp238_engine as E

t0 = time.time()
wells, wids, SP = E.load_all()
TH = E.theta_loc_field(wells, SP)
FBASE = dict(kernel="iso", h=500.0, ll_k=50, ll_alpha=1.0, order="linear", robust=None)
DBASE = dict(gate="hard", gate_thresh=0.35, shrink=["sqrtpos"], kbins=E.KBINS_DEFAULT)
FE_a1 = E.compute_fields(wells, dict(FBASE, ll_alpha=1.0))
FE_a02 = E.compute_fields(wells, dict(FBASE, ll_alpha=0.2))


def mix_fields(FE_hi, FE_lo, near=600.0, far=2000.0):
    FE = []
    for wi in range(len(FE_hi)):
        rec = {}
        for R in E.REGIMES:
            hi, lo = FE_hi[wi][R], FE_lo[wi][R]
            dd = hi["dd"]
            use_lo = (dd >= near) & (dd <= far)
            rec[R] = dict(knn=hi["knn"], lr=np.where(use_lo, lo["lr"], hi["lr"]),
                          ls=np.where(use_lo, lo["ls"], hi["ls"]), dd=dd)
        FE.append(rec)
    return FE


FE_ad = mix_fields(FE_a1, FE_a02, 600., 2000.)


def cv(FE, dcfg, models=("M1", "M2")):
    return E.honest_cv(wells, FE, TH, wids, dcfg, models=models, return_perwell=True)


# ---- ladder (improvement ablation) ----
r_base = cv(FE_a1, DBASE)
r_a02u = cv(FE_a02, DBASE)
r_ad = cv(FE_ad, DBASE)
D2 = dict(DBASE, shrink=["sqrtpos", "sqrtpos2"])
r_final = cv(FE_ad, D2)

M1 = r_base["rmse"]["M1"]
persist = r_base["rmse"]["persist"]
ladder = [
    ("persistence", persist),
    ("M1 (exp195)", M1),
    ("M2 exp233\n(α=1.0)", r_base["rmse"]["M2"]),
    ("+α=0.2\nuniform", r_a02u["rmse"]["M2"]),
    ("+adaptive-α\n(600-2000)", r_ad["rmse"]["M2"]),
    ("M2+ (exp238)\n+√pos²", r_final["rmse"]["M2"]),
]
print("=== improvement ladder (773 honest CV, nested-LOO κ) ===")
for name, v in ladder:
    print(f"  {name.replace(chr(10),' '):32s} {v:.4f}  (Δ vs M2 = {v-r_base['rmse']['M2']:+.4f})")

errs_base = r_base["errs"]["M2"]
errs_final = r_final["rmse"], r_final["errs"]["M2"]


def boot(errs_a, errs_b, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(errs_a)
    sa = np.array([np.sum(e ** 2) for e in errs_a]); na = np.array([len(e) for e in errs_a])
    sb = np.array([np.sum(e ** 2) for e in errs_b]); nb = np.array([len(e) for e in errs_b])
    return np.array([np.sqrt(sa[i].sum()/na[i].sum()) - np.sqrt(sb[i].sum()/nb[i].sum())
                     for i in (rng.integers(0, n, n) for _ in range(B))])


d = boot(r_final["errs"]["M2"], errs_base)
print(f"\nM2+ vs M2(exp233): Δmean={d.mean():+.4f}  95%CI[{np.percentile(d,2.5):+.4f},"
      f"{np.percentile(d,97.5):+.4f}]  P(improve)={(d<0).mean():.3f}")

# per-well
pw = r_base["per_well"][["well", "rmse_M2", "median_donor_dist"]].copy()
pw = pw.rename(columns={"rmse_M2": "rmse_M2_exp233"})
pw["rmse_M2plus"] = r_final["per_well"]["rmse_M2"].values
pw.to_csv(E.OUTDIR / "exp238_per_well.csv", index=False)
win = int((pw["rmse_M2plus"] < pw["rmse_M2_exp233"]).sum())
print(f"per-well: M2+ 改善 {win} / 悪化 {len(pw)-win} 井")

# stratified
eb = np.concatenate(errs_base); ef = np.concatenate(r_final["errs"]["M2"])
ddp = np.concatenate([pw.iloc[i]["median_donor_dist"] * np.ones(len(errs_base[i])) for i in range(len(errs_base))])
strat = []
for lo, hi in zip([0, 600, 800, 1200, 2000], [600, 800, 1200, 2000, 1e18]):
    m = (ddp >= lo) & (ddp < hi)
    if m.sum():
        a = float(np.sqrt(np.mean(eb[m]**2))); b = float(np.sqrt(np.mean(ef[m]**2)))
        strat.append((lo, hi, int(m.sum()), a, b))

# ---- plot ----
try:
    import japanize_matplotlib  # noqa
except Exception:
    from matplotlib import font_manager
    for p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
              "/Library/Fonts/Arial Unicode.ttf"]:
        try:
            font_manager.fontManager.addfont(p); matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name(); break
        except Exception:
            pass
matplotlib.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

names = [n for n, _ in ladder]; vals = [v for _, v in ladder]
colors = ["#999", "#1f77b4", "#d62728", "#ff9944", "#ff7f0e", "#2ca02c"]
ax[0, 0].bar(names, vals, color=colors)
for i, v in enumerate(vals):
    ax[0, 0].text(i, v + 0.1, f"{v:.3f}", ha="center", fontsize=9)
ax[0, 0].set_ylim(min(vals) - 1.0, max(vals) * 1.05)
ax[0, 0].set_ylabel("pooled RMSE (ft)")
ax[0, 0].set_title(f"773 honest CV: M2(exp233)={r_base['rmse']['M2']:.4f} → M2+(exp238)={r_final['rmse']['M2']:.4f}\n"
                   f"Δ={r_final['rmse']['M2']-r_base['rmse']['M2']:+.4f} (P(improve)={(d<0).mean():.2f}, thin-tail)", fontsize=10)
ax[0, 0].tick_params(axis="x", labelsize=8)

# sweep landscape (from CSVs)
try:
    s1 = pd.read_csv(E.OUTDIR / "exp238_sweep_results.csv")
    r2 = pd.read_csv(E.OUTDIR / "exp238_round2_results.csv")
    al = r2[r2["name"].str.startswith("ll_alpha=")].copy()
    al["a"] = al["name"].str.replace("ll_alpha=", "").astype(float)
    al = al.sort_values("a")
    ax[0, 1].plot(al["a"], al["cv"], "o-", color="#d62728")
    ax[0, 1].axhline(r_base["rmse"]["M2"], ls="--", color="#1f77b4", label="M2 exp233 (α=1.0)")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_xlabel("ll_alpha (slope ridge)")
    ax[0, 1].set_ylabel("M2 pooled RMSE"); ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title("唯一の実レバー: 局所線形の slope ridge\n(α=1.0→0.2 で −0.043, U字最適)", fontsize=10)
except Exception as e:
    ax[0, 1].text(0.1, 0.5, str(e))

xs = [f"{int(lo)}-{int(hi) if hi<1e9 else 9999}" for lo, hi, _, _, _ in strat]
a_ = [a for _, _, _, a, _ in strat]; b_ = [b for _, _, _, _, b in strat]
xi = np.arange(len(xs))
ax[1, 0].bar(xi - 0.2, a_, 0.4, color="#1f77b4", label="M2 exp233")
ax[1, 0].bar(xi + 0.2, b_, 0.4, color="#2ca02c", label="M2+ exp238")
ax[1, 0].set_xticks(xi); ax[1, 0].set_xticklabels(xs, fontsize=8, rotation=15)
ax[1, 0].set_xlabel("評価点のドナー距離 (ft)"); ax[1, 0].set_ylabel("pooled RMSE")
ax[1, 0].legend(fontsize=8)
ax[1, 0].set_title("利得の出所: 中距離ドナー(600-2000ft)\n近ドナー/超遠は kernel-mean 相当を維持", fontsize=10)

lim = [0.3, max(pw["rmse_M2_exp233"].max(), pw["rmse_M2plus"].max()) * 1.1]
sc = ax[1, 1].scatter(pw["rmse_M2_exp233"], pw["rmse_M2plus"], s=9, alpha=0.5,
                      c=np.clip(pw["median_donor_dist"], 0, 3000), cmap="viridis")
ax[1, 1].plot(lim, lim, "k--", lw=1)
ax[1, 1].set_xscale("log"); ax[1, 1].set_yscale("log"); ax[1, 1].set_xlim(lim); ax[1, 1].set_ylim(lim)
fig.colorbar(sc, ax=ax[1, 1], label="donor dist (ft)")
ax[1, 1].set_xlabel("per-well RMSE  M2 exp233"); ax[1, 1].set_ylabel("per-well RMSE  M2+ exp238")
ax[1, 1].set_title(f"per-well: 改善 {win} / 悪化 {len(pw)-win} 井", fontsize=10)

fig.suptitle("exp238  純幾何 drift-integrator (exp233 M2) の改善スイープ  ★実レバー = slope-ridge 距離適応 (−0.062)", fontsize=13)
fig.tight_layout()
fig.savefig(E.OUTDIR / "exp238_results.png", dpi=120)
print(f"[plot] exp238_results.png")

# save summary
pd.DataFrame(ladder, columns=["config", "cv"]).to_csv(E.OUTDIR / "exp238_ladder.csv", index=False)
print(f"[done] {time.time()-t0:.1f}s")

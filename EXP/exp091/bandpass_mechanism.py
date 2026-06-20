"""機序: (1) h↔twコヒーレンスの帯域依存 (どの波長帯が共有地質か)。
(2) AUC自体のartifact補正: surrogate dominanceを正解ラベルに対してAUCに通し,
    realAUCが「ピーク鋭化だけ」で説明できないことを確認。
(3) honest selection の実利: 各帯域dominanceで上位採用したときの coverage-precision。"""
import sys, pickle, time
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_records.pkl", "rb") as f:
    D = pickle.load(f)
recs = D["records"]; bands = D["bands"]; CORRECT = D["correct_ft"]
def col(b, k): return np.array([r.get(f"{b}_{k}", np.nan) for r in recs], float)

def auc(score, label):
    s, y = score, label.astype(float)
    m = ~np.isnan(s) & ~np.isnan(y)
    s, y = s[m], y[m]
    if y.sum() in (0, len(y)): return np.nan
    order = np.argsort(s); sr = s[order]; rnk = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j < len(s) and sr[j] == sr[i]: j += 1
        rnk[i:j] = (i + j - 1) / 2 + 1; i = j
    ranks = np.empty(len(s)); ranks[order] = rnk
    P = y.sum(); Ng = len(y) - P
    return (ranks[y == 1].sum() - P * (P + 1) / 2) / (P * Ng)

# ---- (2) artifact補正されたAUC: surrogate dom を同じ正解ラベルでAUC ----
print("=== AUC artifact補正 (real-dom vs surrogate-dom, 同一正解ラベル) ===")
print(f"{'band':10s} {'AUC(real dom)':>13s} {'AUC(surr dom)':>13s} {'純改善':>8s}")
for b in bands:
    err = col(b, "err"); lab = (err <= CORRECT).astype(float)
    a_real = auc(col(b, "dom"), lab)
    a_surr = auc(col(b, "sdom"), lab)   # 偽マッチのdominanceが正解を当てる力(=ピーク鋭化の自明な手掛かり)
    print(f"{b:10s} {a_real:13.3f} {a_surr:13.3f} {a_real-a_surr:8.3f}")

# ---- (1) coherence: マッチ可能井サンプルで帯域別コヒーレンス ----
print("\n=== h↔tw コヒーレンス (真整列, 共有地質の帯域) ===")
fs = _lib.hz_files()
cohs = []; fref = None
n = 0
for p in fs:
    if n >= 200: break
    try: d = _match.prep_well(p)
    except Exception: d = None
    if d is None: continue
    f, C = _match.band_coherence(d["h"], d["tw"])
    if len(f) == 0: continue
    if fref is None: fref = f
    if len(f) == len(fref):
        cohs.append(C); n += 1
cohs = np.array(cohs)
mc = np.nanmedian(cohs, 0)
wl = np.where(fref > 0, 1.0 / fref, np.inf)  # 波長(ft)
print(f"井数={n}")
for lo, hi, name in [(0, 8, "<8ft(短)"), (8, 16, "8-16ft"), (16, 32, "16-32ft"), (32, 1e9, ">32ft(長)")]:
    sel = (wl >= lo) & (wl < hi) & np.isfinite(wl)
    if sel.any():
        print(f"  波長 {name:10s}: コヒーレンス中央 {np.nanmedian(mc[sel]):.3f}")

# ---- 図3: coherence + AUC summary ----
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
order = np.argsort(wl)
ax[0].plot(wl[order], mc[order], "-", lw=2)
ax[0].fill_between(wl[order], np.nanpercentile(cohs, 25, 0)[order],
                   np.nanpercentile(cohs, 75, 0)[order], alpha=0.2)
for x0 in [8, 16, 32]:
    ax[0].axvline(x0, color="gray", ls=":", alpha=0.6)
ax[0].set_xscale("log"); ax[0].set_xlabel("波長 (ft)")
ax[0].set_ylabel("h↔tw コヒーレンス (中央値)")
ax[0].set_title("どの波長帯が共有地質か (真整列, 200井)")
ax[0].grid(alpha=0.3)

aucs_real = [auc(col(b, "dom"), (col(b, "err") <= CORRECT).astype(float)) for b in bands]
aucs_surr = [auc(col(b, "sdom"), (col(b, "err") <= CORRECT).astype(float)) for b in bands]
xx = np.arange(len(bands)); w = 0.38
ax[1].bar(xx - w/2, aucs_real, w, label="AUC(real dominance)")
ax[1].bar(xx + w/2, aucs_surr, w, label="AUC(surrogate dom=artifact)", alpha=0.7)
ax[1].axhline(0.5, color="k", ls="--", alpha=0.4)
ax[1].set_xticks(xx); ax[1].set_xticklabels(bands, rotation=30, ha="right")
ax[1].set_ylim(0.4, 1.0); ax[1].set_ylabel("AUC (dominance → ±2ft正解)")
ax[1].set_title("honest confidence: 帯域別AUCとartifact成分")
ax[1].legend(); ax[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/fig_mechanism.png", dpi=120)
plt.close()
print("\nsaved fig_mechanism.png")

# ---- (3) honest selection実利: HP<16で高dominance採用 ----
print("\n=== honest選別の実利 (HP<16 dominance閾値) ===")
for b in ["broadband", "HP<16", "HP<32"]:
    dom = col(b, "dom"); err = col(b, "err")
    m = ~np.isnan(dom) & ~np.isnan(err); dom, err = dom[m], err[m]
    lab = (err <= CORRECT)
    for q in [0.0, 0.3, 0.5, 0.7]:
        t = np.quantile(dom, q); sel = dom >= t
        print(f"  {b:10s} 採用率{1-q:.0%} (dom>={t:.2f}): precision={lab[sel].mean():.3f}  n={sel.sum()}")

"""bandpass_records.pkl を解析: artifact補正・正確性/一意性トレードオフ・CV・AUC・採用precision。
図を3枚保存。"""
import sys, pickle
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_records.pkl", "rb") as f:
    D = pickle.load(f)
recs = D["records"]; bands = D["bands"]; CORRECT = D["correct_ft"]
N = len(recs)
print(f"wells={N}  bands={bands}  correct=±{CORRECT}ft")

def col(b, k):
    return np.array([r.get(f"{b}_{k}", np.nan) for r in recs], float)

# ---------- 1) artifact補正: real vs surrogate ----------
print("\n=== マッチ品質 (全井, real vs phase-surrogate null) ===")
print(f"{'band':10s} {'hit%(real)':>11s} {'hit%(surr)':>11s} {'hit_corr':>9s} "
      f"{'dom(real)':>10s} {'dom(surr)':>10s} {'dom_corr':>9s} {'real/surr':>9s}")
summary = {}
for b in bands:
    err = col(b, "err"); dom = col(b, "dom")
    sdom = col(b, "sdom"); shit = col(b, "serr_hit")
    hit_real = np.nanmean(err <= CORRECT)
    hit_surr = np.nanmean(shit)
    dom_real = np.nanmedian(dom)
    dom_surr = np.nanmedian(sdom)
    # サロゲートでも正解shiftに当たる率(=偶然/PSDだけで決まる成功率) → real-surr が真の上乗せ
    hit_corr = hit_real - hit_surr
    dom_corr = dom_real - dom_surr
    ratio = dom_real / dom_surr if dom_surr else np.nan
    summary[b] = dict(hit_real=hit_real, hit_surr=hit_surr, hit_corr=hit_corr,
                      dom_real=dom_real, dom_surr=dom_surr, dom_corr=dom_corr, ratio=ratio)
    print(f"{b:10s} {hit_real:11.3f} {hit_surr:11.3f} {hit_corr:9.3f} "
          f"{dom_real:10.2f} {dom_surr:10.2f} {dom_corr:9.2f} {ratio:9.3f}")

# ---------- 2) honest confidence: AUC(dominance → 正解フラグ) ----------
def auc(score, label):
    s = score; y = label.astype(float)
    m = ~np.isnan(s) & ~np.isnan(y)
    s, y = s[m], y[m]
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, m.sum()
    order = np.argsort(s)
    ranks = np.empty(len(s));
    # average ranks for ties
    sr = s[order]
    rnk = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and sr[j] == sr[i]:
            j += 1
        rnk[i:j] = (i + j - 1) / 2 + 1
        i = j
    ranks[order] = rnk
    n_pos = y.sum(); n_neg = len(y) - n_pos
    a = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return a, m.sum()

print("\n=== honest confidence: AUC(dominance → ±2ft正解) ===")
print(f"{'band':10s} {'AUC(dom)':>9s} {'AUC(best)':>10s} {'n':>5s} {'baserate':>9s}")
auc_tbl = {}
for b in bands:
    err = col(b, "err"); dom = col(b, "dom"); best = col(b, "best")
    label = (err <= CORRECT).astype(float)
    a_dom, n = auc(dom, label)
    a_best, _ = auc(best, label)
    auc_tbl[b] = dict(auc_dom=a_dom, auc_best=a_best, baserate=np.nanmean(label))
    print(f"{b:10s} {a_dom:9.3f} {a_best:10.3f} {n:5d} {np.nanmean(label):9.3f}")

# ---------- 3) CV: 井をtrain/testに半分割, trainで最良帯域選択 → testで検証 ----------
print("\n=== CV: train/test半分割 (帯域選択の過学習チェック) ===")
rng = np.random.default_rng(7)
idx = rng.permutation(N)
tr, te = idx[:N//2], idx[N//2:]
def subset_metric(sub, b, metric):
    if metric == "hit_corr":
        err = col(b, "err")[sub]; shit = col(b, "serr_hit")[sub]
        return np.nanmean(err <= CORRECT) - np.nanmean(shit)
    if metric == "auc_dom":
        err = col(b, "err")[sub]; dom = col(b, "dom")[sub]
        a, _ = auc(dom, (err <= CORRECT).astype(float)); return a
for metric in ["hit_corr", "auc_dom"]:
    tr_scores = {b: subset_metric(tr, b, metric) for b in bands}
    best_b = max(tr_scores, key=lambda k: tr_scores[k])
    te_best = subset_metric(te, best_b, metric)
    te_bb = subset_metric(te, "broadband", metric)
    print(f"[{metric}] train最良帯域={best_b} (train={tr_scores[best_b]:.3f}) "
          f"→ test={te_best:.3f}  vs broadband_test={te_bb:.3f}  Δ={te_best-te_bb:+.3f}")

# ---------- 4) precision曲線: dominance閾値で採用 → 採用井の正解率 ----------
def precision_curve(b):
    dom = col(b, "dom"); err = col(b, "err")
    m = ~np.isnan(dom) & ~np.isnan(err)
    dom, err = dom[m], err[m]
    lab = (err <= CORRECT).astype(float)
    thr = np.linspace(np.nanpercentile(dom, 5), np.nanpercentile(dom, 95), 40)
    prec, frac = [], []
    for t in thr:
        sel = dom >= t
        if sel.sum() < 10:
            prec.append(np.nan); frac.append(sel.mean()); continue
        prec.append(lab[sel].mean()); frac.append(sel.mean())
    return np.array(frac), np.array(prec), thr

# ============ 図1: artifact補正 bar ============
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(len(bands))
w = 0.35
ax[0].bar(x - w/2, [summary[b]["hit_real"] for b in bands], w, label="real(本物マッチ)")
ax[0].bar(x + w/2, [summary[b]["hit_surr"] for b in bands], w, label="surrogate(偽マッチnull)", alpha=0.7)
ax[0].set_xticks(x); ax[0].set_xticklabels(bands, rotation=30, ha="right")
ax[0].set_ylabel("±2ft正解率 (global-max が正解に残る率)")
ax[0].set_title("正確性: real vs phase-surrogate")
ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)
ax[1].bar(x - w/2, [summary[b]["dom_real"] for b in bands], w, label="real")
ax[1].bar(x + w/2, [summary[b]["dom_surr"] for b in bands], w, label="surrogate", alpha=0.7)
ax[1].set_xticks(x); ax[1].set_xticklabels(bands, rotation=30, ha="right")
ax[1].set_ylabel("dominance(中央値) 最良/次点")
ax[1].set_title("一意性: real vs surrogate (artifactはsurrが捕捉)")
ax[1].legend(); ax[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/fig_artifact.png", dpi=120)
plt.close()

# ============ 図2: ROC/AUC + coherence機序 ============
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for b in bands:
    err = col(b, "err"); dom = col(b, "dom")
    m = ~np.isnan(dom) & ~np.isnan(err)
    dom2, lab = dom[m], (err[m] <= CORRECT).astype(float)
    # ROC
    thr = np.unique(dom2)[::-1]
    tpr, fpr = [], []
    P = lab.sum(); Ng = len(lab) - P
    for t in thr:
        sel = dom2 >= t
        tpr.append(lab[sel].sum() / P)
        fpr.append((1 - lab[sel]).sum() / Ng if Ng else 0)
    ax[0].plot([0]+fpr, [0]+tpr, label=f"{b} (AUC={auc_tbl[b]['auc_dom']:.2f})", lw=1.6)
ax[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
ax[0].set_title("ROC: dominance → ±2ft正解の予測 (honest confidence)")
ax[0].legend(fontsize=8)
# precision curve
for b in ["broadband", "HP<16", "BP8-24", "HP<8"]:
    frac, prec, thr = precision_curve(b)
    ax[1].plot(frac, prec, "-o", ms=3, label=b)
ax[1].set_xlabel("採用率 (dominance閾値で上位採用した井の割合)")
ax[1].set_ylabel("採用井の±2ft正解率 (precision)")
ax[1].set_title("dominanceで井選別: 採用率 vs precision")
ax[1].invert_xaxis(); ax[1].legend(); ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/fig_confidence.png", dpi=120)
plt.close()

print("\nsaved fig_artifact.png, fig_confidence.png")

# 機序: トレードオフ確認サマリ
print("\n=== トレードオフ正直報告 ===")
bb = summary["broadband"]
for b in bands:
    s = summary[b]
    print(f"{b:10s} hit(real)={s['hit_real']:.3f} (bb比{s['hit_real']-bb['hit_real']:+.3f}) | "
          f"hit_corr={s['hit_corr']:.3f} (bb比{s['hit_corr']-bb['hit_corr']:+.3f}) | "
          f"AUC={auc_tbl[b]['auc_dom']:.3f} (bb比{auc_tbl[b]['auc_dom']-auc_tbl['broadband']['auc_dom']:+.3f})")

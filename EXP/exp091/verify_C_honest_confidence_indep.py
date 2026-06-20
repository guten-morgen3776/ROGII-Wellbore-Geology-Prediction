"""独立再確認: bandpassのhonest confidence(AUC dominance→±2ft正解)主張の精査。
1) surrogate-dominance を同一真ラベルに通したAUC が chance か(=peak鋭化単体に選別力ゼロ)。
2) real-dominance AUC の bootstrap CI で broadband vs HP<16 の差が有意か。
3) CV: 井をseed替えで複数回半分割し、trainで帯域選択→testで検証(cherry-pick/過学習チェック)。
4) 多重比較: 全帯域の test AUC が broadband を超えるか/HP<16が頑健に勝つか。
"""
import sys, pickle
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np

with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_records.pkl", "rb") as f:
    D = pickle.load(f)
recs = D["records"]; bands = D["bands"]; CORRECT = D["correct_ft"]
N = len(recs)
print(f"wells={N} bands={bands} correct=±{CORRECT}ft")

def col(b, k):
    return np.array([r.get(f"{b}_{k}", np.nan) for r in recs], float)

def auc(score, label):
    s, y = score, label.astype(float)
    m = ~np.isnan(s) & ~np.isnan(y)
    s, y = s[m], y[m]
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    order = np.argsort(s); sr = s[order]
    rnk = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j < len(s) and sr[j] == sr[i]:
            j += 1
        rnk[i:j] = (i + j - 1) / 2 + 1
        i = j
    ranks = np.empty(len(s)); ranks[order] = rnk
    P = y.sum(); Ng = len(y) - P
    return (ranks[y == 1].sum() - P * (P + 1) / 2) / (P * Ng)

# === 1) 真ラベルは broadband由来 vs band自身由来 の両方で見る ===
# 重要: 各bandのAUCは「そのbandのdom → そのbandのerr<=2」を見ている。
# bandごとにラベル(母数)が違う=AUCの直接比較は母数の違いを含む。
# honest confidenceの本質: 「どのbandのdomが、最終的に採用するマッチの正解を予測するか」
# 採用するマッチ自体がbandで違うので、各band内でのAUCは妥当な比較。だが基準率も確認。
print("\n=== AUC(dom→自band err<=2) と baserate, surrogate-AUC ===")
for b in bands:
    err = col(b, "err"); dom = col(b, "dom"); sdom = col(b, "sdom")
    lab = (err <= CORRECT).astype(float)
    a_real = auc(dom, lab)
    a_surr = auc(sdom, lab)   # surrogate dominance を同一真ラベルへ
    print(f"{b:10s} base={np.nanmean(lab):.3f} AUC(real_dom)={a_real:.3f} AUC(surr_dom)={a_surr:.3f}")

# === 2) bootstrap CI: broadband vs HP<16 AUC差 ===
print("\n=== bootstrap (1000) AUC差 HP<16 - broadband ===")
rng = np.random.default_rng(0)
bb_dom = col("broadband", "dom"); bb_err = col("broadband", "err")
hp_dom = col("HP<16", "dom"); hp_err = col("HP<16", "err")
diffs = []
for _ in range(1000):
    idx = rng.integers(0, N, N)
    a_bb = auc(bb_dom[idx], (bb_err[idx] <= CORRECT).astype(float))
    a_hp = auc(hp_dom[idx], (hp_err[idx] <= CORRECT).astype(float))
    if np.isfinite(a_bb) and np.isfinite(a_hp):
        diffs.append(a_hp - a_bb)
diffs = np.array(diffs)
print(f"ΔAUC median={np.median(diffs):+.3f} CI95=[{np.percentile(diffs,2.5):+.3f},{np.percentile(diffs,97.5):+.3f}] "
      f"P(Δ>0)={np.mean(diffs>0):.3f}")

# === 3) CV 複数seed: trainでAUC基準best選択→test検証 ===
print("\n=== CV 多seed (帯域選択の安定性/cherry-pick) ===")
def metric_auc(sub, b):
    return auc(col(b,"dom")[sub], (col(b,"err")[sub] <= CORRECT).astype(float))
picks = {}; te_deltas = []
for seed in range(20):
    rng2 = np.random.default_rng(seed)
    idx = rng2.permutation(N); tr, te = idx[:N//2], idx[N//2:]
    tr_a = {b: metric_auc(tr, b) for b in bands}
    best = max(tr_a, key=lambda k: tr_a[k])
    picks[best] = picks.get(best, 0) + 1
    d = metric_auc(te, best) - metric_auc(te, "broadband")
    te_deltas.append(d)
print(f"train選択best帯域の頻度(20seed): {picks}")
print(f"test ΔAUC(best - broadband) mean={np.mean(te_deltas):+.3f} min={np.min(te_deltas):+.3f} 全seed>0={np.all(np.array(te_deltas)>0)}")

# === 4) 精度トレードオフ: blind hit率 (artifact補正後) ===
print("\n=== blind 盲探索 ±2ft 正解率(精度) real vs surrogate補正 ===")
for b in bands:
    err = col(b, "err"); shit = col(b, "serr_hit")
    hr = np.nanmean(err <= CORRECT); hs = np.nanmean(shit)
    print(f"{b:10s} hit_real={hr:.3f} hit_surr={hs:.3f} hit_corr(real-surr)={hr-hs:+.3f}")

# === 5) confidence の実利: 同じ採用率で「採用井の真の予測誤差」が下がるか? ===
# honest使い方: 各wellで採用する(=最終予測に使う)maskを dom閾値で作り、採用井のerr分布を見る。
# bandごとに別のマッチ(err)・別のdomなので、「broadband採用 vs HP<16採用」で
# 同一採用率での採用井 median |err| と hit率を比較。これが真の実利。
print("\n=== 同一採用率(上位50%/30% dom)での採用井の精度比較 ===")
for frac in [0.5, 0.3]:
    print(f"-- 採用率 {frac:.0%} --")
    for b in ["broadband", "HP<16", "HP<32"]:
        dom = col(b,"dom"); err = col(b,"err")
        m = ~np.isnan(dom)&~np.isnan(err); dom,err = dom[m],err[m]
        thr = np.quantile(dom, 1-frac); sel = dom>=thr
        print(f"   {b:10s} 採用n={sel.sum()} hit率={np.mean(err[sel]<=CORRECT):.3f} med|err|={np.median(err[sel]):.2f}ft")

"""
D3: 近傍井は地質的に対象と似ているか — GR/typewell を使った根本原因
- 各井の3空間近傍(median X/Y最近傍, exp028と同じ選択)を全773で再構成
- 対象井GR vs 近傍井GR の類似度を「共通TVT帯で内挿し相関/RMSE」で測る
- 対象GR vs typewell GR も測る
- 悪い井(rawuk_rmse>12) vs 良好井(<6) で GR非類似を比較(中央値・効果量)
- nb_dip_std と GR非類似の相関
"""
import os, glob, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = f"{ROOT}/input/train"
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
K = 3

dec = pd.read_csv(f"{ROOT}/EXP/exp028/exp028_decompose.csv").set_index("wid")

files = sorted(glob.glob(f"{TRAIN}/*__horizontal_well.csv"))
wids = [os.path.basename(f).split("__")[0] for f in files]

# ---- build reference: median X/Y per well (spatial neighbor selection) ----
mx, my = {}, {}
# cache per-well GR-vs-TVT profile (use full horizontal well; TVT is geologic vertical pos)
hgr = {}   # wid -> (tvt_sorted, gr_sorted)  horizontal well GR profile vs TVT
tgr = {}   # wid -> (tvt, gr) typewell GR profile vs TVT
for f in files:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["X", "Y", "TVT", "GR"])
    mx[w] = df.X.median(); my[w] = df.Y.median()
    sub = df.dropna(subset=["TVT", "GR"])
    if len(sub) > 5:
        o = np.argsort(sub.TVT.values)
        hgr[w] = (sub.TVT.values[o], sub.GR.values[o])
    # typewell
    tf = f.replace("__horizontal_well.csv", "__typewell.csv")
    if os.path.exists(tf):
        tdf = pd.read_csv(tf, usecols=["TVT", "GR"]).dropna(subset=["TVT", "GR"])
        if len(tdf) > 5:
            o = np.argsort(tdf.TVT.values)
            tgr[w] = (tdf.TVT.values[o], tdf.GR.values[o])

mxa = np.array([mx[w] for w in wids]); mya = np.array([my[w] for w in wids])
widarr = np.array(wids)

def neighbors(w, k=K):
    tx, ty = mx[w], my[w]
    dd = np.hypot(mxa - tx, mya - ty)
    order = np.argsort(dd)
    out = [(widarr[i], dd[i]) for i in order if widarr[i] != w][:k]
    return out

def gr_similarity(prof_a, prof_b, npts=60):
    """共通TVT帯で内挿し pearson相関 と 正規化RMSE を返す。重なり不足なら nan。"""
    ta, ga = prof_a; tb, gb = prof_b
    lo = max(ta.min(), tb.min()); hi = min(ta.max(), tb.max())
    if hi - lo < 50:  # 重なりが薄すぎ
        return np.nan, np.nan, (hi - lo)
    grid = np.linspace(lo, hi, npts)
    ia = np.interp(grid, ta, ga); ib = np.interp(grid, tb, gb)
    if np.std(ia) < 1e-6 or np.std(ib) < 1e-6:
        return np.nan, np.nan, (hi - lo)
    r = np.corrcoef(ia, ib)[0, 1]
    # 正規化RMSE: 両プロファイルの結合std で割る(振幅違いに頑健)
    rms = np.sqrt(np.mean((ia - ib) ** 2))
    sc = 0.5 * (np.std(ia) + np.std(ib)) + 1e-9
    return r, rms / sc, (hi - lo)

rows = []
for w in wids:
    if w not in hgr:
        continue
    nbs = neighbors(w)
    rs, nrmses, ovlaps = [], [], []
    for nb, dist in nbs:
        if nb not in hgr:
            continue
        r, nr, ov = gr_similarity(hgr[w], hgr[nb])
        if np.isfinite(r):
            rs.append(r); nrmses.append(nr); ovlaps.append(ov)
    # typewell similarity (self horizontal GR vs own typewell)
    tw_r = np.nan; tw_nr = np.nan
    if w in tgr:
        r, nr, ov = gr_similarity(hgr[w], tgr[w])
        tw_r, tw_nr = r, nr
    rec = {
        "wid": w,
        "nb_gr_r_mean": np.mean(rs) if rs else np.nan,
        "nb_gr_r_min": np.min(rs) if rs else np.nan,
        "nb_gr_nrmse_mean": np.mean(nrmses) if nrmses else np.nan,
        "nb_gr_nrmse_max": np.max(nrmses) if nrmses else np.nan,
        "nb_n_valid": len(rs),
        "nb_dist_mean": np.mean([d for _, d in nbs]) if nbs else np.nan,
        "self_tw_r": tw_r,
        "self_tw_nrmse": tw_nr,
    }
    rows.append(rec)

sim = pd.DataFrame(rows).set_index("wid")
out = dec.join(sim)
out.to_csv(f"{ROOT}/EXP/exp028/d3_gr_neighbor.csv")
print("[saved] d3_gr_neighbor.csv  rows=", len(out))

# ---------- analysis ----------
bad = out[out.rawuk_rmse > 12]
good = out[out.rawuk_rmse < 6]
mid = out[(out.rawuk_rmse >= 6) & (out.rawuk_rmse <= 12)]
print(f"\nbad(>12)={len(bad)} good(<6)={len(good)} mid={len(mid)}")

def cliffs_delta(x, y):
    x = np.asarray(x); y = np.asarray(y)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = sum((xi > y).sum() for xi in x)
    lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))

print("\n=== GR neighbor similarity: bad vs good ===")
for col in ["nb_gr_r_mean", "nb_gr_r_min", "nb_gr_nrmse_mean", "nb_gr_nrmse_max",
            "self_tw_r", "self_tw_nrmse", "nb_dist_mean"]:
    b = bad[col].dropna(); g = good[col].dropna()
    if len(b) < 5 or len(g) < 5:
        print(f"{col:18s} insufficient"); continue
    try:
        u, p = mannwhitneyu(b, g, alternative="two-sided")
    except Exception:
        p = np.nan
    d = cliffs_delta(b.values, g.values)
    print(f"{col:18s} bad_med={b.median():7.3f} good_med={g.median():7.3f} "
          f"delta(bad-good)={d:+.3f} p={p:.2e}")

# correlation: nb_dip_std vs GR dissimilarity (within bad, and overall)
print("\n=== nb_dip_std vs GR similarity (correlation) ===")
for sub_name, sub in [("ALL", out), ("BAD", bad)]:
    for col in ["nb_gr_r_mean", "nb_gr_nrmse_mean", "nb_gr_r_min"]:
        m = sub[["nb_dip_std", col]].dropna()
        if len(m) < 10:
            continue
        rho, p = spearmanr(m.nb_dip_std, m[col])
        print(f"[{sub_name:3s}] nb_dip_std ~ {col:18s} rho={rho:+.3f} p={p:.2e} n={len(m)}")

# does GR similarity correlate with rawuk_rmse directly?
print("\n=== rawuk_rmse vs GR similarity (rank corr, all) ===")
for col in ["nb_gr_r_mean", "nb_gr_r_min", "nb_gr_nrmse_mean", "nb_gr_nrmse_max",
            "self_tw_r", "self_tw_nrmse"]:
    m = out[["rawuk_rmse", col]].dropna()
    rho, p = spearmanr(m.rawuk_rmse, m[col])
    print(f"rawuk_rmse ~ {col:18s} rho={rho:+.3f} p={p:.2e} n={len(m)}")

# per-primary-class breakdown
print("\n=== per primary class: nb_gr_r_mean / nb_gr_nrmse_mean medians ===")
out["pclass"] = out.primary.str.split("(").str[0]
for c, s in out.groupby("pclass"):
    print(f"{c:22s} n={len(s):3d} nb_gr_r_mean_med={s.nb_gr_r_mean.median():6.3f} "
          f"nrmse_med={s.nb_gr_nrmse_mean.median():6.3f} self_tw_r_med={s.self_tw_r.median():6.3f}")

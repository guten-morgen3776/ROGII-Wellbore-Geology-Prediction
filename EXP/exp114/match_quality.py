"""
exp114 / match_quality.py

問い(ユーザ): 距離で選ぶと明らかに group を逸脱して見える坑道について、
  割り当てられた typewell との「マッチ度合い」を確認したい。
  作成者の紐付けが不適切なのか、地質的関係を考慮した妥当な紐付けなのか?
方法: typewell は TVT–GR の関係でマッチしている。よって「同じ TVT で GR の値・挙動が
  どれだけズレるか」を定量化できる。逸脱疑惑のある坑道とそうでない坑道でマッチ度合いを比較する。

マッチ度の定義(真 TVT を使用、train は TVT 既知):
  - 各坑道を真 TVT で 0.5ft ビンに集約 → GR_well(TVT) プロファイル
  - 各 group の typewell を統合(共通底datum, exp112)→ GR_tw(TVT) プロファイル
  - 割当 typewell とは **同一 datum** なので lag0 で残差 = GR_well(TVT) − GR_tw(TVT)
      → corr(挙動一致), 残差std(ズレ量), affine後残差std
  - 他 group との比較は datum が違うので **best-lag**(TVT シフト最適化)で公平に corr 最大化
比較:
  - 逸脱疑惑(margin>0: 割当 typewell が幾何最近傍でない)vs 非疑惑 の マッチ度分布
  - 逸脱疑惑坑道で: 割当 typewell vs 幾何最近傍 group の typewell、どちらが良くマッチするか
  - 割当 group は「近傍候補の中で最もマッチする group」か(=地質で選ばれたか)
  - 近傍 group の typewell が坑道の TVT 区間を覆っているか(coverage)— 覆っていなければ
    遠い typewell を選んだ地質的正当性になる
出力: EXP/exp114/fig_*.png, match_results.csv
"""
import numpy as np, pandas as pd, os, glob, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(ROOT, "input", "train")
RES = 0.5
CACHE = os.path.join(HERE, "profiles.pkl")

master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
GROUPS = sorted(master.grp.unique())
gens_mid = np.load(os.path.join(HERE, "..", "exp113", "gens_mid.npy"))  # (G,2) per-group mid geomedian
grp_of = dict(zip(master.case, master.grp))


# ----------------------------------------------------------------- profiles
def build_profiles():
    # per-well GR(TVT) binned on 0.5ft using TRUE TVT
    well_prof = {}
    grp_members = {g: [] for g in GROUPS}
    for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
        case = os.path.basename(f).split("__")[0]
        if case not in grp_of:
            continue
        d = pd.read_csv(f, usecols=["TVT", "GR"]).dropna()
        if len(d) < 50:
            well_prof[case] = (np.array([]), np.array([]))
            continue
        bins = np.round(d.TVT.values / RES) * RES
        s = pd.Series(d.GR.values).groupby(bins).mean()
        well_prof[case] = (s.index.values.astype(float), s.values.astype(float))
        grp_members[grp_of[case]].append(case)
    # per-group merged typewell GR(TVT) (union of slices; common datum so averaging valid)
    grp_prof = {}
    for g in GROUPS:
        recs = []
        for case in grp_members[g]:
            tw = pd.read_csv(os.path.join(TRAIN, f"{case}__typewell.csv"), usecols=["TVT", "GR"]).dropna()
            recs.append(tw)
        if not recs:
            grp_prof[g] = (np.array([]), np.array([]))
            continue
        allrec = pd.concat(recs)
        bins = np.round(allrec.TVT.values / RES) * RES
        s = pd.Series(allrec.GR.values).groupby(bins).mean()
        grp_prof[g] = (s.index.values.astype(float), s.values.astype(float))
    with open(CACHE, "wb") as fh:
        pickle.dump((well_prof, grp_prof), fh)
    return well_prof, grp_prof


if os.path.exists(CACHE):
    with open(CACHE, "rb") as fh:
        well_prof, grp_prof = pickle.load(fh)
else:
    print("building profiles cache...")
    well_prof, grp_prof = build_profiles()
print(f"profiles: {len(well_prof)} wells, {len(grp_prof)} groups")


# ----------------------------------------------------------------- match fns
def lookup(gp_tvt, gp_gr, x):
    """group profile を x(TVT)で線形補間、範囲外は NaN"""
    y = np.interp(x, gp_tvt, gp_gr, left=np.nan, right=np.nan)
    return y


def match_lag0(case, g):
    """割当(同datum)想定の lag0 マッチ: corr, 残差std, affine後std, overlap本数"""
    wt, wg = well_prof[case]
    gt, gg = grp_prof[g]
    if len(wt) < 50 or len(gt) < 50:
        return dict(corr=np.nan, resid_std=np.nan, aff_std=np.nan, n=0, cover=0.0)
    yt = lookup(gt, gg, wt)
    m = ~np.isnan(yt)
    n = int(m.sum())
    cover = n / len(wt)
    if n < 100:
        return dict(corr=np.nan, resid_std=np.nan, aff_std=np.nan, n=n, cover=cover)
    a, b = wg[m], yt[m]
    corr = np.corrcoef(a, b)[0, 1]
    resid_std = np.std(a - b)            # 同TVTでの素の GR ズレ
    # affine: a ≈ p*b + q
    p = np.polyfit(b, a, 1)
    aff_std = np.std(a - np.polyval(p, b))
    return dict(corr=corr, resid_std=resid_std, aff_std=aff_std, n=n, cover=cover)


def match_bestlag(case, g, lag_max=450.0, step=2.0):
    """datum 不明な他group用: TVT shift を最適化して corr 最大。covと最良lag,corr返す"""
    wt, wg = well_prof[case]
    gt, gg = grp_prof[g]
    if len(wt) < 50 or len(gt) < 50:
        return dict(corr=np.nan, lag=np.nan, n=0, cover=0.0)
    lags = np.arange(-lag_max, lag_max + step, step)
    best = (-2, np.nan, 0)
    for lag in lags:
        yt = lookup(gt, gg, wt + lag)
        m = ~np.isnan(yt)
        n = int(m.sum())
        if n < 100:
            continue
        c = np.corrcoef(wg[m], yt[m])[0, 1]
        if c > best[0]:
            best = (c, lag, n)
    return dict(corr=best[0] if best[0] > -2 else np.nan, lag=best[1],
                n=best[2], cover=best[2] / max(len(wt), 1))


# ----------------------------------------------------------------- per-well metrics
# 逸脱 margin(exp113 と同じ: 割当geomedianが最近傍でなければ margin>0)
mid = master[["x_mid", "y_mid"]].values
own_idx = np.array([GROUPS.index(g) for g in master.grp.values])
D = np.linalg.norm(mid[:, None, :] - gens_mid[None, :, :], axis=2)
own_d = D[np.arange(len(master)), own_idx]
Dm = D.copy(); Dm[np.arange(len(master)), own_idx] = np.inf
nearest_other = Dm.argmin(1)
margin = own_d - Dm.min(1)   # >0 = 逸脱疑惑

rows = []
for i, case in enumerate(master.case):
    g_assigned = master.grp.values[i]
    g_near = GROUPS[nearest_other[i]]
    # 近傍 other groups(geomedian距離で 5本)
    order = np.argsort(D[i])
    near_others = [GROUPS[j] for j in order if GROUPS[j] != g_assigned][:5]

    m_assign0 = match_lag0(case, g_assigned)
    m_assignL = match_bestlag(case, g_assigned)
    m_near = match_bestlag(case, g_near)
    # 近傍候補の best-lag corr 群
    cand = {g: match_bestlag(case, g)["corr"] for g in near_others}
    cand[g_assigned] = m_assignL["corr"]
    best_g = max(cand, key=lambda k: (cand[k] if not np.isnan(cand[k]) else -2))
    assigned_is_best = (best_g == g_assigned)
    # 近傍候補のうち assigned 以外の best corr
    others_best = max([v for k, v in cand.items() if k != g_assigned and not np.isnan(v)], default=np.nan)

    rows.append(dict(
        case=case, grp=g_assigned, margin=margin[i], suspect=margin[i] > 0,
        deep_suspect=margin[i] > 2000,
        corr_assigned=m_assign0["corr"], resid_std=m_assign0["resid_std"],
        aff_std=m_assign0["aff_std"], cover_assigned=m_assign0["cover"],
        corr_assigned_bl=m_assignL["corr"], lag_assigned=m_assignL["lag"],
        corr_nearest=m_near["corr"], cover_nearest=m_near["cover"], grp_nearest=g_near,
        assigned_is_best=assigned_is_best, others_best_corr=others_best,
    ))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(HERE, "match_results.csv"), index=False)

# ----------------------------------------------------------------- summary
def summ(mask, col):
    v = res.loc[mask, col].dropna()
    return f"n={len(v):3d} median={v.median():.3f} mean={v.mean():.3f}"

nonsus = ~res.suspect
sus = res.suspect
deep = res.deep_suspect
print("\n=== マッチ度: 逸脱疑惑 vs 非疑惑(割当 typewell, 同TVT lag0)===")
print(f"corr (挙動一致)      非疑惑 {summ(nonsus,'corr_assigned')}")
print(f"                     疑惑   {summ(sus,'corr_assigned')}")
print(f"                     深疑惑 {summ(deep,'corr_assigned')}")
print(f"resid_std (GRズレft) 非疑惑 {summ(nonsus,'resid_std')}")
print(f"                     疑惑   {summ(sus,'resid_std')}")
print(f"                     深疑惑 {summ(deep,'resid_std')}")
print(f"cover (TVT被覆率)    非疑惑 {summ(nonsus,'cover_assigned')}")
print(f"                     疑惑   {summ(sus,'cover_assigned')}")

print("\n=== 逸脱疑惑坑道: 割当 typewell vs 幾何最近傍 typewell(best-lag corr)===")
s = res[sus]
better = (s.corr_assigned_bl > s.corr_nearest).mean()
print(f"割当の方が良くマッチ(corr_assigned>corr_nearest): {100*better:.0f}% of 疑惑坑道")
print(f"corr_assigned(best-lag) 疑惑 median={s.corr_assigned_bl.median():.3f}")
print(f"corr_nearest            疑惑 median={s.corr_nearest.median():.3f}")
print(f"幾何最近傍 group の被覆率 cover_nearest 疑惑 median={s.cover_nearest.median():.3f} "
      f"(<割当 cover {s.cover_assigned.median():.3f} なら近傍は地質的に不適格)")

print("\n=== 割当 group は近傍候補中で最もマッチする group か ===")
print(f"assigned_is_best(近傍6候補中): 非疑惑 {100*res.loc[nonsus,'assigned_is_best'].mean():.0f}%  "
      f"疑惑 {100*res.loc[sus,'assigned_is_best'].mean():.0f}%  深疑惑 {100*res.loc[deep,'assigned_is_best'].mean():.0f}%")
print(f"\nsaved match_results.csv ({len(res)} wells, suspect={sus.sum()}, deep={deep.sum()})")

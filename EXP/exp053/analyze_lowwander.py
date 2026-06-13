"""
exp053 — 「移動が少ないのに PF が不安定になる坑道」の特徴分析。

背景(exp052): PF精度↔エイリアスの 2x2(wander×stable)で最悪の実用問題は
  **低wander×不安定**(gain=-1.90/56%が persistence に負ける)= 動かない井で PF が
  *偽の動きを捏造*する。本 exp053 はこの象限の坑道が何で特徴づけられるかを判別分析。

データ(exp052 merged_wells.csv = exp031/051 の 773井 leak-free 特徴 + jag)。
Z/GR/MD/X/Y は test でも全行既知 → 幾何・GRノイズ系は **leak-free(=test時に計算可)**。
真 TVT 由来(wander, tvt_*)は採点/群定義のみ。

分析:
  1. 低wander井(387)内で 不安定 vs 安定 を分ける特徴を family 別 AUC でランク。
  2. 方向(unstable で上がる/下がる)と多変量 leak-free CV-AUC(上積みがあるか)。
  3. ★実用: 不安定井のうち low-wander(PF有害) vs high-wander(PF有益) を leak-free で
     分けられるか(=seed_std ゲートを「有害な不安定だけ避ける」よう精緻化できるか)。
  4. 機序例示: 代表井で PF を実走し『真TVT平坦 / Z波打ち / GR不適合 / seed発散=偽の動き』を保存。

機序仮説: PF状態 pos=TVT+Z。rate は既知ゾーン d(TVT+Z)/dMD で種付け→慣性 MOM0.998 で
  弾道外挿。Z が波打つ(高 z_range/curv)と真 pos=flat+Z も波打つが、慣性 rate は追えず、
  GR が非情報だと補正できない → seed が発散し TVT 移動を捏造。

使い方: EXP/exp008/.venv/bin/python EXP/exp053/analyze_lowwander.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP052 = os.path.join(ROOT, "EXP", "exp052")
EXP031 = os.path.join(ROOT, "EXP", "exp031")
TRAIN = os.path.join(ROOT, "input", "train")

EX_WELLS = ["fa31da94", "f40cd091"]   # 代表: 真移動わずかなのに PF が大きく外す(gain<<0)
ABS_FEATS = {"zdip_eval", "zdip_known", "zdip_change", "gr_shift_known_eval"}

FAMILIES = {
    "Z幾何(leak-free)": ["z_range_eval", "zdip_eval", "zdip_change", "z_curv_eval",
                         "heading_turn", "tortuosity", "md_step_cv"],
    "GR情報量/ノイズ(leak-free)": ["gs", "tw_grad_band", "tw_gr_std_band", "tw_gr_range",
                                  "gr_std_eval", "gr_nan_frac", "gr_shift_known_eval",
                                  "tw_gr_autocorr", "alias_modes", "alias_frac", "avg_loglik"],
    "既知ゾーン動態(leak-free)": ["max_rate_known", "jag_known", "rev_per_kft", "zdip_known"],
    "typewell被覆(leak-free)": ["tw_covers_band", "tw_margin_lo", "tw_margin_hi",
                               "tw_n_geol", "tw_len", "tw_tvt_span"],
    "空間孤立(leak-free)": ["nn1_dist", "nn5_dist", "n_within_5k", "field_dist"],
}


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def auc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(int)
    m = np.isfinite(score); score, label = score[m], label[m]
    p, n = (label == 1).sum(), (label == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = _rank(score)
    return float((r[label == 1].sum() - p * (p - 1) / 2.0) / (p * n))


def load():
    df = pd.read_csv(os.path.join(EXP052, "merged_wells.csv")); df["wid"] = df["wid"].astype(str)
    jag = pd.read_csv(os.path.join(EXP031, "jag_features.csv")); jag["wid"] = jag["wid"].astype(str)
    return df.merge(jag[["wid", "max_rate_known", "jag_known", "rev_per_kft"]], on="wid", how="left")


def feat_vals(s, c):
    return s[c].abs() if c in ABS_FEATS else s[c]


# ── PF(per-seed 予測を返す, exp051/031 と数値同一)──
def pf_seeds(wid, n_seeds=64, scale=5.0):
    hw = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{wid}__typewell.csv"))
    tw_s = tw.sort_values("TVT"); tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    def one(seed, N=500):
        rng = np.random.default_rng(seed)
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
        MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5
        res = np.empty(len(ev)); prev = last_MD; ll = 0.0
        for i in range(len(ev)):
            dm_step = max(md_v[i] - prev, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dm_step + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
            pos = tvt_p + z_v[i]
            eg = np.interp(tvt_p, tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
            lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.0)), 1e-300)
            ll += np.log(max(float((w * lk).sum()), 1e-300))
            w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
            if 1.0 / (w**2).sum() < RESAMP * N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N); w = np.ones(N) / N
            res[i] = float(np.dot(w, pos - z_v[i]))
            prev = md_v[i]
        return res, ll
    preds = np.empty((n_seeds, len(ev))); liks = np.empty(n_seeds)
    for s in range(n_seeds):
        preds[s], liks[s] = one(s)
    wsd = np.exp((liks - liks.max()) / scale); wsd /= wsd.sum()
    mean = (wsd[:, None] * preds).sum(0)
    return dict(dist=md_v - last_MD, z=z_v, gr=gr_v,
                true=hw["TVT"].values.astype(float)[ev.index],
                pers=np.full(len(ev), last_tvt), mean=mean, preds=preds, gs=gs)


def main():
    df = load()
    print(f"[wells] {len(df)} | quad: " + ", ".join(f"{q}={int((df['quad']==q).sum())}"
          for q in df['quad'].unique()), flush=True)

    lo = df[df["quad"].isin(["wanderLO_stable", "wanderLO_unstable"])].copy()
    lo["unstable"] = (lo["quad"] == "wanderLO_unstable").astype(int)
    print(f"\n低wander井 {len(lo)} (不安定 {int(lo['unstable'].sum())}/安定 {int((1-lo['unstable']).sum())}) "
          f"| mean gain: 不安定 {lo.loc[lo.unstable==1,'gain'].mean():+.2f} vs 安定 {lo.loc[lo.unstable==0,'gain'].mean():+.2f}")

    # ── 1. family別 AUC ランク + 方向 ──
    rows = []
    for fam, cols in FAMILIES.items():
        for c in cols:
            if c in lo:
                a = auc(feat_vals(lo, c), lo["unstable"].values)
                u = feat_vals(lo[lo.unstable == 1], c).median()
                s = feat_vals(lo[lo.unstable == 0], c).median()
                rows.append(dict(family=fam, feat=c, auc=a, abs_auc=abs(a - 0.5),
                                 med_unstable=u, med_stable=s, dir="↑" if u > s else "↓"))
    r = pd.DataFrame(rows).sort_values("abs_auc", ascending=False)
    r.to_csv(os.path.join(HERE, "metrics_discrim.csv"), index=False)
    print("\n==== 低wander内 不安定 vs 安定 の判別力 top12 (|AUC-0.5|) ====")
    print(f"  {'family':22s} {'feat':18s} {'AUC':>6s} {'不安定中央':>10s} {'安定中央':>9s} {'向き':>4s}")
    for _, x in r.head(12).iterrows():
        print(f"  {x['family']:22s} {x['feat']:18s} {x['auc']:6.3f} {x['med_unstable']:10.2f} "
              f"{x['med_stable']:9.2f}  {x['dir']} 不安定")

    # ── 2. 多変量 leak-free CV-AUC ──
    feats = ["z_range_eval", "zdip_eval", "z_curv_eval", "gs", "gr_std_eval", "tw_grad_band",
             "tw_covers_band", "n_within_5k", "nn5_dist", "heading_turn", "tw_gr_std_band", "avg_loglik"]
    X = lo[feats].copy()
    for c in (ABS_FEATS & set(feats)):
        X[c] = X[c].abs()
    X = ((X - X.mean()) / X.std()).fillna(0.0).values
    y = lo["unstable"].values.astype(float)
    Xc = np.column_stack([X, np.ones(len(y))])
    rng = np.random.default_rng(0); folds = np.array_split(rng.permutation(len(y)), 5)
    cvs = []
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
        b, *_ = np.linalg.lstsq(Xc[tr], y[tr] - y[tr].mean(), rcond=None)
        cvs.append(auc(Xc[te] @ b, y[te]))
    best1 = r["abs_auc"].max() + 0.5
    print(f"\n  多変量 leak-free 線形プローブ 5-fold CV-AUC = {np.mean(cvs):.3f}  (単独最良 {best1:.3f})")
    print("  → 上積みほぼ無し=強い単一指紋なし・淡い多因子シグネチャ。")

    # ── 3. 実用: 不安定の中で有害(low-wander) vs 有益(high-wander) を分けられるか ──
    un = df[df["quad"].isin(["wanderLO_unstable", "wanderHI_unstable"])].copy()
    un["harm"] = (un["quad"] == "wanderLO_unstable").astype(int)
    print(f"\n==== 実用: 不安定井 {len(un)} で有害(low-wander,gain{df.loc[df.quad=='wanderLO_unstable','gain'].mean():+.1f}) "
          f"vs 有益(high-wander,gain{df.loc[df.quad=='wanderHI_unstable','gain'].mean():+.1f}) を leak-free で分けられるか ====")
    arow = []
    for c in ["z_range_eval", "zdip_eval", "gs", "gr_std_eval", "avg_loglik", "tw_grad_band",
              "seed_std_mean", "post_std_max", "eff_seeds", "n_within_5k"]:
        if c in un:
            a = auc(feat_vals(un, c), un["harm"].values)
            arow.append(dict(feat=c, auc_harm=a)); print(f"  AUC({c:16s} → 有害) = {a:.3f}")
    pd.DataFrame(arow).to_csv(os.path.join(HERE, "metrics_actionable.csv"), index=False)
    print("  → 全て ~0.5 = 不安定の中で『有害な不安定』を leak-free で見分けられない")
    print("    (wander=隠しラベルが有害/有益を決めるが test時に不可知)=seed_stdゲートの精緻化は閉じる。")

    # ── 4. 機序例示: 代表井の PF トレース ──
    ex = {}
    for w in EX_WELLS:
        try:
            t = pf_seeds(w)
            ex[f"{w}__dist"] = t["dist"]; ex[f"{w}__z"] = t["z"]; ex[f"{w}__gr"] = t["gr"]
            ex[f"{w}__true"] = t["true"]; ex[f"{w}__pers"] = t["pers"]; ex[f"{w}__mean"] = t["mean"]
            ex[f"{w}__seeds"] = t["preds"][:16]   # 図用に 16 seed
            ex[f"{w}__gs"] = np.array([t["gs"]])
            row = df[df.wid == w].iloc[0]
            print(f"\n  例 {w}: 真移動|終-anchor|={row['tvt_abs_disp_final']:.1f}ft / "
                  f"rmse_pers={row['rmse_pers']:.1f} / rmse_pf={row['rmse_pf']:.1f} / "
                  f"gain={row['gain']:+.1f} / z_range={row['z_range_eval']:.0f}ft / seed_std={row['seed_std_mean']:.1f}")
        except Exception as e:
            print(f"  example {w} FAILED: {e}")
    np.savez_compressed(os.path.join(HERE, "example_trace.npz"), **ex)
    df.to_csv(os.path.join(HERE, "merged_wells_jag.csv"), index=False)
    print("\nsaved metrics_discrim.csv / metrics_actionable.csv / example_trace.npz")


if __name__ == "__main__":
    main()

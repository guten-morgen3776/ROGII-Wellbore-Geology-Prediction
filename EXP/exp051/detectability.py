"""
exp051 — エイリアス区間検出器の「有用性」検定。

核心の問い: 「エイリアス区間が存在するか」ではなく、それが
**有用に検出できるか = PF 誤差を seed_std(exp031 の交絡)統制下で予測するか**。
特に confident-but-wrong(seed_std が原理的に盲目な)区間を捉えられるか。

入力:
  zone_well.csv               (exp051: per-well 構造ゾーン集約)
  ../exp031/well_features.csv (rmse_pf, rmse_pers, seed_std_mean, alias_modes[旧スカラ], n, tvt_drift)
  ../exp023/exp023_cv_results.csv (本番セレクタの per-well rmse)
  perpoint.npz                (サンプル井 per-point: 構造 A/B/D + PF spread + 誤差)

出力: metrics_perwell.csv, metrics_perpoint.csv + 標準出力レポート。
使い方: EXP/exp008/.venv/bin/python EXP/exp051/detectability.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP031 = os.path.join(ROOT, "EXP", "exp031")
EXP023 = os.path.join(ROOT, "EXP", "exp023")


def _rank(x):
    x = np.asarray(x, float)
    order = np.argsort(np.argsort(x))
    return order.astype(float)


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    return float(np.corrcoef(_rank(x[m]), _rank(y[m]))[0, 1])


def partial_spearman(x, y, controls):
    """controls を回帰で除いた後の x,y の順位偏相関(= partial Spearman)。"""
    m = np.isfinite(x) & np.isfinite(y)
    C = []
    for c in controls:
        m &= np.isfinite(c)
        C.append(c)
    if m.sum() < 10:
        return np.nan
    xr, yr = _rank(x[m]), _rank(y[m])
    Z = np.column_stack([_rank(c[m]) for c in C] + [np.ones(m.sum())])
    bx, *_ = np.linalg.lstsq(Z, xr, rcond=None)
    by, *_ = np.linalg.lstsq(Z, yr, rcond=None)
    rx, ry = xr - Z @ bx, yr - Z @ by
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(score, label):
    """label∈{0,1} を score で識別する ROC-AUC(Mann-Whitney)。"""
    score = np.asarray(score, float); label = np.asarray(label).astype(int)
    m = np.isfinite(score)
    score, label = score[m], label[m]
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = _rank(score)
    rpos = r[label == 1].sum()
    u = rpos - len(pos) * (len(pos) - 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def main():
    zw = pd.read_csv(os.path.join(HERE, "zone_well.csv"))
    feat = pd.read_csv(os.path.join(EXP031, "well_features.csv"))
    feat["wid"] = feat["wid"].astype(str)
    zw["wid"] = zw["wid"].astype(str)
    keep = ["wid", "rmse_pf", "rmse_pers", "seed_std_mean", "alias_modes",
            "alias_frac", "tw_gr_autocorr", "n", "tvt_drift", "last_tvt"]
    df = zw.merge(feat[keep], on="wid", how="inner", suffixes=("", "_exp031"))
    df["harm"] = (df["rmse_pf"] - df["rmse_pers"]) > 3.0
    ssd_med = df["seed_std_mean"].median()
    df["cbw"] = df["harm"] & (df["seed_std_mean"] < ssd_med)   # confident-but-wrong
    print(f"[wells] {len(df)} | harm(pf-pers>3)={int(df['harm'].sum())} | "
          f"CBW(harm & seed_std<median)={int(df['cbw'].sum())}", flush=True)

    # ════ per-well: rmse_pf を予測するか(unconditional & seed_std 統制) ════
    ctrl = [df["seed_std_mean"].values, np.log(df["n"].values + 1), df["tvt_drift"].abs().values]
    cand = ["alias_modes_mean", "alias_modes_p90", "frac_in_zone", "longest_zone_ft",
            "frac_lowsens", "mismatch_mean", "mismatch_p90", "danger_mean", "danger_p90",
            "alias_modes_exp031", "alias_frac_exp031", "tw_gr_autocorr", "seed_std_mean"]
    rows = []
    y = df["rmse_pf"].values
    for c in cand:
        if c not in df:
            continue
        x = df[c].values.astype(float)
        rows.append(dict(metric=c, rho=spearman(x, y),
                         partial_rho_ctrl_seedstd=partial_spearman(x, y, ctrl),
                         auc_harm=auc(x, df["harm"].values),
                         auc_cbw_among_harm=auc(x[df["harm"].values], df.loc[df["harm"], "cbw"].values)))
    mw = pd.DataFrame(rows)
    mw.to_csv(os.path.join(HERE, "metrics_perwell.csv"), index=False)
    print("\n==== PER-WELL: rmse_pf 予測力(全773 join) ====")
    print("  metric                  rho   partial(|seedstd,n,drift)  AUC_harm  AUC_CBW(harm内)")
    for _, r in mw.iterrows():
        print(f"  {r['metric']:22s} {r['rho']:+.3f}      {r['partial_rho_ctrl_seedstd']:+.3f}"
              f"            {r['auc_harm']:.3f}     {r['auc_cbw_among_harm']:.3f}")
    print("  ※ exp031 旧スカラ alias_modes_exp031 と seed_std_mean を基準線として併記。")
    print("  ※ AUC_CBW: harm井の中で CBW(seed_std低×誤差大)を当てられるか。0.5=無力。"
          "seed_std_mean は構成上ここで無力に近いはず=区間検出器が超えれば勝ち。")

    # ════ per-point: 構造ゾーン/spread と |err| ════
    pp = np.load(os.path.join(HERE, "perpoint.npz"), allow_pickle=True)
    err = pp["err"]; spread = pp["spread"]; am = pp["alias_modes"]
    sr = pp["sens_rel"]; dg = pp["danger"]; mm = pp["mismatch"]; dist = pp["dist"]
    tail = err > 8.0     # 誤差質量の ~85% が居る帯(exp036)
    def block(mask, label):
        return dict(regime=label, npts=int(mask.sum()),
                    corr_spread=spearman(spread[mask], err[mask]),
                    corr_alias_modes=spearman(am[mask], err[mask]),
                    corr_sens_rel=spearman(sr[mask], err[mask]),
                    corr_mismatch=spearman(mm[mask], err[mask]),
                    corr_danger=spearman(dg[mask], err[mask]))
    allm = np.ones(len(err), bool)
    # spread 三分位
    q1, q2 = np.percentile(spread, [33, 66])
    lowsp = spread <= q1
    blocks = [block(allm, "all"), block(tail, "tail|err|>8"),
              block(lowsp, "low-spread(confident)"),
              block(lowsp & tail, "low-spread & |err|>8 (CBW点)")]
    mp = pd.DataFrame(blocks)
    mp.to_csv(os.path.join(HERE, "metrics_perpoint.csv"), index=False)
    print(f"\n==== PER-POINT: {len(err)} 点 (サンプル {len(pp['wids'])} 井) ====")
    print("  regime                        npts   spread  alias_m  sens_rel  mismatch  danger   (各 corr vs |err|)")
    for _, r in mp.iterrows():
        print(f"  {r['regime']:28s} {r['npts']:>7d}  {r['corr_spread']:+.3f}  {r['corr_alias_modes']:+.3f}"
              f"   {r['corr_sens_rel']:+.3f}    {r['corr_mismatch']:+.3f}   {r['corr_danger']:+.3f}")
    print("  ★狙い: 'low-spread(confident)' 帯で spread の相関は消える(構成上)。"
          "そこで danger/alias が正相関を残せば=seed_std が逃す CBW を構造検出器が拾える。")
    # CBW点での danger AUC(|err|>8 を当てる)
    if lowsp.sum() > 50:
        a = auc(dg[lowsp], tail[lowsp]); a2 = auc(spread[lowsp], tail[lowsp])
        print(f"\n  low-spread 帯で |err|>8 を当てる AUC: danger={a:.3f}  vs  spread={a2:.3f}  (0.5=無力)")
    print("\nsaved metrics_perwell.csv / metrics_perpoint.csv")


if __name__ == "__main__":
    main()

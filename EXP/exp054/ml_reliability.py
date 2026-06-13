"""
exp054 — leak-free 特徴を ML(HistGradientBoosting)で束ねて PF 信頼度を予測し、
         PF↔persistence の振り分け(=PFにどれだけ寄せるか)に使えるか検証。

ユーザー提案: exp053 の判別特徴は単体/線形では弱かった(AUC~0.58)が、HGB の非線形・
交互作用で束ねれば有効な PF 信頼度信号になり、leak-free なので *事前に* PF の
信頼度を出して制約強弱や persistence ブレンドを調整できるのでは。

検証設計(罠を避ける):
  * honest CV = **typewell 54群 GroupKFold**(EDA/typewell_groups.csv)。ランダム CV は
    同一型井が train/val をまたぎリーク([[rogii-typewell-dedup]])→必ず群分け。
  * 特徴は **leak-free のみ**(真TVT由来 tvt_*/mono_*/sse_*/gain/quad は除外)。
    - STATIC : PF を *走らせず* 計算できる幾何/GR/typewell/空間特徴(=真の事前信頼度)
    - FULL   : STATIC + PF内部 leak-free(seed_std/post_std_max/eff_seeds/avg_loglik)
  * 予測力だけでなく **realizable**: OOF 予測で PF か persistence かを *硬く振り分け*、
    pooled RMSE を厳密評価(sse_pf/sse_pers から)。fixed-PF/fixed-pers/oracle/seed_std単体と比較。

目標 target = gain = rmse_pers - rmse_pf (>0 で PF が persistence より良い)。
  per-well で sign(gain)=sign(sse_pers-sse_pf) なので、predicted gain の符号で振り分け = 最適決定の近似。

使い方: EXP/exp008/.venv/bin/python EXP/exp054/ml_reliability.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP053 = os.path.join(ROOT, "EXP", "exp053")
EDA = os.path.join(ROOT, "EDA")

# ── 特徴(leak-free)。真TVT由来は厳禁 ──
STATIC = [  # PF を走らせずに test 時計算可能(Z/X/Y/GR/typewell 全既知)
    "z_range_eval", "zdip_eval", "zdip_known", "zdip_change", "z_curv_eval",
    "heading_turn", "tortuosity", "md_step_cv", "md_total", "md_eval_span", "frac_eval", "xy_len",
    "gs", "tw_grad_band", "tw_gr_std_band", "tw_gr_range", "gr_std_eval", "gr_nan_frac",
    "gr_shift_known_eval", "tw_gr_autocorr", "alias_modes", "alias_frac",
    "tw_covers_band", "tw_margin_lo", "tw_margin_hi", "tw_n_geol", "tw_len", "tw_tvt_span",
    "nn1_dist", "nn5_dist", "n_within_5k", "field_dist",
    "n_surf", "layer_thick_med", "surf_prox_med", "surf_dip", "surf_roughness",
    "max_rate_known", "jag_known", "n",
]
PF_INTERNAL = ["seed_std_mean", "post_std_max", "eff_seeds", "avg_loglik"]  # PF走行要・但しleak-free
LEAK_FORBIDDEN = ["rmse_pf", "rmse_pers", "sse_pf", "sse_pers", "gain", "sse_excess",
                  "tvt_drift", "tvt_disp", "tvt_abs_disp_final", "tvt_reversal", "tvt_dip_eval",
                  "tvt_abrupt_jump", "mono_eval", "mono_full", "tv_disp", "net_disp", "move",
                  "quad", "toxic"]

K = 5


def rank(x):
    return np.argsort(np.argsort(np.asarray(x, float))).astype(float)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(rank(x[m]), rank(y[m]))[0, 1]) if m.sum() > 5 else np.nan


def auc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(int)
    m = np.isfinite(score); score, label = score[m], label[m]
    p, n = (label == 1).sum(), (label == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = rank(score)
    return float((r[label == 1].sum() - p * (p - 1) / 2.0) / (p * n))


def oof_predict(df, feats, target, groups, seed=0):
    """typewell-group GroupKFold で HGB の OOF 予測を返す(leak-free)。"""
    X = df[feats].values
    y = df[target].values
    oof = np.full(len(df), np.nan)
    gkf = GroupKFold(n_splits=K)
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
            min_samples_leaf=25, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=seed)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return oof


def pooled(sse, n):
    return float(np.sqrt(np.sum(sse) / np.sum(n)))


def gate_rmse(df, pred_gain, tau=0.0):
    """predicted gain>tau の井は PF, それ以外は persistence へ硬く振り分け、pooled RMSE。"""
    use_pf = pred_gain > tau
    sse = np.where(use_pf, df["sse_pf"].values, df["sse_pers"].values)
    return pooled(sse, df["n"].values), int(use_pf.sum())


def main():
    df = pd.read_csv(os.path.join(EXP053, "merged_wells_jag.csv")); df["wid"] = df["wid"].astype(str)
    g = pd.read_csv(os.path.join(EDA, "typewell_groups.csv"))
    g = g.rename(columns={"case": "wid"}); g["wid"] = g["wid"].astype(str)
    g = g[g["split"] == "train"]
    df = df.merge(g[["wid", "typewell_group"]], on="wid", how="inner").drop_duplicates("wid")
    df = df.dropna(subset=["sse_pf", "sse_pers", "n", "gain"]).reset_index(drop=True)
    groups = df["typewell_group"].values
    print(f"[data] {len(df)} wells, {df['typewell_group'].nunique()} typewell groups (GroupKFold K={K})", flush=True)

    # leak audit
    bad = [c for c in (STATIC + PF_INTERNAL) if c in LEAK_FORBIDDEN]
    assert not bad, f"LEAK feature in list: {bad}"
    static = [c for c in STATIC if c in df]; full = static + [c for c in PF_INTERNAL if c in df]
    print(f"[features] STATIC={len(static)} (PF不要), FULL={len(full)} (+PF内部 leak-free)")

    df["pf_better"] = (df["sse_pf"] < df["sse_pers"]).astype(int)
    print(f"[target] gain=rmse_pers-rmse_pf | PF better in {int(df['pf_better'].sum())}/{len(df)} wells")

    # ── baselines ──
    rmse_pf = pooled(df["sse_pf"], df["n"]); rmse_pers = pooled(df["sse_pers"], df["n"])
    oracle = pooled(np.minimum(df["sse_pf"], df["sse_pers"]), df["n"])
    print(f"\n=== pooled RMSE baselines ===")
    print(f"  fixed PF        : {rmse_pf:.3f}")
    print(f"  fixed pers      : {rmse_pers:.3f}")
    print(f"  ORACLE gate(min): {oracle:.3f}  <- 完全振り分けの上限")

    # ── predictors ──
    preds = {}
    preds["HGB FULL"] = oof_predict(df, full, "gain", groups)
    preds["HGB STATIC(PF不要)"] = oof_predict(df, static, "gain", groups)
    preds["seed_std単体HGB"] = oof_predict(df, ["seed_std_mean"], "gain", groups)
    # 線形プローブ(標準化線形回帰, group OOF)
    Xs = (df[full] - df[full].mean()) / (df[full].std() + 1e-9)
    Xs = Xs.fillna(0.0).values; lin = np.full(len(df), np.nan)
    for tr, te in GroupKFold(K).split(Xs, df["gain"].values, groups):
        Z = np.column_stack([Xs[tr], np.ones(len(tr))])
        b, *_ = np.linalg.lstsq(Z, df["gain"].values[tr], rcond=None)
        lin[te] = np.column_stack([Xs[te], np.ones(len(te))]) @ b
    preds["線形プローブ FULL"] = lin
    # single best static (raw seed: -seed_std as gain proxy not used; use z_range as static single)
    preds["静的単体 z_range_eval"] = -df["z_range_eval"].values  # 高z_range→低gain の符号

    print(f"\n=== 予測力(OOF, typewell-group honest) と realizable gate ===")
    print(f"  {'predictor':22s} {'ρ(pred,gain)':>12s} {'AUC(pf_better)':>14s} {'gate RMSE':>10s} {'→PF井数':>8s}")
    rows = []
    for name, p in preds.items():
        rho = spearman(p, df["gain"].values)
        a = auc(p, df["pf_better"].values)
        gr, npf = gate_rmse(df, p, tau=0.0)
        rows.append(dict(predictor=name, rho=rho, auc=a, gate_rmse=gr, n_pf=npf))
        print(f"  {name:22s} {rho:>12.3f} {a:>14.3f} {gr:>10.3f} {npf:>8d}")
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "metrics_ml.csv"), index=False)

    # ── seed_std 単純しきい gate(回帰でなく素のしきい)も参考 ──
    best = (rmse_pf, None)
    for q in np.linspace(0.3, 0.9, 13):
        thr = df["seed_std_mean"].quantile(q)
        use_pf = df["seed_std_mean"].values <= thr   # 安定(低seed_std)なら PF, 不安定なら pers
        gr = pooled(np.where(use_pf, df["sse_pf"], df["sse_pers"]), df["n"])
        if gr < best[0]:
            best = (gr, q)
    print(f"\n  参考: seed_std 素しきい gate 最良 = {best[0]:.3f} (q={best[1]})  [OOFでなく全データ最適=楽観]")

    # ── τスイープ: 各予測器で *到達可能な最良* gate(全OOFで最適τ=やや楽観な上限)──
    print(f"\n=== τスイープ(predicted gain>τ なら PF, else pers): 到達可能な最良 gate ===")
    for name in ["HGB FULL", "HGB STATIC(PF不要)", "seed_std単体HGB"]:
        p = preds[name]
        taus = np.quantile(p[np.isfinite(p)], np.linspace(0.0, 0.95, 40))
        best = min(((gate_rmse(df, p, t)[0], t) for t in taus), key=lambda z: z[0])
        npf = gate_rmse(df, p, best[1])[1]
        print(f"  {name:22s} 最良 gate = {best[0]:.3f} (→PF {npf}/{len(df)}井, τ={best[1]:+.2f}) "
              f"[全OOF最適τ=上限・楽観]")
    print(f"  ※ これら上限ですら fixed PF {rmse_pf:.3f} を大きく下回らなければ realizable 利得は無い。")

    # ── 上積み判定 ──
    full_gate = rows[0]["gate_rmse"]; static_gate = rows[1]["gate_rmse"]; seed_gate = rows[2]["gate_rmse"]
    print(f"\n=== 判定 ===")
    print(f"  fixed PF {rmse_pf:.3f} → HGB FULL gate {full_gate:.3f} (Δ{full_gate-rmse_pf:+.3f})  | oracle {oracle:.3f}")
    print(f"  HGB FULL {full_gate:.3f} vs seed_std単体 {seed_gate:.3f} = ML束ねの上積み {full_gate-seed_gate:+.3f}")
    print(f"  HGB STATIC(PF不要) gate {static_gate:.3f} (Δ vs fixedPF {static_gate-rmse_pf:+.3f}) = 事前信頼度の実力")
    df[["wid", "typewell_group", "gain", "pf_better", "sse_pf", "sse_pers", "n"]].assign(
        oof_full=preds["HGB FULL"], oof_static=preds["HGB STATIC(PF不要)"]
    ).to_csv(os.path.join(HERE, "oof_predictions.csv"), index=False)
    print(f"\nsaved metrics_ml.csv / oof_predictions.csv")


if __name__ == "__main__":
    main()

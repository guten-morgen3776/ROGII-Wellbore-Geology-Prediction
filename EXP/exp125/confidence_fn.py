"""
exp125 追補3 — PF各stepの confidence 関数を考案・較正・検証(773井 honest)。

設計方針(exp125の知見):
- 単一seedの雲幅は非単調(U字)で confidently-wrong 発散を弾けない → seed間不一致(exp096)を主特徴に。
- 「当たる確率」と「大外し確率」は別挙動 → 両方を出し、総合スコアに合成。
- 誤差幅(band τ)で当たる確率は変わる → τ をパラメータに(P_hit(τ))。

特徴(per step, アンサンブルPFから; pf_ensemble_feat):
  disagree(seed間不一致) / width(雲の幅) / neff / loglik(GR適合)。
較正: well単位 GroupKFold(リーク防止)で
  P_hit(τ)=P(|err|<=τ) と P_big(Θ)=P(|err|>Θ) をロジスティック回帰(可読な式)で予測(OOF)。
総合 confidence:  C = P_hit(3ft) − λ·P_big(10ft)   (λ=1)。
検証: 信頼度曲線(calibration) / 識別AUC(対 素のwidth/neff/disagree) / Cの十分位 vs 実測。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp125/confidence_fn.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
import pf_instrument as P  # noqa: E402
import pf_ensemble_feat as E  # noqa: E402

OUT = ROOT / "EXP" / "exp125"
CACHE = OUT / "_ensemble_feat.parquet"
STRIDE = 4
N_SEEDS, N_PART = 16, 200


def extract():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    wells = pf.list_train_wells()
    parts = []
    for k, wid in enumerate(wells):
        hw, tw = pf.load_well(wid)
        if "TVT" not in hw.columns:
            continue
        S = P.setup(hw, tw)
        if S is None:
            continue
        r = E.run_ensemble(S, n_seeds=N_SEEDS, n_part=N_PART)
        idx = np.arange(0, r["n"], STRIDE)
        parts.append(pd.DataFrame(dict(
            well=k, disagree=r["disagree"][idx], width=r["width"][idx],
            neff=r["neff"][idx], loglik=r["loglik"][idx], ae=r["ae"][idx])))
        if (k + 1) % 100 == 0:
            print(f"...{k+1}/{len(wells)}", file=sys.stderr)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(CACHE)
    return df


def feats(df):
    X = pd.DataFrame({
        "log_disagree": np.log1p(df.disagree),
        "log_width": np.log(df.width + 0.1),
        "log_width2": np.log(df.width + 0.1) ** 2,        # U字
        "log_neff": np.log(df.neff.clip(1)),
        "loglik": df.loglik.clip(-50, 0),
        "log_ratio": np.log1p(df.disagree / (df.width + 0.1)),
    })
    return X


def oof_logit(X, y, groups, gkf):
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def oof_gbdt(X, y, groups, gkf):
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05,
                                           min_samples_leaf=200, l2_regularization=1.0)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def auc_dir(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def main():
    df = extract()
    print(f"pooled steps = {len(df):,}  wells = {df.well.nunique()}")
    ae = df.ae.values
    X = feats(df); groups = df.well.values
    gkf = GroupKFold(n_splits=5)

    TAUS = [1, 3, 5]; THETAS = [10, 20]
    res = {}
    print("\n=== 識別AUC(OOF, well-CV) — 各特徴単体 vs 提案ロジ vs GBDT ===")
    print(f"{'target':<14}{'width':>7}{'neff':>7}{'disag':>7}{'loglik':>7}{'logit':>8}{'gbdt':>7}{'base%':>8}")
    # hit targets
    for tau in TAUS:
        y = (ae <= tau).astype(int)
        b = {f"width": auc_dir(y, df.width), "neff": auc_dir(y, df.neff),
             "disag": auc_dir(y, df.disagree), "loglik": auc_dir(y, df.loglik)}
        lg = oof_logit(X, y, groups, gkf); gb = oof_gbdt(X, y, groups, gkf)
        res[f"P_hit{tau}"] = lg
        res[f"P_hit{tau}_gbdt"] = gb
        print(f"hit |err|<={tau:<5}{b['width']:>7.3f}{b['neff']:>7.3f}{b['disag']:>7.3f}{b['loglik']:>7.3f}"
              f"{roc_auc_score(y, lg):>8.3f}{roc_auc_score(y, gb):>7.3f}{100*y.mean():>7.1f}%")
    for th in THETAS:
        y = (ae > th).astype(int)
        b = {f"width": auc_dir(y, df.width), "neff": auc_dir(y, df.neff),
             "disag": auc_dir(y, df.disagree), "loglik": auc_dir(y, df.loglik)}
        lg = oof_logit(X, y, groups, gkf); gb = oof_gbdt(X, y, groups, gkf)
        res[f"P_big{th}"] = lg
        res[f"P_big{th}_gbdt"] = gb
        print(f"big |err|>{th:<6}{b['width']:>7.3f}{b['neff']:>7.3f}{b['disag']:>7.3f}{b['loglik']:>7.3f}"
              f"{roc_auc_score(y, lg):>8.3f}{roc_auc_score(y, gb):>7.3f}{100*y.mean():>7.1f}%")

    # ---- 提案 confidence: C = P_hit3 - lambda * P_big10 ----
    LAM = 1.0
    C = res["P_hit3"] - LAM * res["P_big10"]
    df_out = df.copy()
    for k, v in res.items():
        df_out[k] = v
    df_out["C"] = C
    df_out.to_parquet(OUT / "_confidence_scored.parquet")

    # ---- 提案ロジ式の係数(可読な関数) ----
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    yhit = (ae <= 3).astype(int); m.fit(X, yhit)
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    print("\n=== 提案 confidence 関数 (P_hit3 のロジスティック係数; 標準化後) ===")
    print(f"  intercept = {lr.intercept_[0]:+.3f}")
    for nm, co in zip(X.columns, lr.coef_[0]):
        print(f"  {nm:<14} coef={co:+.3f}   (mean={sc.mean_[list(X.columns).index(nm)]:+.3f}, "
              f"std={sc.scale_[list(X.columns).index(nm)]:.3f})")

    # ---- C の十分位 vs 実測 ----
    q = pd.qcut(C, 10, labels=False, duplicates="drop")
    tab = pd.DataFrame({"C": C, "ae": ae, "q": q})
    g = tab.groupby("q").agg(C_med=("C", "median"), hit3=("ae", lambda x: (x <= 3).mean()),
                             hit5=("ae", lambda x: (x <= 5).mean()),
                             big10=("ae", lambda x: (x > 10).mean()),
                             med_ae=("ae", "median"), n=("ae", "size")).reset_index()
    g.to_csv(OUT / "confidence_deciles.csv", index=False)
    print("\n=== 総合 confidence C=P_hit3-P_big10 の十分位 vs 実測(q0=低信頼/q9=高信頼) ===")
    print(g.round(3).to_string(index=False))

    # ================= FIGURE =================
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # (a) calibration P_hit3
    ax = axes[0, 0]
    for key, c, lab in [("P_hit3", "#1a73e8", "提案ロジ"), ("P_hit3_gbdt", "#34a853", "GBDT")]:
        p = res[key]; qq = pd.qcut(p, 15, labels=False, duplicates="drop")
        d = pd.DataFrame({"p": p, "y": (ae <= 3).astype(int), "q": qq}).groupby("q").mean()
        ax.plot(d.p, d.y, "o-", color=c, label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="完全較正")
    ax.set_xlabel("予測 P(|誤差|<=3ft)"); ax.set_ylabel("実測 当たる割合")
    ax.set_title("(a) 当たる確率の較正(OOF, well-CV)。対角線=完全較正", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (b) calibration P_big10
    ax = axes[0, 1]
    for key, c, lab in [("P_big10", "#d93025", "提案ロジ"), ("P_big10_gbdt", "#f9ab00", "GBDT")]:
        p = res[key]; qq = pd.qcut(p, 15, labels=False, duplicates="drop")
        d = pd.DataFrame({"p": p, "y": (ae > 10).astype(int), "q": qq}).groupby("q").mean()
        ax.plot(d.p, d.y, "o-", color=c, label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="完全較正")
    ax.set_xlabel("予測 P(|誤差|>10ft)"); ax.set_ylabel("実測 大外し割合")
    ax.set_title("(b) 大外し確率の較正(OOF, well-CV)", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (c) AUC 比較
    ax = axes[1, 0]
    yh = (ae <= 3).astype(int); yb = (ae > 10).astype(int)
    names = ["width", "neff", "disagree", "loglik", "提案ロジ", "GBDT"]
    auc_h = [auc_dir(yh, df.width), auc_dir(yh, df.neff), auc_dir(yh, df.disagree),
             auc_dir(yh, df.loglik), roc_auc_score(yh, res["P_hit3"]), roc_auc_score(yh, res["P_hit3_gbdt"])]
    auc_b = [auc_dir(yb, df.width), auc_dir(yb, df.neff), auc_dir(yb, df.disagree),
             auc_dir(yb, df.loglik), roc_auc_score(yb, res["P_big10"]), roc_auc_score(yb, res["P_big10_gbdt"])]
    x = np.arange(len(names)); ww = 0.38
    ax.bar(x - ww/2, auc_h, ww, color="#1a73e8", label="当たる(|err|<=3) 検出")
    ax.bar(x + ww/2, auc_b, ww, color="#d93025", label="大外し(|err|>10) 検出")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9, rotation=15)
    ax.set_ylabel("AUC (OOF)"); ax.set_ylim(0.5, 1.0)
    ax.set_title("(c) 識別力AUC: 単体特徴 vs 提案。\n合成(提案/GBDT)が単体を上回る", fontsize=11)
    ax.legend(fontsize=9)
    for xi, (h, b) in enumerate(zip(auc_h, auc_b)):
        ax.text(xi - ww/2, h + 0.005, f"{h:.2f}", ha="center", fontsize=7.5)
        ax.text(xi + ww/2, b + 0.005, f"{b:.2f}", ha="center", fontsize=7.5)

    # (d) C の十分位 vs 実測
    ax = axes[1, 1]
    ax.plot(g["q"], g.hit3, "o-", color="#1a73e8", label="当たる率 P(|err|<=3)")
    ax.plot(g["q"], g.hit5, "s-", color="#34a853", label="当たる率 P(|err|<=5)")
    ax.plot(g["q"], g.big10, "^-", color="#d93025", label="大外し率 P(|err|>10)")
    ax.set_xlabel("総合 confidence C の十分位 (0=低信頼 → 9=高信頼)")
    ax.set_ylabel("実測 割合"); ax.set_ylim(0, 1)
    ax.set_title("(d) 総合 confidence C=P_hit3−P_big10 の単調性。\n高Cほど当たり↑・大外し↓(運用可)", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    fig.suptitle(f"FIG8  PF各stepの confidence 関数 — 773井 honest, {len(df):,}step, アンサンブル({N_SEEDS}seed×{N_PART}粒子), well-CV(leak-free)\n"
                 f"特徴=seed不一致/雲幅/neff/GR適合 → P_hit(τ)・P_big(Θ) を較正 → C=P_hit3−P_big10",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig8_confidence_function.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("\nfig8 saved")


if __name__ == "__main__":
    main()

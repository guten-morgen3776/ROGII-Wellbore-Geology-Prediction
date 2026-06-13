"""
exp056 — PF×offset-KNN ブレンドで「ベクトル和(外挿度 R)」を特徴に使えるか

ユーザー依頼(exp041 の PF×offset アンサンブルの文脈):
  ブレンド時に exp055 のベクトル和を特徴量に使うのはどうか。まず
   (Q1) KNN-offset と PF はどの程度補完的か(KNN が弱い時に PF が強いか)
   (Q2) その補完性の指標に ベクトル和 R が使えそうか
  を検証。実装は exp056。

データ(全て leak-free, 全773井, per-eval-point 378万点; 既存キャッシュを結合):
  exp034_components.npz : sel_delta(selector-PF 予測偏差), uk_delta(offset-UK 予測偏差),
                          target(真の偏差=TVT−anchor), sel_seed_std, well。 ★exp055_point と同一順序(検証済)。
  exp055_point.npz      : R_cloud(ベクトル和=外挿度), R_well, h(凸包距離), gap(角ギャップ)。
  exp041/combiner_perwell.csv : disagree_rms, sel_uk_corr(=予測整合性=exp041のhonest利得源),
                          cloud_onesided_R(exp041が既に持つ井レベルR), a_star/b_star(oracle井重み), typewell_group。
  ⇒ 誤差: err_uk=uk_delta−target, err_pf=sel_delta−target, err_flat=−target。pooled で UK=10.641/PF=10.586/flat=15.91 を再現。

実行: EXP/exp008/.venv/bin/python EXP/exp056/exp056_analyze.py
出力: exp056_report.txt + fig1..fig5(日本語 japanize)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = []
def say(s=""):
    print(s); OUT.append(str(s))

def rmse(e): return float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))
def pe(x, y): return float(np.corrcoef(x, y)[0, 1])
def sp(x, y): return float(pd.Series(x).corr(pd.Series(y), method="spearman"))


def auc(score, label):
    """score 大→label=1 であるべき AUC(順位ベース, tie平均)。"""
    score = np.asarray(score, float); label = np.asarray(label, int)
    o = np.argsort(score, kind="mergesort"); r = np.empty(len(score), float)
    r[o] = np.arange(1, len(score) + 1)
    s = score[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    npos = int(label.sum()); nneg = len(label) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((r[label == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load():
    C = np.load(ROOT / "EXP/exp034/exp034_components.npz", allow_pickle=True)
    P = np.load(ROOT / "EXP/exp055/exp055_point.npz", allow_pickle=True)
    uk = C["uk_delta"].astype(np.float64); pf = C["sel_delta"].astype(np.float64)
    t = C["target"].astype(np.float64); well = C["well"].astype(str)
    seed = C["sel_seed_std"].astype(np.float64)
    assert np.array_equal(well, P["wid"].astype(str)), "alignment broken"
    R = P["R_cloud"].astype(np.float64); Rw = P["R_well"].astype(np.float64)
    h = P["h"].astype(np.float64); gap = P["gap"].astype(np.float64)
    # well segment boundaries(連続ブロック前提=同一順序で保証)
    uw, starts = np.unique(well, return_index=True)
    ordr = np.argsort(starts); uw = uw[ordr]; starts = starts[ordr]
    cf = pd.read_csv(ROOT / "EXP/exp041/combiner_perwell.csv").set_index("well")
    return dict(uk=uk, pf=pf, t=t, well=well, seed=seed, R=R, Rw=Rw, h=h, gap=gap,
                uw=uw, starts=starts, cf=cf)


def seg(x, starts): return np.add.reduceat(np.asarray(x, float), starts)


def main():
    D = load()
    uk, pf, t, seed = D["uk"], D["pf"], D["t"], D["seed"]
    R, Rw, h, gap = D["R"], D["Rw"], D["h"], D["gap"]
    uw, starts, cf = D["uw"], D["starts"], D["cf"]
    aeuk = np.abs(uk - t); aepf = np.abs(pf - t); aeflat = np.abs(t)
    disag = np.abs(uk - pf)                      # per-point PF↔UK 不一致(=予測整合性の点版)
    N = len(t)

    say("=" * 100)
    say("exp056 — PF×offset-KNN ブレンドで ベクトル和(外挿度 R)を特徴に使えるか")
    say(f"points={N}  wells={len(uw)}  pooled: flat={rmse(t):.4f} UK={rmse(uk-t):.4f} "
        f"PF={rmse(pf-t):.4f}  (期待 15.91/10.641/10.586)")
    say("=" * 100)

    # ---- per-well 集計 ----
    nW = seg(np.ones(N), starts)
    def well_rmse(ae2): return np.sqrt(seg(ae2, starts) / nW)
    w = pd.DataFrame(index=uw)
    w["n"] = nW.astype(int)
    w["rmse_uk"] = well_rmse((uk - t) ** 2); w["rmse_pf"] = well_rmse((pf - t) ** 2)
    w["rmse_flat"] = well_rmse(t ** 2)
    w["mean_R"] = seg(R, starts) / nW; w["mean_Rw"] = seg(Rw, starts) / nW
    w["mean_h"] = seg(h, starts) / nW; w["mean_gap"] = seg(gap, starts) / nW
    w["mean_seed"] = seg(seed, starts) / nW
    w["adv"] = w["rmse_uk"] - w["rmse_pf"]        # >0 → PF が良い井
    for c in ("disagree_rms", "sel_uk_corr", "cloud_onesided_R", "a_star", "b_star",
              "typewell_group", "avg_loglik"):
        w[c] = cf[c].reindex(uw).values

    # ============================================================ PART A 補完性
    say("\n【A】KNN-offset と PF の補完性(per-well, 773井)")
    say(f"  corr(rmse_uk, rmse_pf) = P{pe(w.rmse_uk, w.rmse_pf):+.3f} / S{sp(w.rmse_uk, w.rmse_pf):+.3f}"
        f"   (低い=誤差が独立=補完的; exp018 のρ0.16 と比較)")
    # pooled の各種
    p_uk, p_pf, p_flat = rmse(uk - t), rmse(pf - t), rmse(t)
    # per-well oracle(井ごとに UK/PF の良い方を選ぶ)
    pick_pf = (w.rmse_pf < w.rmse_uk).values
    oracle_well = np.where(pick_pf[np.searchsorted(uw, D["well"], sorter=None)], pf, uk)
    # ↑ searchsorted は uw が sorted のとき有効
    idx_well = np.searchsorted(uw, D["well"])
    oracle_well = np.where(pick_pf[idx_well], pf, uk)
    p_oraclewell = rmse(oracle_well - t)
    # per-point oracle(下限)
    p_oraclept = rmse(np.where(aepf < aeuk, pf, uk) - t)
    # best fixed convex blend
    ws = np.linspace(0, 1, 51)
    blend_pool = [rmse(wi * uk + (1 - wi) * pf - t) for wi in ws]
    wbest = ws[int(np.argmin(blend_pool))]; p_blend = min(blend_pool)
    # 無制約2スカラ(=lin2)
    A = np.c_[uk, pf]; coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    p_lin2 = rmse(A @ coef - t)
    say(f"  pooled: flat={p_flat:.3f}  UK={p_uk:.3f}  PF={p_pf:.3f}")
    say(f"          best fixed convex blend(w_uk={wbest:.2f})={p_blend:.3f}  "
        f"無制約2スカラ lin2(a={coef[0]:.3f}uk+b={coef[1]:.3f}pf)={p_lin2:.3f}")
    say(f"          oracle 井別pick(leaky上限)={p_oraclewell:.3f}  oracle 点別pick(下限)={p_oraclept:.3f}")
    say(f"  → 補完性の余地: fixed blend {p_blend:.3f} → oracle井別 {p_oraclewell:.3f} "
        f"(−{p_blend-p_oraclewell:.3f}) → 点別 {p_oraclept:.3f}")

    # rescue 分析: KNN が弱い井で PF はどれだけ強いか(その逆も)
    say("\n  ── rescue: 一方が弱い井で他方は強いか(井をrmse四分位で層別) ──")
    for who, col, other in (("UK(KNN)弱い", "rmse_uk", "rmse_pf"), ("PF弱い", "rmse_pf", "rmse_uk")):
        q = pd.qcut(w[col], 4, labels=["Q1良", "Q2", "Q3", "Q4弱"])
        sub = w[q == "Q4弱"]
        winrate = float((sub[other] < sub[col]).mean())
        say(f"   {who}(Q4={len(sub)}井): mean {col}={sub[col].mean():.2f} / 相方 {other}={sub[other].mean():.2f} "
            f"→ 相方が勝つ井={winrate*100:.0f}%  相方優位 中央={(sub[col]-sub[other]).median():+.2f}ft")

    # ============================================================ PART B Rはゲートになるか
    say("\n【B】ベクトル和 R は『どちらが良いか(UK vs PF)』を当てるゲートになるか")
    say("  per-well: adv=rmse_uk−rmse_pf(>0=PF良)。各指標が adv を当てる corr / PF良 を当てる AUC")
    pf_better = (w.adv > 0).astype(int).values
    feats = [("R(ベクトル和=外挿度)", w.mean_R.values), ("R_well", w.mean_Rw.values),
             ("h(凸包距離)", w.mean_h.values), ("gap(角ギャップ)", w.mean_gap.values),
             ("disagree_rms(整合性)", w.disagree_rms.values),
             ("|sel_uk_corr|", np.abs(w.sel_uk_corr.values)),
             ("seed_std(PF不確実)", w.mean_seed.values),
             ("cloud_onesided_R(exp041)", w.cloud_onesided_R.values)]
    say(f"  {'指標':28} {'corr(adv) P':>12} {'AUC(PF良)':>10} {'corr(,rmse_uk)':>14} {'corr(,rmse_pf)':>14}")
    for nm, x in feats:
        m = np.isfinite(x)
        say(f"  {nm:28} {pe(x[m], w.adv.values[m]):>+12.3f} {auc(x[m], pf_better[m]):>10.3f} "
            f"{pe(x[m], w.rmse_uk.values[m]):>+14.3f} {pe(x[m], w.rmse_pf.values[m]):>+14.3f}")
    say("  → R は corr(,rmse_uk)>0(=UKが弱い所を当てる, exp055)。だが corr(,rmse_pf) も同符号なら"
        " 『UK弱い所でPFも弱い』=ゲート無効。adv を当てる力(corr_adv/AUC)が本質。")

    # per-point(井内demean=真のper-point信号か)
    say("\n  per-point(378万点): adv_pt=aeuk−aepf(>0=PF良)。R が点別に当てるか + 井内demean")
    sub = np.random.default_rng(0).choice(N, size=min(800_000, N), replace=False)
    adv_pt = aeuk - aepf
    gpt = D["well"]
    df = pd.DataFrame({"w": gpt, "R": R, "disag": disag, "seed": seed, "adv": adv_pt})
    g = df.groupby("w")
    for c in ("R", "disag", "seed", "adv"):
        df[c + "_dm"] = df[c].values - g[c].transform("mean").values
    d = df.iloc[sub]
    for nm, raw, dm in (("R", "R", "R_dm"), ("disagree|uk−pf|", "disag", "disag_dm"),
                        ("seed_std", "seed", "seed_dm")):
        say(f"   {nm:16} corr(生,adv)={pe(d[raw], d['adv']):+.3f}  "
            f"corr(井内demean)={pe(d[dm], d['adv_dm']):+.3f}  "
            f"AUC(PF良)={auc(d[raw].values, (d['adv'].values>0).astype(int)):.3f}")

    # ============================================================ PART C 実現可能性(honest)
    say("\n【C】R ゲートは fixed blend を honest に超えるか(typewell群 holdout)")
    grp_w = w["typewell_group"].values
    grp_pt = grp_w[idx_well]                       # 点別グループ
    gids = sorted(set(grp_w[~pd.isna(grp_w)].tolist()))
    Aids = set(gids[::2]); Bids = set(gids[1::2])
    mA = np.array([gg in Aids for gg in grp_pt]); mB = ~mA & np.array([gg in Bids for gg in grp_pt])

    def blend_pool(uk, pf, t, w_uk, mask):
        e = (w_uk * uk + (1 - w_uk) * pf - t)[mask]
        return float(np.sqrt(np.mean(e ** 2)))

    def fit_fixed(tr):
        ws = np.linspace(0, 1, 51)
        return ws[int(np.argmin([blend_pool(uk, pf, t, wi, tr) for wi in ws]))]

    def zfn(f, tr):
        mu, sdv = f[tr].mean(), f[tr].std() + 1e-9
        return (f - mu) / sdv

    def fit_gate(feat_list, tr):
        # w_i = clip(w0 + Σ beta_k z(feat_k), 0,1)。粗グリッド(honest=train上で最小化)
        zs = [zfn(f, tr) for f in feat_list]
        w0g = np.linspace(0, 1, 11); bg = np.linspace(-0.6, 0.6, 13)
        best = (1e9, None)
        if len(feat_list) == 1:
            for w0 in w0g:
                for b in bg:
                    wi = np.clip(w0 + b * zs[0], 0, 1)
                    v = blend_pool(uk, pf, t, wi, tr)
                    if v < best[0]:
                        best = (v, (w0, [b]))
        else:
            bg2 = np.linspace(-0.6, 0.6, 9)
            for w0 in w0g:
                for b1 in bg2:
                    for b2 in bg2:
                        wi = np.clip(w0 + b1 * zs[0] + b2 * zs[1], 0, 1)
                        v = blend_pool(uk, pf, t, wi, tr)
                        if v < best[0]:
                            best = (v, (w0, [b1, b2]))
        return best[1], zs

    gates = {"R": [R], "disagree": [disag], "seed_std": [seed],
             "R+disagree": [R, disag]}
    say(f"  {'fold':6} {'fixed-w':>9} " + " ".join(f"{g:>11}" for g in gates) + "   (test pooled, Δ vs fixed)")
    res = {g: [] for g in gates}; resfix = []
    for nm, tr, te in (("A→B", mA, mB), ("B→A", mB, mA)):
        wfix = fit_fixed(tr); pfix = blend_pool(uk, pf, t, wfix, te); resfix.append(pfix)
        row = f"  {nm:6} {pfix:>9.4f} "
        for gname, fl in gates.items():
            (w0, betas), zs = fit_gate(fl, tr)
            wi = np.clip(w0 + sum(b * z for b, z in zip(betas, zs)), 0, 1)
            pg = blend_pool(uk, pf, t, wi, te); res[gname].append(pg)
            row += f"{pg:>+11.4f}"
        say(row)
    say("  Δ(gate − fixed-w) 平均:")
    for gname in gates:
        dlt = np.mean([res[gname][i] - resfix[i] for i in range(2)])
        say(f"    {gname:14}: {dlt:+.4f}  {'✓改善' if dlt<-1e-4 else '✗非改善'}")
    say("  ★R+disagree が disagree 単独と同等なら『R は整合性に何も足さない』(=exp041 と一致)")

    _figs(w, uw, R, disag, seed, aeuk, aepf, adv_pt, p_uk, p_pf, p_flat, p_blend, p_oraclewell, p_oraclept)
    (HERE / "exp056_report.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\n[done] exp056_report.txt + fig1..fig5")


def _figs(w, uw, R, disag, seed, aeuk, aepf, adv_pt, p_uk, p_pf, p_flat, p_blend, p_ow, p_op):
    # fig1: complementarity scatter
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(w.rmse_uk, w.rmse_pf, s=14, c=w.mean_R, cmap="viridis", alpha=.7)
    lim = [0, np.nanpercentile(np.r_[w.rmse_uk, w.rmse_pf], 99)]
    ax.plot(lim, lim, "k--", lw=1, label="UK=PF")
    ax.set(xlim=lim, ylim=lim, xlabel="井 rmse UK(offset-KNN)", ylabel="井 rmse PF",
           title=f"exp056-A: UK と PF の補完性\ncorr={np.corrcoef(w.rmse_uk, w.rmse_pf)[0,1]:+.2f}(低=独立=補完的) 色=外挿度R")
    fig.colorbar(sc, ax=ax, label="mean R(外挿度)"); ax.legend()
    fig.tight_layout(); fig.savefig(HERE / "fig1_complementarity.png", dpi=120); plt.close(fig)

    # fig2: pooled ladder
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = ["flat", "PF", "UK", "best blend", "oracle井別", "oracle点別"]
    vals = [p_flat, p_pf, p_uk, p_blend, p_ow, p_op]
    cols = ["gray", "tab:orange", "tab:blue", "tab:green", "tab:red", "darkred"]
    ax.barh(names[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v:.2f}", va="center")
    ax.set(xlabel="pooled RMSE (ft)", title="exp056-A: 補完性の余地(oracleヘッドルーム)")
    fig.tight_layout(); fig.savefig(HERE / "fig2_pooled_ladder.png", dpi=120); plt.close(fig)

    # fig3: gate 判別力 |AUC-0.5|(方向に依らず比較; 注釈で どちら有利かを表示)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    pf_b = (w.adv > 0).astype(int).values
    items = [("R(ベクトル和)", w.mean_R.values), ("h(凸包距離)", w.mean_h.values),
             ("gap(角ギャップ)", w.mean_gap.values), ("disagree_rms", w.disagree_rms.values),
             ("|sel_uk_corr|", np.abs(w.sel_uk_corr.values)), ("seed_std", w.mean_seed.values)]
    def _auc(x):
        m = np.isfinite(x)
        o = np.argsort(x[m]); r = np.empty(m.sum()); r[o] = np.arange(1, m.sum() + 1)
        lab = pf_b[m]; npos = lab.sum(); nneg = len(lab) - npos
        return (r[lab == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg) if npos and nneg else .5
    aucs = [_auc(x) for _, x in items]
    strength = [abs(a - .5) for a in aucs]
    cols = ["tab:purple" if i < 3 else "tab:gray" for i in range(len(items))]
    bars = ax.bar([n for n, _ in items], strength, color=cols)
    for i, (a, s) in enumerate(zip(aucs, strength)):
        favor = "PF寄" if a > .5 else "UK寄"
        ax.text(i, s, f"AUC={a:.3f}\n({favor})", ha="center", va="bottom", fontsize=8)
    ax.set(ylabel="ゲート判別力 |AUC − 0.5|", ylim=[0, max(strength) + .04],
           title="exp056-B: 『UK と PF どちらが良いか』を当てるゲート力\n"
                 "外挿度系 R/h/gap(紫)はほぼ無力 vs PF不確実 seed_std・整合性 sel_uk_corr(灰)が判別")
    plt.xticks(rotation=18, ha="right")
    fig.tight_layout(); fig.savefig(HERE / "fig3_gate_auc.png", dpi=120); plt.close(fig)

    # fig4: R vs adv(per-well)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(w.mean_R, w.adv, s=14, alpha=.5, color="tab:purple")
    ax.axhline(0, color="k", lw=.8)
    ax.set(xlabel="井 mean R(外挿度)", ylabel="adv = rmse_uk − rmse_pf  (>0 = PFが良い)",
           title=f"exp056-B: 外挿度 R は PF優位を当てるか\ncorr={np.corrcoef(w.mean_R, w.adv)[0,1]:+.2f}")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig4_R_vs_adv.png", dpi=120); plt.close(fig)

    # fig5: UK と PF の弱さ軸(R vs seed_std, 色=どちらが良い)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(w.mean_R, w.mean_seed, s=16, c=np.sign(w.adv), cmap="coolwarm", alpha=.7)
    ax.set(xlabel="mean R(UKの弱さ軸=外挿度)", ylabel="mean seed_std(PFの弱さ軸=不安定)",
           title="exp056: 2つの弱さ軸は直交\n色 赤=PF良 / 青=UK良(右下=R高&seed低→PF有利のはず)")
    fig.colorbar(sc, ax=ax, label="sign(adv): +1=PF良")
    fig.tight_layout(); fig.savefig(HERE / "fig5_two_axes.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()

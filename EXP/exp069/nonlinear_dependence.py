"""
exp069 — 単一特徴の説明力を『非線形』指標(相互情報量 MI / MIC 近似)で再検証。

動機(ユーザー指摘): exp066-068 の単一特徴の説明力は主に R²(=Pearson 相関²)で測っており、
これは *線形*(MIC含め非単調)関係しか捉えない。GR に *非線形* の関係が隠れているかもしれないので
MI・MIC など model-free な指標でも見るべき。

検証する関係: GR系特徴 vs 幾何系特徴 が WHICH(=ΔTVT, PS基準)/ WHEN(=|ΔTVT_W|)とどれだけ
依存するか。各特徴について:
  ・|Pearson|(線形) ・|Spearman|(単調) ・MI(kNN, 任意の依存) ・MIC近似(等頻度グリッド探索, 任意の関係)
MI/MIC は **permutation null(目的変数シャッフル)** を引いて noise floor 上の超過分で評価(MI 推定は正バイアス)。

注: exp066-Part3/068 の GBDT アブレーション(非線形学習器)でも GR→WHICH≈0 を確認済。本 exp は
model-free 単一特徴指標で独立に裏取りする。

出力: fig_nl_dependence.png / fig_nl_validation.png / metrics_nonlinear.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp068"))
import geo_common as G  # noqa  (formation label / smooth_gr)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp066"))
import loader

HERE = os.path.dirname(os.path.abspath(__file__))


# ───────── 非線形依存の指標 ─────────
def mic_approx(x, y, B_exp=0.6):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]; n = len(x)
    if n < 50 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return np.nan
    B = max(4, int(n ** B_exp)); best = 0.0
    for nx in range(2, 11):
        for ny in range(2, 11):
            if nx * ny > B:
                continue
            xb = np.clip(np.searchsorted(np.quantile(x, np.linspace(0, 1, nx + 1))[1:-1], x), 0, nx - 1)
            yb = np.clip(np.searchsorted(np.quantile(y, np.linspace(0, 1, ny + 1))[1:-1], y), 0, ny - 1)
            c = np.zeros((nx, ny)); np.add.at(c, (xb, yb), 1.0); c /= c.sum()
            px = c.sum(1, keepdims=True); py = c.sum(0, keepdims=True); nz = c > 0
            mi = np.sum(c[nz] * np.log2(c[nz] / (px @ py)[nz]))
            best = max(best, mi / np.log2(min(nx, ny)))
    return best


def all_measures(x, y, rng, n_perm=5):
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 200 or np.std(x) < 1e-9:
        return dict(pearson=np.nan, spearman=np.nan, MI=np.nan, MI_null=np.nan,
                    MIC=np.nan, MIC_null=np.nan)
    r = abs(np.corrcoef(x, y)[0, 1])
    sp = abs(spearmanr(x, y)[0])
    mi = mutual_info_regression(x.reshape(-1, 1), y, random_state=0, n_neighbors=5)[0]
    mn = np.mean([mutual_info_regression(x.reshape(-1, 1), rng.permutation(y), random_state=0, n_neighbors=5)[0]
                  for _ in range(n_perm)])
    mic = mic_approx(x, y)
    micn = np.mean([mic_approx(x, rng.permutation(y)) for _ in range(3)])
    return dict(pearson=r, spearman=sp, MI=mi, MI_null=mn, MIC=mic, MIC_null=micn)


# ───────── 特徴量ビルド ─────────
def build(wells, per_well=320, W=64):
    Xc, Yc, Rc, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::4]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx]); Wd.append(np.full(len(idx), wi))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); Wd = np.concatenate(Wd)
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)
    # 地層別 GR 統計(層内正規化用)
    by = {fi: [] for fi in range(len(G.FORMS))}
    for w in wells:
        lab = G.formation_label(w); s = G.smooth_gr(w); ok = np.isfinite(s)
        for fi in range(len(G.FORMS)):
            mm = ok & (lab == fi)
            if mm.sum():
                by[fi].append(s[mm])
    fmed = {fi: (np.median(np.concatenate(v)) if v else 80.0) for fi, v in by.items()}
    fiqr = {fi: (max(1.0, np.subtract(*np.percentile(np.concatenate(v), [75, 25]))) if v else 30.0) for fi, v in by.items()}

    rows = []; t0 = time.time()
    rng = np.random.RandomState(0)
    for wi, w in enumerate(wells):
        s = G.smooth_gr(w); lab = G.formation_label(w); n = len(w["md"]); ev = w["eval_mask"]
        ii = np.where(ev & np.isfinite(s))[0]
        if len(ii) < 20:
            continue
        idx = rng.choice(ii, min(per_well, len(ii)), replace=False)
        last_ti = w["last_ti"]; psi = np.where(w["ps_mask"])[0][-1]
        zps = w["ps_Z"]

        def dG(Wd_):
            a = np.full(n, np.nan)
            if n > Wd_:
                a[Wd_:] = s[Wd_:] - s[:-Wd_]
            return a[idx]
        # 幾何: 近傍 Rsurf 内挿 PS基準ドリフト (= exp067 geometry; ΔRsurf_nbr − Δz)
        _, nbi = ct.query(cent[wi], k=26); nbrs = [j for j in np.atleast_1d(nbi) if j != wi][:24]
        selc = np.isin(Wd, np.array(nbrs)); nx, ny, nr = Xc[selc], Yc[selc], Rc[selc]
        if len(nx) >= 30:
            tl = cKDTree(np.c_[nx, ny]); mm = min(40, len(nx))
            qd, qj = tl.query(np.c_[w["X"][idx], w["Y"][idx]], k=mm)
            ws = np.exp(-0.5 * (qd / 600.) ** 2); Rq = np.sum(ws * nr[qj], 1) / (np.sum(ws, 1) + 1e-9)
            pd0, pj0 = tl.query([w["ps_X"], w["ps_Y"]], k=mm); ws0 = np.exp(-0.5 * (pd0 / 600.) ** 2)
            Rps = np.sum(ws0 * nr[pj0]) / (np.sum(ws0) + 1e-9)
            sdrift = np.clip((Rq - Rps) - (w["Z"][idx] - zps), -60, 60)
        else:
            sdrift = np.zeros(len(idx))
        labi = lab[idx]
        gr_formnorm = (s[idx] - np.array([fmed[l] for l in labi])) / np.array([fiqr[l] for l in labi])
        wmed = np.nanmedian(s[ev]); wiqr = max(1.0, np.subtract(*np.nanpercentile(s[ev], [75, 25])))
        absdt = np.full(n, np.nan)
        if n > W:
            absdt[W:] = np.abs(w["tvt"][W:] - w["tvt"][:-W])
        rows.append(pd.DataFrame(dict(
            # GR 系
            gr=s[idx], dgr32=dG(32), absdgr32=np.abs(dG(32)), absdgr128=np.abs(dG(128)),
            gr_wnorm=(s[idx] - wmed) / wiqr, gr_formnorm=gr_formnorm,
            # 幾何系
            geom_drift=sdrift,
            along=(np.c_[w["X"][idx] - w["ps_X"], w["Y"][idx] - w["ps_Y"]] @ _dhat(wells)),
            dz=w["Z"][idx] - zps,
            lab=labi.astype(float),
            # 目的
            y_which=w["tvt"][idx] - last_ti, y_when=absdt[idx],
        )))
        if (wi + 1) % 200 == 0:
            print(f"  build {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")
    return pd.concat(rows, ignore_index=True)


_DHAT = None
def _dhat(wells):
    global _DHAT
    if _DHAT is None:
        X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells]); R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
        ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
        A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
        cf, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
        import math
        _DHAT = np.array([cf[0], cf[1]]) / math.hypot(cf[0], cf[1])
    return _DHAT


GR_FEATS = ["gr", "dgr32", "absdgr32", "absdgr128", "gr_wnorm", "gr_formnorm"]
GEOM_FEATS = ["geom_drift", "along", "dz", "lab"]
LABELS = {"gr": "GR値", "dgr32": "ΔGR(32ft)", "absdgr32": "|ΔGR|(32)", "absdgr128": "|ΔGR|(128)",
          "gr_wnorm": "GR井内正規化", "gr_formnorm": "GR層内正規化", "geom_drift": "幾何:構造ドリフト",
          "along": "幾何:along-dip変位", "dz": "幾何:ビットΔz", "lab": "地層ラベル"}


def main():
    wells = loader.load_cached()
    print("=== exp069: non-linear dependence (MI/MIC) re-examination ===")
    df = build(wells)
    print(f"  {len(df)} pts")
    # 共通サブサンプル(MI/MIC 用)
    rng = np.random.RandomState(7)
    for target in ["y_which", "y_when"]:
        sub = df[np.isfinite(df[target])]
        if len(sub) > 40000:
            sub = sub.iloc[rng.choice(len(sub), 40000, replace=False)]
        out = []
        for f in GR_FEATS + GEOM_FEATS:
            d = all_measures(sub[f].values, sub[target].values, np.random.RandomState(1))
            d["feature"] = f; d["target"] = target
            d["MI_excess"] = d["MI"] - d["MI_null"]; d["MIC_excess"] = d["MIC"] - d["MIC_null"]
            d["R2"] = d["pearson"] ** 2
            out.append(d)
        res = pd.DataFrame(out)
        res.to_csv(os.path.join(HERE, f"metrics_nonlinear_{target}.csv"), index=False)
        print(f"\n=== target={target} ===")
        print(res[["feature", "pearson", "spearman", "MI_excess", "MIC", "MIC_null"]].round(3).to_string(index=False))

    # ── 図1: WHICH(上段)/ WHEN(下段) × R²・MI・MIC ──
    from matplotlib.patches import Patch
    cols = ["#d62728"] * len(GR_FEATS) + ["#1f77b4"] * len(GEOM_FEATS)
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    for ri, (target, ttl) in enumerate([("y_which", "WHICH(ΔTVT, レベル)"), ("y_when", "WHEN(|ΔTVT|, 移動の大きさ)")]):
        res = pd.read_csv(os.path.join(HERE, f"metrics_nonlinear_{target}.csv")).set_index("feature").loc[GR_FEATS + GEOM_FEATS].reset_index()
        x = np.arange(len(res)); names = [LABELS[f] for f in res["feature"]]
        for ci, (col, lab, ttl2) in enumerate([("R2", "R² = Pearson² [%](線形)", "線形 R²"),
                                               ("MI_excess", "MI − null [nats]", "相互情報量 MI(非線形含む)"),
                                               ("MIC", "MIC [0-1]", "MIC 近似(非線形含む)")]):
            a = axes[ri, ci]
            vals = res[col] * (100 if col == "R2" else 1)
            a.bar(x, vals, color=cols)
            if col == "MIC":
                a.plot(x, res["MIC_null"], "k_", ms=14, label="null floor")
                a.legend(handles=[Patch(color="#d62728", label="GR系"), Patch(color="#1f77b4", label="幾何系")], fontsize=9)
            a.set_xticks(x); a.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
            a.grid(alpha=0.3, axis="y"); a.set_ylabel(lab, fontsize=9)
            a.set_title(f"{ttl}  /  {ttl2}", fontsize=10.5)
    fig.suptitle("非線形指標(MI/MIC)でも検証 — WHICH: GR系は全指標で≈0(非線形の隠れ信号なし, 幾何が支配) / "
                 "WHEN: GR変化は MI/MIC で検出(signed ΔGR は Pearson≈0 でも MIC>0=非線形を捕捉)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(HERE, "fig_nl_dependence.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] -> {p}")

    # ── 図2: 推定器の synthetic 検証(3パネル: 放物線/sin で R²≈0 でも MI/MIC は検出) ──
    n = 8000; rg = np.random.RandomState(0); xv = rg.uniform(-3, 3, n)
    tests = {"線形": xv + rg.normal(0, 1, n), "sin\n(非単調)": np.sin(2 * xv) + rg.normal(0, .3, n),
             "放物線\n(非単調)": xv ** 2 + rg.normal(0, 1, n), "独立": rg.normal(0, 1, n)}
    rv = {k: all_measures(xv, yv, np.random.RandomState(2), n_perm=3) for k, yv in tests.items()}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    lab = list(tests.keys()); xx = np.arange(len(lab))
    for ci, (key, ttl) in enumerate([("R2lin", "(a) 線形 R²"), ("MIe", "(b) MI − null"), ("MICe", "(c) MIC − null")]):
        if key == "R2lin":
            v = [rv[k]["pearson"] ** 2 for k in lab]
        elif key == "MIe":
            v = [max(0, rv[k]["MI"] - rv[k]["MI_null"]) for k in lab]
        else:
            v = [max(0, rv[k]["MIC"] - rv[k]["MIC_null"]) for k in lab]
        ax[ci].bar(xx, v, color=["#1f77b4", "#ff7f0e", "#d62728", "#999"])
        ax[ci].set_xticks(xx); ax[ci].set_xticklabels(lab, fontsize=9); ax[ci].set_title(ttl, fontsize=11)
        ax[ci].grid(alpha=0.3, axis="y")
    fig.suptitle("推定器の妥当性: 放物線・sin は線形 R²≈0 だが MI/MIC は強く検出 / 独立は全指標で 0", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p2 = os.path.join(HERE, "fig_nl_validation.png"); fig.savefig(p2, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[fig2] -> {p2}")
    print("done")


if __name__ == "__main__":
    main()

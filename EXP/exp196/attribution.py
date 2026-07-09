"""exp196: なぜ exp195(K16 spline + kernel-kNN 脱投影ドリフト場)は exp117 UK を
honest CV で -0.85ft 上回るのか。機序を実証で切り分ける。

前提(両者のコードから確定):
  exp117 UK も exp195 も (a)PS で anchor / (b)ドリフトを前方予測 / (c)距離で persistence へ減衰。
  → 差は「ドリフト形状の推定方法」だけ。
     UK   : 近傍4井の絶対 FORM 面(ANCC..BUDA)を等方クリギング→TVT=-Z+面→面の空間勾配がドリフト。
     exp195: 近傍井の実測 TVT ドリフトを heading で脱投影した「ディップ率場」を直接 kNN 内挿。

本スクリプト:
  (1) exp195 を部品ごとに ablation して各部品の寄与(honest 773 pooled RMSE)を測る。
  (2) exp195 と UK の honest OOF を同一 773 井・同一評価点で整列し、
      「PS からの距離」「ドナー距離」別に RMSE を分解=UK がどこで負けるかを可視化。
出力: attribution_results.csv / fig_attribution.png / コンソール表
"""
from __future__ import annotations
import glob, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
import group_uk as guk  # UK core(exp117)

TRAIN = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
THETA0 = 118.4
KAPPA_REGIMES = [0.0, 1000.0, 1500.0, 2000.0]
KBINS5 = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]


# ============================================================ exp195 parametrized
def _seg_geom(X, Y, s, n, K):
    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2)); proj = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        az = np.degrees(np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])) % 360
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(np.radians(az - THETA0))
    return segid, mid, proj


def _knn(field, own, mid, K, KNN_K, KNN_H, min_dist):
    keep = field[:, 3] != own
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    Dh = np.empty(K); dd = np.empty(K)
    for j in range(K):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        kk = min(KNN_K, len(cand) - 1)
        sel = cand[np.argpartition(d2[cand], kk)[:KNN_K]]
        w = np.exp(np.maximum(-d2[sel] / (2 * KNN_H ** 2), -700))
        Dh[j] = np.sum(w * fD[sel]) / np.sum(w)
        dd[j] = np.sqrt(np.median(d2[sel]))
    return Dh, dd


def _load_train(K):
    train = []
    for i, fp in enumerate(TRAIN):
        w = pd.read_csv(fp, usecols=["X", "Y", "Z", "TVT", "TVT_input"])
        X, Y, Z = w.X.to_numpy(), w.Y.to_numpy(), w.Z.to_numpy()
        tvt, ti = w.TVT.to_numpy(), w.TVT_input.to_numpy()
        s = int(np.where(np.isfinite(ti))[0].max())
        ndz = -np.diff(Z)[s:]; n = len(ndz)
        U = np.cumsum(ndz); R0 = tvt[s + 1:] - tvt[s]
        t = np.arange(1, n + 1.0); edges = np.linspace(0, n, K + 1)
        phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])
        c = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]
        segid, mid, proj = _seg_geom(X, Y, s, n, K)
        # 評価点メタ: PS からの水平距離 / row(ft)
        hdist = np.hypot(X[s + 1:] - X[s], Y[s + 1:] - Y[s])
        train.append(dict(wi=i, ndz=ndz, R0=R0, c=c, segid=segid, mid=mid, proj=proj,
                          n=n, hdist=hdist, well=os.path.basename(fp).split("__")[0]))
    return train


def run195(K=16, KNN_K=15, KNN_H=500.0, deproject=True, kappa_nbins=5, gate=0.35,
           force_kappa=None, want_oof=False):
    train = _load_train(K)
    fmin = 0.3
    if deproject:
        field = np.array([(wd["mid"][j, 0], wd["mid"][j, 1], wd["c"][j] / wd["proj"][j], wd["wi"])
                          for wd in train for j in range(K) if abs(wd["proj"][j]) > fmin])
    else:
        field = np.array([(wd["mid"][j, 0], wd["mid"][j, 1], wd["c"][j], wd["wi"])
                          for wd in train for j in range(K) if abs(wd["proj"][j]) > fmin])
    KB = [0.0, 1e18] if kappa_nbins == 1 else KBINS5
    NBIN = len(KB) - 1
    A_full = np.zeros((NBIN, NBIN)); y_full = np.zeros(NBIN); per = []
    for wd in train:
        A_w = np.zeros((NBIN, NBIN)); y_w = np.zeros(NBIN); g_pred = dd_pred = None
        for R in KAPPA_REGIMES:
            Dh, dd = _knn(field, wd["wi"], wd["mid"], K, KNN_K, KNN_H, R)
            c_hat = (Dh * wd["proj"]) if deproject else Dh
            g = wd["ndz"] + c_hat[wd["segid"]]
            g = np.where(np.abs(wd["proj"][wd["segid"]]) < gate, 0.0, g)
            bstep = np.digitize(dd, KB[1:-1])[wd["segid"]]
            G = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(NBIN)])
            A_w += G.T @ G; y_w += G.T @ wd["R0"]
            if R == 0.0:
                g_pred, dd_pred = g, dd
        A_full += A_w; y_full += y_w
        per.append((wd, A_w, y_w, g_pred, dd_pred))

    def _solve(A, y):
        try:
            return np.linalg.solve(A, y)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, y, rcond=None)[0]

    kg = _solve(A_full, y_full)
    errs, R0s, dds, hds, wells, rows = [], [], [], [], [], []
    for wd, A_w, y_w, g_pred, dd_pred in per:
        kap = _solve(A_full - A_w, y_full - y_w)
        if force_kappa is not None:
            kap = np.full(NBIN, force_kappa)
        binid = np.digitize(dd_pred, KB[1:-1])
        pred = np.cumsum(kap[binid][wd["segid"]] * g_pred)
        errs.append(pred - wd["R0"]); R0s.append(wd["R0"])
        dds.append(dd_pred[wd["segid"]]); hds.append(wd["hdist"])
        wells.append(np.full(wd["n"], wd["well"])); rows.append(np.arange(1, wd["n"] + 1))
    e = np.concatenate(errs)
    pooled = float(np.sqrt(np.mean(e ** 2)))
    if not want_oof:
        return pooled
    return dict(pooled=pooled, err=e, R0=np.concatenate(R0s), donor=np.concatenate(dds),
                hdist=np.concatenate(hds), well=np.concatenate(wells), row=np.concatenate(rows))


# ============================================================ UK OOF (exp117)
def run_uk_oof():
    print("[UK] build reference/variogram/groups ...", flush=True)
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    sp = dict(name="augment_k4_a1", mode="augment", k=4, n_aug=1)  # exp117 canonical(10.6217)
    errs, wells, rows = [], [], []
    t0 = time.time()
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        out = guk.predict_well_grp(df, w, ref, cloud, vgm, sp)
        if out is None:
            continue
        pred, anchor, kn = out; ev = ~kn
        true = df.TVT.values[ev]
        errs.append(pred[ev] - true)
        wells.append(np.full(ev.sum(), w)); rows.append(np.arange(1, ev.sum() + 1))
        if (i + 1) % 200 == 0:
            print(f"  UK {i+1}/{len(TRAIN)}  ({time.time()-t0:.0f}s)", flush=True)
    e = np.concatenate(errs)
    pooled = float(np.sqrt(np.mean(e ** 2)))
    return dict(pooled=pooled, err=e, well=np.concatenate(wells), row=np.concatenate(rows))


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


# ============================================================ main
def main():
    t0 = time.time()
    print("=" * 70)
    print("PART 1: exp195 部品 ablation (honest 773 pooled RMSE)")
    print("=" * 70)
    ablations = [
        ("base (K16,k15,h500,deproj,κ5bin)", dict()),
        ("-- 脱投影OFF (生ドリフト率を等方内挿)", dict(deproject=False)),
        ("-- κ=1 (収縮なし=生の運動そのまま)", dict(force_kappa=1.0)),
        ("-- κ 単一bin (距離適応なし)", dict(kappa_nbins=1)),
        ("-- gate OFF (直交セグ flat 化なし)", dict(gate=0.0)),
        ("-- K=4 spline (粗い形状)", dict(K=4)),
        ("-- K=8 spline", dict(K=8)),
        ("-- K=32 spline (細かい形状)", dict(K=32)),
        ("-- k=4 donors (近傍数少)", dict(KNN_K=4)),
        ("-- k=50 donors (近傍数多)", dict(KNN_K=50)),
        ("-- h=250 (狭帯域)", dict(KNN_H=250.0)),
        ("-- h=1500 (広帯域)", dict(KNN_H=1500.0)),
    ]
    base = None; rows_out = []
    for name, kw in ablations:
        p = run195(**kw)
        if base is None:
            base = p
        d = p - base
        rows_out.append(dict(variant=name, pooled=round(p, 4), delta_vs_base=round(d, 4)))
        print(f"  {name:42s} pooled={p:.4f}   Δ={d:+.4f}   ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows_out).to_csv(HERE / "attribution_results.csv", index=False)

    print("\n" + "=" * 70)
    print("PART 2: exp195 vs UK OOF 分解 (同一773井・同一評価点)")
    print("=" * 70)
    o195 = run195(want_oof=True)
    uk = run_uk_oof()
    print(f"\n  exp195 pooled = {o195['pooled']:.4f}   (検算 9.7766)")
    print(f"  exp117 UK pooled = {uk['pooled']:.4f}   (検算 ~10.62)")

    # 整列: (well,row) キーで UK 誤差を exp195 順へ
    key195 = np.char.add(np.char.add(o195["well"].astype(str), "_"), o195["row"].astype(str))
    keyuk = np.char.add(np.char.add(uk["well"].astype(str), "_"), uk["row"].astype(str))
    idx = pd.Series(np.arange(len(keyuk)), index=keyuk)
    common = pd.Index(key195).intersection(pd.Index(keyuk))
    pos_uk = idx.reindex(key195).to_numpy()
    ok = ~np.isnan(pos_uk)
    pos_uk_ok = pos_uk[ok].astype(int)
    e195 = o195["err"][ok]; euk = uk["err"][pos_uk_ok]
    donor = o195["donor"][ok]; hd = o195["hdist"][ok]; rw = o195["row"][ok]
    print(f"  整列できた評価点: {ok.sum()}/{len(key195)} (exp195基準)")
    print(f"  整列後 pooled: exp195={rmse(e195):.4f}  UK={rmse(euk):.4f}  差={rmse(euk)-rmse(e195):+.4f}")

    def strat(x, edges, label):
        print(f"\n  [{label}別 RMSE]  exp195 / UK / 差(UK-195)")
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() < 500:
                continue
            r1, r2 = rmse(e195[m]), rmse(euk[m])
            print(f"    {lo:>6.0f}..{hi:<7.0f}  n={m.sum():>8d}   {r1:6.3f} / {r2:6.3f} / {r2-r1:+.3f}")
            rows.append((f"{int(lo)}-{int(hi) if hi<1e9 else 'inf'}", m.sum(), r1, r2))
        return rows

    ps_rows = strat(rw, [0, 100, 250, 500, 1000, 2000, 4000, 1e18], "PSからのMD距離(ft)")
    dn_rows = strat(donor, [0, 500, 750, 1000, 1500, 2500, 1e18], "ドナー距離(ft)")

    # per-well 勝敗
    dfw = pd.DataFrame({"well": o195["well"][ok], "e195": e195, "euk": euk})
    g = dfw.groupby("well").apply(lambda d: pd.Series(
        dict(r195=rmse(d.e195), ruk=rmse(d.euk))), include_groups=False)
    win195 = int((g.r195 < g.ruk).sum())
    print(f"\n  per-well: exp195 勝ち {win195}/{len(g)} ({100*win195/len(g):.0f}%)  "
          f"median r195={g.r195.median():.3f} ruk={g.ruk.median():.3f}")
    print(f"  per-well 誤差相関 corr(r195,ruk)={g.r195.corr(g.ruk):.3f}")

    _plot(rows_out, base, e195, euk, donor, rw, ps_rows, dn_rows, g)
    print(f"\n[done] {time.time()-t0:.0f}s")


def _plot(ablation_rows, base, e195, euk, donor, rw, ps_rows, dn_rows, g):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    # (1) ablation Δ
    names = [r["variant"].replace("-- ", "") for r in ablation_rows[1:]]
    deltas = [r["delta_vs_base"] for r in ablation_rows[1:]]
    cols = ["#d62728" if d > 0.15 else ("#ff9896" if d > 0.02 else "#aaa") for d in deltas]
    ax[0, 0].barh(range(len(names)), deltas, color=cols)
    ax[0, 0].set_yticks(range(len(names))); ax[0, 0].set_yticklabels(names, fontsize=8)
    ax[0, 0].invert_yaxis(); ax[0, 0].axvline(0, color="k", lw=0.8)
    ax[0, 0].set_title(f"exp195 部品を外した時の悪化量 Δ (base={base:.3f}ft)\n右=その部品が効いている")
    ax[0, 0].set_xlabel("Δ pooled RMSE (ft, +=悪化)")

    # (2) RMSE vs PS距離
    lbls = [r[0] for r in ps_rows]; r1 = [r[2] for r in ps_rows]; r2 = [r[3] for r in ps_rows]
    x = np.arange(len(lbls))
    ax[0, 1].plot(x, r1, "o-", color="#d62728", label="exp195 K16-kNN")
    ax[0, 1].plot(x, r2, "s-", color="#1f77b4", label="exp117 UK")
    ax[0, 1].set_xticks(x); ax[0, 1].set_xticklabels(lbls, rotation=30, fontsize=8)
    ax[0, 1].set_title("PSからの距離別 RMSE(両者anchorで0起点→前方積分)")
    ax[0, 1].set_xlabel("PSからのMD距離(ft)"); ax[0, 1].set_ylabel("RMSE(ft)"); ax[0, 1].legend()

    # (3) RMSE vs ドナー距離
    lbls = [r[0] for r in dn_rows]; r1 = [r[2] for r in dn_rows]; r2 = [r[3] for r in dn_rows]
    x = np.arange(len(lbls))
    ax[1, 0].plot(x, r1, "o-", color="#d62728", label="exp195 K16-kNN")
    ax[1, 0].plot(x, r2, "s-", color="#1f77b4", label="exp117 UK")
    ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(lbls, rotation=30, fontsize=8)
    ax[1, 0].set_title("ドナー距離別 RMSE")
    ax[1, 0].set_xlabel("ドナー距離(ft)"); ax[1, 0].set_ylabel("RMSE(ft)"); ax[1, 0].legend()

    # (4) per-well 散布
    ax[1, 1].scatter(g.ruk, g.r195, s=8, alpha=0.4, color="#1f77b4")
    lim = min(40, np.percentile(g.ruk, 99))
    ax[1, 1].plot([0, lim], [0, lim], "k--", lw=1)
    ax[1, 1].set_xlim(0, lim); ax[1, 1].set_ylim(0, lim)
    ax[1, 1].set_title("per-well RMSE: 対角線下=exp195勝ち")
    ax[1, 1].set_xlabel("exp117 UK per-well RMSE"); ax[1, 1].set_ylabel("exp195 per-well RMSE")

    fig.suptitle("exp196: なぜ exp195(K16-kNN)は exp117 UK を上回るか — 機序分解", fontsize=14)
    fig.tight_layout()
    fig.savefig(HERE / "fig_attribution.png", dpi=120)
    print(f"[plot] {HERE / 'fig_attribution.png'}")


if __name__ == "__main__":
    main()

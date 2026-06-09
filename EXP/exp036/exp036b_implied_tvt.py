"""
exp036b — 2つの主張を実数で検証する。

主張1: 生 gr_mismatch でなく「符号修正」した量を入力にすると、井間で符号が一貫し、
       低容量(線形)モデルでも残差を削れる(床 −0.08 → 天井 −0.21 側へ)。
       機構: raw_mismatch = gr_obs − typewell_GR(lin2_abs) ≈ slope·(TVT_true − lin2_abs) = slope·e_lin2。
       slope=局所 typewell-GR 勾配の符号が井ごとに反転 → corr が 50/50。
       sign(slope)·raw_mismatch ≈ |slope|·e_lin2 → 符号一貫(常に正相関)。
       raw_mismatch/slope ≈ e_lin2(ft 単位の implied-TVT 補正)だが flat-GR で発散。

主張2: 有効メモリ長 100–200ft。MA 窓を広げると corr が伸びる(=長距離受容野に価値)。
       偽相関でないことを「井内循環シフト負の対照」で確認し、受容野幅 vs leak-free RMSE を測る。

全特徴は本番テスト合法(typewell・観測GR・予測 lin2_abs のみ。真TVTは不使用)。リーク監査は workflow で別途。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  日本語の文字化け防止(CLAUDE.md ルール)
import warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
FEAT = ROOT / "EXP" / "exp035" / "exp035_features.npz"

LIN2_A, LIN2_B = 0.62727, 0.70731
MA_WS = [1, 5, 15, 25, 50, 100, 200, 400]
REP = []


def log(s=""):
    print(s, flush=True)
    REP.append(s)


def centered_ma(x, w):
    if w <= 1:
        return x.copy()
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    half = w // 2
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x.copy()
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def safe_corr(a, b):
    if len(a) < 8:
        return np.nan
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-9 or sb < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def build_features():
    d = np.load(FEAT, allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64)
    uk = d["uk_delta"].astype(np.float64)
    target = d["target"].astype(np.float64)
    gr_z = d["gr_z"].astype(np.float64)
    dgr = d["dgr"].astype(np.float64)
    dz = d["dz_dmd"].astype(np.float64)
    well = d["well"].astype(str)
    group = d["group"].astype(int)
    M = len(target)
    lin2 = LIN2_A * sel + LIN2_B * uk
    e = target - lin2

    order = list(dict.fromkeys(well.tolist()))
    bounds = []
    pos = 0
    for wid in order:
        sz = 0
        j = pos
        while j < M and well[j] == wid:
            sz += 1
            j += 1
        bounds.append((wid, pos, pos + sz))
        pos += sz

    # output feature buffers (lin2-anchored)
    mm_raw = np.zeros(M)        # clip((gr_obs-typGR(lin2_abs))/gs,-6,6)  ← 符号スクランブル
    aslope = np.zeros(M)        # |dGR/dTVT|(lin2_abs) で正規化した confidence
    mm_sgn_hard = np.zeros(M)   # sign(slope)·mm_raw           ← 符号一貫(硬)
    mm_sgn_soft = np.zeros(M)   # (slope/(|slope|+s0))·mm_raw  ← 符号一貫(軟, flat-GRで0)
    idtvt = np.zeros(M)         # clip(raw_mismatch/slope,-30,30)  ← ft単位 implied-TVT

    for k, (wid, a, b) in enumerate(bounds):
        sz = b - a
        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")
        ev = hw["TVT_input"].isna().values
        kn = ~ev
        assert int(ev.sum()) == sz
        last_known = float(hw["TVT_input"].values[kn][-1])

        tw_s = tw.sort_values("TVT")
        tw_tvt = tw_s["TVT"].values.astype(float)
        tw_gr_raw = tw_s["GR"].values.astype(float)
        tw_gr_mean = np.nanmean(tw_gr_raw)
        tw_gr = np.where(np.isfinite(tw_gr_raw), tw_gr_raw, tw_gr_mean)
        # 局所勾配: 軽く平滑化した typewell GR を TVT で微分(0.5ft格子→~3ft窓)
        tw_gr_sm = smooth(tw_gr, 7)
        tw_slope = np.gradient(tw_gr_sm, tw_tvt) if len(tw_tvt) > 3 else np.zeros_like(tw_tvt)

        gr_raw = hw["GR"].values.astype(float)
        gr_interp = (hw["GR"].interpolate(limit_direction="both")
                     .fillna(tw_gr_mean).values.astype(float))
        gk = gr_raw[kn]
        tw_at_k = np.interp(hw["TVT_input"].values[kn], tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(gk - tw_at_k), 10.0, 60.0))

        lin2_abs = last_known + lin2[a:b]
        exp_gr = np.interp(lin2_abs, tw_tvt, tw_gr)
        slope_ev = np.interp(lin2_abs, tw_tvt, tw_slope)
        raw = gr_interp[ev] - exp_gr
        mmr = np.clip(raw / gs, -6, 6)

        s0 = 0.2 * np.median(np.abs(tw_slope)) + 1e-6   # softening scale
        soft = slope_ev / (np.abs(slope_ev) + s0)
        floor = np.sign(slope_ev) * np.maximum(np.abs(slope_ev), 0.5)
        idt = np.clip(raw / np.where(floor == 0, 1e9, floor), -30, 30)

        mm_raw[a:b] = mmr
        aslope[a:b] = np.clip(np.abs(slope_ev) / (np.median(np.abs(tw_slope)) + 1e-6), 0, 5)
        mm_sgn_hard[a:b] = np.sign(slope_ev) * mmr
        mm_sgn_soft[a:b] = soft * mmr
        idtvt[a:b] = idt

        if (k + 1) % 150 == 0:
            log(f"  ...{k+1}/{len(bounds)} wells")

    feats = dict(e=e, mm_raw=mm_raw, aslope=aslope, mm_sgn_hard=mm_sgn_hard,
                 mm_sgn_soft=mm_sgn_soft, idtvt=idtvt, gr_z=gr_z, dgr=dgr, dz=dz,
                 group=group, target=target, lin2=lin2)
    np.savez_compressed(HERE / "exp036b_implied.npz", bounds=np.array(bounds, dtype=object), **feats)
    return feats, bounds


def main():
    npz = HERE / "exp036b_implied.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=True)
        feats = {k: z[k] for k in z.files if k != "bounds"}
        bounds = [(w, int(a), int(b)) for w, a, b in z["bounds"]]
        log(f"[cache] loaded {npz.name}")
    else:
        log("[build] recomputing lin2-anchored mismatch + local typewell-GR slope from raw files ...")
        feats, bounds = build_features()
    e = feats["e"]; M = len(e)

    def pooled(x):
        return float(np.sqrt(np.mean(x ** 2)))
    base = pooled(e)
    log(f"\n=== 基準: lin2 残差 RMSE = {base:.4f} ===\n")

    # =========================================================
    # 主張1a — 符号修正で per-well corr の符号が一貫するか
    # =========================================================
    log("=== 主張1a: 符号スクランブルが直るか (per-well corr の符号分布) ===")
    log(f"  {'feature':>14} | {'signed median':>13} | {'med|corr|':>9} | {'+の井':>6} | {'−の井':>6}")
    for name in ["mm_raw", "mm_sgn_hard", "mm_sgn_soft", "idtvt"]:
        x = feats[name]
        cs = []
        for wid, a, b in bounds:
            if b - a >= 50:
                cs.append(safe_corr(e[a:b], x[a:b]))
        cs = np.array([c for c in cs if np.isfinite(c)])
        log(f"  {name:>14} | {np.median(cs):>+13.3f} | {np.median(np.abs(cs)):>9.3f} | "
            f"{np.mean(cs>0):>6.1%} | {np.mean(cs<0):>6.1%}")
    log("  → mm_raw は ~50/50(符号反転)、mm_sgn_* は + に偏れば符号修正成功\n")

    # =========================================================
    # 主張2 — MA 窓スイープ + 負の対照(井内循環シフト)
    # =========================================================
    log("=== 主張2: 有効メモリ長 (MA窓スイープ + 負の対照) ===")
    log("  corr(e, MA_W(mm_sgn_soft)) : 実 vs 井内 n//2 循環シフト(=平滑度同一・整合のみ破壊)")
    log(f"  {'W(ft)':>6} | {'median(corr)実':>13} | {'med|corr|実':>11} | {'control循環shift':>16}")
    sweep_real, sweep_ctrl = [], []
    x = feats["mm_sgn_soft"]
    for w in MA_WS:
        cr, cc = [], []
        for wid, a, b in bounds:
            n = b - a
            if n < 50:
                continue
            xa = x[a:b]; ea = e[a:b]
            ma = centered_ma(xa, w)
            cr.append(safe_corr(ea, ma))
            xs = np.roll(xa, n // 2)
            cc.append(safe_corr(ea, centered_ma(xs, w)))
        cr = np.array([c for c in cr if np.isfinite(c)])
        cc = np.array([c for c in cc if np.isfinite(c)])
        sweep_real.append(np.median(cr)); sweep_ctrl.append(np.median(cc))
        log(f"  {w:>6} | {np.median(cr):>+13.3f} | {np.median(np.abs(cr)):>11.3f} | {np.median(cc):>+16.3f}")
    log("  → 実が W で伸び・control が ~0 で平坦なら、長距離メモリは本物(平滑度artifactでない)\n")

    # =========================================================
    # 主張1b/2 — 実現可能 RMSE: grouped-5fold linear, 受容野幅を変える
    # =========================================================
    log("=== 主張1b: 実現可能 RMSE (grouped 5fold linear ridge, 54型井群) ===")
    grp = feats["group"]
    gkf = GroupKFold(n_splits=5)
    CAP = 8.0

    def cummean(x):
        out = np.zeros(M)
        for wid, a, b in bounds:
            c = np.cumsum(x[a:b]); out[a:b] = c / np.arange(1, b - a + 1)
        return out

    def ma_col(x, w):
        out = np.zeros(M)
        for wid, a, b in bounds:
            out[a:b] = centered_ma(x[a:b], w)
        return out

    def cv(X, fold_groups):
        pred = np.zeros(M)
        gaps = []
        for tr, te in gkf.split(X, e, fold_groups):
            sc = StandardScaler().fit(X[tr])
            rg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), e[tr])
            pred[te] = np.clip(rg.predict(sc.transform(X[te])), -CAP, CAP)
        return pooled(e - pred)

    gz, dgr, dz = feats["gr_z"], feats["dgr"], feats["dz"]
    mmr, mss, asl = feats["mm_raw"], feats["mm_sgn_soft"], feats["aslope"]

    configs = {
        "A baseline (gr系のみ, mismatch無し)": np.column_stack([gz, dgr, dz]),
        "B +mm_raw pointwise (符号スクランブル)": np.column_stack([gz, dgr, dz, mmr]),
        "C +mm_sgn pointwise (符号修正)": np.column_stack([gz, dgr, dz, mss, asl]),
    }
    res = {}
    for name, X in configs.items():
        r = cv(X.astype(np.float32), grp)
        res[name] = r
        log(f"  {name:<42} : {r:.4f}  (Δ {r-base:+.3f})")

    # 受容野幅スイープ: mm_sgn_soft + MA(<=Wmax)
    log("  [受容野幅 W_max スイープ] mm_sgn_soft の MA 窓を W_max まで足す:")
    rf_rmse = []
    rf_ws = [1, 25, 50, 100, 200, 400]
    for wmax in rf_ws:
        cols = [gz, dgr, dz, mss, asl]
        for w in [25, 50, 100, 200, 400]:
            if w <= wmax and w > 1:
                cols.append(ma_col(mss, w))
        if wmax >= 50:
            cols.append(cummean(mss))
        X = np.column_stack(cols).astype(np.float32)
        r = cv(X, grp)
        rf_rmse.append(r)
        log(f"    W_max={wmax:>4}ft (受容野{2*wmax if wmax>1 else 1}ft, {X.shape[1]}feat) : {r:.4f}  (Δ {r-base:+.3f})")

    # well-fold vs typewell-fold gap (exp035 の暗記監査)
    log("  [fold頑健性] 符号修正フル特徴で well-fold vs typewell-fold:")
    well_ids = np.zeros(M, dtype=int)
    for i, (wid, a, b) in enumerate(bounds):
        well_ids[a:b] = i
    Xfull = np.column_stack([gz, dgr, dz, mss, asl, ma_col(mss, 100), ma_col(mss, 200), cummean(mss)]).astype(np.float32)
    r_tw = cv(Xfull, grp)
    r_well = cv(Xfull, well_ids)
    log(f"    typewell-fold(保守)={r_tw:.4f}  well-fold(楽観)={r_well:.4f}  gap={r_tw-r_well:+.4f}")
    log("    (gap小 = 群暗記でない. exp035 ゲート: gap<0.10)\n")

    # 天井(per-well 符号既知 best-W)再掲(mm_sgn_soft で)
    log("=== 天井 (per-well, 符号既知) 参考 ===")
    e_ceil = e.copy()
    for wid, a, b in bounds:
        if b - a < 50:
            continue
        ea = e[a:b]
        bestc, bestma = 0.0, None
        for w in [1, 25, 100, 200]:
            ma = centered_ma(mss[a:b], w); ma = ma - ma.mean()
            cc = safe_corr(ea, ma)
            if np.isfinite(cc) and abs(cc) > abs(bestc):
                bestc, bestma = cc, ma
        if bestma is not None:
            ev2 = ea - ea.mean(); den = float(np.sum(bestma ** 2))
            ah = float(np.sum(bestma * ev2) / den) if den > 1e-9 else 0.0
            e_ceil[a:b] = ea - ah * bestma
    log(f"  per-well best-W slope (in-sample, 揺らぎのみ) : {pooled(e_ceil):.4f}  (Δ {pooled(e_ceil)-base:+.3f})\n")

    # ===== 図 =====
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    # sign-fix hist
    cr_raw = np.array([safe_corr(e[a:b], feats["mm_raw"][a:b]) for w, a, b in bounds if b - a >= 50])
    cr_sgn = np.array([safe_corr(e[a:b], feats["mm_sgn_soft"][a:b]) for w, a, b in bounds if b - a >= 50])
    cr_raw = cr_raw[np.isfinite(cr_raw)]; cr_sgn = cr_sgn[np.isfinite(cr_sgn)]
    ax[0].hist(cr_raw, bins=40, alpha=0.6, label=f"mm_raw (median {np.median(cr_raw):+.2f})")
    ax[0].hist(cr_sgn, bins=40, alpha=0.6, label=f"mm_sgn_soft (median {np.median(cr_sgn):+.2f})")
    ax[0].axvline(0, color="k", lw=1)
    ax[0].set_xlabel("per-well corr(e, feature)"); ax[0].set_ylabel("# wells")
    ax[0].set_title("主張1: 符号修正で corr が + に揃う"); ax[0].legend()
    # memory length: real vs control + RF rmse
    ax[1].plot(MA_WS, sweep_real, "o-", label="実 corr(e, MA(mm_sgn))")
    ax[1].plot(MA_WS, sweep_ctrl, "s--", color="gray", label="負の対照(循環shift)")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xscale("log"); ax[1].set_xlabel("MA window W (ft)")
    ax[1].set_ylabel("median corr"); ax[1].set_title("主張2: 長距離メモリは本物(対照は平坦)")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(HERE / "fig_D_signfix.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot([2 * w if w > 1 else 1 for w in rf_ws], rf_rmse, "o-", color="C3")
    ax.axhline(base, color="gray", ls="--", label=f"lin2 残差 {base:.3f}")
    ax.set_xscale("log"); ax.set_xlabel("受容野幅 (ft)")
    ax.set_ylabel("grouped-CV 残差 RMSE")
    ax.set_title("主張2: 受容野を広げると leak-free RMSE が下がる")
    ax.legend(); fig.tight_layout()
    fig.savefig(HERE / "fig_E_receptive.png", dpi=110); plt.close(fig)

    (HERE / "exp036b_report.txt").write_text("\n".join(REP))
    log("[saved] fig_D_signfix.png, fig_E_receptive.png, exp036b_report.txt, exp036b_implied.npz")


if __name__ == "__main__":
    main()

"""
exp022 — Part A 診断: 既知ゾーン残差トレンドは評価ゾーン残差を予測できるか?

exp021 UK の予測は  pred = base_comb + r_hat(s),  base_comb = Σ_f w_f(-Z+form_f^UK)。
現状(exp021/exp004)は r_hat(s) = r(PS) = 既知ゾーン最終点の残差を**定数**で外挿(0次, 1点アンカー)。
施策: 既知ゾーン全体の残差 r(s)=TVTin(s)-base_comb(s) のトレンドを使って r_hat を作る。

ここでは train の真値 TVT を使い、各バイアスモデルが **評価ゾーンの真の残差 r_ev=TVT-base_comb を
どれだけ当てるか**(= 後処理前の pooled RMSE)を1パスで全モデル比較する。
これが効くなら CV(後処理込み)で確認する(Part B)。

base_comb は exp021_offset_uk の核(krige_uk + 単点 knerr 加重)をそのまま再利用 → M0 は exp021 と一致。
"""
from __future__ import annotations
import glob, os, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP021 = HERE.parents[0] / "exp021"
sys.path.insert(0, str(EXP021))
import exp021_offset_uk as uk   # krige_uk, build_reference, fit_global_variograms, FORMS, K, ...

FORMS = uk.FORMS


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_base_comb(df, w, ref, cloud, vgm):
    """exp021 と同一手順で combined base と既知/評価の残差材料を返す。"""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    TVTin = df.TVT_input.values; MD = df.MD.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:uk.K]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = uk._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < uk.MIN_NB_PTS:
        return None
    bases, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < uk.MIN_NB_PTS:
            continue
        form_all = uk.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base_f = -Ze + form_all
        p_f = base_f + (anchor - base_f[aidx])
        bases.append(base_f); knerr.append(rmse(p_f[kn], TVTin[kn]))
    if not bases:
        return None
    bases = np.array(bases); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    base_comb = (bases * wts[:, None]).sum(0)
    return dict(kn=kn, ev=ev, aidx=aidx, MD=MD, base_comb=base_comb,
                TVTin=TVTin, TVT=df.TVT.values)


# ---------------- bias models: return r_hat over ALL rows ----------------
def _slope_ols(s, r):
    s = s - s.mean()
    den = np.sum(s * s)
    return 0.0 if den < 1e-9 else float(np.sum(s * r) / den)


def bias_rhat(method, r_kn, s_kn, s_all, **cfg):
    s_ps = s_kn[-1]; r_ps = r_kn[-1]
    win = cfg.get("window")
    if win:
        mwin = s_kn >= s_ps - win
        if mwin.sum() >= cfg.get("min_pts", 8):
            r_kn, s_kn = r_kn[mwin], s_kn[mwin]
    if method == "point":
        return np.full_like(s_all, r_ps)
    if method == "mean":
        return np.full_like(s_all, r_kn.mean())
    if method == "median":
        return np.full_like(s_all, float(np.median(r_kn)))
    if method == "wmean":
        wkn = np.exp(-(s_ps - s_kn) / cfg["L"])
        return np.full_like(s_all, float(np.sum(wkn * r_kn) / np.sum(wkn)))
    if method == "linear":            # anchored at PS, slope from (windowed) known
        if len(s_kn) < cfg.get("min_pts", 8):
            return np.full_like(s_all, r_ps)
        m = _slope_ols(s_kn, r_kn)
        cap = cfg.get("cap")          # bound |correction - r_ps| over rows
        rhat = r_ps + m * (s_all - s_ps)
        if cap:
            rhat = r_ps + np.clip(rhat - r_ps, -cap, cap)
        return rhat
    if method == "linear_free":       # OLS intercept+slope, no PS anchor
        if len(s_kn) < cfg.get("min_pts", 8):
            return np.full_like(s_all, r_ps)
        m = _slope_ols(s_kn, r_kn); b = r_kn.mean() - m * s_kn.mean()
        return b + m * s_all
    raise ValueError(method)


# bias models to compare (name -> (method, cfg))
MODELS = {
    "M0_point":        ("point", {}),
    "mean":            ("mean", {}),
    "median":          ("median", {}),
    "wmean_L800":      ("wmean", {"L": 800}),
    "wmean_L2000":     ("wmean", {"L": 2000}),
    "wmean_L5000":     ("wmean", {"L": 5000}),
    "lin_full":        ("linear", {}),
    "lin_full_cap15":  ("linear", {"cap": 15}),
    "lin_win1000":     ("linear", {"window": 1000}),
    "lin_win2000":     ("linear", {"window": 2000}),
    "lin_win2000_cap15": ("linear", {"window": 2000, "cap": 15}),
    "lin_win1000_cap10": ("linear", {"window": 1000, "cap": 10}),
    "lin_free":        ("linear_free", {}),
}

_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    d = compute_base_comb(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    if d is None:
        return None
    kn, ev = d["kn"], d["ev"]
    s = d["MD"]; bc = d["base_comb"]
    r_kn = d["TVTin"][kn] - bc[kn]
    r_ev = d["TVT"][ev] - bc[ev]            # true eval residual to be predicted
    s_kn, s_ev = s[kn], s[ev]
    out = {}
    for name, (method, cfg) in MODELS.items():
        rhat = bias_rhat(method, r_kn, s_kn, s, **cfg)[ev]
        err = rhat - r_ev
        out[name] = (float(np.sum(err * err)), len(err), rmse(rhat, r_ev))
    # diagnostics: known end-slope vs eval drift
    drift_eval = float(np.mean(r_ev) - r_kn[-1])        # how far eval residual moves from PS
    slope_kn = _slope_ols(s_kn[s_kn >= s_kn[-1] - 2000], r_kn[s_kn >= s_kn[-1] - 2000]) \
        if (s_kn >= s_kn[-1] - 2000).sum() >= 8 else 0.0
    pred_drift = slope_kn * float(np.mean(s_ev) - s_kn[-1])   # extrapolated drift
    return out, drift_eval, pred_drift, float(np.std(r_kn))


def main():
    files = sorted(glob.glob(str(uk.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[diag] {len(files)} wells; building ref + variogram (exp021 UK core)")
    ref, cloud, clouds = uk.build_reference(files)
    vgm = uk.fit_global_variograms(ref, clouds, verbose=True)

    agg = {k: [0.0, 0] for k in MODELS}     # sse, n
    perwell = {k: [] for k in MODELS}
    drifts, preds, rstds = [], [], []
    with Pool(9, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        for r in pool.imap_unordered(_work, files, chunksize=4):
            if r is None:
                continue
            out, de, pd_, rs = r
            for k, (sse, n, pw) in out.items():
                agg[k][0] += sse; agg[k][1] += n; perwell[k].append(pw)
            drifts.append(de); preds.append(pd_); rstds.append(rs)

    print(f"\n[diag] pooled RMSE of (base_comb + r_hat) vs TVT on eval zone "
          f"(後処理なし; M0=exp021相当の生値):")
    base = np.sqrt(agg["M0_point"][0] / agg["M0_point"][1])
    rows = []
    for k in MODELS:
        pooled = np.sqrt(agg[k][0] / agg[k][1])
        pwmed = float(np.median(perwell[k]))
        rows.append((k, pooled, pooled - base, pwmed))
    for k, pooled, dvs, pwmed in sorted(rows, key=lambda x: x[1]):
        print(f"   {k:20s} pooled={pooled:8.4f}  d_vs_M0={dvs:+7.4f}  pwmed={pwmed:7.4f}")

    drifts = np.array(drifts); preds = np.array(preds); rstds = np.array(rstds)
    print(f"\n[diag] eval residual drift from PS: |mean(r_ev)-r(PS)| median={np.median(np.abs(drifts)):.2f}ft "
          f"(これが大きいほど定数アンカーが不利)")
    print(f"[diag] known-zone residual std (within-well) median={np.median(rstds):.2f}ft")
    m = np.isfinite(preds) & (preds != 0)
    if m.sum() > 20:
        c = np.corrcoef(preds[m], drifts[m])[0, 1]
        print(f"[diag] corr(known末2000ft slope外挿 drift, 実eval drift) = {c:+.3f} "
              f"(>0なら既知トレンドが評価ドリフトを予測 = 線形外挿が効く根拠)")


if __name__ == "__main__":
    main()

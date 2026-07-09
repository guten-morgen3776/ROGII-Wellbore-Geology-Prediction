"""exp202 — exp170 の HGB 特徴プールの UK(uk117_d) を exp195(K16-kNN ドリフト)へ差し替える。

ユーザ依頼: exp195 を本線採用。exp170 の HGB に UK の代わりに exp195 を入れて学習&CV&feat_imp。

本スクリプト = exp195 の honest-LOO 予測を per-point 特徴 `exp195_d`(= pred − last_known_tvt)として
exp034 canonical 点順に整列し、exp170_feats.npz の uk117_d 列を exp195_d に置換した exp202_feats.npz を作る。

★leak-free 性: exp195 の予測は (a)ドナー場が対象井を除外(field own_wi 除外) (b)nested-LOO κ が対象井を除外。
  anchor(=TVT_input(PS)) と Z(既知幾何)しか自井から使わない → uk117_d と同格の leak-free 特徴。
★exp195_d = pred − anchor = exp195 の run_cv が計算する drift(pred_h) そのもの。
"""
import os, sys, glob, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP195 = os.path.join(ROOT, "EXP", "exp195")
EXP034 = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
EXP170_FEATS = os.path.join(ROOT, "EXP", "exp170", "exp170_feats.npz")
sys.path.insert(0, EXP195)
import exp195_k16_spline_knn_cv as e195   # honest-LOO K16-kNN drift model


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---- exp034 canonical points (alignment 基準) ----
_E34 = np.load(EXP034, allow_pickle=True)
_TGT = _E34["target"].astype(np.float64)      # true - last (method-independent)
_W34 = _E34["well"].astype(str)
_SLICE = {}
_i = 0
while _i < len(_W34):
    w = _W34[_i]; j = _i
    while j < len(_W34) and _W34[j] == w:
        j += 1
    _SLICE[w] = (_i, j); _i = j
log(f"exp034 points={len(_W34):,}  wells={len(_SLICE)}")


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(e195.DATA, "train", "*__horizontal_well.csv")))
    log(f"exp195: loading {len(files)} wells + spline fit ...")
    train = []
    for i, fp in enumerate(files):
        wd = e195.load_well(fp, need_true=True)
        wd["wi"] = i
        wd["wid"] = os.path.basename(fp).split("__")[0]
        wd["c"] = e195.fit_spline_c(wd)
        train.append(wd)
    field = e195.build_field(train)
    log(f"exp195: field points={len(field)}  ({time.time()-t0:.0f}s)  nested-LOO κ ...")

    KB = e195.KBINS; NBIN = len(KB) - 1
    A_full = np.zeros((NBIN, NBIN)); y_full = np.zeros(NBIN); per = []
    for wd in train:
        A_w = np.zeros((NBIN, NBIN)); y_w = np.zeros(NBIN); g_pred = dd_pred = None
        for R in e195.KAPPA_REGIMES:
            Dh, dd = e195.kernel_knn(field, wd["wi"], wd["mid"], min_dist=R)
            g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
            g = np.where(np.abs(wd["proj"][wd["segid"]]) < e195.GATE, 0.0, g)
            bstep = np.digitize(dd, KB[1:-1])[wd["segid"]]
            G = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(NBIN)])
            A_w += G.T @ G; y_w += G.T @ wd["R0"]
            if R == 0.0:
                g_pred, dd_pred = g, dd
        A_full += A_w; y_full += y_w
        per.append((wd, A_w, y_w, g_pred, dd_pred))

    # nested-LOO prediction per well + align to exp034
    Ntot = len(_W34)
    exp195_d = np.full(Ntot, np.nan, np.float64)
    tgt_check = np.full(Ntot, np.nan, np.float64)
    aligned = 0; sse_pool = 0.0; npts = 0
    for wd, A_w, y_w, g_pred, dd_pred in per:
        kap_h = e195.solve_kappa(A_full - A_w, y_full - y_w)
        binid = np.digitize(dd_pred, KB[1:-1])
        pred_h = np.cumsum(kap_h[binid][wd["segid"]] * g_pred)   # = exp195_d (pred - anchor)
        wid = wd["wid"]
        if wid not in _SLICE:
            continue
        a, b = _SLICE[wid]
        if (b - a) != wd["n"]:
            continue
        # method-independent alignment: exp195 の R0(=true-anchor) vs exp034 target
        if float(np.max(np.abs(wd["R0"] - _TGT[a:b]))) > 5e-2:
            continue
        exp195_d[a:b] = pred_h
        tgt_check[a:b] = wd["R0"]
        aligned += 1
        sse_pool += float(np.sum((pred_h - wd["R0"]) ** 2)); npts += wd["n"]
    amax = float(np.nanmax(np.abs(tgt_check - _TGT))) if npts else float("nan")
    log(f"aligned {aligned}/{len(_SLICE)} wells, {npts:,} pts, target max|Δ|={amax:.2e}")
    log(f"exp195 honest LOO pooled(produced pts) = {np.sqrt(sse_pool/npts):.4f}  (期待 ~9.78)")
    m = np.isfinite(exp195_d) & np.isfinite(_TGT)
    log(f"corr(exp195_d, target) = {np.corrcoef(exp195_d[m], _TGT[m])[0,1]:+.4f}  nan={int(np.isnan(exp195_d).sum()):,}")

    # ---- exp170_feats.npz を読み、uk117_d を exp195_d に置換して exp202_feats.npz を作る ----
    z = np.load(EXP170_FEATS, allow_pickle=True)
    assert np.array_equal(z["well"].astype(str), _W34), "exp170_feats well order != exp034"
    out = {"well": z["well"], "target": z["target"], "last": z["last"], "exp195_d": exp195_d.astype(np.float32)}
    for c in ["pf_base_d", "pf_lik_s3_d", "pf_lik_s8_d", "pf_lik_s12_d",
              "pf_combined_d", "pf_selector_d", "pf_seedstd"]:
        out[c] = z[c]
    outp = os.path.join(HERE, "exp202_feats.npz")
    np.savez_compressed(outp, **out)
    log(f"saved {outp}  (uk117_d → exp195_d, PF7本は exp170 と同一)")
    # 参考: uk117_d との corr 比較
    uk = z["uk117_d"].astype(np.float64)
    mu = np.isfinite(uk) & np.isfinite(_TGT)
    log(f"参考 corr(uk117_d, target)={np.corrcoef(uk[mu],_TGT[mu])[0,1]:+.4f}  "
        f"corr(exp195_d, uk117_d)={np.corrcoef(exp195_d[m&mu], uk[m&mu])[0,1]:+.4f}")
    log(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

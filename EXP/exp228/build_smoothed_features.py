"""
exp228 — 元の純GR15ch(exp204)は完全に残し、exp050 §9 の「平滑化してから微分」
スイートスポット σ≈6-8ft の平滑微分チャネルを 3本 *追加* した特徴キャッシュを作る。

追加 3ch(全て GR をガウシアン平滑 → 勾配。leak-free, per-well local):
  gr_d1_s6 = ∇(gauss_σ6(GR))     ← 1階勾配(σ6ft, sweet-spot 下端)
  gr_d1_s8 = ∇(gauss_σ8(GR))     ← 1階勾配(σ8ft, exp050 WHEN-AUC ピーク 0.700)
  gr_d2_s8 = ∇(∇(gauss_σ8(GR)))  ← 2階勾配(σ8ft)

exp204/build_gr_features.py の build_one を **逐語コピー**し、feat の column_stack に上記3本を
末尾追加するのみ(他は完全同一)。→ 生成後に「元15ch が exp204 cache と bit 一致」を検証する。
平滑は base と同じ gr_full(全井・両方向補間済)に対して 1ft=1sample 前提で適用(exp050 と同じ扱い)。

  ../exp008/.venv/bin/python build_smoothed_features.py
出力: gr_features_smooth_cache.pkl(+ 検証ログ)
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TRAIN_DIR = ROOT / "input" / "train"
EXP140_CACHE = ROOT / "EXP" / "exp140" / "features_cache.pkl"
EXP140_FOLD = ROOT / "EXP" / "exp140" / "recovered_fold.npy"
BASE_CACHE = ROOT / "EXP" / "exp204" / "gr_features_cache.pkl"
CACHE = HERE / "gr_features_smooth_cache.pkl"

TW_T = 192
SIGMAS_D1 = [6.0, 8.0]   # 1階勾配を作る平滑スケール
SIGMA_D2 = 8.0           # 2階勾配を作る平滑スケール
ADDED = ["gr_d1_s6", "gr_d1_s8", "gr_d2_s8"]


def _roll(s, w, fn):
    return getattr(s.rolling(w, center=True, min_periods=1), fn)().to_numpy(np.float32)


def build_one(wid):
    hw_p = TRAIN_DIR / f"{wid}__horizontal_well.csv"
    tw_p = TRAIN_DIR / f"{wid}__typewell.csv"
    if not (hw_p.exists() and tw_p.exists()):
        return None
    hw = pd.read_csv(hw_p)
    tw = pd.read_csv(tw_p).sort_values("TVT")
    if "TVT" not in hw.columns or hw["TVT"].isna().all():
        return None
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 10:
        return None

    lk = kn.iloc[-1]
    last_tvt = float(lk["TVT_input"]); last_Z = float(lk["Z"]); last_MD = float(lk["MD"])
    nh = len(ev); ev_start = ev.index[0]

    tw_tvt = tw["TVT"].to_numpy(np.float64)
    tw_gr = tw["GR"].fillna(tw["GR"].mean()).to_numpy(np.float64)
    if len(tw_tvt) < 3:
        return None

    # ---- 生 GR チャネル(base と完全同一)----
    gr_full = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr)))
    gr_s = pd.Series(gr_full.values)
    def ev_slice(a): return np.asarray(a, np.float32)[ev_start:ev_start + nh]
    hgr = ev_slice(gr_full.values)
    gr_d1 = ev_slice(gr_s.diff().fillna(0.).values)
    gr_d2 = ev_slice(gr_s.diff().diff().fillna(0.).values)
    gr_env = ev_slice(_roll(gr_s, 21, "max"))
    gr_sm5 = ev_slice(_roll(gr_s, 5, "mean"))
    gr_sm15 = ev_slice(_roll(gr_s, 15, "mean"))
    gr_lstd = ev_slice(_roll(gr_s, 15, "std"))

    # ---- ★追加: 平滑してから微分(exp050 §9 sweet-spot)----
    grv = gr_full.values.astype(np.float64)
    s6 = gaussian_filter1d(grv, sigma=SIGMAS_D1[0], mode="nearest")
    s8 = gaussian_filter1d(grv, sigma=SIGMAS_D1[1], mode="nearest")
    gr_d1_s6 = ev_slice(np.gradient(s6))
    gr_d1_s8 = ev_slice(np.gradient(s8))
    gr_d2_s8 = ev_slice(np.gradient(np.gradient(s8)))

    # ---- 幾何チャネル(base と完全同一)----
    z_ev = ev["Z"].to_numpy(np.float32)
    z_rel = (z_ev - np.float32(last_Z))
    mdd = hw["MD"].diff().replace(0, np.nan)
    dzdmd = ev_slice((hw["Z"].diff() / mdd).values)
    dxdmd = ev_slice((hw["X"].diff() / mdd).values)
    dydmd = ev_slice((hw["Y"].diff() / mdd).values)
    md_since = (ev["MD"].to_numpy(np.float32) - np.float32(last_MD))
    frac = (np.arange(nh) / max(nh - 1, 1)).astype(np.float32)
    dxy = np.sqrt((ev["X"].values - float(lk["X"])) ** 2 +
                  (ev["Y"].values - float(lk["Y"])) ** 2).astype(np.float32)
    _dx = ev_slice(hw["X"].diff().values); _dy = ev_slice(hw["Y"].diff().values)
    azimuth = np.arctan2(_dy, _dx).astype(np.float32)

    feat = np.column_stack([
        hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd,        # 0-6 (base GR)
        z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth,    # 7-14 (base geom)
        gr_d1_s6, gr_d1_s8, gr_d2_s8,                                # 15-17 (★追加 平滑微分)
    ]).astype(np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    tgrid = np.linspace(tw_tvt[0], tw_tvt[-1], TW_T)
    tw_gr_rs = np.interp(tgrid, tw_tvt, tw_gr).astype(np.float32)
    tw_tvt_rel = (tgrid - last_tvt).astype(np.float32)
    tw_tokens = np.column_stack([tw_gr_rs, tw_tvt_rel]).astype(np.float32)

    true_tvt = ev["TVT"].to_numpy(np.float32)
    dtvt = np.empty(nh, np.float32)
    dtvt[0] = true_tvt[0] - last_tvt
    dtvt[1:] = np.diff(true_tvt)

    return dict(wid=wid, features=feat, tw_tokens=tw_tokens,
                target_tvt=true_tvt, target_dtvt=dtvt,
                target_delta=(true_tvt - last_tvt).astype(np.float32),
                last_tvt=last_tvt, n_eval=nh)


def main():
    cache140 = joblib.load(EXP140_CACHE)
    wid_order = [d["wid"] for d in cache140]
    fold = np.load(EXP140_FOLD)
    assert len(wid_order) == len(fold)
    fold_by_wid = {w: int(f) for w, f in zip(wid_order, fold)}

    print(f"[exp228] building base15 + smoothed-deriv({ADDED}) for {len(wid_order)} wells...")
    t0 = time.time()
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=8, prefer="processes")(delayed(build_one)(w) for w in wid_order)
    out = []
    for w, r in zip(wid_order, results):
        if r is not None:
            r["fold"] = fold_by_wid[w]
            out.append(r)
    n_eval = sum(d["n_eval"] for d in out)
    print(f"[exp228] built {len(out)} wells in {time.time()-t0:.0f}s | eval pts={n_eval:,} "
          f"| in_ch={out[0]['features'].shape[1]} (base15+{out[0]['features'].shape[1]-15})")
    joblib.dump(out, CACHE, compress=3)
    print(f"[exp228] cached -> {CACHE} ({CACHE.stat().st_size/1e6:.0f} MB)")

    # ===== 検証1: flat persistence pooled == 15.9099 =====
    sse = sum(float(np.sum((d["target_tvt"] - d["last_tvt"]) ** 2)) for d in out)
    flat = np.sqrt(sse / n_eval)
    print(f"[verify] flat-persistence pooled RMSE = {flat:.4f} (exp001=15.9099 で整合)")
    assert abs(flat - 15.9099) < 1e-3, "flat mismatch!"

    # ===== 検証2: 元15ch が exp204 cache と bit 一致 =====
    base = joblib.load(BASE_CACHE)
    by = {w["wid"]: w for w in base}
    assert len(base) == len(out), f"well count differ {len(base)} vs {len(out)}"
    maxdiff_feat = 0.0; maxdiff_tw = 0.0; maxdiff_tgt = 0.0
    for w in out:
        b = by[w["wid"]]
        assert w["fold"] == b["fold"] and w["n_eval"] == b["n_eval"]
        maxdiff_feat = max(maxdiff_feat, float(np.abs(w["features"][:, :15] - b["features"]).max()))
        maxdiff_tw = max(maxdiff_tw, float(np.abs(w["tw_tokens"] - b["tw_tokens"]).max()))
        maxdiff_tgt = max(maxdiff_tgt, float(np.abs(w["target_tvt"] - b["target_tvt"]).max()))
    print(f"[verify] base15 bit一致: features maxΔ={maxdiff_feat:.2e} | tw maxΔ={maxdiff_tw:.2e} "
          f"| target maxΔ={maxdiff_tgt:.2e}")
    assert maxdiff_feat == 0.0 and maxdiff_tw == 0.0 and maxdiff_tgt == 0.0, \
        "base 15ch NOT bit-identical to exp204!"
    print("[verify] ✅ 元15ch は exp204 と完全 bit 一致 = clean な追加のみ(追加3ch のみが差分)")

    # 追加chの素性(sanity): 平滑微分は生gr_d1より低振幅・低ノイズのはず
    a = np.concatenate([d["features"] for d in out], 0)
    print(f"[sanity] std: gr_d1(raw)={a[:,1].std():.3f}  gr_d1_s6={a[:,15].std():.3f}  "
          f"gr_d1_s8={a[:,16].std():.3f}  gr_d2_s8={a[:,17].std():.4f} (平滑ほど低振幅)")


if __name__ == "__main__":
    main()

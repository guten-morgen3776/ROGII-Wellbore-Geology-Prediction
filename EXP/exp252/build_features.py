"""
exp252 — WARP 入力特徴の拡張: ① azimuth の sin/cos 化 ② 空間座標の曲率(dogleg)追加。

ユーザ依頼: 「特徴量として azimuth の sin/cos 化、空間座標の曲率を追加したい。base は exp207 の方
(SAM は抜かなくていい)。5fold で学習して CV を算出」

★exp204 [build_gr_features.py](../exp204/build_gr_features.py) を土台に、**追加ch の計算だけを足す**。
既存 15ch の値・wid 順・fold・target は **bit 一致で再現**する(verify_base.py で検算)。

## 動機([[exp251]] の 15ch 構造解析より)

- **azimuth は円周変数**(-π..+π)なのに生の角度で渡している。**±π のラップ不連続**があり、
  z-score 正規化も円周量には無意味。実データでは 2峰(≈-45° と ≈+135°, 対蹠)で、
  **算術平均(40.5°)は2峰の谷間=どの井も取らない方位**([[exp251]] 実測)。
  → `sin/cos` の2ch に置換すれば **連続かつ等長な埋め込み**になり、対蹠2峰も自然に表現される。
- **曲率は 15ch に一切入っていない**。既存の幾何は「方向(単位ベクトル T)」までで、
  **T の変化率(=軌道の曲がり)** は与えていない。exp239 は「WARP=dzdmd の増分積分器」と結論しており、
  積分器にとって **被積分量の微分(曲率)** は自然な追加情報。

## 追加/変更するチャネル

| 変更 | ch |
|---|---|
| 置換 | `azimuth`(1ch) → `az_sin`, `az_cos`(2ch) |
| 追加 | `curv`      = \|r''\| = 3D 曲率(dogleg severity, rad/ft)★無符号 |
| 追加 | `curv_z`    = Z'' = 鉛直曲率(build rate)★符号付き |
| 追加 | `curv_az`   = (X'Y''−Y'X'')/(X'²+Y'²) = 水平旋回率(turn rate, rad/ft)★符号付き |

★**MD は厳密に 1ft 刻み**(全点実測)= r(MD) は**弧長パラメータ**なので |r'|=1、よって曲率は
`κ = |r''|` で厳密([[exp251]] の |T|=1.0001 実測と整合)。

★**符号付き成分も渡す理由**: 無符号 κ だけでは「上に曲がる/下に曲がる」が消える。
[[exp239]] の「WARP は dzdmd の増分積分器」= 符号が本質、かつ [[exp116]] `dTVT = dEGFDL − dZ` は
進行方向で符号反転する。`curv` 単独では積分器に噛み合わないため 3ch セットで渡す。

## ★★微分は Savitzky-Golay(窓31ft, 3次)で取る — 素朴な2階差分は 100% ノイズ

**X/Y/Z は 0.01 ft に量子化されている**(実測: |Δ| の最小値が全井 0.01)。MD 刻みが 1ft なので
素朴な2階差分の量子化ノイズは `0.01/L² = 0.01 rad/ft = 57.296 deg/100ft`(L=1)。
一方 水平ラテラルの真の DLS は 0-3 deg/100ft ≒ 5e-4 rad/ft → **信号はノイズの 1/20**。
実測でも **L=1 の DLS median = 57.296 deg/100ft = 理論ノイズ値と完全一致**(=100%ノイズ)。

基線 L を伸ばすと(ノイズ ∝ 1/L²):

| 窓 | DLS median | 理論ノイズ | 判定 |
|---:|---:|---:|---|
| 1 | **57.296** | 57.296 | 🔴 完全にノイズ |
| 11 | 2.753 | 0.474 | 🟡 なお膨張 |
| **31** | **1.516** | **0.060** | 🟢 採用(SNR≈25) |
| 51 | 1.472 | 0.022 | 🟢 (31とほぼ同値=収束) |
| 101 | 1.380 | 0.006 | 🟢 |

→ **窓31ft を採用**。21/31/51 が 1.47-1.58 とほぼ同値で収束しており、31 は
ERF 120-165ft([[exp146]])に十分収まる。savgol は多項式フィットの解析微分なので
1階・2階を同時に一貫して得られ、`azimuth` の unwrap も不要になる
(turn rate は `(X'Y''−Y'X'')/(X'²+Y'²)` で解析的に出る)。

⚠ **X/Y/Z は評価ゾーンでも既知**(コンペは MD,X,Y,Z,GR を PS 前後すべて与える)ので、
評価ゾーンをまたぐ平滑化に **leak は無い**。

## アーム(ch 数)

| arm | ch | 内容 |
|---|---:|---|
| `base`   | 15 | exp204/207 と同一(対照。**再学習しない** = exp207 の 5-fold を流用) |
| `sincos` | 16 | azimuth → az_sin, az_cos |
| `curv`   | 18 | base + curv, curv_z, curv_az |
| `both`   | 19 | sincos + curv |

  ../exp008/.venv/bin/python build_features.py
出力: features_cache.pkl(全ch入り。アームは学習側で列選択する)
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TRAIN_DIR = ROOT / "input" / "train"
EXP140_CACHE = ROOT / "EXP" / "exp140" / "features_cache.pkl"
EXP140_FOLD = ROOT / "EXP" / "exp140" / "recovered_fold.npy"
CACHE = HERE / "features_cache.pkl"

TW_T = 192
SG_WIN = 31    # 曲率の savgol 窓(ft)。量子化ノイズ 0.01/L² と DLS 収束から決定(上の表)
SG_POLY = 3

# 全ch の並び(base 15ch を先頭に保つ = 列選択でアームを作れる)
BASE_COLS = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
             "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
NEW_COLS = ["az_sin", "az_cos", "curv", "curv_z", "curv_az"]
ALL_COLS = BASE_COLS + NEW_COLS

ARM_COLS = {
    "base":   BASE_COLS,
    "sincos": [c for c in BASE_COLS if c != "azimuth"] + ["az_sin", "az_cos"],
    "curv":   BASE_COLS + ["curv", "curv_z", "curv_az"],
    "both":   [c for c in BASE_COLS if c != "azimuth"] + ["az_sin", "az_cos", "curv", "curv_z", "curv_az"],
}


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

    # ================= exp204 と厳密に同一の 15ch =================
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

    # ================= exp252 追加ch =================
    # ★NaN 処理は最後に一括 nan_to_num(exp204 と同じ)。
    # ① azimuth の sin/cos(円周を連続・等長に埋め込む)
    az_sin = np.sin(azimuth).astype(np.float32)
    az_cos = np.cos(azimuth).astype(np.float32)

    # ② 曲率。★X/Y/Z は 0.01ft 量子化されているため素朴な2階差分は 100% ノイズ
    #    (L=1 の DLS=57.296deg/100ft = 理論ノイズ 0.01/L² と完全一致)。
    #    → Savitzky-Golay(窓 SG_WIN ft, 3次)の解析微分で 1階・2階を一貫して取る。
    #    hw 全体で計算 → ev をスライス(X/Y/Z は評価ゾーンでも既知なので leak 無し)。
    Xf = hw["X"].to_numpy(np.float64); Yf = hw["Y"].to_numpy(np.float64); Zf = hw["Z"].to_numpy(np.float64)
    L = len(Xf)
    win = min(SG_WIN, L if L % 2 == 1 else L - 1)     # 窓は奇数かつ系列長以下
    if win >= SG_POLY + 2:
        d1 = [savgol_filter(v, win, SG_POLY, deriv=1, delta=1.0) for v in (Xf, Yf, Zf)]
        d2 = [savgol_filter(v, win, SG_POLY, deriv=2, delta=1.0) for v in (Xf, Yf, Zf)]
        # MD は厳密に 1ft 刻み = 弧長パラメータ ⇒ |r'|=1 ⇒ 曲率 κ = |r''|
        curv_full = np.sqrt(d2[0] ** 2 + d2[1] ** 2 + d2[2] ** 2)
        curv_z_full = d2[2]                                            # Z'' = build rate(符号付)
        h2 = d1[0] ** 2 + d1[1] ** 2                                   # X'²+Y'²
        with np.errstate(divide="ignore", invalid="ignore"):
            # turn rate dAz/dMD = (X'Y''−Y'X'')/(X'²+Y'²)。解析的なので unwrap 不要
            curv_az_full = (d1[0] * d2[1] - d1[1] * d2[0]) / np.where(h2 > 1e-12, h2, np.nan)
    else:
        curv_full = curv_z_full = curv_az_full = np.full(L, np.nan)
    curv = ev_slice(curv_full)
    curv_z = ev_slice(curv_z_full)
    curv_az = ev_slice(curv_az_full)

    feat = np.column_stack([
        hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd,
        z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth,
        az_sin, az_cos, curv, curv_z, curv_az,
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

    print(f"[exp252] building {len(ALL_COLS)}ch features for {len(wid_order)} wells (exp140 order)...")
    t0 = time.time()
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=8, prefer="processes")(delayed(build_one)(w) for w in wid_order)

    out = []
    for w, r in zip(wid_order, results):
        if r is not None:
            r["fold"] = fold_by_wid[w]
            out.append(r)
    n_eval = sum(d["n_eval"] for d in out)
    print(f"[exp252] built {len(out)}/{len(wid_order)} wells in {time.time()-t0:.0f}s | "
          f"eval pts={n_eval:,} | ch={out[0]['features'].shape[1]} tw_T={out[0]['tw_tokens'].shape[0]}")
    joblib.dump(dict(wells=out, cols=ALL_COLS, arm_cols=ARM_COLS), CACHE, compress=3)
    print(f"[exp252] cached -> {CACHE} ({CACHE.stat().st_size/1e6:.0f} MB)")

    sse = sum(float(np.sum((d["target_tvt"] - d["last_tvt"]) ** 2)) for d in out)
    print(f"[exp252] flat-persistence pooled RMSE = {np.sqrt(sse/n_eval):.4f}  (exp001=15.9099 で整合)")
    for a, c in ARM_COLS.items():
        print(f"  arm {a:7s} -> {len(c):2d}ch  {c}")


if __name__ == "__main__":
    main()

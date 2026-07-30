#!/usr/bin/env python3
"""exp277 STEP1 — 4アーム(full249 / HMM / WARP / CNN-SDF)の井別成績表と井別共変量を作る。

出力:
  artifacts/well_table.csv   … 773行 × (井別共変量 + アーム別 rmse/bias/swing/sse)
  artifacts/gram.npy         … (773, 4, 4) 井別の残差 Gram(= sum_rows e_i e_j)。
                               任意の凸重み w に対し pooled SSE = Σ_w wᵀG_w w で
                               PF/CNN 再実行なしに oracle 天井が測れる([[exp194]] の Gram トリック)。
  artifacts/band_table.csv   … PS からの距離バンド別のアーム別 RMSE(井内の誤差成長プロファイル)
  artifacts/meta.json        … ゲート値・列の由来(leak-free / oracle)

★アーム OOF は exp276 artifacts/anchors/*.npy(全アーム geo_kmeans fold 揃え、
  canonical 行順、drift 空間)。standalone を exp276 既知値と照合してから使う。

★列の接頭辞の意味(これは分析の解釈で最重要):
  lf_ = leak-free  … test でも計算できる(幾何 / GR / pre-PS TVT_input / typewell)。
                     ルータ/ゲートの入力候補になりうる。
  or_ = oracle     … 正解 TVT を使って作った「難易度ラベル」。**test では作れない**。
                     regime の記述には使えるが、ルータの入力にしてはいけない。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
ANCHORS = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
FOLDMAP = REPO / "EXP" / "exp276" / "foldmap_geo.json"
TRAIN = REPO / "input" / "train"

ARMS = ["full249", "hmm", "warp", "sdf"]
# exp276 README §3 の standalone(geo fold 揃え)。ここを通らなければ土台が壊れている。
GATE = {"full249": 7.9543, "hmm": 11.0444, "warp": 11.0542, "sdf": 8.0830}
GATE_PERSIST = 15.9099

FAULT_THR = 1.5   # exp171 analyze.py:32 と同一(|dTVT|>1.5ft/step = 断層ジャンプ)
SG_WIN, SG_ORD = 51, 2   # X/Y/Z は 0.01ft 量子化 → 微分は savgol 必須
BANDS = [0, 100, 250, 500, 1000, 1500, 2000, 3000, 10**9]


def _sg_deriv(v: np.ndarray) -> np.ndarray:
    """1ft サンプリング系列の平滑微分。短すぎる場合は素の diff にフォールバック。"""
    if len(v) < SG_WIN + 2:
        return np.gradient(v) if len(v) > 2 else np.zeros_like(v)
    return savgol_filter(v, SG_WIN, SG_ORD, deriv=1, delta=1.0)


def _detrend_std(x: np.ndarray, y: np.ndarray) -> float:
    """y を x の1次で外して残差 std(= 直線から外れた「うねり」の大きさ)。"""
    if len(y) < 10:
        return np.nan
    A = np.vstack([x - x.mean(), np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(np.std(y - A @ coef))


def well_covariates(wid: str) -> dict:
    """1井ぶんの共変量。lf_ = test でも作れる / or_ = 正解 TVT 由来(難易度ラベル)。"""
    h = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")

    md = h["MD"].to_numpy(np.float64)
    X = h["X"].to_numpy(np.float64)
    Y = h["Y"].to_numpy(np.float64)
    Z = h["Z"].to_numpy(np.float64)
    gr = h["GR"].to_numpy(np.float64)
    tvt = h["TVT"].to_numpy(np.float64)
    tin = h["TVT_input"].to_numpy(np.float64)

    ev = np.isnan(tin)              # 評価ゾーン = TVT_input が NaN
    ps = int(np.argmax(ev))         # PS 行 index(評価ゾーン先頭)
    pre = ~ev
    d = {"wid": wid, "n_eval": int(ev.sum()), "n_pre": int(pre.sum()), "n_total": len(h)}

    # ---- 幾何(leak-free) -------------------------------------------------
    dzdmd = _sg_deriv(Z)
    dxdmd, dydmd = _sg_deriv(X), _sg_deriv(Y)
    d["lf_md_ps"] = float(md[ps])
    d["lf_eval_len"] = float(md[-1] - md[ps])
    d["lf_pre_len"] = float(md[ps] - md[0])
    d["lf_x"] = float(X[ev].mean())
    d["lf_y"] = float(Y[ev].mean())
    d["lf_z_ps"] = float(Z[ps])
    d["lf_z_range_eval"] = float(Z[ev].max() - Z[ev].min())
    d["lf_dzdmd_mean"] = float(dzdmd[ev].mean())
    d["lf_dzdmd_std"] = float(dzdmd[ev].std())
    d["lf_dzdmd_absmean"] = float(np.abs(dzdmd[ev]).mean())
    # dogleg = 単位長あたりの方向変化(曲がりの激しさ)
    t = np.vstack([dxdmd, dydmd, dzdmd]).T
    nrm = np.linalg.norm(t, axis=1, keepdims=True)
    t = t / np.where(nrm == 0, 1.0, nrm)
    dl = np.linalg.norm(np.diff(t, axis=0), axis=1)
    d["lf_dogleg_mean"] = float(dl[ps:].mean()) if len(dl) > ps else np.nan
    d["lf_dogleg_max"] = float(dl[ps:].max()) if len(dl) > ps else np.nan
    # 水平ラテラル = |dZ/dMD| < 0.1 の区間長
    d["lf_lat_len"] = float((np.abs(dzdmd) < 0.1).sum())
    # 方位変化(平面での曲がり)
    az = np.unwrap(np.arctan2(dydmd, dxdmd))
    d["lf_az_range_eval"] = float(np.ptp(az[ev])) if ev.sum() > 2 else np.nan

    # ---- GR(leak-free) ---------------------------------------------------
    d["lf_gr_miss_eval"] = float(np.isnan(gr[ev]).mean())
    d["lf_gr_miss_pre"] = float(np.isnan(gr[pre]).mean())
    with np.errstate(invalid="ignore"):
        d["lf_gr_mean_eval"] = float(np.nanmean(gr[ev]))
        d["lf_gr_std_eval"] = float(np.nanstd(gr[ev]))
        d["lf_gr_mean_pre"] = float(np.nanmean(gr[pre]))
        d["lf_gr_std_pre"] = float(np.nanstd(gr[pre]))
    # GR のテクスチャ(1階差分の std / lag1 自己相関)= マッチング可能性の粗い代理
    g = pd.Series(gr[ev]).interpolate(limit_direction="both").to_numpy()
    if len(g) > 20 and np.isfinite(g).all():
        d["lf_gr_dstd_eval"] = float(np.std(np.diff(g)))
        d["lf_gr_ac1_eval"] = float(np.corrcoef(g[:-1], g[1:])[0, 1])
    else:
        d["lf_gr_dstd_eval"] = d["lf_gr_ac1_eval"] = np.nan

    # ---- pre-PS TVT_input(leak-free。既知の地質挙動) ----------------------
    tip = tin[pre]
    mdp = md[pre]
    d["lf_tvtin_range_pre"] = float(np.ptp(tip))
    # ラテラル部(pre-PS の後半 = 水平引き)の「うねり」= 井固有 wander の代理
    lat = pre & (np.abs(dzdmd) < 0.1)
    if lat.sum() > 20:
        d["lf_tvtin_lat_std"] = _detrend_std(md[lat], tin[lat])
        d["lf_tvtin_lat_len"] = float(lat.sum())
    else:
        d["lf_tvtin_lat_std"], d["lf_tvtin_lat_len"] = np.nan, float(lat.sum())
    # PS 直前 500ft の傾き(= persistence が外挿しようとしている方向)
    tail = mdp >= (mdp[-1] - 500)
    d["lf_tvtin_slope500"] = (np.polyfit(mdp[tail], tip[tail], 1)[0]
                              if tail.sum() > 10 else np.nan)
    d["lf_tvtin_curv500"] = (np.polyfit(mdp[tail], tip[tail], 2)[0]
                             if tail.sum() > 10 else np.nan)
    d["lf_tvtin_fault_pre"] = int((np.abs(np.diff(tip)) > FAULT_THR).sum())
    d["lf_tvt_ps"] = float(tin[ps - 1])

    # ---- typewell(leak-free) --------------------------------------------
    tw_tvt = tw["TVT"].to_numpy(np.float64)
    tw_gr = tw["GR"].to_numpy(np.float64)
    d["lf_tw_n"] = int(len(tw))
    d["lf_tw_span"] = float(tw_tvt.max() - tw_tvt.min())
    d["lf_tw_gr_std"] = float(np.nanstd(tw_gr))
    d["lf_tw_gr_mean"] = float(np.nanmean(tw_gr))
    # PS の TVT が typewell のどこに乗っているか(0=浅端, 1=深端)。端に近いほど外挿
    d["lf_tw_pos_ps"] = float((tin[ps - 1] - tw_tvt.min()) /
                              max(tw_tvt.max() - tw_tvt.min(), 1e-9))
    d["lf_tw_margin_ps"] = float(min(tin[ps - 1] - tw_tvt.min(),
                                     tw_tvt.max() - tin[ps - 1]))
    # hz と typewell の GR レベル差(装置/環境差。[[exp157]] では非レバーだが記述に使う)
    d["lf_gr_offset_hz_tw"] = d["lf_gr_mean_pre"] - d["lf_tw_gr_mean"]

    # ---- oracle(正解 TVT 由来 = 難易度ラベル。ルータ入力には使えない) -----
    drift = tvt[ev] - tin[ps - 1]
    d["or_persist_rmse"] = float(np.sqrt(np.mean(drift ** 2)))
    d["or_drift_final"] = float(drift[-1])
    d["or_drift_absmax"] = float(np.abs(drift).max())
    d["or_drift_range"] = float(np.ptp(drift))
    d["or_drift_std"] = float(np.std(drift))
    dt = np.diff(tvt[ev])
    d["or_fault_steps_eval"] = int((np.abs(dt) > FAULT_THR).sum())
    d["or_has_fault_eval"] = int(d["or_fault_steps_eval"] > 0)
    d["or_fault_throw_max"] = float(np.abs(dt).max()) if len(dt) else 0.0
    d["or_tvt_slope_eval"] = float(np.polyfit(md[ev], tvt[ev], 1)[0]) if ev.sum() > 10 else np.nan
    # 単調性(片側に流れ続けるか / 行って戻るか)
    d["or_monotone_frac"] = float(max((dt > 0).mean(), (dt < 0).mean())) if len(dt) else np.nan
    return d


def main():
    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)

    # ---------------- アーム読み込み + ゲート -------------------------------
    well, target, _ = load_arms()
    N = len(target)
    p = rmse(np.zeros(N), target)
    assert abs(p - GATE_PERSIST) < 1e-3, f"persistence {p} != {GATE_PERSIST}"
    print(f"[gate] OK persistence            {p:.4f}")

    pred = {}
    for a in ARMS:
        pred[a] = np.load(ANCHORS / f"{a}_oof.npy").astype(np.float64)
        assert pred[a].shape == target.shape
        r = rmse(pred[a], target)
        assert abs(r - GATE[a]) < 1e-3, f"{a} standalone {r:.4f} != {GATE[a]}"
        print(f"[gate] OK {a:<8} standalone     {r:.4f}")

    fold_of = json.load(open(FOLDMAP))["fold_of"]

    # canonical 井境界(well は昇順・連続ブロック)
    wu, first, cnt = np.unique(well, return_index=True, return_counts=True)
    order = np.argsort(first)
    wu, first, cnt = wu[order], first[order], cnt[order]
    assert np.array_equal(first, np.concatenate([[0], np.cumsum(cnt)[:-1]])), \
        "canonical 行順が井ブロックで連続していない"
    W = len(wu)
    print(f"[info] N={N:,} wells={W}")

    err = {a: pred[a] - target for a in ARMS}

    # ---------------- 井別共変量 -------------------------------------------
    rows = []
    for i, wid in enumerate(wu):
        rows.append(well_covariates(str(wid)))
        if (i + 1) % 200 == 0:
            print(f"  covariates {i+1}/{W}  ({time.time()-t0:.0f}s)")
    tab = pd.DataFrame(rows)
    assert (tab["wid"].to_numpy() == wu).all()
    # 行数が canonical と一致すること(= 評価ゾーン定義が一致)
    assert np.array_equal(tab["n_eval"].to_numpy(), cnt), "n_eval が canonical 行数と不一致"
    tab["fold"] = [fold_of[w] for w in tab["wid"]]

    # ---------------- アーム別 井別成績 ------------------------------------
    codes = np.repeat(np.arange(W), cnt)
    for a in ARMS:
        e = err[a]
        sse = np.bincount(codes, weights=e ** 2, minlength=W)
        s1 = np.bincount(codes, weights=e, minlength=W)
        bias = s1 / cnt
        tab[f"{a}_sse"] = sse
        tab[f"{a}_rmse"] = np.sqrt(sse / cnt)
        tab[f"{a}_bias"] = bias                       # 井別レベルずれ(符号つき)
        tab[f"{a}_swing"] = np.sqrt(np.maximum(sse / cnt - bias ** 2, 0))
        # persistence 比の説明率(1 = 完全, 0 = persistence 同等, 負 = persistence 以下)
        tab[f"{a}_skill"] = 1 - (sse / cnt) / (tab["or_persist_rmse"] ** 2 + 1e-12)

    # 勝者 / 順位
    R = tab[[f"{a}_rmse" for a in ARMS]].to_numpy()
    tab["best_arm"] = [ARMS[i] for i in R.argmin(1)]
    tab["worst_arm"] = [ARMS[i] for i in R.argmax(1)]
    tab["best_rmse"] = R.min(1)
    tab["spread_rmse"] = R.max(1) - R.min(1)
    rk = R.argsort(1).argsort(1) + 1
    for j, a in enumerate(ARMS):
        tab[f"{a}_rank"] = rk[:, j]
    # アーム間の予測不一致(leak-free! 正解を使わない)= ルータ入力候補
    P = np.vstack([pred[a] for a in ARMS])
    pm = np.vstack([np.bincount(codes, weights=pred[a], minlength=W) / cnt for a in ARMS])
    tab["lf_arm_spread_level"] = pm.max(0) - pm.min(0)      # 井平均レベルの散らばり
    ptv = np.vstack([np.bincount(codes, weights=(pred[a] - pm[j][codes]) ** 2,
                                 minlength=W) / cnt for j, a in enumerate(ARMS)])
    tab["lf_arm_spread_shape"] = np.sqrt(ptv).max(0) - np.sqrt(ptv).min(0)
    tab["lf_arm_disagree"] = np.sqrt(
        np.bincount(codes, weights=P.std(0) ** 2, minlength=W) / cnt)

    tab.to_csv(ART / "well_table.csv", index=False)
    print(f"[save] {ART/'well_table.csv'}  {tab.shape}")

    # ---------------- 井別残差 Gram(oracle 天井計算用) ---------------------
    G = np.zeros((W, len(ARMS), len(ARMS)))
    for i, a in enumerate(ARMS):
        for j, b in enumerate(ARMS):
            if j < i:
                G[:, i, j] = G[:, j, i]
            else:
                G[:, i, j] = np.bincount(codes, weights=err[a] * err[b], minlength=W)
    np.save(ART / "gram.npy", G)
    # 検算: 一様重みの pooled RMSE が直接計算と一致するか
    w0 = np.full(len(ARMS), 1 / len(ARMS))
    g_rmse = np.sqrt(np.einsum("wij,i,j->", G, w0, w0) / N)
    d_rmse = rmse(sum(w0[i] * pred[a] for i, a in enumerate(ARMS)), target)
    assert abs(g_rmse - d_rmse) < 1e-8, f"Gram 検算 NG {g_rmse} vs {d_rmse}"
    print(f"[gate] OK Gram 検算(equal-weight) {g_rmse:.6f}")

    # ---------------- PS からの距離バンド別 --------------------------------
    dist = np.arange(N) - np.repeat(np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
    dist = dist.astype(np.float64)          # PS からの行数(=1ft 刻みなので ft と同義)
    bidx = np.digitize(dist, BANDS[1:-1])
    brows = []
    for b in range(len(BANDS) - 1):
        m = bidx == b
        if m.sum() == 0:
            continue
        row = {"band": f"{BANDS[b]}-{BANDS[b+1] if BANDS[b+1] < 10**8 else 'inf'}ft",
               "lo": BANDS[b], "n_rows": int(m.sum()),
               "persist": rmse(np.zeros(m.sum()), target[m])}
        for a in ARMS:
            row[a] = rmse(pred[a][m], target[m])
        brows.append(row)
    # 相対位置(評価ゾーン内 0-1)でも切る
    frac = dist / np.repeat(cnt, cnt)
    fidx = np.clip((frac * 10).astype(int), 0, 9)
    for b in range(10):
        m = fidx == b
        row = {"band": f"frac {b*10}-{(b+1)*10}%", "lo": -100 + b, "n_rows": int(m.sum()),
               "persist": rmse(np.zeros(m.sum()), target[m])}
        for a in ARMS:
            row[a] = rmse(pred[a][m], target[m])
        brows.append(row)
    bt = pd.DataFrame(brows)
    bt.to_csv(ART / "band_table.csv", index=False)
    print(f"[save] {ART/'band_table.csv'}  {bt.shape}")

    lf = [c for c in tab.columns if c.startswith("lf_")]
    orc = [c for c in tab.columns if c.startswith("or_")]
    json.dump({"n_rows": int(N), "n_wells": int(W), "arms": ARMS,
               "gate": {**GATE, "persistence": GATE_PERSIST},
               "leak_free_cols": lf, "oracle_cols": orc,
               "fault_thr": FAULT_THR, "bands": BANDS,
               "build_sec": round(time.time() - t0, 1)},
              open(ART / "meta.json", "w"), indent=1)
    print(f"[done] {time.time()-t0:.0f}s   lf={len(lf)}列 / oracle={len(orc)}列")


if __name__ == "__main__":
    main()

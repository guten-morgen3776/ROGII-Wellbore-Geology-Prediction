"""
exp034 step1 — 2つの「洗練版」base 予測子の leak-free per-point ΔTVT OOF を全773井で算出。

  * selector-PF (sp45): pub_nb/rogii-ridge-sp45-proj.ipynb の隠れ井エンジン。
      128-seed 多scale 尤度加重 PF アンサンブル {3,5,8,12} + 14-config beam を、
      井ごと(n_eval, z_span)6ビンで variant 出し分け(PF scale / beam混合 / persistence保持)。
      ★sp45 パッチ = PF 初期 spread 4.5(exp023 は 3.0)。seed 数は微レバー([[rogii-exp023-sel15-cv]])
      なので既定 64(=exp023, 10.37 実測, --seeds 128 で NB 完全一致も可)。
  * offset-UK-k4: EXP/exp029/exp029_offset_uk_k4.py。残差バリオグラム + 1次トレンドの
      Universal Kriging、近傍井 K=4(773 honest CV 最小 10.641, LB 12.005)。

両者とも **ラベル非使用 / self 除外** = 構造的 leak-free。出力 ΔTVT(= pred - last_known_tvt)を
EXP/exp033/method_preds.pkl の行順(=井 sorted, 井内は元 wellbore 行順)に厳密整列して保存。
整列の確証: 再計算した target(= TVT[eval] - last_known)が method_preds['target'] と一致するか hard-assert。

  python EXP/exp034/exp034_compute.py --procs 9 --seeds 64       # ~40-50 分
出力: EXP/exp034/exp034_components.npz  (sel_delta, uk_delta, sel_seed_std, well, target_recomp)
"""
from __future__ import annotations
import argparse
import glob
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN_DIR = ROOT / "input" / "train"
METHOD_PREDS = ROOT / "EXP" / "exp033" / "method_preds.pkl"

# offset-UK (exp029) を import して再利用(K=4 などの定数も同梱済)
sys.path.insert(0, str(ROOT / "EXP" / "exp029"))
import exp029_offset_uk_k4 as uk  # noqa: E402

# =============================================================================
# selector-PF (pub_nb/rogii-ridge-sp45-proj.ipynb 隠れ井エンジン, sp45)
#   PF/beam/selector は exp023_cv.py とバイト一致(spread のみ 4.5 にパラメタ化)
# =============================================================================
SELECTOR_N_EVAL_THRESHOLD = 4840.0
SELECTOR_Z_SPAN_THRESHOLDS = (136.73000000000016, 185.5133333333342)
SELECTOR_BIN_VARIANTS = {
    0: "pf_scale_5_hold_0.2",
    1: "pf_scale_3_hold_0.15",
    2: "pf_scale_12_beam_0.2_hold_0.15",
    3: "pf_scale_5_hold_0.15",
    4: "pf_scale_5_beam_0.05_hold_0.05",
    5: "pf_scale_12_beam_0.2_hold_0.05",
}
SELECTOR_GLOBAL_VARIANT = "pf_scale_8_hold_0.2"
SELECTOR_SCALES = (3.0, 5.0, 8.0, 12.0)
PF_SPREAD = 4.5  # ★ sp45 patch (rogii-ridge-sp45-proj). exp023 は 3.0


def run_particle_filter(hw, tw, n_particles=500, seed=42, spread=PF_SPREAD):
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return hw["TVT_input"].values.astype(float).copy(), 0.0
    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"]); last_Z = float(last["Z"]); last_MD = float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles
    rng = np.random.default_rng(seed)
    ls = last_tvt + last_Z
    pos = ls + spread * rng.standard_normal(N)  # sp45
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    out_vals = hw["TVT_input"].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d ** 2, 600.0)); lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum()); log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w ** 2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev_MD = md_v[i]
    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_lik_ensemble_scales(hw, tw, scales=SELECTOR_SCALES, n_particles=500, n_seeds=64, spread=PF_SPREAD):
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s, spread=spread)
        preds.append(p); liks.append(ll)
    pred_arr = np.stack(preds, 0)
    liks = np.array(liks); liks_n = liks - liks.max()
    out = {}
    for scale in scales:
        weights = np.exp(liks_n / float(scale)); weights /= weights.sum()
        out[f"pf_scale_{scale:g}"] = (weights[:, None] * pred_arr).sum(0)
    out["pf_mean"] = pred_arr.mean(0)
    # per-point seed dispersion (uncertainty gate); std across seeds (unweighted)
    out["_seed_std"] = pred_arr.std(0)
    return out


BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2), (10, 8.0, 64.0, 2), (8, 35.0, 220.0, 1),
    (10, 14.0, 90.0, 5), (20, 4.0, 36.0, 3), (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2), (20, 30.0, 200.0, 2), (15, 10.0, 80.0, 4),
    (25, 6.0, 50.0, 3), (10, 40.0, 300.0, 1), (12, 18.0, 120.0, 5),
    (30, 8.0, 70.0, 2), (10, 50.0, 400.0, 0),
]


def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n = len(hgr); nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])
    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()
    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))
    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC = mc * np.array([2.0, 1.0, 0.0, 1.0, 2.0])
    bidx = np.full(bs, si, dtype=np.int64)
    bcost = np.full(bs, np.inf); bcost[0] = 0.0; bn = 1
    result = np.zeros(n)
    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]
        ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)
        gr_e = (gv - tw_gr[ci]) ** 2 / es
        tot = bcost[:bn, None] + gr_e + MC[None, :]
        tot = np.where(valid, tot, np.inf)
        ni_f = ni.flatten(); tot_f = tot.flatten(); vf = valid.flatten()
        ni_f = ni_f[vf]; tot_f = tot_f[vf]
        order = np.argsort(tot_f); ni_s = ni_f[order]; tot_s = tot_f[order]
        _, first = np.unique(ni_s, return_index=True)
        ni_u = ni_s[first]; tot_u = tot_s[first]
        kept = min(bs, len(ni_u))
        top = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top = top[np.argsort(tot_u[top])]
        bidx[:kept] = ni_u[top]; bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:] = bidx[kept - 1]; bcost[kept:] = np.inf
        bn = kept
        result[step] = tw_tvt[bidx[0]]
    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return hw["TVT_input"].values.astype(float).copy()
    last_tvt = float(kn.iloc[-1]["TVT_input"])
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    gr_all = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)
    hgr = gr_all[ev.index]
    beam_results = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
                    for (bs, mc, es, r) in BEAM_CONFIGS]
    beam_mean = np.stack(beam_results, 0).mean(0)
    out = hw["TVT_input"].values.astype(float).copy()
    out[list(ev.index)] = beam_mean
    return out


def selector_well_code(hw):
    eval_mask = hw["TVT_input"].isna().to_numpy()
    n_eval = float(eval_mask.sum())
    z_eval = hw.loc[eval_mask, "Z"].values.astype(float)
    z_span = float(np.nanmax(z_eval) - np.nanmin(z_eval)) if len(z_eval) else 0.0
    n_bin = int(n_eval > SELECTOR_N_EVAL_THRESHOLD)
    z_bin = int(np.searchsorted(SELECTOR_Z_SPAN_THRESHOLDS, z_span, side="right"))
    code = n_bin + 2 * z_bin
    variant = SELECTOR_BIN_VARIANTS.get(code, SELECTOR_GLOBAL_VARIANT)
    return code, variant


def parse_selector_variant(name):
    parts = name.split("_")
    scale = float(parts[2]); beam_weight = 0.0; hold_weight = 0.0
    if "beam" in parts:
        beam_weight = float(parts[parts.index("beam") + 1])
    if "hold" in parts:
        hold_weight = float(parts[parts.index("hold") + 1])
    return scale, beam_weight, hold_weight


def apply_selector_variant(name, pf_by_scale, tvt_beam, last_known_tvt):
    scale, beam_weight, hold_weight = parse_selector_variant(name)
    base = pf_by_scale.get(f"pf_scale_{scale:g}")
    if base is None:
        base = pf_by_scale["pf_scale_8"]
    pred = (1.0 - beam_weight) * base + beam_weight * tvt_beam
    pred = (1.0 - hold_weight) * pred + hold_weight * last_known_tvt
    return pred


# =============================================================================
# worker: 1井で selector-PF と offset-UK-k4 の eval-zone ΔTVT を両方算出
# =============================================================================
_G = {}


def _init(ref, cloud, vgm, n_seeds, n_particles, spread):
    _G["ref"] = ref; _G["cloud"] = cloud; _G["vgm"] = vgm
    _G["n_seeds"] = n_seeds; _G["n_particles"] = n_particles; _G["spread"] = spread


def _work(wid):
    try:
        hw = pd.read_csv(TRAIN_DIR / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN_DIR / f"{wid}__typewell.csv")
        ev = hw["TVT_input"].isna().values
        n = int(ev.sum())
        if n == 0:
            return wid, None
        kn = hw["TVT_input"].notna().values
        last_known = float(hw["TVT_input"].values[kn][-1])
        true = hw["TVT"].values.astype(float)[ev]
        target_recomp = (true - last_known).astype(np.float32)

        # --- selector-PF (sp45) ---
        pf_by_scale = run_pf_lik_ensemble_scales(
            hw, tw, n_particles=_G["n_particles"], n_seeds=_G["n_seeds"], spread=_G["spread"])
        beam_full = run_beam_ensemble(hw, tw)
        _, variant = selector_well_code(hw)
        sel_full = apply_selector_variant(variant, pf_by_scale, beam_full, last_known)
        sel_delta = (sel_full[ev] - last_known).astype(np.float32)
        sel_seed_std = pf_by_scale["_seed_std"][ev].astype(np.float32)

        # --- offset-UK-k4 ---
        uk_out = uk.predict_well(hw, wid, _G["ref"], _G["cloud"], _G["vgm"])
        if uk_out is None:
            uk_delta = np.zeros(n, np.float32)
        else:
            pred_uk = uk_out[0]
            pred_uk = np.where(np.isfinite(pred_uk), pred_uk, last_known)
            uk_delta = (pred_uk[ev] - last_known).astype(np.float32)

        return wid, dict(n=n, sel_delta=sel_delta, uk_delta=uk_delta,
                         sel_seed_std=sel_seed_std, target_recomp=target_recomp)
    except Exception as e:  # pragma: no cover
        return wid, {"error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--seeds", type=int, default=64)
    ap.add_argument("--particles", type=int, default=500)
    ap.add_argument("--spread", type=float, default=PF_SPREAD)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    t0 = time.time()
    # 行順の正準 = method_preds(井 sorted, 井内 元順)
    mp = pd.read_pickle(METHOD_PREDS)
    mp_target = mp["target"].to_numpy(np.float32)
    mp_well = mp["well"].to_numpy()
    well_order = list(dict.fromkeys(mp_well.tolist()))   # first-seen order (== sorted)
    well_sizes = mp.groupby("well", sort=False).size()
    print(f"[canon] method_preds rows={len(mp)} wells={len(well_order)}", flush=True)

    wids = well_order if not args.limit else well_order[:args.limit]

    print(f"[uk] building offset reference from {len(list(TRAIN_DIR.glob('*__horizontal_well.csv')))} train wells ...", flush=True)
    train_files = sorted(glob.glob(str(TRAIN_DIR / "*__horizontal_well.csv")))
    ref, cloud, clouds = uk.build_reference(train_files)
    vgm = uk.fit_global_variograms(ref, clouds, verbose=True)

    print(f"[run] selector(sp45 spread={args.spread}, seeds={args.seeds}) + offset-UK-k4 "
          f"over {len(wids)} wells, procs={args.procs}", flush=True)

    results = {}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.procs, initializer=_init,
                             initargs=(ref, cloud, vgm, args.seeds, args.particles, args.spread)) as ex:
        for i, (wid, r) in enumerate(ex.map(_work, wids), 1):
            results[wid] = r
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  ...{i}/{len(wids)} ({el/60:.1f} min, {el/i:.2f}s/well)", flush=True)

    # --- assemble in canonical row order ---
    errs = {w: r["error"] for w, r in results.items() if r and "error" in r}
    if errs:
        print(f"[ERR] {len(errs)} wells errored:")
        for w, e in list(errs.items())[:10]:
            print("   ", w, e)

    sel = np.full(len(mp), np.nan, np.float32)
    ukd = np.full(len(mp), np.nan, np.float32)
    sstd = np.full(len(mp), np.nan, np.float32)
    tgt = np.full(len(mp), np.nan, np.float32)
    pos = 0
    for wid in well_order:
        sz = int(well_sizes[wid])
        r = results.get(wid)
        if r and "error" not in r and r is not None:
            assert r["n"] == sz, f"{wid}: n {r['n']} != method_preds {sz}"
            sel[pos:pos + sz] = r["sel_delta"]
            ukd[pos:pos + sz] = r["uk_delta"]
            sstd[pos:pos + sz] = r["sel_seed_std"]
            tgt[pos:pos + sz] = r["target_recomp"]
        pos += sz
    assert pos == len(mp)

    # --- alignment proof: recomputed target == method_preds target ---
    good = np.isfinite(tgt)
    max_abs = float(np.nanmax(np.abs(tgt[good] - mp_target[good])))
    print(f"\n[align] target match: max|Δ| = {max_abs:.6g} over {good.sum()} rows "
          f"({'OK' if max_abs < 1e-2 else 'MISMATCH!!'})")
    assert max_abs < 1e-2, "row alignment failed — selector/UK eval order != method_preds"

    # --- standalone pooled (delta-RMSE = official 773 CV) ---
    y = mp_target.astype(np.float64)
    def pooled(d):
        m = np.isfinite(d)
        return float(np.sqrt(np.mean((d[m].astype(np.float64) - y[m]) ** 2)))
    print(f"[pooled] selector-PF(sp45) = {pooled(sel):.4f}   (exp023 spread3/seed64 = 10.368)")
    print(f"[pooled] offset-UK-k4      = {pooled(ukd):.4f}   (exp029 = 10.641)")
    print(f"[pooled] flat              = {float(np.sqrt(np.mean(y**2))):.4f}   (exp001 = 15.9099)")

    out = HERE / "exp034_components.npz"
    np.savez_compressed(out, sel_delta=sel, uk_delta=ukd, sel_seed_std=sstd,
                        target=mp_target, well=mp_well.astype(str),
                        meta=np.array([args.seeds, args.particles, args.spread], float))
    print(f"\n[saved] {out}  ({out.stat().st_size/1e6:.1f} MB)   total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

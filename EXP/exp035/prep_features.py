"""
exp035 step1 — per-point 特徴量を「正準行順」で構築する。

正準行順 = exp034_components.npz の `well` 配列(= 井 sorted、井内は元 wellbore 行順、
評価ゾーン=TVT_input が NaN の行のみ)。各井で生ファイルを読み、評価ゾーン行の
target を再計算して **キャッシュ target と一致するか hard-assert**(exp034 と同じ整合確認)。

出力 exp035_features.npz の per-point 列(全て本番テスト合法、リーク列 ANCC..BUDA/真TVT 不使用):
  sel_delta, uk_delta, sel_seed_std            … exp034 キャッシュ(lin2 成分 + 不確実性)
  md_since                                     … exp019 キャッシュ(外挿度, suspect)
  gr_z, gr_missing, dgr, gr_mismatch           … 生GR から再構築(主信号)
  dz_dmd                                       … 生Z/MD から再構築(TVT=pos-Z の観測ドライバ)
  target, well, well_idx, group                … ラベル / 井 / 54型井群

checksum: flat=15.9099, lin2(fixed 0.627/0.707)≈8.57, sel≈10.586, uk≈10.641。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
COMP = ROOT / "EXP" / "exp034" / "exp034_components.npz"
CPTS = ROOT / "EXP" / "exp019" / "cache_points.npz"
WSTAT = ROOT / "EXP" / "exp019" / "cache_well_stats.csv"

LIN2_A, LIN2_B = 0.62727, 0.70731   # exp034 full-773 no-intercept LS


def main():
    comp = np.load(COMP, allow_pickle=True)
    sel = comp["sel_delta"].astype(np.float64)
    uk = comp["uk_delta"].astype(np.float64)
    sstd = comp["sel_seed_std"].astype(np.float64)
    target = comp["target"].astype(np.float64)
    well = comp["well"].astype(str)
    M = len(target)
    print(f"[load] exp034_components: {M:,} points")

    # canonical well order (first-seen == sorted), contiguous blocks per well
    well_order = list(dict.fromkeys(well.tolist()))
    print(f"[canon] {len(well_order)} wells")

    # md_since from exp019 cache (verify same ordering via d_true == target)
    cp = np.load(CPTS, allow_pickle=True)
    d_true = cp["d_true"].astype(np.float64)
    md_since = cp["md_since"].astype(np.float64)
    assert len(d_true) == M, "cache_points length mismatch"
    dmax = float(np.nanmax(np.abs(d_true - target)))
    print(f"[align] exp019 d_true vs exp034 target: max|Δ|={dmax:.3g} "
          f"({'OK same order' if dmax < 1e-2 else 'MISMATCH!!'})")
    assert dmax < 1e-2, "exp019/exp034 row order differ — md_since misaligned"

    # typewell group (54) + last_tvt from well_stats
    ws = pd.read_csv(WSTAT)
    grp_map = dict(zip(ws["wid"].astype(str), ws["typewell_group"].astype(int)))
    print(f"[group] {len(set(grp_map.values()))} unique typewell groups")

    # output buffers
    gr_z = np.zeros(M, np.float64)
    gr_missing = np.zeros(M, np.float64)
    dgr = np.zeros(M, np.float64)
    gr_mismatch = np.zeros(M, np.float64)
    dz_dmd = np.zeros(M, np.float64)
    group = np.zeros(M, np.int32)
    well_idx = np.zeros(M, np.int32)

    pos = 0
    max_tgt_dev = 0.0
    miss_grp = 0
    for wi, wid in enumerate(well_order):
        # contiguous block for this well
        sz = 0
        j = pos
        while j < M and well[j] == wid:
            sz += 1
            j += 1
        sl = slice(pos, pos + sz)

        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")
        ev = hw["TVT_input"].isna().values
        kn = ~ev
        assert int(ev.sum()) == sz, f"{wid}: eval {int(ev.sum())} != block {sz}"

        last_known = float(hw["TVT_input"].values[kn][-1])
        true_ev = hw["TVT"].values.astype(float)[ev]
        tgt_recomp = true_ev - last_known
        max_tgt_dev = max(max_tgt_dev, float(np.max(np.abs(tgt_recomp - target[sl]))))

        # --- typewell GR(TVT) lookup table ---
        tw_s = tw.sort_values("TVT")
        tw_tvt = tw_s["TVT"].values.astype(float)
        tw_gr_raw = tw_s["GR"].values.astype(float)
        tw_gr_mean = np.nanmean(tw_gr_raw)
        tw_gr = np.where(np.isfinite(tw_gr_raw), tw_gr_raw, tw_gr_mean)

        # --- horizontal GR: PF-style interpolate + missing flag ---
        gr_raw = hw["GR"].values.astype(float)
        gr_interp = (hw["GR"].interpolate(limit_direction="both")
                     .fillna(tw_gr_mean).values.astype(float))
        miss_full = ~np.isfinite(gr_raw)

        # known-zone robust standardize stats (pre-PS only — no eval/target leak)
        gk = gr_raw[kn]
        med = np.nanmedian(gk)
        q25, q75 = np.nanpercentile(gk, [25, 75])
        scale = max((q75 - q25) / 1.349, 1e-3)
        gr_z_full = np.clip((gr_interp - med) / scale, -6, 6)

        # PF clean GR-noise scale gs (for mismatch normalization)
        tw_at_k = np.interp(hw["TVT_input"].values[kn], tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(gk - tw_at_k), 10.0, 60.0))

        # UK-predicted ABSOLUTE TVT → expected GR from typewell (never true TVT)
        uk_abs = last_known + uk[sl]
        exp_gr = np.interp(uk_abs, tw_tvt, tw_gr)
        mismatch_ev = np.clip((gr_interp[ev] - exp_gr) / gs, -6, 6)

        # dz/dmd over full well, then slice eval (first eval step links to last known)
        Z = hw["Z"].values.astype(float)
        MD = hw["MD"].values.astype(float)
        grad = np.zeros(len(Z))
        grad[1:] = (Z[1:] - Z[:-1]) / np.clip(MD[1:] - MD[:-1], 1e-6, None)

        # eval-zone slices
        gz = gr_z_full[ev]
        dgr_ev = np.zeros(sz)
        if sz > 1:
            dgr_ev[1:] = np.diff(gz)

        gr_z[sl] = np.nan_to_num(gz)
        gr_missing[sl] = miss_full[ev].astype(float)
        dgr[sl] = np.nan_to_num(dgr_ev)
        gr_mismatch[sl] = np.nan_to_num(mismatch_ev)
        dz_dmd[sl] = np.nan_to_num(grad[ev])
        well_idx[sl] = wi
        g = grp_map.get(wid, -1)
        if g < 0:
            miss_grp += 1
        group[sl] = g

        pos += sz
        if (wi + 1) % 100 == 0:
            print(f"  ...{wi+1}/{len(well_order)} wells", flush=True)

    assert pos == M
    print(f"[align] recomputed target vs cache: max|Δ|={max_tgt_dev:.3g} "
          f"({'OK' if max_tgt_dev < 1e-2 else 'MISMATCH!!'})")
    assert max_tgt_dev < 1e-2, "row alignment failed"
    if miss_grp:
        print(f"[warn] {miss_grp} points without typewell_group (group=-1)")

    # ---- checksums (delta-RMSE = official 773 pooled CV) ----
    def pooled(pred):
        return float(np.sqrt(np.mean((pred - target) ** 2)))
    flat = float(np.sqrt(np.mean(target ** 2)))
    lin2 = pooled(LIN2_A * sel + LIN2_B * uk)
    print("\n=== checksums ===")
    print(f"  flat persistence  = {flat:.4f}   (exp001 = 15.9099)")
    print(f"  selector-PF       = {pooled(sel):.4f}   (exp034 = 10.586)")
    print(f"  offset-UK         = {pooled(uk):.4f}   (exp034 = 10.641)")
    print(f"  lin2 fixed coeffs = {lin2:.4f}   (exp034 full-fit pooled = 8.568)")

    out = HERE / "exp035_features.npz"
    np.savez_compressed(
        out,
        sel_delta=sel.astype(np.float32), uk_delta=uk.astype(np.float32),
        sel_seed_std=sstd.astype(np.float32), md_since=md_since.astype(np.float32),
        gr_z=gr_z.astype(np.float32), gr_missing=gr_missing.astype(np.float32),
        dgr=dgr.astype(np.float32), gr_mismatch=gr_mismatch.astype(np.float32),
        dz_dmd=dz_dmd.astype(np.float32), target=target.astype(np.float32),
        well=well, well_idx=well_idx, group=group,
    )
    print(f"\n[saved] {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

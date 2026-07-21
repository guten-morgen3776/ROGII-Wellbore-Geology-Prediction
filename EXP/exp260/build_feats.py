"""exp260 特徴生成: PF / HMM / GR・幾何 を 3 ステージで作り、4ft 系列にまとめる。

ステージ分割の理由: PF は prange で全コアを1プロセスが使い、HMM は spawn Pool(8) で
スレッドを1に固定する — 同時に走らせるとオーバーサブスクライブするので分ける
(exp223/run773_hmm.py の運用に合わせた)。

  stage pf   : exp160 pf_numba (CPU, 全コア prange)      → cache_pf_{tag}.npz
  stage hmm  : exp223 hmm2 (spawn Pool, 1 thread/proc)   → cache_hmm_{tag}.npz
  stage asm  : GR/幾何/look-ahead を足して 4ft 系列化     → feats_{tag}.pkl

tag = "orig"(元の井) / "cut"(prefix-cut した井)。

使い方 (EXP/exp008/.venv/bin/python で実行):
  python build_feats.py --stage cuts
  python build_feats.py --stage pf  --tag orig
  python build_feats.py --stage pf  --tag cut
  python build_feats.py --stage hmm --tag orig
  python build_feats.py --stage hmm --tag cut
  python build_feats.py --stage asm --tag orig
  python build_feats.py --stage asm --tag cut
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common260 as C  # noqa: E402

PF_SCALES = (1.0, 5.0, 20.0)   # likelihood temperature 3種(1カーネル走行から得る)
PF_SEEDS = 128
GR_OFFSETS = (-10.0, 0.0, 10.0)  # 固定 TVT オフセットでの GR ミスマッチ

HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")

FEATURE_NAMES = [
    # (A) GR
    "gr_raw", "gr_smooth", "gr_gap", "gr_localstd",
    # (B) 幾何 + 合法 look-ahead
    "z_rel", "dzdmd", "md_since", "la_z_100", "la_z_400",
    "la_gr_100", "la_grstd_100", "dist_to_end",
    # (C) PF 事後
    "pf_d_s1", "pf_d_s5", "pf_d_s20", "pf_spread", "pf_dip",
    "pf_grmis_m10", "pf_grmis_0", "pf_grmis_p10",
    # (D) HMM 事後
    "hmm_d", "hmm_std", "hmm_pf_diff",
]
CUT_DIR = os.path.join(HERE, "cut_wells")


def _base_dir(tag):
    if tag == "orig":
        import pf_common
        return pf_common.train_dir()
    return CUT_DIR


# ------------------------------------------------------------------ stage: cuts
def stage_cuts(args):
    import pf_common
    import prep_cuts
    wids = pf_common.list_train_wells()
    print(f"[cuts] train wells = {len(wids)}")
    info, skipped = prep_cuts.build_cut_set(pf_common.train_dir(), CUT_DIR, wids,
                                            n_splits=1, min_known=20)
    prep_cuts.sanity_report(pf_common.train_dir(), CUT_DIR, info)
    np.savez_compressed(os.path.join(HERE, "cut_info.npz"),
                        wids=np.array(list(info)),
                        k=np.array([info[w]["k"] for w in info]),
                        cut_row=np.array([info[w]["cut_row"] for w in info]),
                        n_syn=np.array([info[w]["n_syn"] for w in info]),
                        skipped=np.array(skipped))
    print(f"[cuts] wrote cut_info.npz ({len(info)} wells)")


# -------------------------------------------------------------------- stage: pf
def stage_pf(args):
    import pf_common
    import pf_store
    base = _base_dir(args.tag)
    wids = sorted(w for w in pf_common.list_train_wells()
                  if os.path.exists(os.path.join(base, f"{w}__horizontal_well.csv")))
    if args.limit:
        wids = wids[:args.limit]
    print(f"[pf/{args.tag}] {len(wids)} wells, base={base}")

    out = {}
    t0 = time.time()
    for i, wid in enumerate(wids):
        S = pf_common.prep_well(wid, base)
        if S is None:
            continue
        preds, liks = pf_store.run_ens_store(S, n_seeds=PF_SEEDS, grid=True)
        rec = {f"s{int(s)}": pf_store.combine(preds, liks, s).astype(np.float32) for s in PF_SCALES}
        rec["spread"] = pf_store.seed_spread(preds, liks, 5.0).astype(np.float32)
        out[wid] = rec
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(wids)}  {el:.0f}s  eta {el/(i+1)*(len(wids)-i-1):.0f}s", flush=True)

    flat = {}
    for wid, rec in out.items():
        for k, v in rec.items():
            flat[f"{wid}|{k}"] = v
    path = os.path.join(HERE, f"cache_pf_{args.tag}.npz")
    np.savez_compressed(path, **flat)
    print(f"[pf/{args.tag}] wrote {path}  ({len(out)} wells, {time.time()-t0:.0f}s)")


# ------------------------------------------------------------------- stage: hmm
def _hmm_one(a):
    wid, base = a
    import pf_common
    from hmm2 import run_hmm2
    try:
        hw, tw = pf_common.load_well(wid, base)
        if hw["TVT_input"].isna().sum() == 0 or hw["TVT_input"].notna().sum() < 5:
            return None
        r = run_hmm2(hw, tw, **HMM_CFG)
        return wid, r["mean_eval"].astype(np.float32), r["std_eval"].astype(np.float32)
    except Exception as e:  # noqa: BLE001
        print(f"  [hmm] {wid} failed: {e}", flush=True)
        return None


def stage_hmm(args):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    import multiprocessing as mp
    import pf_common
    base = _base_dir(args.tag)
    wids = sorted(w for w in pf_common.list_train_wells()
                  if os.path.exists(os.path.join(base, f"{w}__horizontal_well.csv")))
    if args.limit:
        wids = wids[:args.limit]
    print(f"[hmm/{args.tag}] {len(wids)} wells, base={base}, procs={args.procs}")

    t0 = time.time()
    ctx = mp.get_context("spawn")
    flat = {}
    done = 0
    with ctx.Pool(args.procs) as pool:
        for r in pool.imap_unordered(_hmm_one, [(w, base) for w in wids], chunksize=2):
            done += 1
            if r is not None:
                wid, m, s = r
                flat[f"{wid}|mean"] = m
                flat[f"{wid}|std"] = s
            if done % 50 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(wids)}  {el:.0f}s  eta {el/done*(len(wids)-done):.0f}s", flush=True)
    path = os.path.join(HERE, f"cache_hmm_{args.tag}.npz")
    np.savez_compressed(path, **flat)
    print(f"[hmm/{args.tag}] wrote {path}  ({len(flat)//2} wells, {time.time()-t0:.0f}s)")


# ------------------------------------------------------------------- stage: asm
def _assemble_well(wid, base, pf, hmm, fold):
    """1井分の 4ft 系列サンプルを組む。特徴は 1ft で計算してから間引く。"""
    import pf_common
    hw, tw = pf_common.load_well(wid, base)
    ev = hw["TVT_input"].isna().values
    n_eval = int(ev.sum())
    if n_eval < 8 * C.STRIDE:
        return None
    kn = hw[hw["TVT_input"].notna()]
    if len(kn) < 5:
        return None
    last_tvt = float(kn["TVT_input"].iloc[-1])
    last_Z = float(kn["Z"].iloc[-1])
    last_MD = float(kn["MD"].iloc[-1])

    md = hw["MD"].to_numpy(float)[ev]
    z = hw["Z"].to_numpy(float)[ev]
    gr_orig = hw["GR"].to_numpy(float)[ev]
    gr = hw["GR"].interpolate(limit_direction="both").to_numpy(float)[ev]
    gap = np.isnan(gr_orig).astype(np.float64)
    if np.isnan(gr).any():
        gr = np.nan_to_num(gr, nan=float(np.nanmean(hw["GR"])) if hw["GR"].notna().any() else 0.0)

    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].to_numpy(float)
    tw_gr = tw_s["GR"].ffill().bfill().to_numpy(float)

    # --- (A) GR
    gr_sm = C.savgol(gr, 21, 2)
    gr_sd = C.roll_std(gr, 21)
    # --- (B) 幾何 + look-ahead (X/Y/Z は 0.01ft 量子化 → 微分は savgol 必須)
    z_rel = z - last_Z
    dzdmd = C.savgol(z, 31, 2, deriv=1, delta=1.0)
    md_since = (md - last_MD) / 1000.0
    la_z100 = C.fwd_mean(z_rel, 100)
    la_z400 = C.fwd_mean(z_rel, 400)
    la_gr100 = C.fwd_mean(gr, 100)
    la_grsd100 = C.fwd_std(gr, 100)
    dist_end = (md[-1] - md) / 1000.0
    # --- (C) PF
    pf_s1 = pf[f"{wid}|s1"].astype(np.float64) - last_tvt
    pf_s5 = pf[f"{wid}|s5"].astype(np.float64) - last_tvt
    pf_s20 = pf[f"{wid}|s20"].astype(np.float64) - last_tvt
    pf_sp = pf[f"{wid}|spread"].astype(np.float64)
    pf_dip = C.savgol(pf_s5, 101, 2, deriv=1, delta=1.0)
    grmis = []
    for off in GR_OFFSETS:
        tw_at = np.interp(pf_s5 + last_tvt + off, tw_tvt, tw_gr)
        grmis.append(np.abs(gr - tw_at))
    # --- (D) HMM
    hm = hmm[f"{wid}|mean"].astype(np.float64) - last_tvt
    hs = hmm[f"{wid}|std"].astype(np.float64)

    cols = [gr, gr_sm, gap, gr_sd,
            z_rel, dzdmd, md_since, la_z100, la_z400, la_gr100, la_grsd100, dist_end,
            pf_s1, pf_s5, pf_s20, pf_sp, pf_dip, grmis[0], grmis[1], grmis[2],
            hm, hs, hm - pf_s5]
    for nm, c in zip(FEATURE_NAMES, cols):
        assert len(c) == n_eval, f"{wid}/{nm}: {len(c)} vs {n_eval}"
    F1 = np.stack(cols, 1)                       # (n_eval, C) @1ft
    F4 = C.decimate(F1).astype(np.float32)       # (L, C)      @4ft

    true1 = hw["TVT"].to_numpy(float)[ev]
    tgt4 = (C.decimate(true1) - last_tvt).astype(np.float32)

    return dict(wid=wid, fold=fold, features=F4, target4=tgt4,
                target_tvt=true1.astype(np.float32), n_eval=n_eval,
                last_tvt=last_tvt, n4=F4.shape[0])


def stage_asm(args):
    import joblib
    import pf_common
    base = _base_dir(args.tag)
    pf = dict(np.load(os.path.join(HERE, f"cache_pf_{args.tag}.npz")))
    hmm = dict(np.load(os.path.join(HERE, f"cache_hmm_{args.tag}.npz")))
    fmap = C.load_fold_map()
    C.persist_fold_map(fmap)

    wids = sorted({k.split("|")[0] for k in pf} & {k.split("|")[0] for k in hmm} & set(fmap))
    print(f"[asm/{args.tag}] {len(wids)} wells with PF+HMM+fold")
    wells = []
    for i, wid in enumerate(wids):
        w = _assemble_well(wid, base, pf, hmm, fmap[wid])
        if w is not None:
            wells.append(w)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(wids)}", flush=True)

    nan = sum(int(np.isnan(w["features"]).sum()) for w in wells)
    print(f"[asm/{args.tag}] {len(wells)} wells, C={wells[0]['features'].shape[1]}, NaN={nan}")
    if nan:
        for w in wells:
            np.nan_to_num(w["features"], copy=False)
        print("  → NaN を 0 埋めした")
    if args.tag == "orig":
        C.assert_flat_anchor(wells)
    path = os.path.join(HERE, f"feats_{args.tag}.pkl")
    joblib.dump(wells, path, compress=3)
    print(f"[asm/{args.tag}] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cuts", "pf", "hmm", "asm"])
    ap.add_argument("--tag", default="orig", choices=["orig", "cut"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    {"cuts": stage_cuts, "pf": stage_pf, "hmm": stage_hmm, "asm": stage_asm}[args.stage](args)


if __name__ == "__main__":
    main()

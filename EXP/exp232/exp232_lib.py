"""
exp232 — exp176(U2Net 5段 / refined31)の likpf を **exp180 GPU(CUDA)PF** で作り直し、
773井 honest CV を Kaggle 上で計測する本体ライブラリ。

■ 何を差し替えるか(ユーザ指示 2026-07-13: 「likpf 4列のみ」)
    refined31(31ch) のうち likpf_s3/s5/s8/s12_d(31ch内 pos 17/18/19/20)だけを
    exp180 の CUDA PF で作り直す。残り 27列(gr/beam/dtw/form/pf_ancc/pf_ens/pf_std/tdpf/dtw_vs_pf …)は
    u2net_core の既存エンジンのまま = **bit 一致**(クリーンな単一変数 A/B)。

■ 3-pass アーキテクチャ(CUDA と multiprocessing を交差させない)
    pass1: CPU 56特徴ビルド(joblib 4proc)。**lik_pf は stub 化して skip**
           → build_well_features L1319-1322 の `likpf_out.get(k, np.full(nh,last_tvt))` フォールバックで
             likpf 4列は delta=0 のプレースホルダになる(他列は一切変わらない)。
           これで CPU ビルドは 10.2s/well → 1.6s/well(実測: lik_pf が全体の85%)。
    pass2: **GPU likpf**(exp180 pf_cuda, 128seed×512粒子, 単一プロセス)= treatment。
    pass2': (任意) **CPU likpf**(u2net_core 純正, 128seed×500粒子, spread4.5)= control。
           = exp176 control_r31(honest CV 9.2731)の再現アーム。
    pass3: likpf 4列を注入 → 31ch キャッシュ → GroupKFold(5) で U2Net(5段)学習 → pooled honest CV。

  ★pass1+pass2' が「元の build_well_features を丸ごと走らせる」のと **bit 一致**することは
    ローカルで検証済(standalone lik_pf(hw,tw,seed_base=md5(wid)) − last_tvt == 既存 features_cache の
    col32-35, max|Δ|=0)。=> 分解は無害。

■ 参照値(exp176, Mac MPS 学習)
    control_r31 (旧 CPU likpf spread4.5)      honest CV 9.2731
    treat_r31   (exp160 正準 CPU PF spread2.0) honest CV 9.2589   → 実提出 LB 9.107
    persistence(集計健全性の検算)              15.9099
"""
import os
import sys
import json
import time
import hashlib
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
from sklearn.model_selection import GroupKFold

import u2net_core as U
from model5 import SCA_U2Net_Reg_5

# exp147 5段モデルを U2Net の既定クラスとして使う(exp176 retrain_r31.py と同一)
U.SCA_U2Net_Reg = SCA_U2Net_Reg_5

# ---------------------------------------------------------------------------
# 定数(exp137 feat_importance.npy の dImp>=0 = refined31。値はローカルで確定済)
# ---------------------------------------------------------------------------
KEEP_IDX = [0, 2, 3, 4, 6, 7, 11, 12, 14, 21, 22, 25, 26, 28, 29, 30, 31,
            32, 33, 34, 35, 36, 39, 42, 43, 45, 46, 49, 50, 51, 52]
NAMES31 = ['gr', 'gr_env', 'dz_dmd', 'dx_dmd', 'beam_cons_d', 'beam_sm5_d', 'pf_ancc_d',
           'pf_ens_d', 'pf_std', 'dtw_stoch_mean_d', 'dtw_r50_d', 'dtw_slope_mean',
           'form_mean_d', 'tvtF_ANCC_d', 'tvtF_BUDA_d', 'tvt_dense_d', 'tvt_densew_d',
           'likpf_s3_d', 'likpf_s5_d', 'likpf_s8_d', 'likpf_s12_d', 'tdbc_n5', 'tdpf_n5',
           'tddtw_n5', 'tddtw_0', 'dtw_vs_beam', 'dtw_vs_pf', 'sig_std', 'dtw_stoch_cv',
           'md_since', 'frac']
LIKPF_COL56 = {32: "pf_scale_3", 33: "pf_scale_5", 34: "pf_scale_8", 35: "pf_scale_12"}
LIKPF_SCALE = {32: 3.0, 33: 5.0, 34: 8.0, 35: 12.0}
LIKPF_POS31 = {32: 17, 33: 18, 34: 19, 35: 20}
NONLIK_POS31 = [p for p in range(31) if p not in LIKPF_POS31.values()]
SCALES = (3.0, 5.0, 8.0, 12.0)

PERSISTENCE_REF = 15.9099   # exp001 / CLAUDE.md の公式773 CV アンカー
EXP176_CTRL = 9.2731        # exp176 control_r31 (旧 CPU likpf)
EXP176_E160 = 9.2589        # exp176 treat_r31   (exp160 正準 CPU PF) → LB 9.107
N_SPLITS = 5


def well_seed(wid):
    """build_well_features L1207 と同一の per-well seed。"""
    return int(hashlib.md5(wid.encode()).hexdigest(), 16) % (2 ** 31)


def _sanity_names():
    assert len(KEEP_IDX) == 31 and len(NAMES31) == 31
    got = [U.FEATURE_NAMES[i] for i in KEEP_IDX]
    assert got == NAMES31, f"refined31 名不一致: {got}"
    for c, p in LIKPF_POS31.items():
        assert KEEP_IDX[p] == c


# ===========================================================================
# pass1: CPU 56特徴ビルド(likpf は stub 化して skip)
# ===========================================================================
_LIKPF_REAL = U.lik_pf   # ★親では絶対に差し替えない(CPU likpf pass が使う純正エンジン)


def _likpf_stub(hw, tw, *a, **kw):
    """空 dict を返す = build_well_features 側の `.get(k, np.full(nh,last_tvt))` に落ちる。
    likpf 4列は delta=0 のプレースホルダになり、**他の52列は一切変わらない**
    (lik_pf の戻り値は likpf 4列以外のどこからも参照されていない: u2net_core L1318-1322 のみ)。"""
    return {}, np.array([], dtype=int)


def _init_worker(fi, di, skip_likpf):
    U._FI = fi
    U._DI = di
    if skip_likpf:
        U.lik_pf = _likpf_stub


def _build_one(hw_p, tw_p):
    try:
        return U.build_well_features(hw_p, tw_p, True)
    except Exception as e:  # 1井の失敗で全体を落とさない
        print(f"  [warn] build failed {Path(hw_p).stem}: {type(e).__name__}: {e}", flush=True)
        return None


def _pool_ctx():
    # Kaggle(Linux)=fork(親の _FI/_DI/JIT を継承して速い) / Mac=spawn(fork は不安定)
    return mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")


def build_base_features(train_dir, n_jobs=4, skip_likpf=True, cache_path=None,
                        only_wids=None, logger=print):
    """773井 × 56特徴。skip_likpf=True なら likpf 4列は delta=0 プレースホルダ(後で注入)。

    only_wids: テスト用の部分集合(★空間 imputer は必ず全773井から作る = exp137/exp176 と同一。
               CLAUDE.md「スコアは773フルで」に反しないよう、これは配線検証専用)。
    """
    train_dir = Path(train_dir)
    if cache_path and Path(cache_path).exists():
        logger(f"[feat] cache hit -> {cache_path}")
        return joblib.load(cache_path)

    hw_paths = sorted(train_dir.glob("*__horizontal_well.csv"))
    wids = [p.stem.replace("__horizontal_well", "") for p in hw_paths]
    logger(f"[feat] {len(wids)} wells; building spatial imputers (all-well, self-excluded) ...")
    t0 = time.time()
    fi = U.FormationPlaneKNN(wids, train_dir)
    di = U.DenseANCCImputer(wids, train_dir)
    logger(f"[feat] imputers built in {time.time()-t0:.0f}s")

    sel = set(only_wids) if only_wids else None
    args = [(str(p), str(train_dir / f"{w}__typewell.csv"))
            for p, w in zip(hw_paths, wids)
            if (train_dir / f"{w}__typewell.csv").exists() and (sel is None or w in sel)]
    logger(f"[feat] building {len(args)} wells (n_jobs={n_jobs}, skip_likpf={skip_likpf}) ...")
    t0 = time.time()
    with _pool_ctx().Pool(n_jobs, initializer=_init_worker, initargs=(fi, di, skip_likpf)) as pool:
        raw = pool.starmap(_build_one, args, chunksize=4)
    wd = [r for r in raw if r is not None]
    logger(f"[feat] built {len(wd)}/{len(args)} wells in {time.time()-t0:.0f}s "
           f"({(time.time()-t0)/max(len(wd),1):.2f} s/well)")
    assert wd and wd[0]["features"].shape[1] == 56
    if cache_path:
        joblib.dump(wd, cache_path, compress=3)
        logger(f"[feat] cached -> {cache_path}")
    return wd


# ===========================================================================
# pass2': CPU likpf(u2net_core 純正 = exp176 control_r31 と同一エンジン)
# ===========================================================================
def _likpf_cpu_one(wid, train_dir):
    try:
        hw = pd.read_csv(os.path.join(train_dir, f"{wid}__horizontal_well.csv"))
        tw = pd.read_csv(os.path.join(train_dir, f"{wid}__typewell.csv"))
        out, _ = _LIKPF_REAL(hw, tw, seed_base=well_seed(wid))   # ★純正(stub でない)
        if not out:
            return wid, None
        ev = hw[hw["TVT_input"].isna()]
        kn = hw[hw["TVT_input"].notna()]
        md_since = (ev["MD"].values.astype(np.float64) - float(kn.iloc[-1]["MD"]))
        return wid, dict(md_since=md_since,
                         likpf={LIKPF_SCALE[c]: np.asarray(out[k], np.float32)
                                for c, k in LIKPF_COL56.items()})
    except Exception as e:
        print(f"  [warn] cpu likpf failed {wid}: {type(e).__name__}: {e}", flush=True)
        return wid, None


def compute_likpf_cpu(train_dir, wids, n_jobs=4, logger=print):
    """u2net_core 純正 lik_pf(128seed×500粒子, init_spread4.5, per-well seed)を 773井分。
    = exp137/exp176 の features_cache col32-35 と **bit 一致**(ローカル検証済)。"""
    t0 = time.time()
    logger(f"[cpu-likpf] {len(wids)} wells (n_jobs={n_jobs}, ~8.3 s/well/core) ...")
    args = [(w, str(train_dir)) for w in wids]
    with _pool_ctx().Pool(n_jobs) as pool:
        res = pool.starmap(_likpf_cpu_one, args, chunksize=2)
    out = {w: d for w, d in res if d is not None}
    logger(f"[cpu-likpf] done {len(out)}/{len(wids)} in {time.time()-t0:.0f}s "
           f"({(time.time()-t0)/max(len(out),1):.2f} s/well wall)")
    return out


# ===========================================================================
# pass2: GPU likpf(exp180 CUDA PF)= treatment
# ===========================================================================
def compute_likpf_gpu(wids, n_seeds=128, prec="f32", logger=print):
    """exp180 pf_cuda(numba.cuda fused kernel)で likpf 4scale。

    合成式は exp176 pf_numba_diag.run_ens_multi と同一: softmax(liks/scale) で seed 集約。
    CPU(exp160)との差は exp180 が文書化した3点のみ(RNG=xoroshiro / 粒子512 / f32)。
    """
    import pf_common as PC
    import pf_cuda
    import gpu_likpf as GL

    if not pf_cuda.cuda_available():
        raise RuntimeError("CUDA が使えません。Kaggle の Accelerator を GPU(T4 x2 等)にしてください。")
    base = PC.train_dir()
    return GL.build_likpf_all(wids, lambda w: PC.prep_well(w, base=base),
                              n_seeds=n_seeds, scales=SCALES, prec=prec, logger=logger)


# ===========================================================================
# pass2'': (任意) exp160 正準 CPU PF による likpf = exp176 treat_r31 と同一エンジン
#          GPU 版との「完全ペア(同一物理・同一 prep, RNG/粒子/精度だけ違う)」比較用。
#          ★Kaggle 4コアで ~2.5h(exp180 実測 9018s/773井)かかるので既定 OFF。
# ===========================================================================
def _likpf_e160_one(wid, train_dir):
    import pf_common as PC
    import pf_numba_diag as PD
    try:
        S = PC.prep_well(wid, base=str(train_dir))
        if S is None:
            return wid, None
        r = PD.run_ens_multi(S, n_seeds=128, n_particles=500, scales=SCALES,
                             diag_scale=5.0, grid=True)
        return wid, dict(md_since=(np.asarray(S["md_v"], np.float64) - float(S["last_MD"])),
                         likpf={float(sc): r["likpf"][float(sc)].astype(np.float32) for sc in SCALES})
    except Exception as e:
        print(f"  [warn] e160 likpf failed {wid}: {type(e).__name__}: {e}", flush=True)
        return wid, None


def compute_likpf_e160(train_dir, wids, logger=print, log_every=50):
    """★逐次実行(プロセス並列にしない)。_ens_diag は numba prange で seed 並列するので、
    4プロセス×prange(4スレッド)にすると 4コアに16スレッドが乗って thrash する。
    逐次+prange(4) が exp180 が numba baseline を測った条件(9018s/773井)と同一。"""
    t0 = time.time()
    logger(f"[e160-likpf] {len(wids)} wells (serial + numba prange) — ★Kaggle 4コアで ~2.5h 見込み ...")
    out = {}
    for k, w in enumerate(wids):
        wid, d = _likpf_e160_one(w, train_dir)
        if d is not None:
            out[wid] = d
        if log_every and (k + 1) % log_every == 0:
            el = time.time() - t0
            logger(f"[e160-likpf] {k+1}/{len(wids)}  {el:.0f}s  ETA {el/(k+1)*(len(wids)-k-1):.0f}s")
    logger(f"[e160-likpf] done {len(out)}/{len(wids)} in {time.time()-t0:.0f}s")
    return out


# ===========================================================================
# pass3: 31ch キャッシュ組み立て(likpf 4列を注入)
# ===========================================================================
def _align(src_ms, dst_ms):
    """exp176 build_cache_r31._align と同一。通常は完全一致(同じ ev 行)。"""
    if len(src_ms) == len(dst_ms) and np.allclose(src_ms, dst_ms, atol=1e-2):
        return np.arange(len(dst_ms)), np.ones(len(dst_ms), bool)
    pos = np.clip(np.searchsorted(src_ms, dst_ms), 0, len(src_ms) - 1)
    ok = np.abs(src_ms[pos] - dst_ms) < 1.0
    return pos, ok


def assemble_r31(wd56, likpf_map, tag, logger=print):
    """56ch(likpf=0 プレースホルダ) + {wid: {md_since, likpf{scale:abs_tvt}}} → refined31(31ch)。"""
    _sanity_names()
    out = []
    n_ok = 0
    n_missing = 0
    for d in wd56:
        wid = d["wid"]
        ms = np.asarray(d["md_since"], np.float64)
        f31 = d["features"][:, KEEP_IDX].astype(np.float32).copy()
        rec = {k: d[k] for k in ("wid", "n_eval", "md_since", "last_tvt")}
        if "target" in d:
            rec["target"] = d["target"]
        last_tvt = np.float32(d["last_tvt"])

        p = likpf_map.get(wid)
        if p is None:
            n_missing += 1
        else:
            align, ok = _align(np.asarray(p["md_since"], np.float64), ms)
            if ok.all():
                n_ok += 1
            for c, pos in LIKPF_POS31.items():
                col = np.asarray(p["likpf"][LIKPF_SCALE[c]], np.float32)[align] - last_tvt  # delta 空間
                f31[:, pos] = np.where(ok, np.nan_to_num(col), f31[:, pos]).astype(np.float32)
        rec["features"] = f31
        out.append(rec)
    logger(f"[assemble/{tag}] wells={len(out)} align_ok={n_ok} missing_likpf={n_missing}")
    if n_missing:
        logger(f"  ⚠ {n_missing} 井で likpf 欠損 → その井は delta=0(persistence)のまま")
    return out


MIN_LIKPF_CORR = 0.50   # exp176 実測 773フル: 旧 +0.75 / exp160 +0.76 → 0.5 を下回ったら PF が壊れている


def gate_report(wd31_ref, wd31_new, logger=print, ref_name="ctrl(CPU likpf)",
                new_name="gpu (CUDA likpf)"):
    """健全性ゲート。全て満たせば True。

    (1) flat-persistence pooled == 15.9099   … 集計が公式773 CV と同一であることの検算(773井時のみ)
    (2) 非likpf 27列が2アームで bit 一致      … likpf 4列だけが差 = クリーンな単一変数 A/B
    (3) likpf 4列の corr(target) >= 0.50     … PF が実際に効いている(壊れた PF なら corr≈0 に落ちる)
    """
    ok = True
    # target は delta 空間(true_tvt − last_tvt) → flat-persistence の予測は 0
    tgt_all = np.concatenate([d["target"].astype(np.float64) for d in wd31_new])
    p = float(np.sqrt(np.mean(tgt_all ** 2)))
    if len(wd31_new) == 773:
        hit = abs(p - PERSISTENCE_REF) < 1e-3
        ok &= hit
        logger(f"[gate] flat-persistence pooled = {p:.4f}  (expect {PERSISTENCE_REF})  "
               f"{'✅ 集計は公式773 CV と同一' if hit else '❌ 集計バグ/データ不一致'}")
    else:
        logger(f"[gate] flat-persistence pooled = {p:.4f}  "
               f"(井数 {len(wd31_new)} != 773 → 15.9099 ゲートは skip)")

    if wd31_ref is not None:
        byw = {d["wid"]: d for d in wd31_ref}
        mx = 0.0
        for d in wd31_new:
            c = byw.get(d["wid"])
            if c is None:
                continue
            mx = max(mx, float(np.max(np.abs(c["features"][:, NONLIK_POS31]
                                             - d["features"][:, NONLIK_POS31]))))
        hit2 = (mx == 0.0)
        ok &= hit2
        logger(f"[gate] 非likpf 27列 {ref_name} vs {new_name} max|Δ| = {mx:.3e}  "
               f"{'✅ likpf 4列のみが差(クリーンA/B)' if hit2 else '❌ 他列が動いている'}")

    for name, wd in ((ref_name, wd31_ref), (new_name, wd31_new)):
        if wd is None:
            continue
        for c, pos in LIKPF_POS31.items():
            v = np.concatenate([d["features"][:, pos].astype(np.float64) for d in wd])
            r = float(np.corrcoef(v, tgt_all)[0, 1])
            hit3 = r >= MIN_LIKPF_CORR
            ok &= hit3
            logger(f"[gate] {name:18s} {NAMES31[pos]:12s} corr(target) = {r:+.4f}  "
                   f"{'✅' if hit3 else f'❌ < {MIN_LIKPF_CORR} = PF が壊れている'}")
    return ok


# ===========================================================================
# 学習(exp176 retrain_r31.run_one を忠実移植 / fold 単位 resume 付き)
# ===========================================================================
def train_cv(wd31, tag, out_dir, seed=49, device=None, logger=print):
    dev = device or U.DEVICE
    OUT = Path(out_dir) / tag
    OUT.mkdir(parents=True, exist_ok=True)
    in_ch = wd31[0]["features"].shape[1]
    assert in_ch == 31, f"{tag}: in_ch={in_ch} != 31"
    wids = np.array([d["wid"] for d in wd31])
    n = len(wd31)

    cfg_t = U.TrainConfig()
    cfg_t.seed = seed
    cfg_u = U.UNetRegConfig(in_ch=in_ch)
    logger(f"\n===== [{tag}] 5段 U2Net / refined31(31ch) / seed={seed} / dev={dev} =====")

    cat = np.concatenate([d["features"] for d in wd31], 0)
    mean = cat.mean(0).astype(np.float32)
    std = np.maximum(cat.std(0), 1e-6).astype(np.float32)
    del cat
    joblib.dump({"mean": mean, "std": std, "in_ch": in_ch, "seed": seed}, OUT / "norm.pkl")

    gkf = GroupKFold(n_splits=N_SPLITS)
    oof, fold_rmse = {}, []
    for fold, (tr, va) in enumerate(gkf.split(np.arange(n), groups=wids)):
        ckpt = OUT / f"fold{fold}.pt"
        train_data = [wd31[i] for i in tr]
        val_data = [wd31[i] for i in va]
        t0 = time.time()
        if ckpt.exists():   # 9h 制限で落ちた場合の再実行を許す
            model = SCA_U2Net_Reg_5(cfg_u).to(dev)
            model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
            model.eval()
            vp = {d["wid"]: U.predict_well_oof(model, d, mean, std, dev,
                                               cfg_t.window_size, cfg_t.stride) for d in val_data}
            tt = np.concatenate([d["target"] for d in val_data])
            pp = np.concatenate([vp[d["wid"]] for d in val_data])
            vr = float(np.sqrt(np.mean((tt - pp) ** 2)))
            logger(f"[{tag}] fold{fold} RESUME vr={vr:.4f} ({time.time()-t0:.0f}s)")
        else:
            model, vr, vp = U.train_one_fold(fold, train_data, val_data, mean, std, dev, cfg_t, cfg_u)
            torch.save(model.state_dict(), ckpt)
            logger(f"[{tag}] fold{fold} vr={vr:.4f} ({time.time()-t0:.0f}s, "
                   f"{len(train_data)}tr/{len(val_data)}va)")
        oof.update(vp)
        fold_rmse.append(vr)
        model.cpu()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # pooled honest CV(TVT 絶対値空間 = 公式773 CV と同一集計)
    tt, pp, ps, rows = [], [], [], []
    for d in wd31:
        last = d["last_tvt"]
        truth = d["target"] + last
        pred = oof[d["wid"]] + last
        tt.append(truth)
        pp.append(pred)
        ps.append(np.full_like(truth, last))
        rows.append({"wid": d["wid"], "n_eval": int(d["n_eval"]),
                     "rmse": float(np.sqrt(np.mean((truth - pred) ** 2))),
                     "sse": float(np.sum((truth - pred) ** 2))})
    TT, PP, PS = np.concatenate(tt), np.concatenate(pp), np.concatenate(ps)
    cv = float(np.sqrt(np.mean((TT - PP) ** 2)))
    pers = float(np.sqrt(np.mean((TT - PS) ** 2)))

    pd.DataFrame(rows).to_csv(OUT / "per_well_rmse.csv", index=False)
    np.savez_compressed(OUT / "oof.npz",
                        wid=np.array([d["wid"] for d in wd31]),
                        n_eval=np.array([d["n_eval"] for d in wd31]),
                        pred=PP.astype(np.float32), true=TT.astype(np.float32))
    summary = {"tag": tag, "seed": seed, "in_ch": in_ch, "honest_cv_tvt": cv,
               "persistence": pers, "fold_rmse_delta": fold_rmse,
               "n_wells": len(wd31), "n_eval_points": int(len(TT)),
               "ref_exp176_ctrl": EXP176_CTRL, "ref_exp176_e160": EXP176_E160}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False)
    logger(f"[{tag}] ★ honest CV = {cv:.4f}   persist={pers:.4f} (expect {PERSISTENCE_REF})   "
           f"folds={[round(x,3) for x in fold_rmse]}")
    return summary

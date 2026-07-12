"""
exp223 full-773 honest CV: HMM(公開NB移植) standalone + exp160 canonical PF + blend50。
+ HMM と PF系統(exp160)の相関を算出。

CLAUDE.md 鉄則: 採否は 773 フルで。persistence pooled が 15.9099 と一致すれば集計健全。

  python run773_hmm.py --procs 8 [--limit N] [--step 0.20] [--band 150]

各 well: HMM pred / PF(exp160, 128seed×500) pred / true / persistence を保存し、
末尾に pooled RMSE と corr(HMM,PF) を print。生配列は cv773_hmm.npz に保存。
"""
import os, sys, time, argparse
# numba スレッドは 1 に固定(well 単位の multiproc と衝突させない)
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
sys.path.insert(0, HERE)
sys.path.insert(0, EXP160)

from pf_common import prep_well, load_well, list_train_wells, train_dir  # noqa
import pf_numba  # noqa
from hmm2 import run_hmm2  # noqa

HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")


def _one(args):
    wid, step, band = args
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, train_dir())
    ev_mask = hw["TVT_input"].isna().to_numpy()
    true = S["true"]
    cfg = dict(HMM_CFG); cfg["step"] = step; cfg["band_pad"] = band
    r = run_hmm2(hw, tw, **cfg)
    hmm_pred = r["pred"][ev_mask]
    pf_pred = pf_numba.run_ens(S, n_seeds=128, n_particles=500, grid=True)
    per = np.full(len(true), S["last_tvt"], float)
    if not (len(hmm_pred) == len(pf_pred) == len(true) == len(per)):
        sys.stderr.write(f"LEN MISMATCH {wid}\n")
        return None
    return (wid, true.astype(np.float64), hmm_pred.astype(np.float64),
            pf_pred.astype(np.float64), per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--step", type=float, default=0.20)
    ap.add_argument("--band", type=float, default=150.0)
    a = ap.parse_args()

    wells = list_train_wells()
    if a.limit:
        wells = wells[:a.limit]
    tasks = [(w, a.step, a.band) for w in wells]
    t0 = time.time()
    rows = []
    if a.procs > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(_one, tasks, chunksize=1)):
                if r:
                    rows.append(r)
                if (i + 1) % 25 == 0:
                    sys.stderr.write(f"{i+1}/{len(tasks)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()
    else:
        for i, tk in enumerate(tasks):
            r = _one(tk)
            if r:
                rows.append(r)
            if (i + 1) % 25 == 0:
                sys.stderr.write(f"{i+1}/{len(tasks)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()
    dt = time.time() - t0

    rows.sort(key=lambda x: x[0])
    wid = [r[0] for r in rows]
    n = np.array([len(r[1]) for r in rows])
    true = np.concatenate([r[1] for r in rows])
    hmm = np.concatenate([r[2] for r in rows])
    pf = np.concatenate([r[3] for r in rows])
    per = np.concatenate([r[4] for r in rows])
    blend = 0.5 * hmm + 0.5 * pf

    def pooled(p):
        return float(np.sqrt(np.mean((p - true) ** 2)))

    # per-well rmse
    def perwell(p):
        out = np.empty(len(rows)); off = 0
        for i, nn in enumerate(n):
            seg = slice(off, off + nn)
            out[i] = np.sqrt(np.mean((p[seg] - true[seg]) ** 2)); off += nn
        return out
    rw_hmm = perwell(hmm); rw_pf = perwell(pf)

    r_hmm, r_pf = hmm - true, pf - true
    res_corr = float(np.corrcoef(r_hmm, r_pf)[0, 1])          # 残差(誤差)相関 = ブレンド律速
    pred_corr = float(np.corrcoef(hmm, pf)[0, 1])             # 生予測相関(level支配で高く出る)
    rw_corr = float(np.corrcoef(rw_hmm, rw_pf)[0, 1])         # per-well RMSE 相関(同じ井で失敗?)
    # optimal blend weight (grid) minimizing pooled rmse
    ws = np.linspace(0, 1, 101)
    best_w, best_r = 0.5, 1e9
    for w in ws:
        rr = pooled(w * hmm + (1 - w) * pf)
        if rr < best_r:
            best_r, best_w = rr, w

    np.savez(os.path.join(HERE, "cv773_hmm.npz"),
             wid=np.array(wid), n=n, true=true, hmm=hmm, pf=pf, per=per,
             rw_hmm=rw_hmm, rw_pf=rw_pf)

    print(f"\n=== exp223 full-773 | wells={len(rows)} | step={a.step} band={a.band} | {dt:.0f}s ({a.procs}p) ===")
    print(f"pooled persist : {pooled(per):.4f}   (公式=15.9099 一致で集計健全)")
    print(f"pooled PF(160) : {pooled(pf):.4f}   (exp160 base honest≈11.08)")
    print(f"pooled HMM     : {pooled(hmm):.4f}")
    print(f"pooled blend50 : {pooled(blend):.4f}")
    print(f"pooled blend*  : {best_r:.4f}   (w_hmm={best_w:.2f})")
    print(f"--- corr(HMM, PF) ---")
    print(f"residual(error) corr : {res_corr:.4f}   <- ブレンド利得を決める相関")
    print(f"raw-pred corr        : {pred_corr:.4f}")
    print(f"per-well RMSE corr   : {rw_corr:.4f}")


if __name__ == "__main__":
    main()

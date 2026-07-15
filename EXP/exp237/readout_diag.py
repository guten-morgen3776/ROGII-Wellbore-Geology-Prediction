"""exp237 軸4: HMM 事後の「読み出し(readout)」診断 — 773 井フル。

1 回の forward-backward パスから得た周辺事後 post_p[t,:] に対し、
  - mean(現行), median, mode, power-posterior(marginal^gamma), HPD トリム平均, modal-cluster 平均
を全部計算して pooled RMSE を比較する。
さらに事後の較正(std_eval vs |err|, PIT, z-score)を実測し、
「事後は正直か(=読み出しの問題か、ポテンシャルの問題か)」を判定する。

true / pf は EXP/exp223/cv773_hmm.npz を再利用(PF 再計算しない)。
"""
import os, sys, time, json, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP223 = os.path.abspath(os.path.join(HERE, '..', 'exp223'))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
sys.path.insert(0, EXP223); sys.path.insert(0, EXP160)
from pf_common import load_well, train_dir  # noqa
from hmm2 import run_hmm2  # noqa

HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0]
THRS = [0.1, 0.3, 0.5]   # keep post >= thr*max (renormalize)


def _cluster_mean(post, grid, thr):
    """mode を含む連結領域(post >= thr*max)のみで平均。"""
    T, P = post.shape
    mx = post.max(1, keepdims=True)
    mask = post >= thr * mx
    idx = np.arange(P)[None, :]
    am = post.argmax(1)
    # 左境界: mask=False の最後の index (<= p)
    L = np.maximum.accumulate(np.where(mask, -1, idx), axis=1)
    R = np.minimum.accumulate(np.where(mask, P, idx)[:, ::-1], axis=1)[:, ::-1]
    lb = L[np.arange(T), am] + 1
    rb = R[np.arange(T), am] - 1
    cw = np.concatenate([np.zeros((T, 1)), np.cumsum(post, 1)], 1)
    cg = np.concatenate([np.zeros((T, 1)), np.cumsum(post * grid[None, :], 1)], 1)
    r = np.arange(T)
    w = cw[r, rb + 1] - cw[r, lb]
    g = cg[r, rb + 1] - cg[r, lb]
    return g / np.maximum(w, 1e-30), w


def _quantile(post, grid, q):
    c = np.cumsum(post, 1)
    c /= c[:, -1:]
    j = np.argmax(c >= q, axis=1)
    return grid[j]


def _one(wid):
    hw, tw = load_well(wid, train_dir())
    ev = hw["TVT_input"].isna().to_numpy()
    true = hw["TVT"].to_numpy(float)[ev]
    r = run_hmm2(hw, tw, return_post=True, **HMM_CFG)
    post = np.ascontiguousarray(r["post"], dtype=np.float64)   # [T,P]
    grid = r["grid"]
    post /= post.sum(1, keepdims=True)
    mean = post @ grid
    var = post @ (grid ** 2) - mean ** 2
    std = np.sqrt(np.maximum(var, 0.0))
    out = {}
    out["mean"] = mean
    out["median"] = _quantile(post, grid, 0.5)
    out["mode"] = grid[post.argmax(1)]
    for g in GAMMAS:
        if g == 1.0:
            continue
        pg = post ** g
        pg /= pg.sum(1, keepdims=True)
        out[f"gam{g}"] = pg @ grid
    for thr in THRS:
        mx = post.max(1, keepdims=True)
        pm = np.where(post >= thr * mx, post, 0.0)
        pm /= pm.sum(1, keepdims=True)
        out[f"trim{thr}"] = pm @ grid
        cm, w = _cluster_mean(post, grid, thr)
        out[f"clus{thr}"] = cm
        if thr == 0.1:
            modal_mass = w
    # calibration
    c = np.cumsum(post, 1); c /= c[:, -1:]
    pit = np.array([np.interp(t, grid, cc) for t, cc in zip(true, c)])  # F(true)
    # posterior mass within +-2ft of true / of mean
    step = grid[1] - grid[0]
    def mass_near(x, half=2.0):
        lo = np.clip(np.searchsorted(grid, x - half), 0, len(grid))
        hi = np.clip(np.searchsorted(grid, x + half), 0, len(grid))
        cw = np.concatenate([[0.0], np.cumsum(post, 1).T[-1] * 0])  # placeholder
        return None
    cw = np.concatenate([np.zeros((post.shape[0], 1)), np.cumsum(post, 1)], 1)
    def _mass(x, half):
        lo = np.clip(np.searchsorted(grid, x - half), 0, len(grid))
        hi = np.clip(np.searchsorted(grid, x + half), 0, len(grid))
        rr = np.arange(post.shape[0])
        return cw[rr, hi] - cw[rr, lo]
    m_true = _mass(true, 2.0)
    m_mean = _mass(mean, 2.0)
    # in-band flag: true が grid 内か
    inband = (true >= grid[0]) & (true <= grid[-1])
    nmode = ((post[:, 1:-1] > post[:, :-2]) & (post[:, 1:-1] >= post[:, 2:]) &
             (post[:, 1:-1] > 0.1 * post.max(1, keepdims=True))).sum(1)
    # ★support oracle: 事後の台(post >= c*max)の中で true に最も近い格子点を選べたら?
    #   小さい => 「真値は事後に載っている(=読み出し/選択の問題)」
    #   大きい => 「真値は事後の台の外(=ポテンシャルの問題、readoutでは届かない)」
    d = np.abs(grid[None, :] - true[:, None])
    mx = post.max(1, keepdims=True)
    orc = {}
    for c in (0.1, 0.01, 0.001):
        orc[c] = np.where(post >= c * mx, d, np.inf).min(1)
    return wid, true, out, std, pit, m_true, m_mean, inband, nmode, modal_mass, orc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ref = np.load(os.path.join(EXP223, "cv773_hmm.npz"), allow_pickle=True)
    wids = list(ref["wid"]); ns = ref["n"]
    off = np.concatenate([[0], np.cumsum(ns)])
    true_all, pf_all, hmm_all = ref["true"], ref["pf"], ref["hmm"]
    if a.limit:
        wids = wids[:a.limit]
    import multiprocessing as mp
    t0 = time.time()
    res = {}
    with mp.Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, wids, chunksize=1)):
            res[r[0]] = r[1:]
            if (i + 1) % 25 == 0:
                print(f"{i+1}/{len(wids)} {time.time()-t0:.0f}s", flush=True)
    keys = ["mean", "median", "mode"] + [f"gam{g}" for g in GAMMAS if g != 1.0] + \
           [f"trim{t}" for t in THRS] + [f"clus{t}" for t in THRS]
    T = np.concatenate([res[w][0] for w in wids])
    PF = np.concatenate([pf_all[off[i]:off[i + 1]] for i, w in enumerate(wids)])
    HREF = np.concatenate([hmm_all[off[i]:off[i + 1]] for i, w in enumerate(wids)])
    STD = np.concatenate([res[w][2] for w in wids])
    PIT = np.concatenate([res[w][3] for w in wids])
    MT = np.concatenate([res[w][4] for w in wids])
    MM = np.concatenate([res[w][5] for w in wids])
    INB = np.concatenate([res[w][6] for w in wids])
    NMODE = np.concatenate([res[w][7] for w in wids])
    MODM = np.concatenate([res[w][8] for w in wids])
    ORC = {c: np.concatenate([res[w][9][c] for w in wids]) for c in (0.1, 0.01, 0.001)}
    P = {k: np.concatenate([res[w][1][k] for w in wids]) for k in keys}
    rmse = lambda x: float(np.sqrt(np.mean((x - T) ** 2)))
    print("\n== pooled RMSE (773 wells, n=%d) ==" % len(T))
    print(f"  ref npz hmm  : {rmse(HREF):.4f}  (reproduce check: |mean-HREF| max = "
          f"{np.abs(P['mean']-HREF).max():.4f})")
    print(f"  PF (exp160)  : {rmse(PF):.4f}")
    for k in keys:
        print(f"  {k:10s} : {rmse(P[k]):.4f}")
    print("\n== support oracle (事後の台の中で true に最も近い格子点を選べたら) ==")
    for c in (0.1, 0.01, 0.001):
        e = ORC[c]
        print(f"  post>={c:<6g}*max : RMSE={np.sqrt(np.mean(e**2)):7.4f}  median|e|={np.median(e):6.3f} "
              f"frac|e|>2ft={np.mean(e>2):.3f}")
    # --- linear shrink toward persistence (gamma<1 の正体を分離する対照) ---
    PER = np.concatenate([ref["per"][off[i]:off[i + 1]] for i, w in enumerate(wids)])
    print("\n== linear shrink toward persistence: a*readout + (1-a)*persistence ==")
    print(f"  persistence pooled = {rmse(PER):.4f}  (must be 15.9099 on full 773)")
    for k in ["mean", "gam0.5", "gam0.25"]:
        line = f"  {k:8s}: "
        for aa in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
            line += f" a={aa:.1f}:{rmse(aa * P[k] + (1 - aa) * PER):.4f}"
        print(line)
    # calibration
    err = P["mean"] - T
    print("\n== calibration ==")
    print(f"  RMS err {np.sqrt(np.mean(err**2)):.3f}   RMS posterior std {np.sqrt(np.mean(STD**2)):.3f}"
          f"   mean std {STD.mean():.3f} median std {np.median(STD):.3f}")
    z = err / np.maximum(STD, 1e-6)
    print(f"  z=err/std: rms {np.sqrt(np.mean(z**2)):.2f}  frac|z|>2 {np.mean(np.abs(z)>2):.3f}"
          f"  frac|z|>5 {np.mean(np.abs(z)>5):.3f}")
    print(f"  corr(std,|err|) {np.corrcoef(STD, np.abs(err))[0,1]:.3f}   "
          f"spearman-ish(rank) {np.corrcoef(np.argsort(np.argsort(STD)), np.argsort(np.argsort(np.abs(err))))[0,1]:.3f}")
    q = np.quantile(STD, np.linspace(0, 1, 11))
    for i in range(10):
        m = (STD >= q[i]) & (STD < q[i + 1] + (1e-9 if i == 9 else 0))
        if m.sum() == 0: continue
        print(f"   std bin {q[i]:6.2f}-{q[i+1]:6.2f}: n={m.sum():8d} rmse_hmm={np.sqrt(np.mean(err[m]**2)):7.3f} "
              f"rmse_pf={np.sqrt(np.mean((PF[m]-T[m])**2)):7.3f} mean_std={STD[m].mean():6.2f}")
    print(f"\n  PIT (F(true)): frac<0.05 {np.mean(PIT<0.05):.3f} frac>0.95 {np.mean(PIT>0.95):.3f} "
          f"frac in [0.25,0.75] {np.mean((PIT>0.25)&(PIT<0.75)):.3f}  (calibrated => 0.05/0.05/0.50)")
    print(f"  posterior mass within +-2ft of TRUE: mean {MT.mean():.3f} median {np.median(MT):.3f} "
          f"frac<0.01 {np.mean(MT<0.01):.3f}")
    print(f"  posterior mass within +-2ft of MEAN: mean {MM.mean():.3f} median {np.median(MM):.3f}")
    print(f"  true inside grid band: {INB.mean():.4f}")
    print(f"  n local modes(>0.1max): mean {NMODE.mean():.2f} frac>=2 {np.mean(NMODE>=2):.3f}; "
          f"modal-cluster mass(0.1max) mean {MODM.mean():.3f}")
    # multimodal subset
    mm = NMODE >= 2
    if mm.sum():
        print(f"  [multimodal pts n={mm.sum()}] rmse mean={np.sqrt(np.mean(err[mm]**2)):.3f} "
              f"mode={np.sqrt(np.mean((P['mode'][mm]-T[mm])**2)):.3f} "
              f"clus0.1={np.sqrt(np.mean((P['clus0.1'][mm]-T[mm])**2)):.3f} "
              f"pf={np.sqrt(np.mean((PF[mm]-T[mm])**2)):.3f}")
        um = ~mm
        print(f"  [unimodal   pts n={um.sum()}] rmse mean={np.sqrt(np.mean(err[um]**2)):.3f} "
              f"pf={np.sqrt(np.mean((PF[um]-T[um])**2)):.3f}")
    # per-well tiers (exp224 diag: easy/mid/hard by PF rmse)
    rw_pf = ref["rw_pf"]; wmap = {w: i for i, w in enumerate(list(ref["wid"]))}
    tiers = {"easy(pf<5)": [], "mid(5-15)": [], "hard(pf>15)": []}
    for w in wids:
        v = rw_pf[wmap[w]]
        tiers["easy(pf<5)" if v < 5 else ("mid(5-15)" if v <= 15 else "hard(pf>15)")].append(w)
    print("\n== per-tier pooled RMSE ==")
    for tn, ws in tiers.items():
        idx = np.concatenate([np.arange(o, o + len(res[w][0])) for w, o in
                              zip(ws, np.cumsum([0] + [len(res[x][0]) for x in wids])[
                                  [wids.index(w) for w in ws]])]) if ws else np.array([], int)
        if len(idx) == 0: continue
        line = f"  {tn:12s} nw={len(ws):3d} n={len(idx):8d}  pf={np.sqrt(np.mean((PF[idx]-T[idx])**2)):6.3f}"
        for k in ["mean", "median", "mode", "gam2.0", "gam5.0", "clus0.1", "trim0.1"]:
            line += f"  {k}={np.sqrt(np.mean((P[k][idx]-T[idx])**2)):6.3f}"
        print(line)
    np.savez_compressed(os.path.join(HERE, "readout_diag.npz"),
                        wid=np.array(wids), n=np.array([len(res[w][0]) for w in wids]),
                        true=T, pf=PF, std=STD, pit=PIT, mass_true=MT, mass_mean=MM,
                        nmode=NMODE, modal_mass=MODM, per=PER,
                        orc01=ORC[0.1], orc001=ORC[0.01], orc0001=ORC[0.001],
                        **{k: P[k] for k in keys})
    print("\nsaved readout_diag.npz  elapsed %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()

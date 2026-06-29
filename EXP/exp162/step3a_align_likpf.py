"""exp162 step3a: align likpf (s5_d,s8_d,s12_d) from exp137 cache to train.csv row order.

The exp137 features_cache.pkl is the public SCA-U2Net pipeline's per-well feature cache; cols
33/34/35 are likpf_s5_d, likpf_s8_d, likpf_s12_d (delta space) — the exact 128-seed lik-PF
features exp143 used to get -0.88 ft on the HGB stack. fleongg's lik-PF is the same workhorse.
Alignment is by (well, md_since) match, identical to exp143's verified procedure.
Output: likpf_aligned.npz with s5d,s8d,s12d aligned to train_keycols.npz id order.
"""
import numpy as np, joblib, time
SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
CACHE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp137/features_cache.pkl"
LIKPF_COLS = [33, 34, 35]  # s5_d, s8_d, s12_d

t0 = time.time()
z = np.load(f"{SCRATCH}/train_keycols.npz", allow_pickle=True)
well = z["well"].astype(str); md = z["md_since"].astype(np.float64); idc = z["id"].astype(str)
N = len(well)
print("train rows:", N, flush=True)

wd = joblib.load(CACHE)
cache_lp = {e["wid"]: e["features"][:, LIKPF_COLS].astype(np.float64) for e in wd}
cache_md = {e["wid"]: np.asarray(e["md_since"], np.float64) for e in wd}
print("cache wells:", len(wd), "load %.0fs"%(time.time()-t0), flush=True)

likpf = np.full((N, 3), np.nan, np.float64)
i = 0; nbad = 0; nwell = 0
while i < N:
    w = well[i]; j = i
    while j < N and well[j] == w:
        j += 1
    n = j - i
    if w not in cache_lp:
        print("MISSING in cache:", w); i = j; continue
    lp = cache_lp[w]; cmd = cache_md[w]
    if lp.shape[0] != n:
        print(f"LEN MISMATCH {w}: cache {lp.shape[0]} != train {n}"); nbad += 1; i = j; continue
    if not np.allclose(md[i:j], cmd, atol=1e-2):
        nbad += 1
    likpf[i:j] = lp
    nwell += 1; i = j
print(f"aligned wells={nwell} bad={nbad} nan_rows={int(np.isnan(likpf).any(1).sum())}", flush=True)
assert nbad == 0 and not np.isnan(likpf).any(), "alignment failed"
np.savez(f"{SCRATCH}/likpf_aligned.npz", id=idc, s5d=likpf[:,0], s8d=likpf[:,1], s12d=likpf[:,2])
print("saved likpf_aligned.npz  %.0fs"%(time.time()-t0), flush=True)

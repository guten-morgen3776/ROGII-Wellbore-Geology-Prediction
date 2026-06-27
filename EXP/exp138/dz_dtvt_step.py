import glob, os
import numpy as np
import pandas as pd

files = sorted(glob.glob('input/train/*__horizontal_well.csv'))
print(f"n_wells = {len(files)}")

dz_all, dtvt_all = [], []
dz_known, dtvt_known = [], []   # TVT_input known (pre-PS)
dz_eval,  dtvt_eval  = [], []   # eval zone (TVT_input is NaN)
md_step_all = []

for f in files:
    df = pd.read_csv(f)
    df = df.sort_values('MD').reset_index(drop=True)
    md = df['MD'].to_numpy()
    z  = df['Z'].to_numpy()
    tvt= df['TVT'].to_numpy()
    known = df['TVT_input'].notna().to_numpy()

    dmd  = np.diff(md)
    dz   = np.diff(z)
    dtvt = np.diff(tvt)
    # only contiguous 1ft steps (guard against gaps)
    ok = np.isclose(dmd, 1.0, atol=1e-6) & np.isfinite(dz) & np.isfinite(dtvt)

    md_step_all.append(dmd)
    dz_all.append(dz[ok]); dtvt_all.append(dtvt[ok])

    # zone of a step = zone of its *end* point (the row whose TVT we'd predict)
    zk = known[1:]
    ek = ok & zk
    eo = ok & (~zk)
    dz_known.append(dz[ek]); dtvt_known.append(dtvt[ek])
    dz_eval.append(dz[eo]);  dtvt_eval.append(dtvt[eo])

dz   = np.concatenate(dz_all);   dtvt = np.concatenate(dtvt_all)
dmd  = np.concatenate(md_step_all)
diff = dtvt - dz                 # how much ΔTVT departs from ΔZ
summ = dtvt + dz                 # = dEGFDL (exp116 identity)

def pct(a, ps=(1,5,25,50,75,95,99)):
    return {p: np.percentile(a, p) for p in ps}

print("\n=== MD step sizes (sanity: should be ~1.0) ===")
print(f"  median dMD={np.median(dmd):.4f}, frac==1ft={np.mean(np.isclose(dmd,1.0,atol=1e-6)):.4f}, n_steps={dz.size:,}")

def report(name, a):
    print(f"\n--- {name} (n={a.size:,}) ---")
    print(f"  mean={np.mean(a):+.4f}  std={np.std(a):.4f}  RMS={np.sqrt(np.mean(a**2)):.4f}  MAD(median|a|)={np.median(np.abs(a)):.4f}")
    p = pct(a)
    print("  pctile:", "  ".join(f"p{k}={v:+.3f}" for k,v in p.items()))

report("ΔZ   per 1ft step (ft)", dz)
report("ΔTVT per 1ft step (ft)", dtvt)
report("ΔTVT - ΔZ  (divergence per step, ft)", diff)
report("ΔTVT + ΔZ  (= dEGFDL formation-top move, ft)", summ)

r = np.corrcoef(dz, dtvt)[0,1]
print(f"\ncorr(ΔZ, ΔTVT) = {r:+.4f}")
print(f"corr(ΔZ, ΔTVT-ΔZ) = {np.corrcoef(dz, diff)[0,1]:+.4f}")

print("\n=== BY ZONE: divergence |ΔTVT-ΔZ| per step ===")
for nm, dzz, dtt in [("KNOWN (pre-PS)", np.concatenate(dz_known), np.concatenate(dtvt_known)),
                     ("EVAL  zone   ", np.concatenate(dz_eval),  np.concatenate(dtvt_eval))]:
    d = dtt - dzz
    print(f"  {nm}: n={d.size:,}  |ΔZ|med={np.median(np.abs(dzz)):.3f}  |ΔTVT|med={np.median(np.abs(dtt)):.4f}  "
          f"|ΔTVT-ΔZ|med={np.median(np.abs(d)):.4f}  RMS(ΔTVT-ΔZ)={np.sqrt(np.mean(d**2)):.4f}  std(ΔTVT)={np.std(dtt):.4f}")

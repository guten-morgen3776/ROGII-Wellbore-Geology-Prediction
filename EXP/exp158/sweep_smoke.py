"""exp158 direction-finding sweep (SMALL subset, 24-seed ensemble) — NOT for adjudication
(CLAUDE.md鉄則: 採否は773フル). Goal: does ANY inj_thresh / variant keep GOOD wells ~= base
while not exploding, before paying for the full 773 run? Reports per-well base vs amcl RMSE."""
import os, glob, sys
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
sys.path.insert(0, HERE)
from amcl_pf_core import run_pf_baseline, run_pf_amcl, ens, ens_diag

NS = 24
def load_args(wid):
    hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(BASE, f'{wid}__typewell.csv'))
    tw_s = tw.sort_values('TVT'); tw_tvt = tw_s.TVT.values.astype(float)
    tw_gr = tw_s.GR.fillna(tw_s.GR.mean()).values.astype(float)
    kn = hw[hw.TVT_input.notna()]; ev = hw[hw.TVT_input.isna()]
    if len(ev) == 0 or len(kn) < 5: return None
    last = kn.iloc[-1]; last_tvt, last_Z, last_MD = float(last.TVT_input), float(last.Z), float(last.MD)
    tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30); dt = np.diff(tail.TVT_input.values); dz = np.diff(tail.Z.values); dm = np.diff(tail.MD.values)
    m = dm > 0; ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev.MD.values.astype(float); z_v = ev.Z.values.astype(float)
    gr_v = hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
    true = ev.TVT.values.astype(float)
    return (md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir), true

CONFIGS = {
    'atresamp_t0.0': dict(force_resample=False, inj_thresh=0.0),
    'atresamp_t0.3': dict(force_resample=False, inj_thresh=0.3),
    'atresamp_t0.5': dict(force_resample=False, inj_thresh=0.5),
    'force_t0.5':    dict(force_resample=True,  inj_thresh=0.5),
    'force_t0.7':    dict(force_resample=True,  inj_thresh=0.7),
}

def main():
    wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))[:24]
    rows = []
    for wid in wells:
        got = load_args(wid)
        if got is None: continue
        args, true = got; n = len(true)
        pb = ens(lambda s: run_pf_baseline(*args, seed=s), n_seeds=NS)
        rb = float(np.sqrt(np.mean((true - pb) ** 2)))
        rec = dict(wid=wid, n=n, base=rb)
        for name, cfg in CONFIGS.items():
            pa, _ = ens_diag(lambda s, c=cfg: run_pf_amcl(*args, seed=s, **c), n_seeds=NS)
            rec[name] = float(np.sqrt(np.mean((true - pa) ** 2)))
        rows.append(rec);
        sys.stderr.write('.'); sys.stderr.flush()
    sys.stderr.write('\n')
    df = pd.DataFrame(rows)
    # pooled over this subset (sse-weighted)
    def pooled(col):
        sse = np.sum([(df[col].values[i] ** 2) * df.n.values[i] for i in range(len(df))])
        return np.sqrt(sse / df.n.sum())
    print(f'=== sweep on {len(df)} wells | {NS} seeds (DIRECTIONAL ONLY) ===')
    print(f'{"config":16s} {"pooled":>8s} {"vs base":>8s}  #explode(>50)')
    pb = pooled('base'); print(f'{"baseline":16s} {pb:8.3f} {"":>8s}')
    for name in CONFIGS:
        p = pooled(name); nex = int((df[name] > 50).sum())
        print(f'{name:16s} {p:8.3f} {p-pb:+8.3f}  {nex}')
    print('\nper-well (base | atresamp_t0.5 | force_t0.7):')
    for _, r in df.iterrows():
        print(f'  {r.wid} n={int(r.n):4d}  base={r.base:7.2f}  at0.5={r["atresamp_t0.5"]:7.2f}  fc0.7={r["force_t0.7"]:7.2f}')

if __name__ == '__main__':
    main()

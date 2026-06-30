"""
exp164: per-well 診断特徴 + 処置グリッド SSE 表を全773で構築(honest CV)。
PF は exp163 高速版(pf_engine_sel, spread3=3.0, 128seed)を1回/井→per-seed 予測+lik。
scale は事後 combine。beam は exp023 を再利用。全特徴 leak-free / 真TVTは scoring とオラクルのみ。

  python build_table.py            # full 773 (~35min)
  python build_table.py --limit 12 # smoke
"""
import os, sys, time, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
EXP163 = os.path.abspath(os.path.join(HERE, '..', 'exp163'))
EXP023 = os.path.abspath(os.path.join(HERE, '..', 'exp023'))
for p in (HERE, EXP163, EXP160, EXP023):
    sys.path.insert(0, p)

import pf_engine_sel as eng
from pf_common import prep_well, list_train_wells, load_well, train_dir
import exp023_cv as sel

_TRAIN = train_dir()
N_SEEDS, N_PART, SPREAD, ENTROPY, SCALE_W = 128, 500, 3.0, 12345, 5.0
SCALES = (3, 5, 8, 12)
HOLDS = (0.0, 0.05, 0.15, 0.2)
BEAMS = (0.0, 0.2)
TREAT = [(s, h, b) for s in SCALES for h in HOLDS for b in BEAMS]  # 32
FEATS = ['z_span', 'n_eval', 'ps_md_span', 'seed_std_mean', 'seed_std_max',
         'lik_std', 'lik_range', 'lik_ess', 'lik_top', 'mean_loglik_step',
         'pred_drift', 'gs', 'ir_abs', 'z_total_var']


def combine(preds, liks, scale):
    lk = liks - liks.max()
    w = np.exp(lk / float(scale)); w /= w.sum()
    return w @ preds


def build_well(wid):
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, _TRAIN)
    preds, liks = eng.run_store(S, n_seeds=N_SEEDS, n_particles=N_PART,
                                init_spread=SPREAD, entropy=ENTROPY)
    true = S["true"].astype(np.float64)
    n = len(true)
    pers = float(S["last_tvt"])
    z_v = S["z_v"]; md_v = S["md_v"]
    ev_mask = hw['TVT_input'].isna().values
    beam_ev = sel.run_beam_ensemble(hw, tw)[ev_mask]

    sc = {s: combine(preds, liks, s) for s in SCALES}
    w = np.exp((liks - liks.max()) / SCALE_W); w /= w.sum()
    sstd = preds.std(0)  # (n,) per-point seed dispersion

    feat = dict(
        z_span=float(np.nanmax(z_v) - np.nanmin(z_v)),
        n_eval=float(n),
        ps_md_span=float(md_v[-1] - md_v[0]) if n > 1 else 0.0,
        seed_std_mean=float(sstd.mean()),
        seed_std_max=float(sstd.max()),
        lik_std=float(liks.std()),
        lik_range=float(liks.max() - liks.min()),
        lik_ess=float(1.0 / np.sum(w ** 2)),
        lik_top=float(w.max()),
        mean_loglik_step=float((w @ liks) / n),
        pred_drift=float(np.mean(np.abs(sc[8] - pers))),
        gs=float(S["gs"]),
        ir_abs=float(abs(S["ir"])),
        z_total_var=float(np.sum(np.abs(np.diff(z_v)))) if n > 1 else 0.0,
    )

    sse = np.empty(len(TREAT))
    for k, (s, h, b) in enumerate(TREAT):
        pred = (1 - h) * ((1 - b) * sc[s] + b * beam_ev) + h * pers
        sse[k] = float(np.sum((true - pred) ** 2))
    sse_pers = float(np.sum((true - pers) ** 2))

    # selector が実際に選ぶ処置(z_span/n_eval routing)。beam_w=0.05 等グリッド外もあるので
    # グリッド逆引きせず selector 予測を直接計算して SSE を保存する。
    code, variant, _, _ = sel.selector_well_code(hw)
    s_v, b_v, h_v = sel.parse_selector_variant(variant)
    sel_pred = (1 - h_v) * ((1 - b_v) * sc[int(round(s_v))] + b_v * beam_ev) + h_v * pers
    sse_sel = float(np.sum((true - sel_pred) ** 2))

    return dict(wid=wid, n=n, feat=feat, sse=sse, sse_pers=sse_pers, sse_sel=sse_sel,
                code=int(code), sel_scale=float(s_v), sel_beam=float(b_v), sel_hold=float(h_v))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    t0 = time.time()
    rows = []
    for i, wid in enumerate(wells):
        r = build_well(wid)
        if r:
            rows.append(r)
        if (i + 1) % 50 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    wids = np.array([r["wid"] for r in rows])
    n = np.array([r["n"] for r in rows])
    feat = np.array([[r["feat"][f] for f in FEATS] for r in rows])      # (W, F)
    sse = np.stack([r["sse"] for r in rows], 0)                          # (W, 32)
    sse_pers = np.array([r["sse_pers"] for r in rows])
    sse_sel = np.array([r["sse_sel"] for r in rows])                     # selector 実 config の SSE
    code = np.array([r["code"] for r in rows])

    np.savez_compressed(os.path.join(HERE, "table.npz"),
                        wids=wids, n=n, feat=feat, feat_names=np.array(FEATS),
                        sse=sse, sse_pers=sse_pers, sse_sel=sse_sel, code=code,
                        treat=np.array(TREAT, float))
    # persistence sanity
    persist = float(np.sqrt(sse_pers.sum() / n.sum()))
    # scale8/no-hold/no-beam index
    i8 = TREAT.index((8, 0.0, 0.0))
    pooled8 = float(np.sqrt(sse[:, i8].sum() / n.sum()))
    dt = time.time() - t0
    summ = dict(wells=len(rows), npts=int(n.sum()), persist=persist,
                pooled_scale8=pooled8, n_treat=len(TREAT), time_s=dt)
    with open(os.path.join(HERE, "build_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"=== exp164 table | wells={len(rows)} npts={int(n.sum())} treat={len(TREAT)} ===")
    print(f"persistence pooled: {persist:.4f}  (=15.9099 なら集計健全)")
    print(f"scale8_global pooled: {pooled8:.4f}")
    print(f"time: {dt:.0f}s  saved -> table.npz")


if __name__ == "__main__":
    main()

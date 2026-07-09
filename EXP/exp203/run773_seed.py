"""
exp203 full-773: exp201 の stiff 相手に「seed decorrelation」を追加した版を走らせる。

問い(ユーザ): stiff の seed も base と変えて誤差相関 corr をさらに下げれば、
exp201 の blend 利得(−0.177)は伸びるか?

再利用(exp201/blend_cache.npz): base(pn=1.0,seed12345), stiff_0.7(pn=0.7,seed12345=同seed)。
本スクリプトは新規構成のみ実行(exp201 と同一 well 順で整列):
  - stiff pn=0.7 @ seed 777 / 2024  … process-noise + seed 両 decorrelation (本命 ×2, 安定性)
  - base  pn=1.0 @ seed 777         … 対照: 純粋な seed decorrelation のみ(dynamics 不変)

  ../exp008/.venv/bin/python run773_seed.py           # full 773 (~70分)
  ../exp008/.venv/bin/python run773_seed.py --limit 20

アンカー: base@777 は base@12345 と同 CV スケール(10.7近辺)、persist=15.9099 で集計健全。
出力 seed_cache.npz を analyze_seed.py が exp201 cache と併せて解析。
"""
import os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp201"))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import prep_well, list_train_wells  # noqa
import pf_numba_pn as pf  # noqa

# (name, pn_mult, seed_root)
CONFIGS = [
    ("stiff07_s777",  0.7, 777),
    ("stiff07_s2024", 0.7, 2024),
    ("base_s777",     1.0, 777),
]
N_SEEDS = 128
N_PART = 500
SCALE = 5.0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    # JIT warmup
    S0 = None
    for w in wells:
        S0 = prep_well(w)
        if S0 is not None and S0["true"] is not None:
            break
    for _, m, sr in CONFIGS:
        pf.run_ens(S0, n_seeds=8, n_particles=50, grid=True, pn_mult=m, seed_root=sr)

    t0 = time.time()
    rows, trues = [], []
    outs = {nm: [] for nm, _, _ in CONFIGS}
    persist_sse = []
    for i, w in enumerate(wells):
        S = prep_well(w)
        if S is None or S["true"] is None:
            continue
        t = S["true"]
        for nm, m, sr in CONFIGS:
            outs[nm].append(pf.run_ens(S, n_seeds=args.seeds, n_particles=N_PART,
                                       scale=SCALE, grid=True, pn_mult=m, seed_root=sr)
                            .astype(np.float64))
        rows.append((w, len(t)))
        trues.append(t.astype(np.float64))
        persist_sse.append(float(np.sum((t - S["last_tvt"]) ** 2)))
        if (i + 1) % 25 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)}  {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    dt = time.time() - t0
    wid = np.array([r[0] for r in rows])
    n = np.array([r[1] for r in rows])
    true_cat = np.concatenate(trues)
    bounds = np.cumsum(np.concatenate([[0], n]))
    persist_pooled = float(np.sqrt(np.sum(persist_sse) / n.sum()))

    def pooled(pc):
        return float(np.sqrt(np.mean((true_cat - pc) ** 2)))

    save = dict(wid=wid, n=n, bounds=bounds, true=true_cat,
                persist_sse=np.array(persist_sse))
    pooled_by = {}
    for nm, _, _ in CONFIGS:
        cat = np.concatenate(outs[nm])
        save[nm] = cat
        pooled_by[nm] = pooled(cat)
    np.savez_compressed(os.path.join(HERE, "seed_cache.npz"), **save)

    summ = dict(wells=len(rows), seeds=args.seeds, configs=CONFIGS,
                persist_pooled=persist_pooled, pooled_by=pooled_by, time_s=dt)
    with open(os.path.join(HERE, "run773_seed.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"=== exp203 full-773 | wells={len(rows)} seeds={args.seeds} time={dt:.0f}s ===")
    print(f"persist pooled : {persist_pooled:.4f}   (exp001=15.9099 で集計健全)")
    for nm, m, sr in CONFIGS:
        print(f"{nm:<14} (pn={m}, seed={sr}) : {pooled_by[nm]:.4f}")
    print("cache -> seed_cache.npz (解析は analyze_seed.py, exp201 cache と併用)")


if __name__ == "__main__":
    main()

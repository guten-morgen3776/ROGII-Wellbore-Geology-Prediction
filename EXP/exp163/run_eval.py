"""
exp163: numba_grid PF を 773 全井で走らせ、seed 部分集合ごとの per-well SSE を **ストリーミング集計**
する(巨大な per-seed 配列をディスク/メモリに保持しない = memsafe)。

各 well で全 S_max seed の個別予測を一時的に作り、指定した seed-count grid の
  - prefix:    seeds[0:k]        (deploy と同じ「先頭 k seed」)
  - bootstrap: k 個を非復元抽出  (k-seed アンサンブルの seed-draw 分散 = 誤差棒用)
の lik 加重アンサンブル(deploy と同一 softmax, scale=5.0)を再構成して per-well SSE を貯める。

  python run_eval.py --np 500 --seeds 128 --entropy 12345            # 粒子 sweep の1点(S=128)
  python run_eval.py --np 500 --seeds 512 --entropy 12345 --boot 15  # seed 収束(prefix+bootstrap)
  python run_eval.py --np 500 --seeds 128 --limit 20                 # smoke

保存: eval_npN{N}_S{S}_e{E}.npz
  sse   (n_wells, n_cfg)  各 well・各 config の SSE
  cfg_k (n_cfg,)          その config の seed 数 k
  cfg_t (n_cfg,)          0=prefix, 1=bootstrap
  cfg_r (n_cfg,)          bootstrap の rep index (prefix は 0)
  n     (n_wells,)        各 well の eval 点数
  per_sse (n_wells,)      flat persistence の SSE
  wids  (n_wells,)
  meta  [N, S, E]
集計健全性: persistence pooled == 15.9099(exp001) で集計=公式773CV と同一を検算。
"""
import os, sys, time, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
sys.path.insert(0, EXP160)
import pf_numba                                    # noqa: E402
from pf_common import prep_well, list_train_wells  # noqa: E402

SCALE = 5.0
GRID = [16, 32, 64, 128, 256, 512]


def pf_store(S, n_seeds, n_particles, entropy):
    """1 well: 全 seed の個別予測(Sd,n)と個別 log-lik(Sd,)。grid=True(exp160 と同設定)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N = n_seeds, n_particles
    gg, vmin, step = pf_numba._build_grid(tw_tvt, tw_gr)
    preds = np.empty((Sd, len(md_v)))
    seeds = np.random.SeedSequence(entropy).generate_state(Sd).astype(np.int64)
    liks = pf_numba._ens(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, True,
                         S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                         S["lo"], S["hi"], N, Sd, seeds, preds)
    return preds, liks


def combine_sse(preds, liks, idx, true, scale=SCALE):
    """seed 部分集合 idx の lik 加重アンサンブル予測の SSE。"""
    lk = liks[idx]
    w = np.exp((lk - lk.max()) / scale)
    w /= w.sum()
    pred = w @ preds[idx]          # (n,)
    d = true - pred
    return float(d @ d)


def build_configs(Smax, boot, entropy):
    """評価する seed 部分集合の (k, type, rep, idx) リスト。idx は全 well 共通(seed index)。"""
    grid = [k for k in GRID if k <= Smax]
    rng = np.random.default_rng(entropy ^ 0x9E3779B9)
    cfgs = []
    for k in grid:
        cfgs.append((k, 0, 0, np.arange(k)))                       # prefix
        if k < Smax and boot > 0:
            for r in range(boot):
                idx = rng.choice(Smax, size=k, replace=False)      # k-seed 非復元抽出
                cfgs.append((k, 1, r + 1, idx))
    return cfgs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--np", dest="npart", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--entropy", type=int, default=12345)
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]
    cfgs = build_configs(args.seeds, args.boot, args.entropy)
    cfg_k = np.array([c[0] for c in cfgs], np.int32)
    cfg_t = np.array([c[1] for c in cfgs], np.int32)
    cfg_r = np.array([c[2] for c in cfgs], np.int32)
    cfg_idx = [c[3] for c in cfgs]
    n_cfg = len(cfgs)

    t0 = time.time()
    sse_rows, per_rows, n_rows, wids = [], [], [], []
    for i, wid in enumerate(wells):
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        preds, liks = pf_store(S, args.seeds, args.npart, args.entropy)
        true = S["true"].astype(np.float64)
        row = np.array([combine_sse(preds, liks, idx, true) for idx in cfg_idx])
        sse_rows.append(row)
        per_rows.append(float(np.sum((true - S["last_tvt"]) ** 2)))
        n_rows.append(len(true))
        wids.append(wid)
        if (i + 1) % 50 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    sse = np.stack(sse_rows, 0)               # (n_wells, n_cfg)
    per_sse = np.array(per_rows, np.float64)
    n = np.array(n_rows, np.int32)
    wids = np.array(wids)
    npts = int(n.sum())

    # pooled at full S (= prefix の最大 k)
    full_col = int(np.where((cfg_t == 0) & (cfg_k == cfg_k.max()))[0][0])
    pooled_pf = float(np.sqrt(sse[:, full_col].sum() / npts))
    pooled_per = float(np.sqrt(per_sse.sum() / npts))
    dt = time.time() - t0

    fn = os.path.join(HERE, f"eval_npN{args.npart}_S{args.seeds}_e{args.entropy}.npz")
    np.savez_compressed(fn, sse=sse, cfg_k=cfg_k, cfg_t=cfg_t, cfg_r=cfg_r,
                        n=n, per_sse=per_sse, wids=wids,
                        meta=np.array([args.npart, args.seeds, args.entropy]))
    summ = dict(npart=args.npart, seeds=args.seeds, entropy=args.entropy, boot=args.boot,
                wells=len(wids), npts=npts, n_cfg=n_cfg,
                pooled_pf_fullS=pooled_pf, pooled_persist=pooled_per, time_s=dt)
    with open(os.path.join(HERE, f"summ_npN{args.npart}_S{args.seeds}_e{args.entropy}.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"=== exp163 eval | N={args.npart} S={args.seeds} e={args.entropy} boot={args.boot} | "
          f"wells={len(wids)} npts={npts} cfgs={n_cfg} ===")
    print(f"pooled PF (full S={args.seeds}) : {pooled_pf:.4f}")
    print(f"pooled persist            : {pooled_per:.4f}   (full773=15.9099 一致なら集計健全)")
    print(f"time                      : {dt:.0f}s   saved -> {os.path.basename(fn)}")


if __name__ == "__main__":
    main()

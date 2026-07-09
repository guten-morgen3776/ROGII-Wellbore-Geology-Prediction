"""
exp201 full-773 honest CV: base PF (exp160 正準) と process-noise を pn_mult 倍した
stiff PF を各 well で走らせ、全予測を npz キャッシュに保存する。

  ../exp008/.venv/bin/python run773_blend.py                 # full 773
  ../exp008/.venv/bin/python run773_blend.py --limit 20      # smoke test

CLAUDE.md 鉄則: 採否は 773 フル。アンカー: base pooled=10.7248, persist=15.9099。
seed は base/stiff 共通(SeedSequence 12345)=「process noise スケールだけ」を変える忠実版。
出力 blend_cache.npz を analyze_blend.py が読んで重み掃引・相関・図を作る(PF 再計算不要)。
"""
import os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")  # numba prange が全コアを使うので BLAS は 1
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import prep_well, list_train_wells  # noqa

# 検証する stiff 構成 (process noise 一律スケール)。1.0=base。<1=stiff。
# 20井の予備確認で pn≥0.7 は corr≈0.97(無効)、pn≤0.4 は単体崩壊、有用域は 0.45-0.65。
# writeup の相手 decorrelation 水準(Student-t で corr0.90)に対応する pn=0.65 を含め、
# 彼らの 0.65/0.35 レシピを直接検証できるようにする。
PN_MULTS = [1.0, 0.7, 0.65, 0.55, 0.45]
N_SEEDS = 128
N_PART = 500
SCALE = 5.0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    args = ap.parse_args()

    import pf_numba_pn as pf

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    # JIT warmup (最初の well で compile。計測外)
    S0 = None
    for w in wells:
        S0 = prep_well(w)
        if S0 is not None and S0["true"] is not None:
            break
    for m in PN_MULTS:
        pf.run_ens(S0, n_seeds=8, n_particles=50, grid=True, pn_mult=m)

    t0 = time.time()
    rows = []          # (wid, n)
    trues, bases = [], []
    stiffs = {m: [] for m in PN_MULTS if m != 1.0}
    persist_sse = []
    for i, w in enumerate(wells):
        S = prep_well(w)
        if S is None or S["true"] is None:
            continue
        t = S["true"]
        preds = {}
        for m in PN_MULTS:
            preds[m] = pf.run_ens(S, n_seeds=args.seeds, n_particles=N_PART,
                                  scale=SCALE, grid=True, pn_mult=m)
        rows.append((w, len(t)))
        trues.append(t.astype(np.float64))
        bases.append(preds[1.0].astype(np.float64))
        for m in stiffs:
            stiffs[m].append(preds[m].astype(np.float64))
        persist_sse.append(float(np.sum((t - S["last_tvt"]) ** 2)))
        if (i + 1) % 25 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)}  {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    dt = time.time() - t0
    wid = np.array([r[0] for r in rows])
    n = np.array([r[1] for r in rows])
    true_cat = np.concatenate(trues)
    base_cat = np.concatenate(bases)
    bounds = np.cumsum(np.concatenate([[0], n]))  # well 境界 (offset)

    def pooled(pred_cat):
        return float(np.sqrt(np.mean((true_cat - pred_cat) ** 2)))

    base_pooled = pooled(base_cat)
    persist_pooled = float(np.sqrt(np.sum(persist_sse) / n.sum()))

    save = dict(wid=wid, n=n, bounds=bounds, true=true_cat, base=base_cat,
                persist_sse=np.array(persist_sse))
    stiff_pooled = {}
    for m in stiffs:
        sc = np.concatenate(stiffs[m])
        save[f"stiff_{m}"] = sc
        stiff_pooled[m] = pooled(sc)

    np.savez_compressed(os.path.join(HERE, "blend_cache.npz"), **save)

    summ = dict(wells=len(rows), seeds=args.seeds, npart=N_PART, scale=SCALE,
                pn_mults=PN_MULTS, base_pooled=base_pooled, persist_pooled=persist_pooled,
                stiff_pooled=stiff_pooled, time_s=dt)
    with open(os.path.join(HERE, "run773_blend.json"), "w") as f:
        json.dump(summ, f, indent=2)

    print(f"=== exp201 full-773 | wells={len(rows)} seeds={args.seeds} time={dt:.0f}s ===")
    print(f"persist pooled : {persist_pooled:.4f}   (exp001=15.9099 と一致なら集計健全)")
    print(f"base   pooled  : {base_pooled:.4f}   (exp160 numba_grid=10.7248 がアンカー)")
    for m in sorted(stiff_pooled):
        print(f"stiff  pn={m:<4} : {stiff_pooled[m]:.4f}")
    print("cache -> blend_cache.npz (重み掃引/相関/図は analyze_blend.py)")


if __name__ == "__main__":
    main()

"""
exp224: numba.cuda HMM で full-773 honest CV + 速度を測る(Kaggle T4 で実行)。

- 井を T でソートし、alpha[(Tmax+1)*B*Pmax*R*4] <= budget_gb を満たす動的 B でバケット化。
- 各バケットを run_batch_cuda で一括処理。pooled RMSE(公式集計) / persist(=15.9099健全性) / 時間を出力。

  # Kaggle T4:
  python run773_cuda.py --budget_gb 8 --tpb 128
  # ローカル smoke(CUDASIM は激遅、数井のみ):
  NUMBA_ENABLE_CUDASIM=1 python run773_cuda.py --limit 4 --budget_gb 2

CV等価の合否ゲート: pooled CV が CPU 11.0444 と |Δ|<=0.02。persist=15.9099 で集計健全。
"""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp160")))
import numpy as np
from pf_common import list_train_wells, load_well, train_dir  # noqa
import hmm2_cuda

CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
           sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
R = 41


def make_buckets(preps, budget_gb):
    """T 昇順ソート後、動的 B(メモリ予算)でバケット化。"""
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    budget = budget_gb * 1e9
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        need = (Tmax + 1) * len(cur) * Pmax * R * 4
        if need > budget and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget_gb", type=float, default=8.0)
    ap.add_argument("--tpb", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--engine", choices=["cuda", "torch"], default="cuda",
                    help="cuda=numba.cuda(T4 deploy) / torch=MPS,CPU(ローカル駆動検証)")
    ap.add_argument("--device", default="mps", help="engine=torch 時の device")
    a = ap.parse_args()

    if a.engine == "torch":
        import hmm2_gpu

        def _run(sub, tpb):
            return hmm2_gpu._fb_torch_batch(sub, a.device)
    else:
        def _run(sub, tpb):
            return hmm2_cuda.run_batch_cuda(sub, tpb=tpb)

    base = train_dir()
    wells = list_train_wells()
    if a.limit:
        wells = wells[:a.limit]

    # prep
    preps, wids, trues = [], [], []
    for w in wells:
        hw, tw = load_well(w, base)
        S = hmm2_cuda._prep(hw, tw, **CFG)
        ev = hw["TVT_input"].isna().to_numpy()
        if S is None or "TVT" not in hw.columns:
            continue
        preps.append(S); wids.append(w)
        trues.append(hw["TVT"].to_numpy(float)[ev])
        S["last_tvt"] = float(hw[hw["TVT_input"].notna()]["TVT_input"].iloc[-1])
    print(f"prepped {len(preps)} wells")

    buckets = make_buckets(preps, a.budget_gb)
    print(f"{len(buckets)} buckets, sizes {min(len(b) for b in buckets)}-{max(len(b) for b in buckets)}")

    preds = [None] * len(preps)
    t0 = time.time()
    for bi, bk in enumerate(buckets):
        res = _run([preps[i] for i in bk], a.tpb)
        for i, (mean, std) in zip(bk, res):
            preds[i] = mean
        if a.engine == "torch" and a.device == "mps":
            import torch
            torch.mps.empty_cache()   # バケット間で MPS プールを解放(ローカル駆動検証用; cuda経路は不要)
        if (bi + 1) % 10 == 0:
            sys.stderr.write(f"bucket {bi+1}/{len(buckets)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()
    dt = time.time() - t0

    sse = per = n = 0.0
    for i in range(len(preps)):
        t = trues[i]; p = preds[i]
        sse += float(np.sum((t - p) ** 2))
        per += float(np.sum((t - preps[i]["last_tvt"]) ** 2))
        n += len(t)
    pooled = float(np.sqrt(sse / n)); pooled_per = float(np.sqrt(per / n))

    summ = dict(wells=len(preps), pooled_cuda=pooled, pooled_persist=pooled_per,
                time_s=dt, per_well_s=dt / len(preps), budget_gb=a.budget_gb, buckets=len(buckets))
    with open(os.path.join(os.path.dirname(__file__), "cv773_cuda.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"\n=== exp224 numba.cuda full-{len(preps)} ===")
    print(f"pooled HMM(cuda): {pooled:.4f}   (CPU=11.0444, |Δ|<=0.02 で CV等価)")
    print(f"pooled persist  : {pooled_per:.4f}   (773なら 15.9099 で集計健全)")
    print(f"time            : {dt:.0f}s  ({dt/len(preps):.2f}s/well, {len(buckets)} buckets)")


if __name__ == "__main__":
    main()

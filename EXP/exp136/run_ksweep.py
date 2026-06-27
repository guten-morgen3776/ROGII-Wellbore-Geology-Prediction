"""
exp136 Stage1 — 入力を増やす: flat MLP の k_feat(近傍点数) を大きく振る。
損失・トレンド・モデルは exp110 最良のまま据え置き(local trend / γon λ0.3 / shared / 12ep)。
近傍“点”を増やせば自然に複数井へ広がり 2D 構造が入る、という仮説の検証。
全773 honest CV(flat=15.9099 検算), vs UK-on-5fold 11.16 / 旧 k8=13.64・k16=13.69。
各 run 後に ksweep_results.json へ checkpoint。
"""
from __future__ import annotations
import json, time
import nk_train as T

DEV = "mps"
OUT = "ksweep_results.json"
KS = [64, 256, 1024, 2048]
results = [{"id": "ref_k8", "k_feat": 8, "pooled": 13.6427, "note": "exp110"},
           {"id": "ref_k16", "k_feat": 16, "pooled": 13.69, "note": "exp110 best-effort"}]


def save():
    json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)


t_all = time.time()
for k in KS:
    print(f"\n########## k_feat={k} ##########", flush=True)
    t0 = time.time()
    pooled, flat = T.run_cv(k_feat=k, mode="shared", lam=0.3, epochs=12, trend="local",
                            device=DEV, verbose=False)
    rec = dict(id=f"k{k}", k_feat=k, pooled=round(float(pooled), 4),
               flat=round(float(flat), 4), sec=round(time.time() - t0, 1))
    results.append(rec); save()
    print(f">>> k_feat={k}: pooled={pooled:.4f} (flat={flat:.4f}) {rec['sec']:.0f}s", flush=True)

print("\n===== K-SWEEP SUMMARY (flat MLP, 損失据え置き) =====")
print(f"{'k_feat':>7s} {'pooled':>9s}")
for r in results:
    print(f"{r['k_feat']:7d} {r['pooled']:9.4f}" + (f"  ({r.get('note','')})" if r.get('note') else ""))
print("\nbaseline k8=13.64  UK-on-5fold=11.16  LOO-UK=10.6414  flat=15.9099")
print(f"[ksweep] total {(time.time()-t_all)/60:.0f}min")

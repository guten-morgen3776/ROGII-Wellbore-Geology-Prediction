"""
exp111 — FF 実験マトリクス driver (in-process orchestrator)

E0 raw → E1 σ-sweep → (best σ) → E2 n_freq → (best σ,nf) → E3 all対照 / E5 learnable
→ E4 (E1 に signal が出た時のみ capacity 併用)。
各 run 後に matrix_results.json へ checkpoint。全 full-773 honest CV, flat=15.9099 検算。
base 固定: local IDW trend / γon(λ=0.3) / shared / k_feat=8 / 12ep / seed=0 (exp110 最良)。
"""
from __future__ import annotations
import json, time
import nk_train as T

DEV = "mps"
OUT = "matrix_results.json"
results = []


def save():
    json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)


def run(eid, ff_scope, n_freq=8, sigma=1.0, learnable=False, mode="shared", k_feat=8, epochs=12):
    print(f"\n########## {eid}  scope={ff_scope} nf={n_freq} sig={sigma} "
          f"learn={learnable} mode={mode} k={k_feat} ep={epochs} ##########", flush=True)
    t0 = time.time()
    pooled, flat = T.run_cv(k_feat=k_feat, mode=mode, lam=0.3, epochs=epochs, trend="local",
                            ff_scope=ff_scope, n_freq=n_freq, sigma=sigma, learnable=learnable,
                            device=DEV, verbose=False)
    rec = dict(id=eid, pooled=round(float(pooled), 4), flat=round(float(flat), 4),
               ff_scope=ff_scope, n_freq=n_freq, sigma=sigma, learnable=learnable,
               mode=mode, k_feat=k_feat, epochs=epochs, sec=round(time.time() - t0, 1))
    results.append(rec); save()
    print(f">>> {eid}: pooled={pooled:.4f} (flat={flat:.4f}) {rec['sec']:.0f}s", flush=True)
    return float(pooled)


t_all = time.time()

# E0 baseline (FF off, expect ~13.64)
e0 = run("E0_raw", "raw")

# E1 σ-sweep (coords, n_freq=8)
e1 = {s: run(f"E1_sig{s}", "coords", n_freq=8, sigma=s) for s in [0.5, 1.0, 2.0, 4.0, 8.0]}
best_sigma = min(e1, key=e1.get)
print(f"\n[matrix] E1 best σ = {best_sigma}  (pooled {e1[best_sigma]:.4f}; E0 {e0:.4f})", flush=True)

# E2 n_freq at best σ (8 は E1 と共有)
e2 = {8: e1[best_sigma]}
for nf in [4, 16]:
    e2[nf] = run(f"E2_nf{nf}", "coords", n_freq=nf, sigma=best_sigma)
best_nf = min(e2, key=e2.get)
best_ff = min(e2.values())
print(f"\n[matrix] best (σ,nf) = ({best_sigma},{best_nf})  best-FF {best_ff:.4f}", flush=True)

# E3 all (wrong control) + E5 learnable, at best (σ,nf)
run("E3_all", "all", n_freq=best_nf, sigma=best_sigma)
run("E5_learn", "coords", n_freq=best_nf, sigma=best_sigma, learnable=True)

# E4 conditional on E1 signal (best-FF が E0 を seed ノイズ規模 0.2ft 超で下回ったら)
if best_ff < e0 - 0.2:
    print(f"\n[matrix] signal あり (best-FF {best_ff:.3f} < E0 {e0:.3f}-0.2) → E4 capacity 併用", flush=True)
    run("E4_perform_k16_25ep", "coords", n_freq=best_nf, sigma=best_sigma,
        mode="per_form", k_feat=16, epochs=25)
else:
    print(f"\n[matrix] signal なし (best-FF {best_ff:.3f} vs E0 {e0:.3f}) → E4 skip", flush=True)

# ---- summary ----
print("\n===== MATRIX SUMMARY =====", flush=True)
print(f"{'id':22s} {'scope':7s} {'nf':>3s} {'sig':>4s} {'learn':>5s} {'mode':9s} {'pooled':>8s}")
for r in results:
    print(f"{r['id']:22s} {r['ff_scope']:7s} {r['n_freq']:3d} {r['sigma']:4.1f} "
          f"{str(r['learnable']):>5s} {r['mode']:9s} {r['pooled']:8.4f}")
print(f"\nbaseline E0(raw)={e0:.4f}  best-FF={best_ff:.4f}  "
      f"UK-on-5fold=11.16  LOO-UK=10.6414  flat=15.9099")
print(f"[matrix] total {time.time()-t_all:.0f}s ({(time.time()-t_all)/60:.0f}min)")

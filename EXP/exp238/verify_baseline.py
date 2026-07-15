"""baseline 再現テスト: exp238 engine が exp233 の M1/M2/M3 を厳密再現するか。
期待: persistence=15.9099, M1=9.7576, M2=9.3354, M3=9.3580。"""
import time
import exp238_engine as E

t0 = time.time()
wells, wids, SP = E.load_all()
print(f"[load] wells={len(wells)} ({time.time()-t0:.1f}s)")
TH = E.theta_loc_field(wells, SP)
print(f"[theta_loc] done ({time.time()-t0:.1f}s)")

# baseline field config = exp233 (iso, h=500, ll_k=50, alpha=1, linear)
fcfg = dict(kernel="iso", h=500.0, ll_k=50, ll_alpha=1.0, order="linear", robust=None)
FE = E.compute_fields(wells, fcfg)
print(f"[field] done ({time.time()-t0:.1f}s)")

# baseline design = exp233 M2 (hard gate, sqrtpos, default bins)
dcfg = dict(gate="hard", gate_thresh=0.35, shrink=["sqrtpos"], kbins=E.KBINS_DEFAULT)
res = E.honest_cv(wells, FE, TH, wids, dcfg, models=("M1", "M2", "M3"))
r = res["rmse"]

print("\n=============== exp238 baseline reproduction ===============")
print(f"  persistence : {r['persist']:.4f}   (exp233=15.9099)")
print(f"  M1          : {r['M1']:.4f}   (exp233=9.7576)")
print(f"  M2          : {r['M2']:.4f}   (exp233=9.3354)  ★")
print(f"  M3          : {r['M3']:.4f}   (exp233=9.3580)")
print("============================================================")
exp = {"persist": 15.9099, "M1": 9.7576, "M2": 9.3354, "M3": 9.3580}
ok = all(abs(r[k] - v) < 5e-4 for k, v in exp.items())
print(f"  MATCH exp233 (<5e-4): {ok}")
for k, v in exp.items():
    print(f"    {k}: Δ = {r[k]-v:+.5f}")
print(f"[done] {time.time()-t0:.1f}s")

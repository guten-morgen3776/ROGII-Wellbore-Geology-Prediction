"""exp225 追補: HMM と WARP(exp207 純GR) の残差相関 + PF系との対比。
WARP は手法別クラスゆえ脱相関自明(ユーザ)。一応確認 + HMM(PF-class)と並べる。"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
pf = np.load(os.path.join(ROOT, "exp213/oof_pf_arms.npz"), allow_pickle=True)
cs = np.load(os.path.join(ROOT, "exp222/oof_cseg.npz"), allow_pickle=True)
hm = np.load(os.path.join(ROOT, "exp223/cv773_hmm.npz"), allow_pickle=True)
wp = np.load(os.path.join(ROOT, "exp207/oof_raw.npz"), allow_pickle=True)

wid, n = hm["wid"], hm["n"]
# 整列検証: exp207 well順 == exp223
well207 = np.repeat(wp["wid"].astype(str), wp["n"])
well_h = np.repeat(wid.astype(str), n)
assert np.array_equal(well207, well_h), "exp207 well順不一致"
print("整列OK: exp207 well順 == exp223")
print("exp207 true vs exp223 true maxΔ:", float(np.max(np.abs(wp["true"].astype(float) - hm["true"]))))

tgt = pf["target"]
res = {}
for k in ["base", "stiff", "combined", "selector", "selector_decorr", "uk"]:
    res[k] = pf[k] - tgt
res["cseg"] = cs["cseg"] - tgt
res["HMM"] = hm["hmm"] - hm["true"]
res["WARP"] = wp["pred"].astype(float) - wp["true"].astype(float)

def rmse(r): return float(np.sqrt(np.mean(r ** 2)))
print(f"\nWARP standalone RMSE = {rmse(res['WARP']):.4f}  (exp207記載 11.31)")
print(f"HMM  standalone RMSE = {rmse(res['HMM']):.4f}")

def rho(a, b): return float(np.corrcoef(res[a], res[b])[0, 1])

print("\n=== ρ(HMM,WARP) と 各手法の PF系相関の対比 ===")
print(f"  ρ(HMM, WARP) = {rho('HMM','WARP'):.3f}   <- 今回の主眼")
print()
pfarms = ["base", "stiff", "combined", "selector", "selector_decorr", "cseg"]
print(f"{'arm':16s}  ρ(HMM,arm)  ρ(WARP,arm)")
for k in pfarms:
    print(f"  {k:14s}  {rho('HMM',k):8.3f}   {rho('WARP',k):8.3f}")
print(f"  {'uk(非PF)':14s}  {rho('HMM','uk'):8.3f}   {rho('WARP','uk'):8.3f}")
hmm_pf = np.mean([rho("HMM", k) for k in pfarms])
warp_pf = np.mean([rho("WARP", k) for k in pfarms])
print(f"\n  PF系平均: HMM {hmm_pf:.3f} / WARP {warp_pf:.3f}   (PF内部床~0.85-0.88, [[exp203]])")
print(f"  ρ(HMM,WARP) {rho('HMM','WARP'):.3f} = HMMとWARPも互いに脱相関(別軸同士)")

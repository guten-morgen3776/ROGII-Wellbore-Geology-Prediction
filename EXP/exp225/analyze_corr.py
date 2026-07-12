"""
exp225: exp223 HMM と PF系アーム(exp211/219 がブレンドに使う亜種)の残差相関を測る。

問い: exp219 は既に多数の PF 亜種(base/stiff/combined/beam/selector/selector_decorr/cseg)を
ブレンドしている。HMM はこれら PF 系と PF内部の相関床(~0.88, [[exp203]])に近い=冗長 か、
十分下回る=新しい脱相関軸として上積み余地があるか。

整列: exp213(oof_pf_arms, relative frame)/exp222(cseg)/exp223(hmm, absolute)は per-point well 一致、
within-well の (true-target) は定数offset(std<3e-4)ゆえ **残差 = pred - (各自のtarget)** で frame不変・比較可能。
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
pf = np.load(os.path.join(ROOT, "exp213/oof_pf_arms.npz"), allow_pickle=True)
cs = np.load(os.path.join(ROOT, "exp222/oof_cseg.npz"), allow_pickle=True)
hm = np.load(os.path.join(ROOT, "exp223/cv773_hmm.npz"), allow_pickle=True)

tgt = pf["target"]                     # relative-frame target (= true - per-well offset)
wid, n = hm["wid"], hm["n"]
gpt = np.repeat(pf["g_r"], n)          # per-point gate weight

# --- residuals (pred - own target) = absolute-frame error, comparable across files ---
res = {}
for k in ["base", "stiff", "combined", "beam", "selector", "selector_decorr", "uk", "winner211"]:
    res[k] = pf[k] - tgt
res["cseg"] = cs["cseg"] - tgt
res["pf160"] = hm["pf"] - hm["true"]           # canonical exp160 PF (exp223)
res["HMM"] = hm["hmm"] - hm["true"]
# composites
anchor219 = 0.65 * pf["selector_decorr"] + 0.35 * cs["cseg"]
res["anchor219"] = anchor219 - tgt
win219 = (1 - gpt) * anchor219 + gpt * pf["uk"]
res["winner219"] = win219 - tgt

def rmse(r):
    return float(np.sqrt(np.mean(r ** 2)))

# --- residual (error) correlation with HMM ---
PF_FAMILY = ["base", "stiff", "combined", "beam", "selector", "selector_decorr",
             "cseg", "pf160", "winner211", "anchor219", "winner219"]
rh = res["HMM"]
print(f"HMM standalone pooled RMSE = {rmse(rh):.4f}\n")
print("=== 残差(誤差)相関 ρ(HMM, arm)  [PF内部床 ~0.88 と比較] ===")
rows = []
for k in PF_FAMILY + ["uk"]:
    rho = float(np.corrcoef(rh, res[k])[0, 1])
    rows.append((k, rho, rmse(res[k])))
    tag = "  <- 非PF(UK)" if k == "uk" else ("  <- 現本命blend" if k in ("winner211", "winner219") else "")
    print(f"  ρ(HMM,{k:16s}) = {rho:5.3f}   (arm RMSE {rmse(res[k]):6.3f}){tag}")

# --- PF内部の相関床(HMM抜きで PF亜種同士) ---
core = ["base", "stiff", "combined", "beam", "selector", "selector_decorr", "cseg"]
M = np.array([[float(np.corrcoef(res[a], res[b])[0, 1]) for b in core] for a in core])
iu = np.triu_indices(len(core), 1)
print(f"\n=== PF内部 残差相関(亜種同士, n={len(iu[0])}ペア) ===")
print(f"  平均 {M[iu].mean():.3f} / 中央 {np.median(M[iu]):.3f} / 範囲 [{M[iu].min():.3f}, {M[iu].max():.3f}]")
print(f"  → HMM の ρ 平均 {np.mean([r[1] for r in rows if r[0] in core]):.3f} (PF亜種7本平均)")

# --- per-well RMSE 相関 ---
def perwell(r):
    out = np.empty(len(wid)); off = 0
    for i, nn in enumerate(n):
        out[i] = np.sqrt(np.mean(r[off:off + nn] ** 2)); off += nn
    return out
rwh = perwell(rh)
print("\n=== per-well RMSE 相関 ρ_rw(HMM, arm) ===")
for k in ["selector_decorr", "cseg", "winner211", "winner219", "pf160"]:
    print(f"  ρ_rw(HMM,{k:14s}) = {float(np.corrcoef(rwh, perwell(res[k]))[0,1]):.3f}")

# --- blend uplift: HMM を現ブレンドに足すと下がるか(最適w) ---
def best_blend(base_key):
    rb = res[base_key]
    ws = np.linspace(0, 0.6, 121); best = (0.0, rmse(rb))
    for w in ws:
        rr = rmse(w * rh + (1 - w) * rb)
        if rr < best[1]:
            best = (w, rr)
    return best
print("\n=== blend uplift  w*HMM + (1-w)*BLEND  (pooled RMSE 最適w) ===")
for bk in ["winner211", "winner219", "anchor219"]:
    w, r = best_blend(bk)
    print(f"  {bk:11s}: {rmse(res[bk]):.4f} -> {r:.4f}  (Δ{r-rmse(res[bk]):+.4f}, w_HMM={w:.2f})")

# --- figure ---
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
labs = [r[0] for r in rows]; vals = [r[1] for r in rows]
cols = ["#a58" if l not in ("uk",) else "#888" for l in labs]
ax[0].bar(range(len(labs)), vals, color=cols)
ax[0].axhline(0.88, color="crimson", ls="--", lw=1, label="PF内部床 0.88 (exp203)")
ax[0].axhline(M[iu].mean(), color="orange", ls=":", lw=1, label=f"PF内部実測平均 {M[iu].mean():.2f}")
ax[0].set_xticks(range(len(labs))); ax[0].set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
ax[0].set_ylabel("残差相関 ρ(HMM, arm)"); ax[0].set_ylim(0, 1)
ax[0].set_title("HMM vs PF系アーム 残差相関"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.25, axis="y")

allk = core + ["winner219", "HMM"]
Mh = np.array([[float(np.corrcoef(res[a], res[b])[0, 1]) for b in allk] for a in allk])
im = ax[1].imshow(Mh, vmin=0.4, vmax=1.0, cmap="magma")
ax[1].set_xticks(range(len(allk))); ax[1].set_xticklabels(allk, rotation=45, ha="right", fontsize=7)
ax[1].set_yticks(range(len(allk))); ax[1].set_yticklabels(allk, fontsize=7)
for i in range(len(allk)):
    for j in range(len(allk)):
        ax[1].text(j, i, f"{Mh[i,j]:.2f}", ha="center", va="center", fontsize=6,
                   color="white" if Mh[i, j] < 0.8 else "black")
ax[1].set_title("残差相関マトリクス(PF亜種 ⊕ HMM)"); plt.colorbar(im, ax=ax[1], fraction=0.046)
plt.tight_layout()
out = os.path.join(HERE, "exp225_hmm_pf_corr.png")
plt.savefig(out, dpi=120); print("\nsaved", out)

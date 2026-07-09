"""
exp212 analysis — factorial.npz から軸分解。
各変種 X について:
  - standalone pooled RMSE(773) と健全性(base=10.7248 検算 / accuracy gate)
  - base PF との誤差相関 ρ(per-point / per-well)。★RNG null floor=ρ(base, base_altseed)と比較:
    真の脱相関は floor を有意に下回る。floor 付近は seed ノイズ。
  - 2-arm blend の実利(最適重み・pooled RMSE・bootstrap CI, well-resample)
  - easy/hard(base per-well RMSE 上位25%=exp171 E+F テール代理)別 ρ = 集中度 guard
判定: 低ρ かつ standalone 健全(<~12)かつ blend gain が bootstrap 有意 → 真の別クラス。
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "factorial.npz")
D = np.load(NPZ, allow_pickle=True)
true = D["true"]; ns = D["ns"]; NP = int(ns.sum())
variants = [k for k in D.files if k not in ("wids", "ns", "true", "per_sse")]
e = {v: D[v] - true for v in variants}
e0 = e["base"]
bnd = np.concatenate([[0], np.cumsum(ns)]); Wn = len(ns)

AXIS = {
    "base_altseed": "— (RNG null floor)",
    "B_cauchy": "B 尤度 Cauchy (mean)",
    "A_lite_argmax": "A across-seed MAP (probe)",
    "C_segment_pf": "C セグメント (SMC mean)",
    "A_beam_perrow": "A within-decode MAP (beam)",
    "full_backbone": "A+B+C seg-MAP+Cauchy",
    "full_backbone_gauss": "A+C seg-MAP",
}


def pooled(err):
    return np.sqrt(np.mean(err ** 2))


def perwell_rmse(err):
    return np.array([np.sqrt(np.mean(err[bnd[i]:bnd[i+1]] ** 2)) for i in range(Wn)])


def perwell_err(err):
    return np.array([np.mean(err[bnd[i]:bnd[i+1]]) for i in range(Wn)])


def blend_min(ev):
    best = (1.0, pooled(e0))          # w=base重み; w=1 は全 base(=基準)
    for w in np.linspace(0, 1, 201):
        r = pooled(w * e0 + (1 - w) * ev)
        if r < best[1]:
            best = (w, r)
    return best


def boot_gain(ev, B=3000, seed=0):
    w = blend_min(ev)[0]
    eb = w * e0 + (1 - w) * ev
    sb = np.array([np.sum(eb[bnd[i]:bnd[i+1]] ** 2) for i in range(Wn)])
    s0 = np.array([np.sum(e0[bnd[i]:bnd[i+1]] ** 2) for i in range(Wn)])
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, Wn, Wn); nn = ns[idx].sum()
        out[k] = np.sqrt(sb[idx].sum() / nn) - np.sqrt(s0[idx].sum() / nn)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), w


# hard/easy 分割: base per-well RMSE 上位25% = hard tail
pw_base = perwell_rmse(e0)
hard_w = pw_base >= np.percentile(pw_base, 75)
hard_pt = np.concatenate([np.full(ns[i], hard_w[i]) for i in range(Wn)])
pw0 = perwell_err(e0)

# RNG null floor
floor_pt = np.corrcoef(e["base_altseed"], e0)[0, 1] if "base_altseed" in variants else np.nan

print(f"=== exp212 factorial | n_pts={NP} wells={Wn} ===")
print(f"pooled persist {np.sqrt(D['per_sse'].sum()/NP):.4f} | base {pooled(e0):.4f} "
      f"(exp160 numba_grid=10.7248 検算) | RNG null floor ρ={floor_pt:.3f}")
print(f"\n{'variant':20s} {'axis':26s} {'RMSE':>6s} {'ρpt':>5s} {'ρeasy':>6s} {'ρhard':>6s} {'blend':>6s} {'w*':>4s} {'gain':>7s} {'CI':>16s}")
rows = []
for v in variants:
    if v == "base":
        continue
    ev = e[v]
    rho_pt = np.corrcoef(ev, e0)[0, 1]
    rho_easy = np.corrcoef(ev[~hard_pt], e0[~hard_pt])[0, 1]
    rho_hard = np.corrcoef(ev[hard_pt], e0[hard_pt])[0, 1]
    lo, hi, w = boot_gain(ev)
    br = blend_min(ev)[1]; gain = br - pooled(e0)
    sig = "有意" if hi < 0 else ("0跨ぎ" if lo < 0 else "害")
    rows.append(dict(variant=v, axis=AXIS.get(v, "?"), rmse=pooled(ev), rho_pt=rho_pt,
                     rho_easy=rho_easy, rho_hard=rho_hard, blend=br, wstar=w, gain=gain,
                     ci=[lo, hi], sig=sig, below_floor=bool(rho_pt < floor_pt - 0.02)))
    print(f"{v:20s} {AXIS.get(v,'?'):26s} {pooled(ev):6.2f} {rho_pt:5.2f} {rho_easy:6.2f} "
          f"{rho_hard:6.2f} {br:6.2f} {w:4.2f} {gain:+7.3f} [{lo:+.2f},{hi:+.2f}] {sig}")

json.dump({"n_pts": NP, "base_rmse": float(pooled(e0)), "rng_floor": float(floor_pt), "rows": rows},
          open(os.path.join(HERE, "analyze_factorial.json"), "w"), indent=2, default=float)

# figure
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for r in rows:
    if r["variant"] == "base_altseed":
        continue
    ax[0].scatter(r["rho_pt"], r["gain"], s=max(30, (r["rmse"] - 9) * 40), alpha=0.7)
    ax[0].annotate(r["variant"], (r["rho_pt"], r["gain"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
ax[0].axvline(floor_pt, color="r", ls="--", lw=1, label=f"RNG null floor ρ={floor_pt:.2f}")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xlabel("誤差相関 ρ (base と, per-point) ←低いほど脱相関"); ax[0].set_ylabel("2-arm blend gain [ft] (負=改善)")
ax[0].set_title("軸ごとの 脱相関 × 実利 (点サイズ=standalone RMSE)"); ax[0].legend(); ax[0].grid(alpha=0.3)
labels = [r["variant"] for r in rows if r["variant"] != "base_altseed"]
xs = np.arange(len(labels))
ax[1].bar(xs - 0.2, [r["rho_easy"] for r in rows if r["variant"] != "base_altseed"], 0.4, label="easy 75%")
ax[1].bar(xs + 0.2, [r["rho_hard"] for r in rows if r["variant"] != "base_altseed"], 0.4, label="hard 25% (E+F尾)")
ax[1].axhline(floor_pt, color="r", ls="--", lw=1, label="null floor")
ax[1].set_xticks(xs); ax[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
ax[1].set_ylabel("ρ"); ax[1].set_title("集中度: 脱相関は hard 尾に集中するか"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "analyze_factorial.png"), dpi=120)
print("\nsaved analyze_factorial.json / analyze_factorial.png")

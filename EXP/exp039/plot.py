"""exp039 Stage-0 figure + CSV group relabel (save loop mislabeled rand->ctrl;
analysis/log numbers were correct, only the saved CSV 'group' col was wrong).
Re-derives the deterministic tail/ctrl/rand split and fixes the CSV, then plots.
English labels (japanize not in venv)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NPZ = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
HARD = os.path.join(ROOT, "EXP", "exp031", "well_hardness.csv")
RES = os.path.join(ROOT, "EXP", "exp023", "exp023_cv_results.csv")

# --- re-derive the exact deterministic selection (mirrors stage0.select_wells) ---
d = np.load(NPZ, allow_pickle=True)
well = d["well"]; uk = d["uk_delta"]; tgt = d["target"]
order = list(dict.fromkeys(well.tolist()))
sizes = pd.Series(well).value_counts(sort=False)
uk_rmse = {}; pos = 0
for w in order:
    s = int(sizes[w]); a = uk[pos:pos+s].astype(np.float64); t = tgt[pos:pos+s].astype(np.float64)
    uk_rmse[w] = float(np.sqrt(np.mean((a-t)**2))); pos += s

h = pd.read_csv(HARD)
r = pd.read_csv(RES)[["wid", "rmse_selector", "n"]]
m = h.merge(r, on="wid", how="left")
m["rmse_uk"] = m["wid"].map(uk_rmse)
tail = m.sort_values("rmse_selector", ascending=False).head(40)
used = set(tail.wid)
body = m[(m.rmse_selector < 6.0) & (m.rmse_selector < m.rmse_uk - 2.0) & (~m.wid.isin(used))]
ctrl = body.sort_values("rmse_selector").head(15); used |= set(ctrl.wid)
rand = m[~m.wid.isin(used)].sample(n=25, random_state=0)
grp = {**{w: "tail" for w in tail.wid}, **{w: "ctrl" for w in ctrl.wid}, **{w: "rand" for w in rand.wid}}

df = pd.read_csv(os.path.join(HERE, "stage0_results.csv"))
df["group"] = df["wid"].map(grp)          # fix mislabeled groups
df.to_csv(os.path.join(HERE, "stage0_results.csv"), index=False)
df["sig"] = df["sigma"].apply(lambda s: np.inf if str(s) == "inf" else float(s))
print("relabeled groups:", df.drop_duplicates("wid").group.value_counts().to_dict())

SIGS = [8.0, 12.0, 16.0, 25.0, 40.0, np.inf]
xs = list(range(len(SIGS)))
xl = [("inf" if not np.isfinite(s) else f"{s:g}") for s in SIGS]


def pooled(mask, sig):
    sub = df[mask & (df["sig"] == sig)]
    return np.sqrt(sub["sse"].sum() / sub["n"].sum()) if len(sub) else np.nan


tail_m = df.group == "tail"; cbw = tail_m & df.is_cbw; drift = tail_m & ~df.is_cbw
rand_m = df.group == "rand"; ctrl_m = df.group == "ctrl"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
for mask, lab, c, ls in [(tail_m, "TAIL (40 catastrophic)", "C3", "-"),
                         (cbw, "  - CBW subset (low seed_std)", "C1", "--"),
                         (drift, "  - drift subset", "C5", "--"),
                         (rand_m, "RAND (typical body ~95% of pop)", "C0", "-"),
                         (ctrl_m, "CTRL (PF-wins, worst case)", "C2", "-")]:
    ax1.plot(xs, [pooled(mask, s) for s in SIGS], ls, marker="o", color=c, label=lab, lw=2)
ax1.set_xticks(xs); ax1.set_xticklabels(xl)
ax1.set_xlabel("spatial prior sigma  (inf = prior OFF = exp023 baseline)")
ax1.set_ylabel("pooled selPF-RMSE (ft)")
ax1.set_title("Prior helps the tail (-9ft) but HARMS the body (+3ft)\nat every sigma")
ax1.legend(fontsize=8, loc="center right"); ax1.grid(alpha=0.3)

BODY_SCALE = (773 - 40) / 25.0
sse_tail_inf = df[tail_m & (df.sig == np.inf)]["sse"].sum()
sse_rand_inf = df[rand_m & (df.sig == np.inf)]["sse"].sum()
finite = [s for s in SIGS if np.isfinite(s)]; fx = list(range(len(finite)))
tail_d = [df[tail_m & (df.sig == s)]["sse"].sum() - sse_tail_inf for s in finite]
body_d = [(df[rand_m & (df.sig == s)]["sse"].sum() - sse_rand_inf) * BODY_SCALE for s in finite]
net = [a + b for a, b in zip(tail_d, body_d)]
w = 0.26
ax2.bar([x - w for x in fx], np.array(tail_d) / 1e6, w, color="C3", label="tail gain (40 wells)")
ax2.bar(fx, np.array(body_d) / 1e6, w, color="C0", label=f"body harm (rand x{BODY_SCALE:.0f} ~ 733 wells)")
ax2.bar([x + w for x in fx], np.array(net) / 1e6, w, color="k", label="NET")
ax2.axhline(0, color="grey", lw=1)
ax2.set_xticks(fx); ax2.set_xticklabels([f"{s:g}" for s in finite])
ax2.set_xlabel("spatial prior sigma")
ax2.set_ylabel("pooled-SSE change vs baseline (millions, ft^2)")
ax2.set_title("Population NET is POSITIVE at every sigma\n(body harm dwarfs tail gain)  =>  NO-GO")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3, axis="y")

fig.suptitle("exp039 Stage-0: spatial-prior-PF (unconditional UK prior inside PF likelihood)",
             fontsize=12, y=1.02)
fig.tight_layout()
out = os.path.join(HERE, "stage0_plot.png")
fig.savefig(out, dpi=120, bbox_inches="tight")
print("saved ->", out)
print(f"net SSE (millions): {[round(n/1e6) for n in net]}  (all positive = net loss)")

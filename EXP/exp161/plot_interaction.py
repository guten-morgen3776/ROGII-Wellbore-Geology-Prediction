"""exp161 — 両発火井の合体悪化を可視化(プロファイル + 散布)。verify_interaction.py の出力を読む。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = Path(__file__).resolve().parent
pw = pd.read_csv(HERE / "verify_perwell.csv")
npz = np.load(HERE / "verify_profiles.npz")
prof_wells = sorted({k.split("__")[0] for k in npz.files})

fired = pw[(pw.n_grp > 0) & (pw.n_peer > 0)].copy()
fired["I_sse"] = fired.n_eval * (fired.rmse_both**2 - fired.rmse_peer**2 - fired.rmse_grp**2 + fired.rmse_base**2)
# LB レジーム = 健全井(base<10)。そこで peer/both が overshoot で崩す井を選ぶ
fired["degr"] = fired.rmse_both - fired.rmse_base
cand = fired[(fired.w.isin(prof_wells)) & (fired.rmse_base < 10)].sort_values("degr", ascending=False)

fig = plt.figure(figsize=(17, 9))
gs = fig.add_gridspec(2, 4)

# --- 上段: 4井の TVT プロファイル ---
sel = cand.head(4).w.tolist()
for i, w in enumerate(sel):
    ax = fig.add_subplot(gs[0, i])
    g = {k.split("__", 1)[1]: npz[k] for k in npz.files if k.startswith(w + "__")}
    md = g["md"]; kn = g["kn"].astype(bool); ev = ~kn
    ax.plot(md, g["truth"], color="k", lw=2.0, label="truth", zorder=5)
    ax.plot(md, g["pred_base"], color="#999", lw=1.2, label="base")
    ax.plot(md, g["pred_grp"], color="#4C72B0", lw=1.2, label="+group")
    ax.plot(md, g["pred_peer"], color="#55A868", lw=1.2, label="+peer")
    ax.plot(md, g["pred_both"], color="#C44E52", lw=1.8, label="+both")
    ps = md[kn][-1] if kn.any() else md[0]
    ax.axvline(ps, color="orange", ls=":", lw=1, label="PS")
    r = pw[pw.w == w].iloc[0]
    ax.set_title(f"{w}\nbase={r.rmse_base:.1f} grp={r.rmse_grp:.1f} peer={r.rmse_peer:.1f} "
                 f"both={r.rmse_both:.1f}", fontsize=9)
    ax.set_xlabel("MD (ft)");
    if i == 0:
        ax.set_ylabel("TVT (ft)"); ax.legend(fontsize=7, loc="best")

# --- 下段左: base vs both 散布(両発火井, 健全井が崩れるか)---
ax = fig.add_subplot(gs[1, 0])
ax.scatter(fired.rmse_base, fired.rmse_both, s=18, c="#C44E52", alpha=0.6)
lim = [0, max(fired.rmse_base.max(), fired.rmse_both.max()) * 1.05]
ax.plot(lim, lim, "k--", lw=1, label="both=base")
ax.set_xlabel("base RMSE (ft)"); ax.set_ylabel("both RMSE (ft)")
ax.set_title("両発火井: base→both\n(対角線上=不変, 上=合体で悪化)", fontsize=9)
ax.legend(fontsize=8)

# --- 下段中1: peer vs both(group を足した害)---
ax = fig.add_subplot(gs[1, 1])
ax.scatter(fired.rmse_peer, fired.rmse_both, s=18, c="#4C72B0", alpha=0.6)
ax.plot(lim, lim, "k--", lw=1, label="both=peer")
ax.set_xlabel("peer-only RMSE (ft)"); ax.set_ylabel("both RMSE (ft)")
ax.set_title("両発火井: peer→both\n(group を上に足した効果)", fontsize=9)
ax.legend(fontsize=8)

# --- 下段中2: drift(eval max|pred-anchor|)base→both ---
ax = fig.add_subplot(gs[1, 2])
ax.scatter(fired.drift_base, fired.drift_both, s=18, c="#8172B3", alpha=0.6)
dl = [0, max(fired.drift_base.max(), fired.drift_both.max()) * 1.05]
ax.plot(dl, dl, "k--", lw=1)
ax.set_xlabel("base drift = max|pred−anchor| (ft)")
ax.set_ylabel("both drift (ft)")
ax.set_title("UK面のovershoot量\n(上=合体でanchorから離れる=過外挿)", fontsize=9)

# --- 下段右: 悪化量 vs n_grp/n_peer など要約テキスト ---
ax = fig.add_subplot(gs[1, 3]); ax.axis("off")
def pl(d,c): return np.sqrt((d.n_eval*d[c]**2).sum()/d.n_eval.sum())
def stratum(lo,hi):
    d=pw[(pw.rmse_base>=lo)&(pw.rmse_base<hi)]
    return len(d), pl(d,'rmse_base'), pl(d,'rmse_peer')-pl(d,'rmse_base'), pl(d,'rmse_both')-pl(d,'rmse_base')
txt = ("base健全度で層別した peer/both 効果\n(LB=健全レジーム; CV全体は破綻井に支配)\n\n"
       f"{'層':<9}{'n':>4}{'base':>7}{'peer':>7}{'both':>7}\n")
for lo,hi,nm in [(0,7,'0-7'),(7,10,'7-10'),(10,15,'10-15'),(15,1e9,'15+')]:
    n,b,pe,bo=stratum(lo,hi)
    txt+=f"{nm:<9}{n:>4}{b:>7.1f}{pe:>+7.2f}{bo:>+7.2f}\n"
txt+=("\n→ 健全井(=LB)で peer/both は\n  +0.7〜+2.9ft 害(overshoot)\n"
      "  group はほぼ中立 / both≈peer\n→ 破綻井(CVのみ)で救済 −3.2\n"
      "  =CVが合体を良く見せる罠")
ax.text(0.0, 0.98, txt, va="top", ha="left", fontsize=9)

fig.suptitle("exp161 — 両レバー同時適用井で UK面が過外挿し合体悪化(deployment-faithful 実測)", fontsize=13, y=1.01)
fig.tight_layout()
out = HERE / "fig_interaction.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out, "| profiled wells:", sel)

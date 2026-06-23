"""
exp115 / viz_geology_evidence.py
直接的地質証拠: 相互(reciprocal)ペアの typewell は同じ TVT で別 formation。
typewell の Geology 列(formation ラベル)を使い、同位置・同深さの2group が
地質的に別物であることを示す = 割当の本質は地質コンパートメント。

加えて datum-shift 確認: formation 列を best-shift で揃えても一致しないなら
「同一層序を別深度」でなく「別層序パッケージ」=より強い区画化。
"""
import numpy as np, pandas as pd, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
TRAIN = os.path.join(HERE, "..", "..", "input", "train")
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
FCOL = {f: plt.get_cmap("tab10")(i) for i, f in enumerate(FORMS)}


def rep_case(g):
    s = master[master.grp == g]
    return s.loc[s.tw_n.idxmax(), "case"]


def load_tw(g):
    return pd.read_csv(os.path.join(TRAIN, f"{rep_case(g)}__typewell.csv"))


PAIRS = [(1, 7), (3, 13), (9, 26), (0, 30)]
fig, axes = plt.subplots(1, 4, figsize=(18, 8), sharey=False)
for ax, (a, b) in zip(axes, PAIRS):
    ta, tb = load_tw(a), load_tw(b)
    ax.plot(ta.GR, ta.TVT, "-", color="C0", lw=1.2, label=f"grp{a}")
    ax.plot(tb.GR + 0, tb.TVT, "-", color="C3", lw=1.0, alpha=0.7, label=f"grp{b}")
    # formation バンド(右端に色帯)
    xmax = max(ta.GR.max(), tb.GR.max())
    for t, xoff, gid in [(ta, xmax * 1.05, a), (tb, xmax * 1.18, b)]:
        tt = t.dropna(subset=["Geology"])
        for f in FORMS:
            sel = tt[tt.Geology == f]
            if len(sel):
                ax.scatter([xoff] * len(sel), sel.TVT, s=8, color=FCOL[f], marker="s")
    ax.invert_yaxis()
    ax.set_xlabel("GR (API) + formation帯")
    ax.set_ylabel("TVT (ft)")
    # overlap 同一geology率
    lo, hi = max(ta.TVT.min(), tb.TVT.min()), min(ta.TVT.max(), tb.TVT.max())
    grid = np.arange(lo, hi, 1.0)
    if len(grid):
        def labat(t):
            tt = t.dropna(subset=["Geology"])
            idx = np.clip(np.searchsorted(tt.TVT.values, grid), 0, len(tt) - 1)
            return tt.Geology.values[idx]
        same = (labat(ta) == labat(tb)).mean()
    else:
        same = np.nan
    ax.set_title(f"grp{a} vs grp{b}\n同TVT同一formation率={same*100:.0f}%", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")

# formation 凡例
handles = [plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=FCOL[f], markersize=9, label=f) for f in FORMS]
fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=9, title="formation")
fig.suptitle("相互ペアの typewell は同じ TVT(深さ)で別 formation・別 GR形状\n"
             "= 同位置・同深さでも地質が違う = 割当の本質は『地質コンパートメント』(operator/leaseでない)",
             fontsize=12, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(HERE, "fig_geology_evidence.png"), dpi=130)
plt.close(fig)

# datum-shift 確認: formation 系列を best-shift で揃うか(全 reciprocal pair)
RECIP = [(1, 7), (3, 13), (13, 16), (9, 26), (3, 6), (11, 14), (0, 30), (15, 40), (28, 36), (14, 37)]
print("=== formation 系列: best TVT-shift で揃うか(同層序別深度 vs 別層序)===")
def form_lookup(t):
    tt = t.dropna(subset=["Geology"]).sort_values("TVT")
    tv = tt.TVT.values
    fl = tt.Geology.values
    def at(x):
        idx = np.clip(np.searchsorted(tv, x), 0, len(tv) - 1)
        out = fl[idx]
        out[(x < tv[0]) | (x > tv[-1])] = None
        return out
    return at, tv[0], tv[-1]
for a, b in RECIP:
    fa, alo, ahi = form_lookup(load_tw(a))
    tb = load_tw(b).dropna(subset=["Geology"]).sort_values("TVT")
    best = 0
    for sh in range(-400, 401, 5):
        x = tb.TVT.values + sh
        la = fa(x)
        m = np.array([v is not None for v in la]) & pd.notna(tb.Geology.values)
        if m.sum() < 50:
            continue
        agree = (la[m] == tb.Geology.values[m]).mean()
        best = max(best, agree)
    print(f"pair {a}-{b}: best-shift formation 一致率={best*100:.0f}%  "
          f"({'同層序を別深度(datum差)' if best > 0.7 else '別層序パッケージ(真の別区画)'})")
print("\nsaved fig_geology_evidence.png")

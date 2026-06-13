#!/usr/bin/env python3
"""fig3: 6 地域マーカ毎の GR シグネチャが typewell と horizontal で一致するか。
各 horizontal 点を真TVTで typewell 形成ラベルに割当て、その形成内の
horizontal GR と typewell GR を形成別にプール比較する。"""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train"); OUT = os.path.join(ROOT, "EXP", "exp057")
SURF6 = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

def labels_at_vec(gT, gL, ts):
    if len(gT) == 0: return np.array([None]*len(ts), dtype=object)
    idx = np.clip(np.searchsorted(gT, ts), 1, len(gT)-1)
    take_left = (ts - gT[idx-1]) <= (gT[idx] - ts)
    return gL[np.where(take_left, idx-1, idx)]

# 形成別 per-well 平均GR差 (horizontal - typewell) を蓄積
diff = {f: [] for f in SURF6}      # 各井の (mean GR_h_in_f - mean GR_tw_in_f)
hpool = {f: [] for f in SURF6}     # pooled horizontal GR
tpool = {f: [] for f in SURF6}     # pooled typewell GR
for hf in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    wid = os.path.basename(hf).split("__")[0]
    h = pd.read_csv(hf).dropna(subset=["TVT", "GR"])
    tw = pd.read_csv(os.path.join(TRAIN, f"{wid}__typewell.csv")).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    if "Geology" not in tw.columns: continue
    g = tw.dropna(subset=["Geology"])
    if len(g) == 0 or len(h) == 0: continue
    gT = g["TVT"].values.astype(float); gL = g["Geology"].values.astype(object)
    hlab = labels_at_vec(gT, gL, h["TVT"].values.astype(float))
    for f in SURF6:
        hm = (hlab == f)
        tm = (gL == f)
        if hm.sum() >= 5 and tm.sum() >= 5:
            gh = h["GR"].values[hm]; gt = g["GR"].values[tm]
            diff[f].append(np.mean(gh) - np.mean(gt))
            if len(hpool[f]) < 60000: hpool[f].extend(gh.tolist())
            if len(tpool[f]) < 60000: tpool[f].extend(gt.tolist())

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
# 左: 形成別の pooled GR 分布(typewell vs horizontal)を箱で
pos = np.arange(len(SURF6))
bt = ax[0].boxplot([tpool[f] for f in SURF6], positions=pos-0.18, widths=0.32,
                   patch_artist=True, showfliers=False)
bh = ax[0].boxplot([hpool[f] for f in SURF6], positions=pos+0.18, widths=0.32,
                   patch_artist=True, showfliers=False)
for b in bt['boxes']: b.set_facecolor("black"); b.set_alpha(.35)
for b in bh['boxes']: b.set_facecolor("crimson"); b.set_alpha(.45)
ax[0].set_xticks(pos); ax[0].set_xticklabels(SURF6)
ax[0].set_ylabel("GR"); ax[0].set_title("形成別 GR 分布: typewell(黒) vs horizontal(赤)\nレベルはほぼ一致(地層シグネチャ移送)")
ax[0].legend([bt['boxes'][0], bh['boxes'][0]], ["typewell", "horizontal"])
# 右: 形成別の per-well 平均GR差
ax[1].boxplot([diff[f] for f in SURF6], labels=SURF6, showfliers=False, patch_artist=True)
ax[1].axhline(0, color="r", ls="--")
ax[1].set_ylabel("per-well mean(GR_h − GR_tw)")
ax[1].set_title("形成別 井ごとの GR レベル差\n(0付近=シグネチャ一致, 散らばり=横不均質)")
for f in SURF6:
    d = np.array(diff[f])
    print(f"{f:6s} n_well={len(d):3d}  mean_diff={d.mean():+.2f}  std={d.std():.2f}")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig3_per_formation_gr.png"), dpi=110); plt.close()
print("saved fig3_per_formation_gr.png")

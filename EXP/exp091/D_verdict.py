"""決着図: dominance(一意性) vs blind-hit(実localization), どちらも artifact差引で比較。
dominance改善は real だが、honest blind localization では broadband が最良。
両指標を1枚に。"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

R = json.load(open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/B_results.json"))
names = ["broadband", "HP<32ft", "HP<24ft", "HP<16ft", "BP8-24ft"]
# blind hit real-surr from C (hardcode from run)
blind = {"broadband": 0.879, "HP<32ft": 0.826, "HP<24ft": 0.825, "HP<16ft": 0.812, "BP8-24ft": 0.837}
dom_diff = {n: R[n]["diff"] for n in names}

fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(len(names))
ax2 = ax.twinx()
b1 = ax.bar(x - 0.2, [dom_diff[n] for n in names], 0.4, color="steelblue",
            label="dominance gap (real-surr)\n=ピーク一意性の純改善")
b2 = ax2.bar(x + 0.2, [blind[n] * 100 for n in names], 0.4, color="seagreen",
             label="blind-hit gap (real-surr)\n=±20ft盲探索 正解率の純改善")
ax.set_ylabel("dominance gap (real - surrogate)", color="steelblue")
ax2.set_ylabel("blind ±2ft hit gap [%pt] (real - surrogate)", color="seagreen")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20)
ax.axhline(0, color="gray", lw=0.8)
ax.set_title("bandpass の二面性(artifact差引後)\n一意性は HP で上がるが、実blind localization は broadband が最良")
lines = [b1, b2]
ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9)
for i, n in enumerate(names):
    ax.text(i - 0.2, dom_diff[n] + 0.05, f"{dom_diff[n]:.2f}", ha="center", fontsize=8)
    ax2.text(i + 0.2, blind[n] * 100 + 0.5, f"{blind[n]*100:.0f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/D_verdict.png", dpi=120)
print("saved D_verdict.png")
print("dom_diff:", {n: round(dom_diff[n], 2) for n in names})
print("blind_gap:", blind)

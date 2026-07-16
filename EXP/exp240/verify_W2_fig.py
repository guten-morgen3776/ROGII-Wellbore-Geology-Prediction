"""W2 独立再検証の要約図。res_W2_verify.json + _W2v.npz を読む。"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_lib2 as P2
plt = P2.PL.setup_jp_font()

d = json.load(open(os.path.join(HERE, "res_W2_verify.json")))
npz = np.load(os.path.join(HERE, "_W2v.npz"))

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (1) model-diff (IG-free) per-well corr vs W2 IG-reported
mdf = d["model_diff_perwell"]
tgt = ["dEGFDL\n(地層面)", "negdZ\n(-縦運動)", "dTVT\n(真の層厚変化)", "絶対レベル\n(pred_a)"]
md = [mdf["dEGFDL"]["mean"], mdf["negdZ"]["mean"], mdf["dTVT"]["mean"], d["model_diff_perwell_predlevel"]["mean"]]
ig = [0.036, 0.331, 0.275, -0.011]   # W2 IG-reported per-well means
x = np.arange(len(tgt)); w = 0.38
ax[0, 0].bar(x - w/2, ig, w, label="W2 IG経路 (主張値)", color="#c44")
ax[0, 0].bar(x + w/2, md, w, label="model-diff 経路 (独立/IG非依存)", color="#268")
ax[0, 0].axhline(0, color="k", lw=0.6)
ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(tgt, fontsize=9)
ax[0, 0].set_ylabel("per-well 平均相関")
ax[0, 0].set_title("① GR駆動 の相関: IG経路 vs 独立 model-diff 経路\n"
                   "dEGFDL/レベルは両経路で≈0(一致)。だが negdZ/dTVT は独立経路で約1/3に縮む")
ax[0, 0].legend(fontsize=8)
for xi, v in zip(x - w/2, ig):
    ax[0, 0].text(xi, v + (0.01 if v >= 0 else -0.03), f"{v:.3f}", ha="center", fontsize=8)
for xi, v in zip(x + w/2, md):
    ax[0, 0].text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

# (2) per-well corr distributions (model-diff, IG-free)
ax[0, 1].hist(npz["pw_negdZ"][np.isfinite(npz["pw_negdZ"])], bins=40, alpha=0.6, label="vs -dZ (mean 0.115)", color="#268")
ax[0, 1].hist(npz["pw_dEGFDL"][np.isfinite(npz["pw_dEGFDL"])], bins=40, alpha=0.6, label="vs dEGFDL (mean 0.054)", color="#c44")
ax[0, 1].hist(npz["pw_level"][np.isfinite(npz["pw_level"])], bins=40, alpha=0.5, label="vs level cumD (mean 0.054)", color="#888")
ax[0, 1].axvline(0, color="k", lw=0.6)
ax[0, 1].set_xlabel("per-well 相関"); ax[0, 1].set_ylabel("井数")
ax[0, 1].set_title("② model-diff GR駆動 の per-well 相関分布\n"
                   "-dZ 側にわずかにシフト、dEGFDL/レベルは 0 近傍。全て弱い")
ax[0, 1].legend(fontsize=8)

# (3) S1 circular-shift null: frac wells beating own p95 (5% = chance)
s1 = d["spurious_S1_circular_shift"]
labs = ["dTVT", "negdZ", "dEGFDL", "cumD_level"]
frac95 = [s1[k]["frac_wells_true_gt_null_p95"] for k in labs]
zmean = [s1[k]["z"]["mean"] for k in labs]
xb = np.arange(len(labs))
b = ax[1, 0].bar(xb, frac95, 0.55, color=["#268", "#38a", "#c44", "#888"])
ax[1, 0].axhline(0.05, color="r", ls="--", lw=1, label="偶然水準 (5%)")
ax[1, 0].set_xticks(xb); ax[1, 0].set_xticklabels(labs, fontsize=9)
ax[1, 0].set_ylabel("真値 > 自井 循環シフト null p95 の井割合")
ax[1, 0].set_title("③ スプリアス排除S1: 循環シフトnull(自己相関・レベル完全保存)\n"
                   "真の信号なら偶然5%を超える。全て超過=関係は実在(だが弱い)")
for xi, v, z in zip(xb, frac95, zmean):
    ax[1, 0].text(xi, v + 0.01, f"{v:.2f}\n(z̄={z:.2f})", ha="center", fontsize=8)
ax[1, 0].legend(fontsize=8)

# (4) S3 block-average pooled corr vs block size (low-freq real signal check)
s3 = d["spurious_S3_block_average"]
Bs = [1, 5, 10, 20, 40]
for t, c in [("dTVT", "#268"), ("negdZ", "#38a"), ("dEGFDL", "#c44")]:
    y = [s3[f"B{B}"][t]["pooled"] for B in Bs]
    ax[1, 1].plot(Bs, y, "o-", color=c, label=t)
ax[1, 1].set_xlabel("非重複ブロック平均サイズ B (ft)")
ax[1, 1].set_ylabel("pooled 相関")
ax[1, 1].set_title("④ スプリアス排除S3: 非重複ブロック平均\n"
                   "B を上げても相関が増大=低周波の実在関係(自己相関artifactでない)")
ax[1, 1].axhline(0, color="k", lw=0.6)
ax[1, 1].legend(fontsize=9)

plt.tight_layout()
out = os.path.join(HERE, "figs", "W2verify_summary.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved", out)

"""exp217 Precise BN 診断の確定(fold0/1 で方向確定 → 打ち止め)。crash 前に取得した2-fold結果を記録+図化。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent

# crash 前に取得(task b3iuvd5sp)。base は exp207 raw と完全一致(パリティ✓)。
folds = {
    0: dict(base=9.3834, pbn=9.7168, exp207_raw=9.383371,
            mean_shift_med=0.051, mean_shift_max=0.271, var_shift_med=0.075, var_shift_max=0.588),
    1: dict(base=10.8668, pbn=11.6193, exp207_raw=10.866821,
            mean_shift_med=0.327, mean_shift_max=1.439, var_shift_med=0.118, var_shift_max=0.670),
}
for f, d in folds.items():
    d["delta"] = d["pbn"] - d["base"]
    d["parity_diff"] = d["base"] - d["exp207_raw"]

res = dict(
    status="stopped_after_2folds_direction_decisive",
    note="fold2 で MPS OOM crash(traceback無=SIGKILL)。fold0/1 で方向確定ゆえ打ち止め(ユーザ判断)。",
    folds=folds,
    verdict="Precise BN は両fold悪化(+0.33/+0.75)。BN統計は取り直すと実際にシフトするのに精度が下がる="
            "元のcrop-based running統計は学習済み重みに整合的で、汚染は非律速。→ BN→GN の eval-stat改善見込み薄。",
    caveat="Precise BN は eval時statのみ修正で学習時重み(padded batch-stat最適化済)は不変=GNの下界。"
           "但し重みがBN統計に強く結合(取り直すと+0.3〜0.75悪化)=BNは正常機能、GNは非レバーの公算。",
)
json.dump(res, open(HERE / "res_precise_bn_partial.json", "w"), indent=2, ensure_ascii=False)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
fl = sorted(folds)
x = np.arange(len(fl)); w = 0.38
ax[0].bar(x - w/2, [folds[f]["base"] for f in fl], w, label="元BN (exp207 raw)", color="#455a64")
ax[0].bar(x + w/2, [folds[f]["pbn"] for f in fl], w, label="Precise BN (取り直し)", color="#00838f")
for xi, f in zip(x, fl):
    ax[0].text(xi + w/2, folds[f]["pbn"] + 0.05, f"+{folds[f]['delta']:.2f}", ha="center", color="#b71c1c", weight="bold")
ax[0].set_xticks(x); ax[0].set_xticklabels([f"fold{f}\n(base={folds[f]['base']:.2f})" for f in fl])
ax[0].set_ylabel("val pooled RMSE (ft)")
ax[0].set_title("Precise BN は両fold悪化(+0.33/+0.75)\n=BN統計取り直しは精度を下げる")
ax[0].legend(); ax[0].grid(axis="y", alpha=.3)

ax[1].bar(x - w/2, [folds[f]["mean_shift_med"] for f in fl], w, label="running_mean 相対シフト(med)", color="#6a1b9a")
ax[1].bar(x + w/2, [folds[f]["var_shift_med"] for f in fl], w, label="running_var 相対シフト(med)", color="#ad1457")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"fold{f}" for f in fl])
ax[1].set_ylabel("||Δstat|| / ||stat|| (median)")
ax[1].set_title("BN統計は実際に動く(=空でない診断)\nが動かすほど精度悪化=元統計が正しい")
ax[1].legend(fontsize=9); ax[1].grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(HERE / "fig_exp217_precise_bn.png", dpi=130)
print("saved res_precise_bn_partial.json / fig_exp217_precise_bn.png")
for f in fl:
    print(f" fold{f}: base={folds[f]['base']:.4f} preciseBN={folds[f]['pbn']:.4f} Δ={folds[f]['delta']:+.4f} "
          f"parity_diff={folds[f]['parity_diff']:+.5f}")

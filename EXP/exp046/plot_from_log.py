#!/usr/bin/env python
"""Parse out/run.log (overfit run) -> history.json + overfit_curve.png."""
import re, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

OUT = Path(__file__).resolve().parent / "out"
log = (OUT / "run.log").read_text().splitlines()

persist = oracle = None
ep, loss, rmse = [], [], []
for ln in log:
    m = re.search(r"persistence RMSE\s*=\s*([\d.]+)", ln)
    if m: persist = float(m.group(1))
    m = re.search(r"oracle RMSE\s*=\s*([\d.]+)", ln)
    if m: oracle = float(m.group(1))
    m = re.search(r"ep\s+(\d+)\s+\|\s+SDF-loss\s+([\d.]+)\s+\|\s+train-RMSE\s+([\d.]+)", ln)
    if m:
        ep.append(int(m.group(1))); loss.append(float(m.group(2))); rmse.append(float(m.group(3)))

json.dump({"persistence": persist, "oracle": oracle,
           "epoch": ep, "sdf_loss": loss, "train_rmse": rmse},
          open(OUT / "history.json", "w"), indent=2)

fig, ax1 = plt.subplots(figsize=(9, 5.5))
ax1.set_xlabel("ステップ(=勾配更新回数)")
ax1.set_ylabel("train SDF-loss (log)", color="tab:blue")
ax1.plot(ep, loss, color="tab:blue", lw=1.6, label="SDF-loss (train)")
ax1.tick_params(axis="y", labelcolor="tab:blue"); ax1.set_yscale("log")

ax2 = ax1.twinx()
ax2.set_ylabel("honest 1ft 復元 RMSE [ft]", color="tab:red")
ax2.plot(ep, rmse, "o-", color="tab:red", lw=1.8, ms=3.5, label="train RMSE (honest 1ft)")
ax2.axhline(persist, ls="--", color="gray", label=f"persistence {persist:.1f} ft(何もしない床)")
ax2.axhline(oracle, ls=":", color="green", lw=2.2, label=f"true-SDF オラクル {oracle:.2f} ft(配管/解像度床)")
ax2.tick_params(axis="y", labelcolor="tab:red"); ax2.set_ylim(0, persist * 1.08)

l1, lab1 = ax1.get_legend_handles_labels()
l2, lab2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, lab1 + lab2, loc="center right", fontsize=9)
plt.title("exp046 overfit テスト(4井)— 損失↓にタスク指標(RMSE)は追従するか")
fig.tight_layout()
fig.savefig(OUT / "overfit_curve.png", dpi=130)
print(f"persistence={persist} oracle={oracle} | last: ep{ep[-1]} loss{loss[-1]} rmse{rmse[-1]} min_rmse={min(rmse):.2f}")
print(f"saved -> {OUT/'overfit_curve.png'} , {OUT/'history.json'}")

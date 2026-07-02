"""
exp137 add-on — reconstruct the training curves from retrain.log.

No per-epoch history was saved during retrain.py (only final per-fold RMSE in
summary.json). The ONLY epoch-level data is the throttled prints in retrain.log
(printed on best-update or every 5 epochs), so the curves below are sparse but
faithfully show the shape: fast drop to best epoch, then overfitting climb.

Two things share the log line but live on very different scales:
  - train_rmse = deep-supervision loss (sum over fuse + 6 side outputs) ~ 40-75
  - val_rmse   = pooled ΔTVT RMSE (the honest metric)                   ~ 8-13
So we plot val ΔRMSE (left, the metric that matters) and train deep-sup loss
(right) in separate panels, per fold, for keep_pos(31) vs full56(56).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = Path(__file__).resolve().parent

# --- data transcribed from retrain.log (epoch, train_rmse, val_rmse), '*' = best/final kept ---
LOG = {
    "keep_pos": {
        0: [(1,74.4304,9.5967),(2,65.2262,9.2280),(4,60.7086,8.9823),(5,58.0694,10.6007),(10,51.6901,9.6450)],
        1: [(1,72.6310,9.8713),(4,59.3592,9.1981),(5,56.4232,10.2241),(10,50.1645,9.6166)],
        2: [(1,73.5497,9.2850),(5,58.1484,9.2138),(6,55.4176,9.0449),(10,50.5530,9.4696)],
        3: [(1,73.7665,9.1666),(2,65.6756,9.0359),(3,63.1397,8.3635),(4,59.8982,8.3397),(5,58.1112,8.7673),(10,51.2912,9.0121)],
        4: [(1,73.9678,12.7298),(2,61.5712,11.7309),(3,58.7926,11.4159),(5,55.1120,11.0401),(10,49.8120,11.2046),(12,47.2270,10.8297),(15,45.4559,10.7974),(20,42.6090,10.9812)],
    },
    "full56": {
        0: [(1,76.8760,9.8114),(2,64.3418,9.0606),(5,54.6299,11.1005)],
        1: [(1,73.8456,10.6042),(3,59.2946,9.5214),(4,56.6994,9.3390),(5,53.2565,10.6892),(6,51.6837,9.2168),(9,47.5387,9.2026),(10,46.1761,9.6969),(12,44.5136,9.1467),(15,42.5097,9.3401)],
        2: [(1,73.7523,9.4638),(4,56.2753,9.4580),(5,53.5305,10.0929),(8,47.6810,9.3881),(10,44.9855,9.6480),(15,40.6439,9.8793)],
        3: [(1,73.8757,9.3642),(5,54.7448,9.7378),(6,53.1640,9.1895),(10,46.8200,9.5178),(13,43.2066,9.0662),(14,43.1645,8.8565),(15,42.0002,9.2047),(20,39.0557,9.5405)],
        4: [(1,71.0146,11.9588),(2,60.5497,11.5923),(3,56.9826,11.1417),(4,54.5907,10.9518),(5,51.2406,11.4249),(10,45.7174,10.7779),(15,40.5176,11.3263)],
    },
}
BEST = {  # (best_val, best_epoch, stop_epoch) from the log
    "keep_pos": {0:(8.9823,4,11),1:(9.1981,4,11),2:(9.0449,6,13),3:(8.3397,4,11),4:(10.7974,15,22)},
    "full56":   {0:(9.0606,2,9),1:(9.1467,12,19),2:(9.3881,8,15),3:(8.8565,14,21),4:(10.7779,10,17)},
}
CV = {"keep_pos": 9.3045, "full56": 9.4695}
COLORS = plt.cm.viridis([0.05,0.30,0.50,0.68,0.88])

fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for col, tag in enumerate(["keep_pos", "full56"]):
    axv, axt = axes[0][col], axes[1][col]
    for f in range(5):
        pts = LOG[tag][f]
        ep = [p[0] for p in pts]; tr = [p[1] for p in pts]; vl = [p[2] for p in pts]
        bv, be, se = BEST[tag][f]
        axv.plot(ep, vl, "-o", color=COLORS[f], ms=4, lw=1.4, label=f"fold{f} (best {bv:.2f}@e{be})")
        axv.scatter([be],[bv], color=COLORS[f], s=120, marker="*", zorder=5, edgecolor="k", linewidth=0.5)
        axt.plot(ep, tr, "-o", color=COLORS[f], ms=4, lw=1.4, label=f"fold{f}")
    lbl = "refined31" if tag == "keep_pos" else "full56"
    axv.axhline(15.9099, ls=":", c="gray", lw=1); axv.text(0.5, 15.6, "persistence 15.91", fontsize=8, c="gray")
    axv.set_title(f"{lbl}: val ΔRMSE / epoch  (★=採用epoch, honest CV={CV[tag]:.3f})", fontsize=11)
    axv.set_xlabel("epoch"); axv.set_ylabel("val ΔRMSE (ft)"); axv.set_ylim(8, 13.2)
    axv.legend(fontsize=7.5, loc="upper right"); axv.grid(alpha=0.3)
    axt.set_title(f"{lbl}: train deep-sup loss / epoch (fuse+6side和)", fontsize=11)
    axt.set_xlabel("epoch"); axt.set_ylabel("train loss"); axt.set_ylim(38, 80)
    axt.legend(fontsize=7.5, loc="upper right"); axt.grid(alpha=0.3)

fig.suptitle("exp137 再学習 学習曲線（retrain.log の間引きprintから再構成 / 未保存のため疎）", fontsize=13)
fig.tight_layout(rect=[0,0,1,0.97])
out = HERE / "learning_curve.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print(f"[save] {out}")

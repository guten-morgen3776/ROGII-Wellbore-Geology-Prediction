"""
exp119 / plot.py — UK 差し替え(faithful)の honest CV、churn 分解、頑健性、placebo を 1 枚に。
usage: EXP/exp008/.venv/bin/python EXP/exp119/plot.py
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))

# robustness / placebo の確定値(analysis_robust.py の実行ログより; 決定的)
ROBUST = [  # (label, base, aug, delta)
    ("tw gs0", 8.1824, 8.1512, -0.0312), ("tw gs1", 8.1824, 8.1512, -0.0312),
    ("tw gs2", 8.1824, 8.1512, -0.0312), ("tw gs3", 8.1824, 8.1512, -0.0312),
    ("tw gs4", 8.1824, 8.1512, -0.0312), ("well fs0", 8.1006, 8.0577, -0.0429),
    ("well fs1", 8.0903, 8.0958, +0.0055), ("well fs2", 8.1112, 8.1173, +0.0061),
]
PLACEBO = dict(mean=-0.0188, std=0.0127, lo=-0.0443, hi=0.0108, real=-0.0312, z=-0.98, frac_le=0.05)


def main():
    z = np.load(os.path.join(HERE, "exp119_final.npz"), allow_pickle=True)
    well = z["well"].astype(str); tgt = z["target"].astype(np.float64)
    proj0 = z["proj_base"].astype(np.float64); proj1 = z["proj_v1"].astype(np.float64)
    chg = z["chg_mask"]
    cw = z["changed_wells"].astype(str)

    def pooled(d):
        return float(np.sqrt(np.mean((d - tgt) ** 2)))
    base = pooled(proj0); faith = pooled(proj1)

    # per-well RMSE on 19 changed wells (faithful)
    rows = []
    for w in cw:
        m = well == w
        rows.append((w, float(np.sqrt(np.mean((proj0[m]-tgt[m])**2))),
                     float(np.sqrt(np.mean((proj1[m]-tgt[m])**2)))))
    pw = pd.DataFrame(rows, columns=["well", "base", "aug"]).sort_values("aug")
    pw["d"] = pw.aug - pw.base

    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    # A: honest CV headline
    a = ax[0, 0]
    labels = ["flat\npersist", "exp94\n(現best)", "exp119 faithful\nUK差替のみ", "full re-fit\n(churn,不採用)"]
    vals = [15.9099, base, faith, 8.1512]
    cols = ["#bbb", "#4C72B0", "#2ca02c", "#d62728"]
    bars = a.bar(labels, vals, color=cols)
    for b, v in zip(bars, vals):
        a.text(b.get_x()+b.get_width()/2, v+0.05, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    a.set_ylim(8.0, 16.3); a.set_ylabel("honest 773 pooled RMSE (ft)")
    a.set_title("① honest CV: exp94 → exp119(faithful UK差替)= 8.1824→8.1731(−0.0093)\n"
                "full re-fit 8.1512 は churn のため不採用", fontsize=11)
    a.grid(axis="y", alpha=0.3)

    # B: decomposition waterfall
    b2 = ax[0, 1]
    steps = ["base\n8.1824", "+19井UK\n(direct)", "+gate再学習\nspillover(churn)", "= full re-fit"]
    yv = [8.1824, 8.1759, 8.1512, 8.1512]
    b2.plot(range(4), yv, "o-", color="#d62728", lw=2, ms=9, label="full re-fit 経路")
    b2.plot([0, 1], [8.1824, 8.1731], "s--", color="#2ca02c", lw=2, ms=11, label="faithful(19井のみ採用)")
    for i, v in enumerate(yv):
        b2.text(i, v+0.004, f"{v:.4f}", ha="center", fontsize=9)
    b2.text(1, 8.1731-0.008, "8.1731\n(faithful採用)", ha="center", fontsize=9, color="#2ca02c", fontweight="bold")
    b2.set_xticks(range(4)); b2.set_xticklabels(steps, fontsize=9)
    b2.set_ylabel("pooled RMSE (ft)"); b2.legend(fontsize=9)
    b2.set_title("② 分解: −0.0312 の内訳\ndirect(19井)−0.0065 + spillover(754井 gate churn)−0.0247", fontsize=11)
    b2.grid(axis="y", alpha=0.3)

    # C: robustness across fold/seed
    c = ax[1, 0]
    d = np.array([r[3] for r in ROBUST]); lab = [r[0] for r in ROBUST]
    colors = ["#2ca02c" if x < 0 else "#d62728" for x in d]
    c.bar(range(len(d)), d*1000, color=colors)
    c.axhline(0, color="k", lw=0.8)
    c.set_xticks(range(len(d))); c.set_xticklabels(lab, rotation=35, ha="right", fontsize=8)
    c.set_ylabel("Δproj (aug − base) ×1000 ft")
    c.set_title("③ 頑健性: fold/seed を振ると full re-fit Δ は符号反転\n"
                "(well-fold seed1,2 で +0.005/+0.006 = 改悪)→ spillover は churn", fontsize=11)
    c.grid(axis="y", alpha=0.3)

    # D: placebo null + per-well
    dd = ax[1, 1]
    # represent null as gaussian for visualization
    xs = np.linspace(PLACEBO["lo"]-0.01, PLACEBO["hi"]+0.01, 200)
    g = np.exp(-0.5*((xs-PLACEBO["mean"])/PLACEBO["std"])**2)
    dd.fill_between(xs*1000, g, alpha=0.3, color="#888", label="placebo null\n(19ランダム井 摂動+gate再学習)")
    dd.axvline(PLACEBO["mean"]*1000, color="#555", ls=":", label=f"null平均 {PLACEBO['mean']:+.4f}")
    dd.axvline(PLACEBO["real"]*1000, color="#d62728", lw=2,
               label=f"real augment {PLACEBO['real']:+.4f}\n(z={PLACEBO['z']:.2f}, frac<=real {PLACEBO['frac_le']:.2f})")
    dd.set_xlabel("Δproj ×1000 ft"); dd.set_yticks([])
    dd.set_title("④ placebo: ランダム19井摂動でも平均−0.0188 改善\n"
                 "= 「摂動+gate再学習」自体の人工的利得。real は z=−0.98 のみ", fontsize=11)
    dd.legend(fontsize=8, loc="upper left")

    plt.suptitle("exp119 — exp94 の offset-UK 片腕を exp117 augment-UK へ差し替え\n"
                 "faithful(gate不変, 19境界井のみ)= honest 8.1824→8.1731(−0.0093, leak-free, churn無)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(HERE, "fig_exp119.png")
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)

    # also dump a compact results json
    res = dict(flat=15.9099, exp94=base, exp119_faithful=faith,
               full_refit=8.1512, delta_faithful=round(faith-base, 4),
               n_changed_wells=int(len(cw)),
               changed19_proj_base=float(np.sqrt(np.mean((proj0[chg]-tgt[chg])**2))),
               changed19_proj_aug=float(np.sqrt(np.mean((proj1[chg]-tgt[chg])**2))),
               robust=ROBUST, placebo=PLACEBO)
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2)
    print("wrote results.json")
    print(pw.to_string(index=False))


if __name__ == "__main__":
    main()

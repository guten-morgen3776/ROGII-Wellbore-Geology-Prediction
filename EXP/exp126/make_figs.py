"""
exp126 figures.
 fig1: 例井(rescuable / GR-misleading / lead必要)の発散と oracle 注入の反実仮想。
 fig2: 集計(onset で真は雲内か / 早すぎる枝刈り / 注入回復率 vs offset / 救済可能性の内訳)。
実行(workflow完了後): /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp126/make_figs.py
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
import pf_track as T  # noqa: E402

OUT = ROOT / "EXP" / "exp126"
C_TRUE, C_BASE, C_INJ, C_ENV = "#d93025", "#202124", "#1a73e8", "#9aa0a6"


def load_jsonl():
    rows = []
    for f in sorted(glob.glob(str(OUT / "inj_part_*.jsonl"))):
        for ln in open(f):
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return [r for r in rows if "error" not in r]


def fig1_examples():
    # (rescuable@onset, GR-misleading, lead必要) の代表
    exs = [("3e011332", "回復可: onsetで真パスを残せば追従", None),
           ("86454a6f", "回復不可: GRが別地層を選好(残しても死ぬ)", None),
           ("f0188a48", "要リード: onset前に残せば回復", None)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex="col")
    for j, (wid, title, _) in enumerate(exs):
        S = T.setup(wid)
        base = T.run_track(S, seed=0, n_part=1000)
        d = T.detect(base)
        onset, ponr = d["onset"], d["ponr"]
        inj = T.run_track(S, seed=0, n_part=1000, inject_step=onset, inject_frac=0.4)
        md = base["md_v"]
        axT = axes[0, j]
        lo = min(base["tvt_true"].min(), base["pred"].min()) - 10
        hi = max(base["tvt_true"].max(), base["pred"].max()) + 10
        axT.fill_between(md, base["Q"][:, 1], base["Q"][:, 5], color=C_ENV, alpha=0.3, label="baseline 粒子5–95%")
        axT.plot(md, base["tvt_true"], color=C_TRUE, lw=2, label="真TVT")
        axT.plot(md, base["pred"], color=C_BASE, lw=1.3, label=f"baseline PF (RMSE{d['rmse']:.0f})")
        axT.plot(md, inj["pred"], color=C_INJ, lw=1.3, label="onsetで真パス注入")
        axT.axvline(md[onset], color="#f9ab00", lw=1.4, ls="--", label="onset")
        axT.axvline(md[ponr], color="#7b1fa2", lw=1.4, ls=":", label="PONR")
        axT.set_ylim(hi, lo)
        axT.set_title(f"{wid}\n{title}", fontsize=10)
        if j == 0:
            axT.set_ylabel("TVT [ft]"); axT.legend(fontsize=7, loc="best")
        axB = axes[1, j]
        axB.plot(md, base["mindist"], color="#188038", lw=1.2, label="min|粒子−真| (baseline)")
        axB.axhline(3, color="#888", ls=":", lw=1, label="3ft(真が雲内)")
        axB.axvline(md[onset], color="#f9ab00", lw=1.4, ls="--")
        axB.axvline(md[ponr], color="#7b1fa2", lw=1.4, ls=":")
        axB.set_yscale("symlog", linthresh=3)
        axB.set_xlabel("MD [ft]")
        if j == 0:
            axB.set_ylabel("真への最近傍粒子距離 [ft]"); axB.legend(fontsize=7, loc="best")
    fig.suptitle("FIG1  発散坑井の反実仮想 — onset(橙)で真パスを残せば追従できるか。"
                 "下段=真が雲を離れるタイミング(PONR紫より早く離れる)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig1_examples.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig1 done")


def fig2_aggregate():
    dv = pd.read_csv(OUT / "div_wells.csv")
    rows = load_jsonl()
    if not rows:
        print("no jsonl yet — skip fig2"); return
    R = pd.DataFrame([{k: v for k, v in r.items() if k != "offs"} for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))

    # (a) onset/PONR で真が雲内か
    ax = axes[0, 0]
    ax.hist(np.clip(dv.mindist_onset, 0, 30), bins=40, alpha=0.7, color="#1a73e8", label="onset時")
    ax.hist(np.clip(dv.mindist_ponr, 0, 30), bins=40, alpha=0.6, color="#d93025", label="PONR時")
    ax.axvline(3, color="k", ls=":", lw=1)
    ax.set_xlabel("真への最近傍粒子距離 mindist [ft]"); ax.set_ylabel("井数")
    ax.set_title(f"(a) onsetでは真が雲内({(dv.mindist_onset<=3).mean()*100:.0f}%が≤3ft)、"
                 f"PONRでは離脱({(dv.mindist_ponr<=3).mean()*100:.0f}%のみ≤3ft)", fontsize=11)
    ax.legend(fontsize=9)

    # (b) 早すぎる枝刈り: onset→真が雲を離れる vs onset→PONR(物理)
    ax = axes[0, 1]
    ax.hist(np.clip(dv.leave_minus_onset_md, 0, 4000), bins=40, alpha=0.7, color="#188038", label="onset→真が雲を離れる")
    ax.hist(np.clip(dv.lead_md, 0, 4000), bins=40, alpha=0.5, color="#7b1fa2", label="onset→PONR(物理)")
    ax.axvline(dv.leave_minus_onset_md.median(), color="#188038", ls="--")
    ax.axvline(dv.lead_md.median(), color="#7b1fa2", ls="--")
    ax.set_xlabel("onset からの MD [ft]"); ax.set_ylabel("井数")
    ax.set_title(f"(b) 雲は物理PONR(中央{dv.lead_md.median():.0f}ft)より遥かに早く"
                 f"({dv.leave_minus_onset_md.median():.0f}ft)真を捨てる=早すぎる枝刈り", fontsize=11)
    ax.legend(fontsize=9)

    # (c) 注入回復率 vs offset(全井平均)
    ax = axes[1, 0]
    offs_all = {}
    for r in rows:
        for o, v in r["offs"].items():
            offs_all.setdefault(int(o), []).append(v["rec_rate"])
    xs = sorted(offs_all)
    ys = [np.mean(offs_all[o]) for o in xs]
    ns = [len(offs_all[o]) for o in xs]
    ax.plot(xs, ys, "o-", color="#1a73e8")
    ax.axvline(0, color="#f9ab00", ls="--", lw=1.4, label="onset")
    ax.set_xlabel("注入step(onset基準 step offset; 負=onset前)")
    ax.set_ylabel("回復率(終端で真へ戻る割合)")
    ax.set_title("(c) 真パス注入の回復率 vs タイミング。\nonset前後に残せば一定割合で回復", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (d) 救済可能性の内訳
    ax = axes[1, 1]
    N = len(R)
    rec_onset = (R.rec_at_onset >= 0.5).mean()
    resc_pre = R.rescuable_at_or_before_onset.mean()
    resc_ponr = R.rescuable_before_ponr.mean()
    never = 1 - resc_ponr
    # realistic: rescuable & mindist_at_earliest<=3
    realistic = ((R.mindist_at_earliest.notna()) & (R.mindist_at_earliest <= 3) &
                 (R.rescuable_at_or_before_onset)).mean()
    labs = ["onsetで\n残せば回復", "onset以前に\n残せば回復", "PONR前に\n残せば回復",
            "現実的beam\n(真が雲内で回復)", "一度も\n回復せず\n(GR選好)"]
    vals = [rec_onset, resc_pre, resc_ponr, realistic, never]
    cols = ["#1a73e8", "#34a853", "#0b8043", "#00897b", "#d93025"]
    ax.bar(range(5), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v*100:.0f}%", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("big-miss井に占める割合")
    ax.set_title(f"(d) 救済可能性(top{N}big-miss)。緑=beam探索で救える / 赤=GRが別地層選好で救えない", fontsize=11)

    fig.suptitle(f"FIG2  発散の到達可能性・救済可能性 集計 — big-miss {len(dv)}井(うち注入検証 top{N})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig2_aggregate.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig2 done")


if __name__ == "__main__":
    fig1_examples()
    fig2_aggregate()
    print("ALL DONE")

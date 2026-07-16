"""A1 fig(c) 再生成: z_rel(live level knob) vs md_since(wash) の予測TVTカーブ対比。
2代表井 × [z_rel±Δ, md_since±Δ]。案1(再アンカー=DC shift)のチャネル別帰結を直接可視化。"""
import os, json, numpy as np, probe_lib as PL
HERE = os.path.dirname(os.path.abspath(__file__)); FIGD = os.path.join(HERE, "figs")
dev = PL.get_device(); wells = PL.load_wells(); assets = PL.load_fold_assets(wells, device=dev)
res = json.load(open(os.path.join(HERE, "res_A1.json")))
wid2w = {w["wid"]: w for w in wells}
reps = res["rep_wids"]           # L の 10/30/50/70/90 pct
cwells = [wid2w[reps[2]], wid2w[reps[4]]]   # median & p90 length
plt = PL.setup_jp_font()
deltas = [-40, -20, 0, 20, 40]
COLS = [(7, "z_rel", "feat", "z_rel DC (=案1で唯一のlive channel)"),
        (11, "md_since", "feat", "md_since DC (=案1で inert / wash)")]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for r, w in enumerate(cwells):
    a = assets[w["fold"]]; xs = np.arange(w["features"].shape[0])
    for c, (ci, name, space, subtitle) in enumerate(COLS):
        ax = axes[r, c]
        curves = {}
        for dd in deltas:
            f = w["features"].copy(); t = w["tw_tokens"].copy()
            if space == "feat": f[:, ci] += dd
            else: t[:, ci] += dd
            dp, _ = PL.forward_delta(a["model"], f, t, a["norm"], dev)
            curves[dd] = dp + w["last_tvt"]
            ax.plot(xs, curves[dd], lw=1.2, label=f"{name}{dd:+d}")
        ax.plot(xs, w["target_tvt"], color="black", lw=1.4, ls="--", label="target TVT")
        # per-well level spread = mean over steps of (Δ=+40 curve - Δ=-40 curve)
        spread = float(np.mean(curves[40] - curves[-40]))
        slope = spread / 80.0
        ax.set_title(f"{w['wid'][:8]} (L={xs[-1]+1}, fold{w['fold']})  |  {subtitle}\n"
                     f"±40 レベル拡がり={spread:+.1f}ft  slope={slope:+.3f}ft/ft", fontsize=9)
        ax.set_xlabel("eval step (=MD index)"); ax.set_ylabel("予測 TVT [ft]")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)
fig.suptitle("(c) DC再アンカー(=一様シフト)の予測TVTへの影響: 左列 z_rel=カーブが平行に上下(level knob, 形状不変) / "
             "右列 md_since=完全に重なる(wash)\n→ exp229案1: md_since/tw_tvt_rel は inert、z_rel のみ効くが符号は幾何(TVT=EGFDL-Z+C→-1)と逆の弱結合",
             fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(FIGD, "A1_tvt_curve_overlay.png"), bbox_inches="tight")
plt.close(fig)
print("regenerated A1_tvt_curve_overlay.png")

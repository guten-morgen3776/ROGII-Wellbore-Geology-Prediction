"""
exp251 — ablation 結果の作図(res_all.json → exp251_ablation.png)。

  ../exp008/.venv/bin/python plot_ablation.py

左: 学習曲線(5ep移動平均で平滑化, 生は薄く) / 中: 終盤20ep の分布(box) / 右: base 差分バー。
★主指標は **last20avg**(終盤20ep平均)。`best`(100ep 中の最小)は**ノイズ列の min = 選択バイアス**で、
振動が大きいアームほど不当に良く出る([[exp210]] best-over-50 の罠)ため参考値に留める。
日本語フォントは同梱 ipaexg.ttf を直接 addfont([[env-japanize-matplotlib-broken-py312]])。
"""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent


def setup_font():
    # japanize-matplotlib は py3.12 で壊れているので ttf を直接 addfont([[env-japanize-matplotlib-broken-py312]])
    cands = glob.glob(str(HERE.parent / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")) + \
            glob.glob(str(HERE.parent.parent / "**" / "ipaexg.ttf"), recursive=True)
    for p in cands:
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        print(f"[font] {p}")
        return True
    print("[warn] ipaexg.ttf 未検出 → 日本語が豆腐になる可能性")
    return False


LABEL = {
    "base":     "base(exp204/207 と同一)",
    "no_sam":   "no_sam(SAM=位置ゲート除去)",
    "no_cam":   "no_cam(CAM=chゲート除去)",
    "q_gr":     "q_gr(Query=GRのみ)",
    "q_geom":   "q_geom(Query=幾何のみ)",
    "flat_rsu": "flat_rsu(RSU入れ子→平坦dilated)",
}
COLOR = {"base": "#111111", "no_sam": "#d62728", "no_cam": "#ff7f0e",
         "q_gr": "#1f77b4", "q_geom": "#2ca02c", "flat_rsu": "#9467bd"}
W = 20  # 終盤何 ep を主指標にするか


def smooth(c, k=5):
    return np.convolve(c, np.ones(k) / k, mode="valid")


def main():
    setup_font()
    recs = json.load(open(HERE / "res_all.json"))
    arms = [a for a in LABEL if a in recs]
    flat = recs["base"]["flat"]
    tail = {a: np.array(recs[a]["curve"])[-W:] for a in arms}
    base_t = tail["base"].mean()

    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [1.5, 1.0, 1.3]})

    # --- 左: 学習曲線(平滑化) ---
    for a in arms:
        c = np.array(recs[a]["curve"])
        ax[0].plot(np.arange(1, len(c) + 1), c, color=COLOR[a], lw=0.5, alpha=0.18)
        s = smooth(c)
        ax[0].plot(np.arange(len(s)) + 3, s, label=LABEL[a], color=COLOR[a],
                   lw=2.4 if a == "base" else 1.6)
    ax[0].axhline(flat, ls="--", c="gray", lw=1, label=f"flat persistence ({flat:.2f})")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("fold0 val pooled TVT RMSE (ft)")
    ax[0].set_title("学習曲線(太線=5ep移動平均, 薄線=生)")
    ax[0].set_ylim(9.0, flat + 0.9); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[0].axvspan(100 - W, 100, color="gold", alpha=0.15)
    ax[0].text(100 - W / 2, 9.1, f"主指標\n終盤{W}ep", ha="center", fontsize=8, color="#8a6d00")

    # --- 中: 終盤20ep の分布 ---
    bp = ax[1].boxplot([tail[a] for a in arms], vert=True, patch_artist=True, widths=0.6)
    for p, a in zip(bp["boxes"], arms):
        p.set_facecolor(COLOR[a]); p.set_alpha(0.55)
    for a_i, a in enumerate(arms):
        ax[1].scatter([a_i + 1], [recs[a]["best"]], marker="v", s=55, color=COLOR[a],
                      edgecolor="k", zorder=5, lw=0.6)
    ax[1].set_xticks(range(1, len(arms) + 1))
    ax[1].set_xticklabels([a for a in arms], rotation=30, ha="right", fontsize=9)
    ax[1].axhline(base_t, ls=":", c="k", lw=1.2, label=f"base 終盤{W}ep平均 ({base_t:.2f})")
    ax[1].set_ylabel("fold0 val RMSE (ft)")
    ax[1].set_title(f"終盤{W}ep の分布(▽=100ep中のbest)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, axis="y")

    # --- 右: base 差分 ---
    d = [tail[a].mean() - base_t for a in arms]
    db = [recs[a]["best"] - recs["base"]["best"] for a in arms]
    y = np.arange(len(arms))
    cols = ["#111111" if a == "base" else ("#d62728" if x > 0 else "#2ca02c") for a, x in zip(arms, d)]
    ax[2].barh(y, d, color=cols, alpha=0.85, height=0.55, label=f"終盤{W}ep平均差(主指標)")
    ax[2].scatter(db, y, marker="D", s=42, color="white", edgecolor="k", zorder=5,
                  label="best 差(参考・選択バイアス有)")
    ax[2].set_yticks(y); ax[2].set_yticklabels([LABEL[a] for a in arms], fontsize=9)
    ax[2].axvline(0, c="k", lw=1); ax[2].invert_yaxis()
    for i, x in enumerate(d):
        ax[2].text(x + (0.04 if x >= 0 else -0.04), i, f"{x:+.2f}", va="center",
                   ha="left" if x >= 0 else "right", fontsize=9, fontweight="bold")
    ax[2].set_xlabel("base 差分 (ft) — 正=除去で悪化=その機構が効いている")
    ax[2].set_title(f"機構除去のコスト(base 終盤{W}ep={base_t:.2f} ft)")
    ax[2].grid(alpha=0.3, axis="x"); ax[2].legend(fontsize=8, loc="lower left")
    mx = max(abs(min(d + db)), abs(max(d + db)))
    ax[2].set_xlim(-mx * 1.4, mx * 1.4)

    fig.suptitle("exp251 — WARP の「幾何×GR」はどの機構が担うか(fold0 単一・1seed のざっくり比較 / "
                 "★SAM除去は無コスト・cross-attn は GR キーの ruler 参照)", fontsize=12.5)
    fig.tight_layout()
    out = HERE / "exp251_ablation.png"
    fig.savefig(out, dpi=140)
    print(f"[exp251] saved -> {out}")
    print(f"\n{'arm':10s} {'last20avg':>9s} {'Δbase':>8s} {'best':>7s} {'Δbest':>8s} {'tail sd':>8s}")
    for a, x, xb in zip(arms, d, db):
        print(f"{a:10s} {tail[a].mean():9.3f} {x:+8.3f} {recs[a]['best']:7.3f} {xb:+8.3f} {tail[a].std():8.3f}")


if __name__ == "__main__":
    main()

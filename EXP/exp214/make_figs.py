"""
exp214 — 「純GR WARP はなぜ効くか」比較図(全 config 完了版)。res_*.json を読み描画。

Fig A: 帰属ラダー(flat → gr-only → geom-only → geom_direct → all_notw → full)= 分解
Fig B: モデル観点 — 同一自坑井特徴(geom/gr/all)を point-wise HGB vs sequence WARP(no-ruler で公平比較)
Fig C: PF 脱相関(各 WARP config + HGB)
Fig D: シナジー — 幾何単独/GR単独/加算予測/実測(both) = 交互作用の可視化

  ../exp008/.venv/bin/python make_figs.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = Path(__file__).resolve().parent
FLAT = 15.9099
FULL = 11.3089   # exp207 raw = geom+rawGR+ruler+cumsum


def warp(tag):
    p = HERE / f"res_{tag}.json"
    return json.load(open(p))["raw"] if p.exists() else None


def hgb():
    p = HERE / "res_hgb.json"
    return json.load(open(p)) if p.exists() else None


def cv(tag):
    r = warp(tag); return r["cv"] if r else None


def fig_A():
    order = [("flat\npersistence", FLAT, "#999999"),
             ("gr-only\n(GR7ch+ruler\n幾何無)", cv("gr"), "#d1495b"),
             ("geom-only\n(幾何8ch\ncumsum有)", cv("geom"), "#f0a202"),
             ("geom_direct\n(幾何8ch\ncumsum無)", cv("geom_direct"), "#e08e0b"),
             ("all_notw\n(幾何+生GR\nruler無)", cv("all_notw"), "#2e86ab"),
             ("full\n(+ruler\n=exp207)", FULL, "#0b3d57")]
    fig, ax = plt.subplots(figsize=(11, 6))
    xs = np.arange(len(order))
    for i, (lab, v, c) in enumerate(order):
        if v is None:
            ax.text(i, 13, "pending", ha="center", rotation=90, color="gray"); continue
        ax.bar(i, v, color=c, width=0.66)
        ax.text(i, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    # 分解の矢印注記(テキストは重なり回避で個別配置)
    ann = [(1, 2, "幾何単独\n−1.76", "#f0a202", 1.5, 15.35),
           (2, 4, "+生GRch −2.58\n(シナジー)", "#2e86ab", 3.15, 14.15),
           (4, 5, "+ruler\n−0.26", "#0b3d57", 4.5, 12.15)]
    for a, b, txt, col, tx, ty in ann:
        va = order[a][1]; vb = order[b][1]
        if va and vb:
            ax.annotate("", xy=(b, vb), xytext=(a, va),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.6, alpha=.6))
            ax.text(tx, ty, txt, ha="center", fontsize=8.5, color=col, fontweight="bold")
    for y, t, c in [(10.7248, "isolated PF 10.72", "green"), (10.18, "full U2Net 10.18", "purple")]:
        ax.axhline(y, ls=":", lw=1, color=c, alpha=.6); ax.text(5.4, y, t, color=c, fontsize=8, va="center", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels([o[0] for o in order], fontsize=8.5)
    ax.set_ylabel("pooled TVT RMSE (ft, honest 773井 OOF, raw)")
    ax.set_ylim(9.5, 16.4)
    ax.set_title("Fig A. 純GR WARP の帰属分解 — GR単独≈無力・幾何単独弱・両方でシナジー(−4.60)\n"
                 "typewell ruler は −0.26 のみ / cumsum はむしろ幾何を +0.88 悪化(geom_direct<geom)")
    fig.tight_layout(); fig.savefig(HERE / "figA_warp_attribution.png", dpi=140); plt.close(fig)
    print("saved figA", [round(o[1], 3) if o[1] else None for o in order])


def fig_B():
    h = hgb()
    sets = ["geom", "gr", "all"]
    set_lab = {"geom": "幾何 8ch", "gr": "GR 7ch", "all": "幾何+GR 15ch"}
    hgb_cv = {s: (h["sets"][s]["cv"] if h else None) for s in sets}
    # WARP の no-ruler 系で公平比較(HGB に ruler は無い): geom=geom-only, gr=gr-only(ruler有だが幾何無=近似), all=all_notw
    warp_cv = {"geom": cv("geom"), "gr": cv("gr"), "all": cv("all_notw")}
    fig, ax = plt.subplots(figsize=(10.5, 6))
    xs = np.arange(len(sets)); w = 0.36
    for i, s in enumerate(sets):
        hv, wv = hgb_cv[s], warp_cv[s]
        if hv: ax.bar(xs[i]-w/2, hv, width=w, color="#e08e0b", label="point-wise HGB" if i == 0 else None); ax.text(xs[i]-w/2, hv+0.08, f"{hv:.2f}", ha="center", fontsize=10)
        if wv: ax.bar(xs[i]+w/2, wv, width=w, color="#1b6ca8", label="sequence WARP" if i == 0 else None); ax.text(xs[i]+w/2, wv+0.08, f"{wv:.2f}", ha="center", fontsize=10)
    # 差分注記
    for i, s in enumerate(sets):
        if hgb_cv[s] and warp_cv[s]:
            d = warp_cv[s]-hgb_cv[s]
            ax.text(xs[i], min(hgb_cv[s], warp_cv[s])-0.5, f"アーキ差\n{d:+.2f}", ha="center", fontsize=8.5, color="#c0392b" if d<-1 else "#666")
    ax.axhline(FLAT, ls="-", lw=1, color="#999", alpha=.6); ax.text(2.45, FLAT, "flat 15.91", fontsize=8, va="bottom", ha="right", color="#666")
    ax.axhline(10.41, ls="--", lw=1, color="#b06a00", alpha=.6); ax.text(-0.45, 10.41, "exp075 HGB +cross-well 10.41", fontsize=8, va="bottom", color="#b06a00")
    ax.set_xticks(xs); ax.set_xticklabels([set_lab[s] for s in sets]); ax.set_ylim(9.5, 16.4)
    ax.set_ylabel("pooled TVT RMSE (ft)"); ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Fig B. モデル観点 — アーキ差は「幾何+GR両方」で最大(−3.17)=シナジーはシーケンスでのみ発現\n"
                 "(幾何のみ/GRのみでは HGB≈WARP。同一 target=Δ from last_tvt, WARP は ruler 無=公平)")
    fig.tight_layout(); fig.savefig(HERE / "figB_model_perspective.png", dpi=140); plt.close(fig)
    print("saved figB | HGB", {k: round(v, 2) for k, v in hgb_cv.items() if v}, "| WARP", {k: round(v, 2) for k, v in warp_cv.items() if v})


def fig_C():
    rows = []
    for tag, lab, col in [("gr", "WARP GR-only", "#d1495b"), ("geom", "WARP geom-only", "#f0a202"),
                          ("geom_direct", "WARP geom-direct", "#e08e0b"), ("all_notw", "WARP all(no ruler)", "#2e86ab")]:
        r = warp(tag)
        if r and r.get("corr") is not None:
            rows.append((lab, r["corr"], r.get("blend_delta"), col))
    rows.append(("WARP full (exp207)", 0.3778, -1.5956, "#0b3d57"))
    h = hgb()
    if h:
        for s, lab in [("geom", "HGB geom"), ("all", "HGB all")]:
            r = h["sets"].get(s)
            if r and r.get("pf_corr") is not None:
                rows.append((lab, r["pf_corr"], r.get("blend_delta"), "#999"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    ys = np.arange(len(rows))
    a1.barh(ys, [r[1] for r in rows], color=[r[3] for r in rows])
    for y, r in zip(ys, rows): a1.text(r[1]+.004, y, f"{r[1]:.3f}", va="center", fontsize=9)
    a1.set_yticks(ys); a1.set_yticklabels([r[0] for r in rows], fontsize=9); a1.invert_yaxis()
    a1.axvline(0.88, ls=":", color="red", alpha=.6); a1.text(0.88, -0.4, "PF族床0.88", color="red", fontsize=8, ha="center")
    a1.set_xlabel("PF との誤差相関(低=脱相関)"); a1.set_title("PF 誤差相関")
    bd = [(r[0], r[2], r[3]) for r in rows if r[2] is not None]
    ys2 = np.arange(len(bd))
    a2.barh(ys2, [b[1] for b in bd], color=[b[2] for b in bd])
    for y, b in zip(ys2, bd): a2.text(b[1]-.02, y, f"{b[1]:+.2f}", va="center", ha="right", fontsize=9)
    a2.set_yticks(ys2); a2.set_yticklabels([b[0] for b in bd], fontsize=9); a2.invert_yaxis()
    a2.axvline(0, color="k", lw=.8); a2.set_xlabel("PF×arm ブレンド Δ(負=改善)"); a2.set_title("PF×arm ブレンド利得")
    fig.suptitle("Fig C. WARP の真価は standalone でなく PF 脱相関。full(11.31)が最も強い脱相関ブレンド相手(−1.60)", fontsize=11)
    fig.tight_layout(); fig.savefig(HERE / "figC_pf_decorrelation.png", dpi=140); plt.close(fig)
    print("saved figC")


def fig_D():
    g = FLAT - cv("geom")        # 幾何単独の改善量(+)
    r = FLAT - cv("gr")          # GR単独の改善量(+)
    both = FLAT - cv("all_notw") # 両方(ruler無)の改善量
    bothf = FLAT - FULL          # 両方+ruler
    add = g + r
    fig, ax = plt.subplots(figsize=(9, 5.6))
    bars = [("幾何単独\n(GR無)", g, "#f0a202"),
            ("GR単独\n(幾何無)", r, "#d1495b"),
            ("加算予測\n(幾何+GR)", add, "#bbbbbb"),
            ("実測 both\n(all_notw)", both, "#2e86ab"),
            ("実測 both\n+ruler(full)", bothf, "#0b3d57")]
    xs = np.arange(len(bars))
    for i, (lab, v, c) in enumerate(bars):
        ax.bar(i, v, color=c, width=0.62)
        ax.text(i, v+0.03, f"−{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    # 交互作用の注記
    ax.annotate("", xy=(3, both), xytext=(2, add), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=2))
    ax.text(2.5, (add+both)/2, f"交互作用\n(シナジー)\n−{both-add:.2f}", ha="center", color="#c0392b", fontsize=10, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylabel("flat からの改善量 (ft, 正=改善)")
    ax.set_title("Fig D. 幾何×GR のシナジー — 片方ずつの加算(−2.03)を実測(−4.34)が大きく超過\n"
                 "= 交互作用 −2.31 が主。幾何(粗い位置)×GR(型井への登録)は両方揃って初めて効く")
    fig.tight_layout(); fig.savefig(HERE / "figD_synergy.png", dpi=140); plt.close(fig)
    print(f"saved figD | geom −{g:.2f} + gr −{r:.2f} = add −{add:.2f} vs both −{both:.2f} (interaction −{both-add:.2f})")


if __name__ == "__main__":
    fig_A(); fig_B(); fig_C(); fig_D()

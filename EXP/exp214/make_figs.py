"""
exp214 — 「純GR WARP はなぜ そこそこ効くか」の比較図。既存 res_*.json / oof_*.npz を読み、
揃った分だけ描画(未完 config は "pending" 表示)。

Fig A: WARP 内での特徴帰属(flat → GR-only → geom-only → all(ruler無) → full(+ruler))
Fig B: モデルの観点 — 同一「自坑井」特徴(geom/gr/all)を point-wise HGB vs sequence WARP
Fig C: PF 脱相関 & ブレンド価値(WARP vs HGB)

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

# 既存の参照値(再学習不要)
REF = {
    "flat persistence": 15.9099,
    "WARP full (exp207 raw, 15ch+ruler, 100ep)": 11.3089,
    "WARP all+ruler (exp204, 40ep 未収束)": 13.1584,
    "WARP all no-ruler (exp204, 40ep 未収束)": 13.5791,
    "isolated PF (exp160)": 10.7248,
    "full-feature U2Net (exp140, 56ch)": 10.18,
    "HGB cross-well (exp075, geom_drift)": 10.41,
}


def load_warp(tag):
    p = HERE / f"res_{tag}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return d.get("raw", {})   # raw が exp207 と同じ headline 指標


def load_hgb():
    p = HERE / "res_hgb.json"
    if not p.exists():
        return None
    return json.load(open(p))


def fig_A():
    """WARP 内特徴帰属ラダー。"""
    warp = {
        "flat\npersistence": FLAT,
        "WARP\nGR only\n(7ch+ruler)": (load_warp("gr") or {}).get("cv"),
        "WARP\ngeom only\n(8ch)": (load_warp("geom") or {}).get("cv"),
        "WARP\nall no-ruler\n(15ch)": (load_warp("all_notw") or {}).get("cv"),
        "WARP full\n+ruler\n(exp207)": 11.3089,
    }
    labels = list(warp); vals = [warp[k] for k in labels]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    xs = np.arange(len(labels))
    colors = ["#999999", "#d1495b", "#2e86ab", "#1b6ca8", "#0b3d57"]
    for i, (x, v) in enumerate(zip(xs, vals)):
        if v is None:
            ax.text(x, FLAT - 2, "pending", ha="center", va="center", rotation=90, color="gray")
            continue
        ax.bar(x, v, color=colors[i], width=0.62)
        ax.text(x, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(11.3089, ls="--", lw=1, color="#0b3d57", alpha=.6)
    ax.axhline(10.7248, ls=":", lw=1, color="green", alpha=.7)
    ax.text(len(labels)-.4, 10.72, "isolated PF 10.72", color="green", fontsize=8, va="bottom", ha="right")
    ax.axhline(10.18, ls=":", lw=1, color="purple", alpha=.7)
    ax.text(len(labels)-.4, 10.18, "full U2Net 10.18", color="purple", fontsize=8, va="top", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("pooled TVT RMSE (ft, honest 773井 OOF)")
    ax.set_ylim(9.5, 16.3)
    ax.set_title("Fig A. WARP の『そこそこ精度』の正体 — 幾何が主役・GR は小\n"
                 "(全て dTVT cumsum 積分アンカー・6段U2Net・100ep収束・同一recovered_fold)")
    fig.tight_layout(); fig.savefig(HERE / "figA_warp_attribution.png", dpi=140); plt.close(fig)
    print("saved figA_warp_attribution.png", vals)


def fig_B():
    """同一自坑井特徴を point-wise HGB vs sequence WARP。"""
    hgb = load_hgb()
    sets = ["geom", "gr", "all"]
    set_lab = {"geom": "幾何 8ch", "gr": "GR 7ch(+ruler)", "all": "全 15ch"}
    hgb_cv = {s: (hgb["sets"][s]["cv"] if hgb and s in hgb.get("sets", {}) else None) for s in sets}
    warp_cv = {"geom": (load_warp("geom") or {}).get("cv"),
               "gr": (load_warp("gr") or {}).get("cv"),
               "all": 11.3089}  # all(+ruler) = exp207 full
    fig, ax = plt.subplots(figsize=(10, 5.8))
    xs = np.arange(len(sets)); w = 0.36
    for i, s in enumerate(sets):
        hv = hgb_cv[s]; wv = warp_cv[s]
        if hv is not None:
            ax.bar(xs[i]-w/2, hv, width=w, color="#e08e0b",
                   label="point-wise HGB" if i == 0 else None)
            ax.text(xs[i]-w/2, hv+0.1, f"{hv:.2f}", ha="center", va="bottom", fontsize=10)
        if wv is not None:
            ax.bar(xs[i]+w/2, wv, width=w, color="#1b6ca8",
                   label="sequence WARP (cumsum積分)" if i == 0 else None)
            ax.text(xs[i]+w/2, wv+0.1, f"{wv:.2f}", ha="center", va="bottom", fontsize=10)
        else:
            ax.text(xs[i]+w/2, 12, "pending", ha="center", rotation=90, color="gray")
    ax.axhline(FLAT, ls="-", lw=1, color="#999", alpha=.7); ax.text(2.4, FLAT, "flat 15.91", fontsize=8, va="bottom", ha="right", color="#666")
    ax.axhline(10.41, ls="--", lw=1, color="#e08e0b", alpha=.6); ax.text(-0.45, 10.41, "exp075 HGB +cross-well geom 10.41", fontsize=8, va="bottom", color="#b06a00")
    ax.axhline(10.18, ls=":", lw=1, color="purple", alpha=.7); ax.text(-0.45, 10.18, "full U2Net 56ch 10.18", fontsize=8, va="top", color="purple")
    ax.set_xticks(xs); ax.set_xticklabels([set_lab[s] for s in sets])
    ax.set_ylabel("pooled TVT RMSE (ft, honest 773井 OOF)"); ax.set_ylim(9.5, 16.3)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Fig B. モデルの観点 — 同一『自坑井のみ』特徴でも point-wise HGB は無力・sequence WARP は活かす\n"
                 "(同じ target=Δ from last_tvt。差は cumsum積分アンカー + 長距離シーケンス文脈)")
    fig.tight_layout(); fig.savefig(HERE / "figB_model_perspective.png", dpi=140); plt.close(fig)
    print("saved figB_model_perspective.png | HGB", hgb_cv, "| WARP", warp_cv)


def fig_C():
    """PF 脱相関 & ブレンド価値。"""
    hgb = load_hgb()
    rows = []  # (label, corr, blend_delta, color)
    for tag, lab, col in [("gr", "WARP GR", "#d1495b"), ("geom", "WARP geom", "#2e86ab"),
                          ("all_notw", "WARP all(no ruler)", "#1b6ca8")]:
        r = load_warp(tag)
        if r and r.get("corr") is not None:
            rows.append((lab, r["corr"], r.get("blend_delta"), col))
    rows.append(("WARP full (exp207)", 0.3778, -1.5956, "#0b3d57"))
    if hgb:
        for s, lab in [("geom", "HGB geom"), ("gr", "HGB GR"), ("all", "HGB all")]:
            if s in hgb.get("sets", {}) and hgb["sets"][s].get("pf_corr") is not None:
                rows.append((lab, hgb["sets"][s]["pf_corr"], hgb["sets"][s].get("blend_delta"), "#e08e0b"))
    if not rows:
        print("fig_C: no data yet"); return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.3))
    labs = [r[0] for r in rows]; ys = np.arange(len(rows))
    a1.barh(ys, [r[1] for r in rows], color=[r[3] for r in rows])
    for y, r in zip(ys, rows):
        a1.text(r[1]+.005, y, f"{r[1]:.3f}", va="center", fontsize=9)
    a1.set_yticks(ys); a1.set_yticklabels(labs, fontsize=9); a1.invert_yaxis()
    a1.set_xlabel("PF との誤差相関 (低いほど脱相関=ブレンド価値大)")
    a1.axvline(0.88, ls=":", color="red", alpha=.6); a1.text(0.88, len(rows)-0.5, "PF族床0.88\n(exp203)", color="red", fontsize=8, ha="center")
    a1.set_title("PF 誤差相関")
    bd = [(r[0], r[2], r[3]) for r in rows if r[2] is not None]
    ys2 = np.arange(len(bd))
    a2.barh(ys2, [b[1] for b in bd], color=[b[2] for b in bd])
    for y, b in zip(ys2, bd):
        a2.text(b[1]-.02, y, f"{b[1]:+.2f}", va="center", ha="right", fontsize=9)
    a2.set_yticks(ys2); a2.set_yticklabels([b[0] for b in bd], fontsize=9); a2.invert_yaxis()
    a2.set_xlabel("PF×arm ブレンド Δ vs PF単体 (負=改善)")
    a2.axvline(0, color="k", lw=.8)
    a2.set_title("PF×arm ブレンド利得")
    fig.suptitle("Fig C. WARP の真価は standalone でなく PF 脱相関(異手法アーム) — HGB も自坑井特徴なら似た脱相関だが standalone は弱い", fontsize=11)
    fig.tight_layout(); fig.savefig(HERE / "figC_pf_decorrelation.png", dpi=140); plt.close(fig)
    print("saved figC_pf_decorrelation.png")


if __name__ == "__main__":
    fig_A(); fig_B(); fig_C()

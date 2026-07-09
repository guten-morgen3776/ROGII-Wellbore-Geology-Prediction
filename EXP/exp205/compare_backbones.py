"""
exp205 比較: 各バックボーンの standalone CV / PF 誤差相関 / PF×arm ブレンド利得をまとめ作図。
  ../exp008/.venv/bin/python compare_backbones.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
BBS = ["u2net", "tcn", "gru", "transformer"]
REF = {"flat": 15.9099, "isolated PF": 10.7248, "full-feat U2Net(exp140)": 10.18}

rows = []
for bb in BBS:
    p = HERE / f"res_{bb}.json"
    if not p.exists():
        continue
    d = json.load(open(p))
    rows.append(dict(bb=bb, cv=d["pooled"], corr=d.get("corr"), blend=d.get("blend_best"),
                     bw=d.get("blend_best_w"), dblend=d.get("blend_delta"), t=d.get("time_s")))

print(f"{'backbone':12s} {'standalone':>10s} {'PF corr':>8s} {'PF×blend':>9s} {'w_pf':>5s} {'Δblend':>8s} {'time':>6s}")
for r in rows:
    print(f"{r['bb']:12s} {r['cv']:>10.4f} {r['corr']:>8.4f} {r['blend']:>9.4f} "
          f"{r['bw']:>5.2f} {r['dblend']:>+8.4f} {r['t']/60:>5.0f}m")
print(f"\n参照: flat {REF['flat']}, isolated PF {REF['isolated PF']}, full-feat U2Net {REF['full-feat U2Net(exp140)']}")

if rows:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    bbs = [r["bb"] for r in rows]
    a1.bar(bbs, [r["cv"] for r in rows], color="tab:red", alpha=0.8)
    a1.axhline(REF["isolated PF"], color="tab:blue", ls="--", label="isolated PF 10.72")
    a1.axhline(REF["full-feat U2Net(exp140)"], color="tab:green", ls="--", label="full-U2Net 10.18")
    a1.axhline(REF["flat"], color="gray", ls=":", label="flat 15.91")
    for i, r in enumerate(rows):
        a1.text(i, r["cv"] + 0.05, f"{r['cv']:.2f}", ha="center", fontsize=9)
    a1.set_ylabel("standalone pooled TVT RMSE (ft)")
    a1.set_title("純GR WARP: バックボーン別 standalone CV")
    a1.legend(fontsize=8); a1.set_ylim(9, 16)

    a2.bar(bbs, [r["dblend"] for r in rows], color="tab:purple", alpha=0.8)
    for i, r in enumerate(rows):
        a2.text(i, r["dblend"] - 0.03, f"{r['dblend']:.3f}\n(ρ={r['corr']:.2f})", ha="center", va="top", fontsize=8)
    a2.axhline(0, color="k", lw=0.8)
    a2.set_ylabel("PF×arm ブレンド Δpooled (ft, 負=改善)")
    a2.set_title("PF との脱相関ブレンド利得(deploy 指標)")
    plt.tight_layout(); plt.savefig(HERE / "backbone_compare.png", dpi=120)
    print("saved backbone_compare.png")

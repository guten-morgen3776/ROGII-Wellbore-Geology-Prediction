#!/usr/bin/env python3
"""C354(FG2_NUPF_A2_M2)の 354特徴を分解し、我々の ModelB441 との重複を測る + 作図。

出力: artifacts/c354_breakdown.json / exp296_c354_breakdown.png
考察は [C354_BREAKDOWN.md](C354_BREAKDOWN.md)。
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
REPO = E.parents[1]
Y = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "code"
ART = E / "artifacts"

LOAD = lambda p: json.loads(Path(p).read_text())  # noqa: E731
BLOCKS = {
    "full249": LOAD(Y / "full249_source/feature_columns.json"),
    "FG2": LOAD(Y / "upf_fg2_deploy/fg2_features.json"),
    "UPF10": LOAD(Y / "upf_fg2_deploy/upf_features.json"),
    "A2": LOAD(Y / "a2_deploy/a2_features.json"),
    "M2": LOAD(Y / "d_deploy/m2_features.json"),
}
EXPECT = {"full249": 249, "FG2": 26, "UPF10": 10, "A2": 49, "M2": 20}

F249_RULES = [
    ("td* テンプレ距離", r"^td"),
    ("mk3_ 3候補合意", r"^mk3_"),
    ("tvtF/frm/form 地層面", r"^(tvtF|frm_rmse|form_)"),
    ("srf_ 面(自井/近傍)", r"^srf_"),
    ("m_ 坑跡幾何", r"^m_"),
    ("sc* 自己整合", r"^sc"),
    ("beam ビーム探索", r"^beam"),
    ("dip 層傾斜", r"^dip"),
    ("既知区間・幾何", r"^(last_tvt|known_|eval_|ktvt_|md_|dz|dxy|frac|tw_range)"),
    ("pf_ 粒子フィルタ", r"^pf_"),
    ("dense/spatial 空間近傍", r"^(dense_|spatial_|tvt_dense)"),
    ("ext/slp 外挿・傾き", r"^(ext_|slp_)"),
    ("cal/noc/cn 較正経路", r"^(cal_|noc_|cn_)"),
    ("PF 診断ほか", r"^(seed_std|eff|loglik|rough|hyb_d|pmf_)"),
    ("GR", r"^(gr|tw_gr)"),
]


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    for k, v in BLOCKS.items():
        assert len(v) == EXPECT[k], f"{k} 列数不一致: {len(v)} != {EXPECT[k]}"
    c354 = [c for v in BLOCKS.values() for c in v]
    assert len(c354) == 354 and len(set(c354)) == 354, f"354 ユニークでない: {len(set(c354))}"

    mb = LOAD(E.parent / "exp293/artifacts/modelb/arm_upf_s42/features.json")
    mb = mb if isinstance(mb, list) else mb["features"]
    assert len(mb) == 441, f"ModelB441 が 441 でない: {len(mb)}"
    ov = {k: len(set(v) & set(mb)) for k, v in BLOCKS.items()}

    rest, groups = list(BLOCKS["full249"]), collections.OrderedDict()
    for name, pat in F249_RULES:
        g = [c for c in rest if re.match(pat, c)]
        groups[name] = g
        rest = [c for c in rest if c not in g]
    assert not rest, f"full249 に未分類が残った: {rest}"

    out = {"block_sizes": {k: len(v) for k, v in BLOCKS.items()},
           "overlap_with_modelb441": ov,
           "total": len(c354), "modelb441_total": len(mb),
           "overlap_total": len(set(c354) & set(mb)),
           "full249_groups": {k: v for k, v in groups.items()}}
    (ART / "c354_breakdown.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("=== C354 ブロック構成 / ModelB441 との同名重複 ===")
    for k, v in BLOCKS.items():
        print(f"  {k:8s} {len(v):3d}列   ModelB にも在る {ov[k]:3d} ({ov[k]/len(v)*100:5.1f}%)")
    print(f"  {'合計':8s} 354列   ModelB にも在る {out['overlap_total']:3d} "
          f"({out['overlap_total']/354*100:.0f}%)  → 差分 {354-out['overlap_total']} 列")
    print("\n=== full249(249)の内訳 ===")
    for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"  {k:24s} {len(v):4d}")

    # ------------------------------------------------ 作図
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))

    names = list(BLOCKS)
    sizes = [len(BLOCKS[k]) for k in names]
    have = [ov[k] for k in names]
    miss = [s - h for s, h in zip(sizes, have)]
    x = np.arange(len(names))
    ax[0].bar(x, have, 0.6, color="#8fbf7f", edgecolor="black", lw=0.7, label="ModelB441 に同名で在る")
    ax[0].bar(x, miss, 0.6, bottom=have, color="#e0663d", edgecolor="black", lw=0.7,
              label="★我々に無い")
    for i, (h, m, s) in enumerate(zip(have, miss, sizes)):
        ax[0].text(i, s + 5, f"{s}列", ha="center", fontsize=10, fontweight="bold")
        if m:
            ax[0].text(i, h + m / 2, f"{m}", ha="center", va="center", fontsize=10,
                       color="white", fontweight="bold")
        if h:
            ax[0].text(i, h / 2, f"{h}", ha="center", va="center", fontsize=10,
                       color="white", fontweight="bold")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"{k}\n{len(BLOCKS[k])}列" for k in names], fontsize=9.5)
    ax[0].set_ylabel("特徴数")
    ax[0].set_ylim(0, 275)
    ax[0].legend(fontsize=9)
    ax[0].set_title("C354 の5ブロック — ★差分は FG2 26 + A2 49 + M2 20 = 95列(27%)\n"
                    "残り 259列(73%)は我々の ModelB441 に同名で存在", fontsize=10.5)
    ax[0].grid(axis="y", alpha=0.3)

    gk = [k for k, v in sorted(groups.items(), key=lambda kv: len(kv[1]))]
    gv = [len(groups[k]) for k in gk]
    cols = ["#c0392b" if k == "GR" else "#6b8fb5" for k in gk]
    ax[1].barh(range(len(gk)), gv, color=cols, edgecolor="black", lw=0.6)
    for i, v in enumerate(gv):
        ax[1].text(v + 0.8, i, str(v), va="center", fontsize=9.5)
    ax[1].set_yticks(range(len(gk)))
    ax[1].set_yticklabels(gk, fontsize=9)
    ax[1].set_xlabel("特徴数")
    ax[1].set_xlim(0, 70)
    ax[1].set_title("full249(249列)の中身 — ★GR はたった5列\n"
                    "主体は経路候補の合意度(td 62 + mk3 52 = 114列)と地層面幾何", fontsize=10.5)
    ax[1].grid(axis="x", alpha=0.3)

    fig.suptitle("C354(FG2_NUPF_A2_M2)の内訳 — 354特徴の完全分解", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(E / "exp296_c354_breakdown.png", dpi=140)
    print("\nsaved", E / "exp296_c354_breakdown.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

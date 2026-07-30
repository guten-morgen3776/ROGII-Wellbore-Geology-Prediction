#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 STEP2 — redundancy_report.json から「互いに素な6つの drop グループ」を生成する。

6グループを軸にした **2^6 = 64 セルの完全要因計画**(baseline 含む)を回すのが exp282 の設計。
グループが互いに素なので、任意の部分集合の union がそのままセルの drop リストになる。

  A unused    split==0(5fold のどの木も使わなかった列)
  B dup       完全一致 / 単調同値ペアの片方(代表は gain 最大の列を残す)
  C spread    「候補ばらつき」1軸クラスタ(disagree / src_stack / *_minus_sc_ens)の余剰
  D membpath  member 平滑度族(mtw*/prop_best)の余剰。代表 memb_prop_mean_d を残す
  E smallclus 小クラスタ群(ext 差分の4アーム反復 / std-range ペア / best-mean 差分 / base249 内クラスタ)
  F warporig  WARP を「原点」として使う列(warp_sg sidecar 17 + warp 差分 cross + blend035)

★互いに素化は A→B→C→D→E→F の優先順で行う(先のグループに入った列は後から除く)。
★代表(keep)の選び方だけは gain を使う。剪定基準そのものは冗長性で、重要度ではない。

出力:
  groups/<name>.txt   … 1行1列の drop リスト
  groups.json         … 各グループの列・由来・gain 合計・keep した代表
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
E276 = EXP_DIR.parent / "exp276"
FEATS_JSON = E276 / "artifacts" / "modelb" / "geo_v5na" / "features.json"
IMP = E276 / "artifacts" / "modelb" / "geo_v5na" / "feature_importances.csv"

# ★互いに素化の優先順。設計監査(2026-07-26)で2回直した:
#   1. `unused` を最後に回す。先頭にすると spread の 23列中 20列が unused に吸収され、
#      「候補ばらつき」軸が2列になって要因として測れなくなる。
#   2. ★`warporig` を先頭に置く。dup を先にすると、WARP 原点列 41本のうち 12本が
#      dup/spread/smallclus に取られ、warporig を落としても
#      `warp_sg_minus_warp_base`(= `warp_sg_move_d` と **全行 max|Δ|=0**)が dup 側に残る。
#      = 「WARP 原点軸を消す」実験にならない。warporig を先頭にすると意図どおり 41列になる。
GROUP_ORDER = ["warporig", "dup", "spread", "membpath", "smallclus", "unused"]

SG17 = [
    "sg_base_d", "sg_prop_d", "sg_move_d", "sg_abs_move_d", "sg_move_x_frac",
    "sg_abs_move_x_frac", "sg_abs_move_x_mdsqrt", "sg_prop_minus_ext50",
    "sg_prop_minus_ext200", "sg_prop_minus_extall", "sg_prop_minus_pf_ancc",
    "sg_prop_minus_beam_mean", "sg_prop_minus_sc_ens", "sg_prop_minus_cal_proj",
    "sg_prop_minus_noc_proj", "sg_candidate_disagree_std", "sg_candidate_disagree_range",
]

# ---- C: 「候補ばらつき」1軸(4本の sg pass が同じ候補プールを共有するため同じ量を測る)
SPREAD = (
    [f"{p}sg_candidate_disagree_{s}" for p in ("", "warp_", "hmm_", "sdf_") for s in ("std", "range")]
    + ["memb_candidate_disagree_std", "memb_candidate_disagree_range"]
    + [f"src_stack_{k}_{s}" for k in ("warp_sg", "tri", "quad") for s in ("std", "range", "mean")]
    + [f"{p}sg_prop_minus_sc_ens" for p in ("", "warp_", "hmm_", "sdf_")]
    + ["memb_best_minus_sc_ens"]
)
SPREAD_KEEP_HINT = "sg_candidate_disagree_std"

# ---- D: member 平滑度族(相互 ρ>=0.998、mtw0 だけ別軸なので残す)
MEMBPATH = ["memb_path_mtw0p25_d", "memb_path_mtw0p5_d", "memb_path_mtw1_d",
            "memb_path_mtw2_d", "memb_path_mtw4_d", "memb_prop_best_d", "memb_prop_mean_d"]
MEMBPATH_KEEP_HINT = "memb_prop_mean_d"

# ---- E: 小クラスタ群(代表は exp249 側 / std 側を残す)
EXT_REPL = [f"{p}sg_prop_minus_ext{e}" for p in ("warp_", "hmm_", "sdf_")
            for e in ("50", "200", "all")]
STD_RANGE = ["memb_prop_range_d", "memb_prop_range_x_frac"]
BEST_MEAN = [f"{p}_sg_minus_memb_mean" for p in ("warp", "hmm", "sdf")]

# ---- F: WARP を原点として使う列
WARP_ORIGIN_CROSS = [
    "warp_sg_minus_sg_prop", "abs_warp_sg_minus_sg_prop",
    "warp_sg_minus_memb_best", "abs_warp_sg_minus_memb_best",
    "warp_sg_minus_memb_mean", "abs_warp_sg_minus_memb_mean",
    "warp_sg_minus_exp249_base", "abs_warp_sg_minus_exp249_base",
    "warp_sg_minus_warp_base",
    "warp_sg_minus_hmm_sg", "abs_warp_sg_minus_hmm_sg",
    "warp_base_minus_hmm_base", "abs_warp_base_minus_hmm_base",
    "warp_sg_minus_sdf_sg", "abs_warp_sg_minus_sdf_sg",
    "warp_base_minus_sdf_base", "abs_warp_base_minus_sdf_base",
    "blend035_exp249sg_warpsg_d", "blend035_minus_exp249_base",
    "blend035_minus_memb_best", "abs_blend035_minus_sg_prop",
    "src_stack_warp_sg_std", "src_stack_warp_sg_range", "src_stack_warp_sg_mean",
]
# ★blend_tri_* / blend_quad_* / src_stack_tri|quad_* は「多アーム要約」であって WARP 専用ではない。
#   ここから WARP を抜くには再計算が要る(削除では表現できない)ので F に入れない。

BASE249 = set(json.loads((EXP_DIR.parent / "exp242" / "artifacts" / "full" / "features.json").read_text()))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, default=EXP_DIR / "redundancy_report.json")
    p.add_argument("--threshold", type=float, default=0.995,
                   help="E の base249 内クラスタを取る閾値(Pearson と Spearman の両方)")
    p.add_argument("--out", type=Path, default=EXP_DIR / "groups")
    a = p.parse_args(argv)

    rep = json.loads(a.report.read_text())
    feats = json.loads(FEATS_JSON.read_text())
    fset = set(feats)
    imp = pd.read_csv(IMP)
    gain = dict(zip(imp["feature"], imp["gain_pct"]))
    split = dict(zip(imp["feature"], imp["split"]))

    bad = [c for c in feats if re.search(r"[*?\[\]]", c)]
    assert not bad, f"fnmatch のメタ文字を含む列名(--drop-cols が glob 解釈して事故る): {bad}"

    def _rep_key(c: str):
        """代表(残す列)の選び方: 実際に使われた列 > gain > split > 短い名前。
        ★剪定の基準は冗長性。gain はクラスタ内で「どれを残すか」だけに使う。"""
        return (split.get(c, 0) > 0, gain.get(c, 0.0), split.get(c, 0), -len(c))

    assigned: set[str] = set()
    groups: dict[str, dict] = {}

    def emit(name: str, cols: list[str], keep: list[str], why: str) -> None:
        cols = [c for c in dict.fromkeys(cols) if c in fset and c not in assigned and c not in keep]
        assigned.update(cols)
        groups[name] = {
            "n": len(cols), "cols": sorted(cols), "keep": sorted(set(keep) & fset), "why": why,
            "gain_pct_dropped": round(sum(gain.get(c, 0.0) for c in cols), 4),
            "in_base249": sum(c in BASE249 for c in cols),
        }
        print(f"  {name:10s} {len(cols):3d}列  gain={groups[name]['gain_pct_dropped']:7.3f}%  "
              f"(base249 {groups[name]['in_base249']})  keep={groups[name]['keep'][:3]}", flush=True)

    print("[groups] 互いに素化の優先順: " + " -> ".join(GROUP_ORDER), flush=True)

    # ---------- F warporig(★最優先。WARP 原点 41列を丸ごと確保する) ----------
    emit("warporig", [f"warp_{c}" for c in SG17] + WARP_ORIGIN_CROSS, [],
         "WARP を原点として使う列を全部(warp_sg sidecar 17 + warp 差分 cross 20 + blend035 4)。"
         "★blend_tri/blend_quad/src_stack_tri|quad は WARP を含む『多アーム要約』だが、"
         "削除では WARP 成分だけを抜けない(再計算が要る)ので対象外 = このグループは"
         "「WARP 原点列の除去」であって「WARP アーム除去」ではない")

    # ---------- B dup ----------
    # 完全一致 / 単調同値 / float32 誤差レベル一致 のペアで連結成分を作り、代表以外を落とす
    edges = [(d["a"], d["b"]) for d in rep["exact_candidates"]
             if d["verdict"] in ("exact_duplicate", "near_exact", "monotone_identical")]
    adj: dict[str, set[str]] = {}
    for x, y in edges:
        adj.setdefault(x, set()).add(y)
        adj.setdefault(y, set()).add(x)
    seen, dup_drop, dup_keep = set(), [], []
    for c in adj:
        if c in seen:
            continue
        stack, comp = [c], []
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.append(v)
            stack += list(adj[v])
        rep_col = max(comp, key=_rep_key)
        dup_keep.append(rep_col)
        dup_drop += [x for x in comp if x != rep_col]
    emit("dup", dup_drop, dup_keep,
         "全行 max|Δ|==0 の完全一致 / 順位が同一の単調同値。代表(gain最大)以外を削除")

    # ---------- C spread ----------
    keep_c = [SPREAD_KEEP_HINT]
    emit("spread", SPREAD, keep_c,
         "★3成分の束: (i) disagree 軸(4アーム×std/range + memb 2 + src_stack std/range)= "
         "候補プール共有により同一軸(代表との ρs 0.993-0.999)、(ii) src_stack_*_mean = "
         "スタック平均というレベル量で別軸(代表との ρs -0.64〜-0.78)、(iii) *_minus_sc_ens = "
         "相互 ρ≈1 だが代表とは ρs 0.97 で別成分。代表は (i) の1本だけ。"
         "★全列 gain≈0 / split<=6 なので、このグループの主効果は『情報の効果』ではなく "
         "colsample_bytree=0.6 の列抽選が変わることの効果(=ノイズ床)として読むこと")

    # ---------- D membpath ----------
    emit("membpath", MEMBPATH, [MEMBPATH_KEEP_HINT],
         "member 平滑度族(mtw*/prop_best/prop_mean)が相互 ρ>=0.998。mtw0 は族内最小相関"
         "(prop_mean との ρs=0.956、他は ρs>=0.997)で閾値の外 = 平滑化ラダーの端であり"
         "完全な別軸ではない。安全側に倒して残す")

    # ---------- E smallclus ----------
    th = f"{a.threshold}"
    comps = rep["thresholds"][th]["components"]
    base_clus, base_keep = [], []
    for c in comps:
        cols = [x for x in c["cols"] if x in BASE249]
        if len(cols) < 2:
            continue
        rep_col = max(cols, key=_rep_key)
        base_keep.append(rep_col)
        base_clus += [x for x in cols if x != rep_col]
    emit("smallclus", EXT_REPL + STD_RANGE + BEST_MEAN + base_clus, base_keep,
         f"ext差分の4アーム反復 / std-range ペア / best-mean 差分 / base249 内 |ρ|>={th} クラスタ")

    # ---------- A unused(★最後。概念グループに属さない未使用列の掃き出し) ----------
    emit("unused", rep["unused_split0"], [],
         "どの概念グループにも属さない split==0 列(5fold のどの木も分割に使わなかった)。"
         "★spread と同じく、このグループの主効果は colsample 抽選の変化 = ノイズ床")

    # ---------- 出力 ----------
    a.out.mkdir(parents=True, exist_ok=True)
    for name in GROUP_ORDER:
        (a.out / f"{name}.txt").write_text("\n".join(groups[name]["cols"]) + "\n", encoding="utf-8")

    total = sum(groups[n]["n"] for n in GROUP_ORDER)
    overlap = total - len(assigned)
    assert overlap == 0, f"グループが互いに素でない(重複 {overlap} 列)"
    meta = {
        "exp": "exp282", "step": "STEP2 drop groups",
        "base": "exp276 geo_v5na (411列, anchor=exp249, geo_kmeans fold)",
        "threshold_for_base249_clusters": a.threshold,
        "group_order_for_disjointness": GROUP_ORDER,
        "n_total_dropped_if_all": total,
        "n_cols_if_all_dropped": len(feats) - total,
        "groups": groups,
    }
    (EXP_DIR / "groups.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    print(f"\n[total] 6グループ合計 {total}列 → 全部落とすと {len(feats)-total}列 "
          f"(2^6 = 64 セル)", flush=True)
    print(f"[out] {a.out}/ と groups.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

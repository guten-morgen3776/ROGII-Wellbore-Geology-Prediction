#!/usr/bin/env python3
"""共有 typewell fold の読み込みと健全性ゲート（exp266 / exp276 共通ロジック）.

CLAUDE.md「CV 分割の鉄則」に従い、fold は必ず
`docs/typewell_cv_share/typewell_group_5fold.csv` を**直読み**する。
自前で GroupKFold を呼んで作り直してはいけない（チーム内で分割が割れる）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FOLD_CSV = REPO / "docs" / "typewell_cv_share" / "typewell_group_5fold.csv"

N_WELLS = 773
N_FOLDS = 5
FLAT_PERSISTENCE = 15.9099   # exp001 の公式 773 CV アンカー


def load_fold_table() -> pd.DataFrame:
    """train 773井の well_id / typewell_group / fold を返す（well_id 昇順）."""
    df = pd.read_csv(FOLD_CSV)
    df = df[df["split"] == "train"].sort_values("well_id").reset_index(drop=True)
    assert len(df) == N_WELLS, f"train 井数が {len(df)}（期待 {N_WELLS}）"
    assert sorted(df["fold"].unique()) == list(range(N_FOLDS)), \
        f"fold の値域が {sorted(df['fold'].unique())}（期待 0..{N_FOLDS-1}）"
    return df[["well_id", "typewell_group", "fold"]]


def fold_of() -> dict[str, int]:
    t = load_fold_table()
    return dict(zip(t["well_id"].astype(str), t["fold"].astype(int)))


def groupkfold_well_fold_of(well_row: np.ndarray) -> dict[str, int]:
    """対照群: 旧来の `GroupKFold(5, groups=well)`（行単位）で作る well→fold(0始まり).

    exp242 / exp244 / exp249 / exp262 ModelB が使っていた分割。**A/B の対照専用**で、
    新規実験でこれを本線に使ってはいけない。
    """
    from sklearn.model_selection import GroupKFold

    g = np.asarray(well_row).astype(str)
    out: dict[str, int] = {}
    for f, (_tr, va) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.arange(len(g)), np.zeros(len(g)), g)):
        for w in np.unique(g[va]):
            out[w] = f
    return out


def audit(fold_map: dict[str, int], name: str, y: np.ndarray | None = None,
          well_row: np.ndarray | None = None) -> dict:
    """分割の健全性ゲート。CLAUDE.md「検算」3点 + fold サイズを print して返す."""
    t = load_fold_table()
    t = t.assign(f=t["well_id"].astype(str).map(fold_map))

    print(f"\n=== fold audit [{name}] ===", flush=True)
    ok = True

    # ① 773 井を過不足なく分割しているか
    miss = int(t["f"].isna().sum())
    sizes = t["f"].dropna().astype(int).value_counts().sort_index().to_dict()
    print(f"  wells={len(t)} 未割当={miss} fold sizes={sizes}")
    if miss or sum(sizes.values()) != N_WELLS or len(sizes) != N_FOLDS:
        ok = False
        print("  🔴 fold が 773 井を分割していない")

    # ② typewell_group が fold をまたがないか
    span = t.groupby("typewell_group")["f"].nunique()
    n_span = int((span > 1).sum())
    leak = []
    for f in sorted(t["f"].dropna().unique()):
        va = t[t["f"] == f]
        seen = set(t[t["f"] != f]["typewell_group"])
        leak.append(100.0 * va["typewell_group"].isin(seen).mean())
    print(f"  typewell_group 54群中 複数foldに跨る = {n_span}  "
          f"| 型井リーク率 fold別 = {[f'{v:.1f}%' for v in leak]}  (平均 {np.mean(leak):.1f}%)")
    if n_span:
        print("  ⚠ この分割は型井リークあり（対照群なら想定内 / 本線なら 🔴）")

    # ③ flat persistence pooled == 15.9099
    flat = None
    if y is not None:
        flat = float(np.sqrt(np.mean(np.asarray(y, np.float64) ** 2)))
        good = abs(flat - FLAT_PERSISTENCE) < 5e-4
        print(f"  flat persistence pooled = {flat:.6f} (期待 {FLAT_PERSISTENCE}) {'OK' if good else '🔴 集計バグ'}")
        ok = ok and good

    # 行→fold の被覆（学習に使う配列側の検算）
    if well_row is not None:
        fr = pd.Series(np.asarray(well_row).astype(str)).map(fold_map)
        print(f"  行の fold 被覆: {len(fr)} 行 / 未割当 {int(fr.isna().sum())} 行 "
              f"/ 行数 fold別 = {fr.dropna().astype(int).value_counts().sort_index().to_dict()}")
        if fr.isna().any():
            ok = False
            print("  🔴 fold が付かない行がある")

    print(f"  => {'PASS' if ok else 'FAIL'}", flush=True)
    return {"name": name, "ok": ok, "sizes": sizes, "n_group_span": n_span,
            "leak_pct_by_fold": leak, "leak_pct_mean": float(np.mean(leak)), "flat": flat}

#!/usr/bin/env python3
"""wody の `geo_kmeans_5fold` を読み込み・健全性ゲートにかける（exp270 / exp271 共通ロジック）.

分割は必ず `wody_wody/geo_kmeans_5fold.csv` を**直読み**する（自前で作り直さない）。
型井グループ(`typewell_group`)は audit のリーク計測用に
`docs/typewell_cv_share/typewell_group_5fold.csv` から join する（分割自体には使わない）。

★geo_kmeans は「井単位・地理層化」分割で、型井グループは fold をまたぐ設計（＝型井リークは
高いのが正常）。したがって audit は型井リークを **print するだけ**でゲートしない
（exp266 の共有 typewell fold は 0% を要求したが、geo はそれとは別物）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GEO_CSV = REPO / "wody_wody" / "geo_kmeans_5fold.csv"
SHARE_CSV = REPO / "docs" / "typewell_cv_share" / "typewell_group_5fold.csv"

N_WELLS = 773
N_FOLDS = 5
FLAT_PERSISTENCE = 15.9099   # exp001 の公式 773 CV アンカー


def load_fold_table() -> pd.DataFrame:
    """train 773井の well_id / typewell_group / fold を返す（well_id 昇順）.

    fold は geo_kmeans、typewell_group は共有CSVから join（audit のリーク計測用）。
    """
    geo = pd.read_csv(GEO_CSV)
    geo.columns = [c.strip() for c in geo.columns]
    assert set(geo.columns) >= {"well_id", "fold"}, f"geo CSV の列が想定外: {list(geo.columns)}"
    geo = geo[["well_id", "fold"]].copy()
    geo["well_id"] = geo["well_id"].astype(str)

    share = pd.read_csv(SHARE_CSV)
    share = share[share["split"] == "train"][["well_id", "typewell_group"]].copy()
    share["well_id"] = share["well_id"].astype(str)

    df = geo.merge(share, on="well_id", how="left").sort_values("well_id").reset_index(drop=True)
    assert len(df) == N_WELLS, f"train 井数が {len(df)}（期待 {N_WELLS}）"
    assert df["typewell_group"].notna().all(), "typewell_group の join に欠損がある"
    assert sorted(df["fold"].unique()) == list(range(N_FOLDS)), \
        f"fold の値域が {sorted(df['fold'].unique())}（期待 0..{N_FOLDS-1}）"
    return df[["well_id", "typewell_group", "fold"]]


def fold_of() -> dict[str, int]:
    t = load_fold_table()
    return dict(zip(t["well_id"].astype(str), t["fold"].astype(int)))


def groupkfold_well_fold_of(well_row: np.ndarray) -> dict[str, int]:
    """対照群: 旧来の `GroupKFold(5, groups=well)`（行単位）で作る well→fold(0始まり).

    exp242 / exp244 / exp249 / exp262 ModelB が使っていた分割。**A/B の対照専用**。
    exp266 と同一実装（同一 well 順なら同一分割になる）。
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
    """分割の健全性ゲート。CLAUDE.md「検算」3点 + fold サイズを print して返す.

    ok は「773井を過不足なく分割」＋「flat persistence 一致」で判定する。
    型井リークは **print するだけ**でゲートしない（geo は型井をまたぐ設計）。
    """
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

    # ② typewell_group が fold をまたぐか（geo では跨ぐのが正常 → 参考表示）
    span = t.groupby("typewell_group")["f"].nunique()
    n_span = int((span > 1).sum())
    leak = []
    for f in sorted(t["f"].dropna().unique()):
        va = t[t["f"] == f]
        seen = set(t[t["f"] != f]["typewell_group"])
        leak.append(100.0 * va["typewell_group"].isin(seen).mean())
    print(f"  typewell_group {t['typewell_group'].nunique()}群中 複数foldに跨る = {n_span}  "
          f"| 型井リーク率 fold別 = {[f'{v:.1f}%' for v in leak]}  (平均 {np.mean(leak):.1f}%)")
    print("  （geo_kmeans は型井をまたぐ井単位・地理層化分割 → 型井リークが高いのは仕様。ゲートしない）")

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

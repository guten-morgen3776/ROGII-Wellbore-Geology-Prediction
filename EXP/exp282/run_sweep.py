#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 STEP3 — 6つの drop グループの **2^6 = 64 セル完全要因計画** を回す。

各セル = 「どのグループを落とすか」の部分集合。グループは互いに素なので union がそのまま
drop リストになる。学習は EXP/exp276/train_modelb.py を **fork せずそのまま** 呼ぶ
(--features v5na / --foldmap-geo は exp276 既定 = 全アーム同一 geo_kmeans fold / --out-root で
出力だけ exp282 に向ける)。→ レシピ・fold・アーム源・sidecar は baseline と bit 同一。

実行順(途中で止めても有益な順):
  1. cell00 baseline(411列)+ **seed 43/44 の baseline 2本** ← ノイズ床を測る。
     ★同一 seed の再実行は OOF が bit 一致(= スレッド非決定性はゼロ)と実証済みなので、
       意味のあるノイズ床は「seed 抽選」と「colsample 抽選(gain=0 のグループを落とすセル)」の2つ。
  2. 6 singles(1グループだけ落とす)= 各グループの主効果
  3. 6 leave-one-in(5グループ落とす)= 各グループの「他が無いときの」効果
  4. all(6グループ全部)
  5. 残り 50 セル(popcount 2 → 3 → 4 の順)

冪等: artifacts/modelb/<cell>/summary.json があるセルは skip。
後始末: 各 run 後に model_fold*.txt(27MB)を削除(空きディスク 13GB のため)。
        異常終了で残った _X.f32.memmap(6.2GB)も掃除する。

  python3 run_sweep.py --phase 1        # baseline(+seed rep) + singles まで
  python3 run_sweep.py                  # 全 64 セル
  python3 run_sweep.py --dry-run
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
E276 = REPO / "EXP" / "exp276"
TRAINER = E276 / "train_modelb.py"
OUT_ROOT = EXP_DIR / "artifacts" / "modelb"
LOGS = EXP_DIR / "logs"
DROPS = EXP_DIR / "drops"
GROUPS_DIR = EXP_DIR / "groups"
PY = Path(os.path.expanduser("~/.pyenv/versions/3.13.0/bin/python3"))

N_BASE_COLS = 411
# ★baseline のリピートは **1回で足りる**。cell00 は exp276 geo_v5na と OOF が bit 一致
#   (max|Δ|=0, best_iteration 全fold一致)= この機械・n_jobs=6 で LightGBM は決定論的。
#   よって「同じ列集合を2回回す」ノイズ床はゼロで、測っても情報が無い。
#   代わりに (a) seed を変えた baseline = seed 抽選のノイズ床、
#          (b) gain=0 の unused / spread 単独セル = colsample 抽選のノイズ床、を使う。
BASELINE_REPEATS = 1
SEED_REPS = (43, 44)   # baseline を別 seed で回す(seed 抽選ノイズ床)


def load_groups() -> tuple[list[str], dict[str, list[str]]]:
    meta = json.loads((EXP_DIR / "groups.json").read_text())
    order = meta["group_order_for_disjointness"]
    cols = {g: [l.strip() for l in (GROUPS_DIR / f"{g}.txt").read_text().splitlines() if l.strip()]
            for g in order}
    seen: set[str] = set()
    for g in order:
        d = seen & set(cols[g])
        assert not d, f"グループが互いに素でない: {g} と既出が {sorted(d)[:5]} で重複"
        seen |= set(cols[g])
    return order, cols


def cell_name(idx: int, mask: tuple[int, ...]) -> str:
    return f"cell{idx:02d}_" + "".join(str(b) for b in mask)


def build_plan(order: list[str]) -> list[dict]:
    """(idx, mask) の実行順。popcount でなく「情報量の多い順」に並べる。"""
    k = len(order)
    all_masks = list(itertools.product([0, 1], repeat=k))
    idx_of = {m: i for i, m in enumerate(all_masks)}

    zero = tuple([0] * k)
    ones = tuple([1] * k)
    singles = [tuple(1 if j == i else 0 for j in range(k)) for i in range(k)]
    five = [tuple(0 if j == i else 1 for j in range(k)) for i in range(k)]

    ordered: list[tuple[int, tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()

    def push(m: tuple[int, ...]) -> None:
        if m not in seen:
            seen.add(m)
            ordered.append((idx_of[m], m))

    push(zero)
    for m in singles:
        push(m)
    for m in five:
        push(m)
    push(ones)
    for pc in (2, 3, 4):
        for m in all_masks:
            if sum(m) == pc:
                push(m)
    for m in all_masks:
        push(m)
    assert len(ordered) == len(all_masks)
    return [{"idx": i, "mask": m, "groups": [order[j] for j in range(k) if m[j]],
             "name": cell_name(i, m)} for i, m in ordered]


def run_cell(cell: dict, cols: dict[str, list[str]], a: argparse.Namespace,
             tag_suffix: str = "", seed: int | None = None) -> dict | None:
    name = cell["name"] + tag_suffix
    out_dir = OUT_ROOT / name
    if (out_dir / "summary.json").exists() and not a.force:
        s = json.loads((out_dir / "summary.json").read_text())
        print(f"[skip] {name}  n={s['n_features']} rmse={s['rmse']:.4f}", flush=True)
        # ★skip でも results.csv に載せる(中断→再開で CSV が穴あきになるのを防ぐ)。
        #   集計の正は artifacts/modelb/*/summary.json 走査(collect.py)だが二重化しておく。
        append_result(name, cell, s, float("nan"))
        return s

    drop = sorted({c for g in cell["groups"] for c in cols[g]})
    expect = N_BASE_COLS - len(drop)
    DROPS.mkdir(parents=True, exist_ok=True)
    drop_file = DROPS / f"{cell['name']}.txt"
    drop_file.write_text(("\n".join(drop) + "\n") if drop else "", encoding="utf-8")

    cmd = [str(PY), str(TRAINER),
           "--features", "v5na",
           "--expect-cols", str(expect),
           "--n-jobs", str(a.n_jobs),
           "--out-root", str(OUT_ROOT),
           "--tag", name]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if drop:
        cmd += ["--drop-cols", f"@{drop_file}"]

    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{name}.log"
    print(f"\n{'='*78}\n[run] {name}  drop={len(drop)} -> {expect}列  "
          f"groups={cell['groups'] or ['(baseline)']}\n      {datetime.now():%H:%M:%S}  log={log_path.name}\n{'='*78}",
          flush=True)
    if a.dry_run:
        print("      (dry-run: " + " ".join(cmd) + ")", flush=True)
        return None

    t0 = time.time()
    # ★ROGII_SURFACE_PRIOR_EXCLUDE_SELF は sidecar 生成時の設定で、trainer は読まない(no-op)。
    #   混乱の元なので渡さない。sidecar は exp276 で生成済みのものをそのまま使う。
    env = dict(os.environ)
    with log_path.open("w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(E276), env=env)
    el = time.time() - t0

    # 後始末: 巨大スクラッチと model dump
    for p in list(out_dir.glob("_X.f32.memmap")) + list(out_dir.glob("model_fold*.txt")):
        try:
            p.unlink()
        except OSError:
            pass

    if rc != 0 or not (out_dir / "summary.json").exists():
        print(f"[FAIL] {name} rc={rc} ({el/60:.1f}min) — log 末尾:", flush=True)
        print("      " + "\n      ".join(log_path.read_text().splitlines()[-8:]), flush=True)
        return None
    s = json.loads((out_dir / "summary.json").read_text())
    print(f"[done] {name}  n={s['n_features']}  rmse={s['rmse']:.4f}  "
          f"level={s['level_resid']:.4f} swing={s['swing_resid']:.4f}  ({el/60:.1f}min)", flush=True)
    append_result(name, cell, s, el)
    return s


def append_result(name: str, cell: dict, s: dict, elapsed: float) -> None:
    import csv
    path = EXP_DIR / "results.csv"
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["cell", "idx", "mask", "groups", "n_features", "rmse",
                        "level_resid", "swing_resid", "best_iters", "elapsed_min", "finished_at"])
        w.writerow([name, cell["idx"], "".join(str(b) for b in cell["mask"]),
                    "+".join(cell["groups"]) or "(baseline)", s["n_features"],
                    f"{s['rmse']:.6f}", f"{s['level_resid']:.6f}", f"{s['swing_resid']:.6f}",
                    "|".join(str(f.get("best_iteration", "")) for f in s["folds"] if f["fold"] != 0),
                    f"{elapsed/60:.1f}", datetime.now().isoformat(timespec="seconds")])


def free_gb() -> float:
    st = shutil.disk_usage(str(EXP_DIR))
    return st.free / 1e9


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=int, default=0,
                   help="1=baseline×2+singles, 2=+leave-one-in+all, 0=全64セル")
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed-reps", default=",".join(str(x) for x in SEED_REPS),
                   help="baseline を回す追加 seed(カンマ区切り、空で無効)")
    p.add_argument("--max-consecutive-failures", type=int, default=3)
    p.add_argument("--min-free-gb", type=float, default=9.0,
                   help="空きがこれを下回ったら中断(_X.f32.memmap が 6.2GB 必要)")
    a = p.parse_args(argv)

    assert TRAINER.exists(), f"trainer が無い: {TRAINER}"
    assert PY.exists(), f"python が無い: {PY}"
    order, cols = load_groups()
    plan = build_plan(order)
    print(f"[plan] グループ順={order}", flush=True)
    print(f"[plan] 各グループ列数=" + ", ".join(f"{g}:{len(cols[g])}" for g in order), flush=True)

    if a.phase == 1:
        plan = plan[:7]
    elif a.phase == 2:
        plan = plan[:14]
    print(f"[plan] {len(plan)} セルを実行(baseline は {BASELINE_REPEATS} 回)", flush=True)

    # ★二重起動ロック。2本同時に走ると memmap 2×6.22GB + RSS 2×8GB で 17GB マシンが確実に落ち、
    #   しかも同じ tag の出力を互いに壊す。
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = OUT_ROOT / ".sweep.lock"
    lock_fh = lock_path.open("w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[ABORT] 別の run_sweep.py が走っています({lock_path})。二重起動は破綻します。", flush=True)
        return 3
    lock_fh.write(f"{os.getpid()}\n")
    lock_fh.flush()

    t0 = time.time()
    fails = 0
    for n, cell in enumerate(plan, 1):
        is_base = sum(cell["mask"]) == 0
        jobs = [("", None)]
        if is_base:
            jobs += [(f"_seed{sd}", sd) for sd in
                     (int(x) for x in a.seed_reps.split(",") if x.strip())]
            jobs += [(f"_rep{r+1}", None) for r in range(1, BASELINE_REPEATS)]
        for suffix, sd in jobs:
            if free_gb() < a.min_free_gb:
                print(f"\n[ABORT] 空きディスク {free_gb():.1f}GB < {a.min_free_gb}GB。中断します。", flush=True)
                return 2
            r = run_cell(cell, cols, a, tag_suffix=suffix, seed=sd)
            if r is None and not a.dry_run:
                fails += 1
                if fails >= a.max_consecutive_failures:
                    print(f"\n[ABORT] {fails} 連続失敗。設定不良の可能性が高いので中断します。", flush=True)
                    return 4
            elif r is not None:
                fails = 0
        print(f"[progress] {n}/{len(plan)} セル  経過 {(time.time()-t0)/3600:.2f}h  "
              f"空き {free_gb():.1f}GB", flush=True)
    print(f"\n[ALL DONE] {(time.time()-t0)/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

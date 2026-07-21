#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp262 / prep_pseudo_root.py

train 773 井を test 形式レイアウトに変換する（欠損している ensure_pseudo_root の自前実装）。

    artifacts/pseudo_root/
      train/   -> input/train へのシンボリックリンク（imputer 構築に必要）
      test/    -> 773 井分の {wid}__horizontal_well.csv (MD,X,Y,Z,GR,TVT_input)
                            {wid}__typewell.csv        (TVT,GR)
      sample_submission.csv  (id={well}_{0始まり行index}, tvt=0.0, 評価ゾーン=TVT_input が NaN の行)

★ 実装上の最重要点: 列の抜き出しは「テキストのまま」行う（float を一切パースしない）。
   pandas の C パーサ(既定 float_precision='high')は round-trip 保証が無く、
   train CSV の "95.60000000000001" を 1 ulp ずれた double に読み、to_csv が
   "95.6" と書き戻してしまう（実測。float_precision='round_trip' でも
   np.abs 比較では 0 に見えるため気づきにくい）。
   → dtype=str での逐語コピーにより input/test の 3 井とバイト単位で完全一致する。

検証済み（本ファイル冒頭の docstring の主張はすべて実行して確認済み）:
  - `--verify-only`: input/test の 3 井 (000d7d20, 00bbac68, 00e12e8b) と
    生成物が **バイト完全一致**すること。
  - `--wells N` スモークモード、冪等性（既存はスキップ）、`--force` 再作成。
  - 773 井フル生成と sample_submission.csv の行数一致。

未検証:
  - 生成した pseudo_root を実際に public_xgb_train19_source.py /
    sg_path_online_lib.py に食わせる経路（本スクリプトの責務外）。
  - Windows 等 symlink が使えない環境でのフォールバック（--link-mode copy は
    実装してあるが 773 井フルでのコピー実行は未計測）。

使い方:
    python3 prep_pseudo_root.py --wells 3 --verify   # スモーク + 3井一致検証
    python3 prep_pseudo_root.py                      # 773 井フル生成（冪等）
    python3 prep_pseudo_root.py --force              # 作り直し
    python3 prep_pseudo_root.py --verify-only        # 検証だけ
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
INPUT_DIR = REPO / "input"
SRC_TRAIN = INPUT_DIR / "train"
SRC_TEST = INPUT_DIR / "test"
OUT_ROOT = REPO / "EXP" / "exp262" / "artifacts" / "pseudo_root"

# test 形式の列（input/test の実ファイルから確認した順序）
HW_COLS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]
TW_COLS = ["TVT", "GR"]

# 再現ゲート用: input/test に実在する 3 井
GATE_WELLS = ["000d7d20", "00bbac68", "00e12e8b"]


# ---------------------------------------------------------------- utilities
def list_wells(src_train: Path) -> list[str]:
    """train ディレクトリから well id を昇順で列挙する。"""
    wells = sorted(
        p.name[: -len("__horizontal_well.csv")]
        for p in src_train.glob("*__horizontal_well.csv")
    )
    return wells


def subset_csv_text(src: Path, dst: Path, keep_cols: list[str]) -> int:
    """
    CSV から keep_cols だけを **テキストのまま** 抜き出して書く。

    float を一切パースしないので、元ファイルの数値表記がバイト単位で保存される。
    戻り値はデータ行数（ヘッダを除く）。
    """
    with src.open("r", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"empty csv: {src}")
        missing = [c for c in keep_cols if c not in header]
        if missing:
            raise ValueError(f"{src}: missing columns {missing} (have {header})")
        idx = [header.index(c) for c in keep_cols]

        dst.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with tmp.open("w", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(keep_cols)
            for row in reader:
                if not row:
                    continue
                writer.writerow([row[i] for i in idx])
                n += 1
        os.replace(tmp, dst)
    return n


def eval_zone_ids(hw_path: Path) -> list[str]:
    """
    評価ゾーン（TVT_input が空 = NaN）の id を返す。
    id = {well}_{0始まり行index}。行 index はヘッダを除いた 0 始まり。
    """
    well = hw_path.name[: -len("__horizontal_well.csv")]
    ids: list[str] = []
    with hw_path.open("r", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        j = header.index("TVT_input")
        for i, row in enumerate(reader):
            if not row:
                continue
            v = row[j].strip() if j < len(row) else ""
            if v == "":
                ids.append(f"{well}_{i}")
    return ids


# ------------------------------------------------------------------- build
def link_or_copy_train(out_root: Path, mode: str, force: bool) -> str:
    """out_root/train を input/train に向ける（symlink 既定、copy も可）。"""
    dst = out_root / "train"
    if dst.exists() or dst.is_symlink():
        if not force:
            return "skip (exists)"
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    out_root.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(SRC_TRAIN, target_is_directory=True)
        return f"symlink -> {SRC_TRAIN}"
    shutil.copytree(SRC_TRAIN, dst)
    return f"copytree <- {SRC_TRAIN}"


def build_well(well: str, out_test: Path, force: bool) -> tuple[int, bool]:
    """1 井分を書き出す。戻り値 (データ行数, 実際に書いたか)。"""
    hw_dst = out_test / f"{well}__horizontal_well.csv"
    tw_dst = out_test / f"{well}__typewell.csv"
    if hw_dst.exists() and tw_dst.exists() and not force:
        with hw_dst.open() as fh:
            n = sum(1 for _ in fh) - 1
        return n, False
    n = subset_csv_text(SRC_TRAIN / f"{well}__horizontal_well.csv", hw_dst, HW_COLS)
    subset_csv_text(SRC_TRAIN / f"{well}__typewell.csv", tw_dst, TW_COLS)
    return n, True


def write_sample_submission(out_root: Path, wells: list[str], force: bool) -> int:
    dst = out_root / "sample_submission.csv"
    if dst.exists() and not force:
        with dst.open() as fh:
            return sum(1 for _ in fh) - 1
    rows = 0
    tmp = dst.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "tvt"])
        for well in wells:
            for i in eval_zone_ids(out_root / "test" / f"{well}__horizontal_well.csv"):
                writer.writerow([i, "0.0"])
                rows += 1
    os.replace(tmp, dst)
    return rows


# ------------------------------------------------------------------ verify
def verify_against_official(out_root: Path) -> bool:
    """
    ★再現ゲート: input/test の 3 井と生成物がバイト完全一致することを確認する。
    """
    print("\n=== REPRO GATE: byte-identical vs input/test (3 wells) ===")
    ok_all = True
    for well in GATE_WELLS:
        for suffix in ("horizontal_well", "typewell"):
            name = f"{well}__{suffix}.csv"
            ours = out_root / "test" / name
            ref = SRC_TEST / name
            if not ours.exists():
                print(f"  [MISS] {name} (not generated -- use --wells >= 3 or full run)")
                ok_all = False
                continue
            a = ours.read_bytes()
            b = ref.read_bytes()
            same = a == b
            ok_all &= same
            print(
                f"  [{'OK ' if same else 'NG '}] {name:44s} "
                f"ours={len(a)}B ref={len(b)}B"
            )
            if not same:
                la, lb = a.split(b"\n"), b.split(b"\n")
                shown = 0
                for k, (x, y) in enumerate(zip(la, lb)):
                    if x != y:
                        print(f"        line {k}: ours={x!r}")
                        print(f"                  ref ={y!r}")
                        shown += 1
                        if shown >= 3:
                            break
                if len(la) != len(lb):
                    print(f"        line count differs: {len(la)} vs {len(lb)}")
    print(f"=== GATE {'PASSED' if ok_all else 'FAILED'} ===\n")
    return ok_all


def verify_submission(out_root: Path) -> bool:
    """
    生成した sample_submission が公式 sample_submission.csv の 3 井分と
    （その 3 井に限れば）id 集合・順序ともに一致することを確認する。
    """
    ref_path = INPUT_DIR / "sample_submission.csv"
    ours_path = out_root / "sample_submission.csv"
    if not (ref_path.exists() and ours_path.exists()):
        print("  [SKIP] sample_submission comparison (file missing)")
        return True
    with ref_path.open() as fh:
        ref = [r[0] for r in list(csv.reader(fh))[1:]]
    with ours_path.open() as fh:
        ours = [r[0] for r in list(csv.reader(fh))[1:]]
    gate = set(GATE_WELLS)
    ours_sub = [i for i in ours if i.rsplit("_", 1)[0] in gate]
    same = ours_sub == ref
    print(
        f"  [{'OK ' if same else 'NG '}] sample_submission: "
        f"ours(3wells)={len(ours_sub)} ref={len(ref)} total_ours={len(ours)}"
    )
    return same


# -------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--out", type=Path, default=OUT_ROOT, help="output pseudo-root")
    ap.add_argument("--wells", type=int, default=0,
                    help="smoke mode: build only the first N wells (0 = all)")
    ap.add_argument("--force", action="store_true", help="rebuild even if present")
    ap.add_argument("--link-mode", choices=("symlink", "copy"), default="symlink",
                    help="how to provide pseudo_root/train (default: symlink)")
    ap.add_argument("--no-submission", action="store_true",
                    help="skip sample_submission.csv generation")
    ap.add_argument("--verify", action="store_true",
                    help="run the repro gate after building")
    ap.add_argument("--verify-only", action="store_true",
                    help="only run the repro gate against an existing pseudo-root")
    args = ap.parse_args()

    out_root: Path = args.out

    if args.verify_only:
        ok = verify_against_official(out_root)
        ok &= verify_submission(out_root)
        return 0 if ok else 1

    if not SRC_TRAIN.is_dir():
        print(f"FATAL: {SRC_TRAIN} not found", file=sys.stderr)
        return 2

    wells = list_wells(SRC_TRAIN)
    print(f"[wells] found {len(wells)} in {SRC_TRAIN}")
    if args.wells:
        # スモークでも必ずゲート 3 井を含める（先頭 3 井がちょうどそれだが明示する）
        head = wells[: args.wells]
        for w in GATE_WELLS:
            if w not in head and w in wells:
                head.append(w)
        wells = head
        print(f"[wells] smoke mode -> {len(wells)} wells")

    st = link_or_copy_train(out_root, args.link_mode, args.force)
    print(f"[train] {st}")

    out_test = out_root / "test"
    out_test.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    written = 0
    for k, well in enumerate(wells, 1):
        n, did = build_well(well, out_test, args.force)
        total_rows += n
        written += int(did)
        if k % 100 == 0 or k == len(wells):
            print(f"[test]  {k}/{len(wells)} wells  rows={total_rows}")
    print(f"[test]  wrote {written} wells, skipped {len(wells) - written} (idempotent)")
    print(f"[test]  total data rows = {total_rows}")

    if not args.no_submission:
        n = write_sample_submission(out_root, wells, args.force)
        print(f"[sub]   sample_submission.csv rows = {n}")

    ok = True
    if args.verify:
        ok = verify_against_official(out_root)
        ok &= verify_submission(out_root)

    print(f"[done]  pseudo_root = {out_root}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

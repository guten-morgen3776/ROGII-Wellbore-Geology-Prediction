#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp262 オーケストレータ (設計書 §8 の実行順序の司令塔).

    stage 0 : ⑦a 削除アブレーション        (heavy, パイプライン再生成が前提)
    stage 1 : Step 1 = ⑦b HMM sg pass 追加 (heavy, 本 exp の中心)
    stage 2 : Step 3 Scheme2 側            (cheap, repro pack のみで完結)
    stage 3 : Step 3 Pair 側               (cheap, repro pack のみで完結)

安い順に回せるよう、stage 2/3 は既定で即実行できる。stage 0/1 は
「実行可能な前提が揃っていない」ことを --dry-run で正直に出す。

★現状の正直な可否 (2026-07-20 時点で本ファイルが実測した結果)
  - repro pack 資産 (targets/oof/lowo/caches/costs/gate lib) は **全て存在** → stage 2/3 は前提充足
  - `Xy.parquet` (249特徴表 3,783,989行), sg/member/warp_sg sidecar,
    ModelB-v3 fold 重み は **いずれも存在しない**
    → stage 0/1 は「パイプライン再生成」(pseudo-root 不要・DATA_DIR + is_train=True で
      約2.5h の full249 特徴生成 → sidecar 生成 → ModelB 5fold 再学習) が前提。
      本スクリプトはその再生成を **自動では行わない**。前提として要求し、
      欠けていれば「何を先に走らせるべきか」を出して停止する。

使い方:
    python3 run_all.py --dry-run                 # 実行計画と可否だけ表示
    python3 run_all.py --stage 2                 # Scheme2 側 (数分)
    python3 run_all.py --stage all               # 実行可能な安い段だけ回す
    python3 run_all.py --stage 1 --allow-heavy   # 重い段は明示的な確認が必須

検証済み (py3.13.0 で実際に実行して確認):
  (a) 全 prereq の実在チェック  (b) --dry-run の可否表示  (c) run_log.json 追記
  (d) runner 不在時に NO_RUNNER で停止  (e) prereq 欠落時に BLOCKED で停止
  (f) --stage all の順序制御 (安い順 2,3,0,1 / --design-order で 0,1,2,3)
  (g) READY 経路の subprocess 起動 (scratchpad の stub runner に差し替えて確認、
      --extra の pass-through 込み)
  (h) --check-alignment → arms.verify_alignment(strict=True) が 24/24 PASS
      (persistence 15.909853 / HMM 11.044430 / WARP 11.308900 / full249 7.876978 /
       HMM×WARP corr 0.258602 / exp249_leaky 7.238464 / exp249_honest_e207 7.483105)

未検証 (正直に明記):
  - **stage 0/1/2/3 の実処理そのものは未検証**。本スクリプトは runner
    (ablation_7a.py / step1_hmm_sgpass.py / gate_lab.py) を subprocess で呼ぶだけで、
    それらは別エージェントが並列執筆中で本ファイル作成時点では存在しない。
    実 runner を完走させた経路は未検証 (stub での起動確認のみ)。
  - stage 0/1 の heavy 経路 (--allow-heavy 後の実行) は、prereq が揃っていないため
    到達しておらず未検証。--allow-heavy 無しで NEEDS_ALLOW_HEAVY を返す分岐も、
    prereq 欠落が先に効くため現状では到達しない (コード上は prereq → heavy の順)。
  - Xy.parquet / sidecar / ModelB 再学習の所要時間 (2.5h / 数時間 / 6-12h) は
    recon の外挿見積であり、本スクリプトでは実測していない。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- paths

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent.parent
ART = EXP / "artifacts"
RUN_LOG = ART / "run_log.json"

PACK = ROOT / "yiyu_" / "rogii_exp1_exp2_full_local_repro_B_20260718"
ASSETS = (
    ROOT
    / "yiyu_"
    / "rogii_memberpath_modelb_v2_assets_pack_20260718"
    / "assets"
    / "rogii-online-common-memberpath-assets-v001"
)
FULL249 = ROOT / "yiyu_" / "full249"

PY = sys.executable  # 既定は自分を起動したインタプリタ (3.13.0 想定)
PY_NUMBA = Path("/Users/aokitenju/.venvs/numba311/bin/python3")  # 特徴生成専用 (numba 必須)


# ---------------------------------------------------------------- prereqs


@dataclass(frozen=True)
class Prereq:
    key: str
    path: Path
    what: str
    howto: str  # 欠けていたとき「先に何を走らせるべきか」

    def ok(self) -> bool:
        return self.path.exists()


P = {p.key: p for p in [
    # ---- repro pack (すべて実在を実測確認済) ----
    Prereq("targets", PACK / "data" / "targets.parquet",
           "773井 3,783,989行 の target(drift)", "同梱済 — 欠けたら repro pack を再展開"),
    Prereq("oof", PACK / "data" / "oof_candidates.npz",
           "9アームの OOF 候補", "同梱済 — 欠けたら repro pack を再展開"),
    Prereq("lowo", PACK / "data" / "lowo_candidates.npz",
           "同 LOWO(-proxy) 版", "同梱済 — 欠けたら repro pack を再展開"),
    Prereq("caches", PACK / "data" / "well_caches.pkl",
           "任意アンカーのコスト計算材料", "同梱済 — 欠けたら repro pack を再展開"),
    Prereq("costs", PACK / "data" / "traj_gr_all_candidates.parquet",
           "前計算済 traj/gr コスト(14キー)", "同梱済 — 欠けたら repro pack を再展開"),
    Prereq("expected", PACK / "data" / "expected_metrics.json",
           "EXP1/EXP2 の既知値(1e-5 ゲート)", "同梱済 — 欠けたら repro pack を再展開"),
    Prereq("gatelib", PACK / "scripts" / "scheme2_candidate_pool_experiments_20260716.py",
           "ゲート本体 (conservative_candidate_gate 他)", "同梱済 — 欠けたら repro pack を再展開"),
    # ---- 我々のアーム ----
    Prereq("hmm", ROOT / "EXP" / "exp223" / "cv773_hmm.npz",
           "HMM/PF の 773井 OOF(絶対TVT)", "EXP/exp223 の成果物"),
    Prereq("warp", ROOT / "EXP" / "exp207" / "oof_raw.npz",
           "WARP 単一 OOF(絶対TVT, honest)", "EXP/exp207 の成果物"),
    Prereq("warp_ens", ROOT / "EXP" / "exp229" / "idea5" / "results-5" / "oof_multiseed.npz",
           "WARP S=3 multi-seed ens (honest / deploy 整合)", "EXP/exp229 idea5 の成果物"),
    Prereq("f249_oof", ROOT / "EXP" / "exp242" / "artifacts" / "full" / "oof_full249.npz",
           "full249 OOF(drift)", "EXP/exp242 の成果物"),
    # ---- 特徴生成側 ----
    Prereq("f249_src", FULL249 / "public_xgb_train19_source.py",
           "249特徴の生成本体", "yiyu_/full249 に同梱"),
    Prereq("f249_cols", FULL249 / "feature_columns.json",
           "249列名(列一致ゲート用)", "yiyu_/full249 に同梱"),
    Prereq("lgb_repro", FULL249 / "public_train19_lgb5fold_repro.py",
           "train_lgb_5fold / lgb_params", "yiyu_/full249 に同梱"),
    Prereq("sg_assets", ASSETS,
           "sg/member selector 資産一式", "modelb_v2 assets pack に同梱"),
    Prereq("data_in", ROOT / "input" / "train",
           "773井の生データ", "コンペデータ"),
    # ---- ★存在しない(再生成が必要)なもの ----
    Prereq("xy", ART / "features" / "Xy.parquet",
           "249特徴表 3,783,989行 x 252列 (約3.4GB)",
           "make_features.py 相当を numba311 で実行 (DATA_DIR=input, is_train=True, 約2.5h)。"
           "★pseudo-root は不要かつ有害 (自井リーク) — recon 済"),
    Prereq("sc_sg", ART / "sidecars" / "sg_path_features.parquet",
           "sg sidecar 17列 (exp249 アンカー)",
           "build_sidecars.py 相当を Xy.parquet 生成後に実行 (数時間〜)"),
    Prereq("sc_memb", ART / "sidecars" / "member_path_features.parquet",
           "member sidecar 29列",
           "build_sidecars.py と同時に生成 (pool 再利用でほぼ無料)"),
    Prereq("sc_warp", ART / "sidecars" / "warp_anchor_sg_path_features.parquet",
           "warp_sg sidecar 17列 (⑦a: 生WARPアンカー)",
           "build_sidecars.py を base_source=warp_base_d で もう1本実行"),
    Prereq("sc_hmm", ART / "sidecars" / "hmm_anchor_sg_path_features.parquet",
           "hmm_sg sidecar 17列 (⑦b: 生HMMアンカー) ← 本 exp の新規物",
           "build_sidecars.py を base_source=hmm_base_d で実行 (stage 1 の中心コスト)"),
    Prereq("modelb_v2_repro", ART / "modelb" / "v2_repro" / "summary.csv",
           "ModelB-v2 (329列) のローカル再現 = 検収点 CV 6.41454",
           "train_modelb.py --profile modelb_v2_warpsg_rel (6-12h)。"
           "★これが再現するまで stage 0/1 の数値は意味を持たない"),
]}


def missing(keys: list[str]) -> list[Prereq]:
    return [P[k] for k in keys if not P[k].ok()]


# ---------------------------------------------------------------- stages


@dataclass
class Stage:
    idx: int
    name: str
    desc: str
    heavy: bool
    needs: list[str]
    runner: Path
    args: list[str] = field(default_factory=list)
    interp: Path = PY
    note: str = ""

    def runner_ok(self) -> bool:
        return self.runner.exists()


GATE_LAB = EXP / "gate_lab.py"

STAGES: dict[int, Stage] = {
    0: Stage(
        0, "ablation_7a", "⑦a(WARP sg pass) 削除アブレーション = 仕組みの有効性判定",
        heavy=True,
        needs=["xy", "sc_sg", "sc_memb", "sc_warp", "modelb_v2_repro",
               "lgb_repro", "f249_cols"],
        runner=EXP / "ablation_7a.py",
        args=["--profiles", "modelb_v1,modelb_v2_warpsg_rel"],
        note="profile modelb_v1(295列) vs modelb_v2_warpsg_rel(329列) の同一 GroupKFold 比較。"
             " 新規実装は不要だが ModelB 学習 6-12h x 2 本。",
    ),
    1: Stage(
        1, "step1_hmm_sgpass", "Step 1 = ⑦b HMM アンカー sg pass 追加 (329→368列)",
        heavy=True,
        needs=["xy", "sc_sg", "sc_memb", "sc_warp", "sc_hmm", "modelb_v2_repro",
               "hmm", "warp_ens", "lgb_repro"],
        runner=EXP / "step1_hmm_sgpass.py",
        note="hmm_sg 17列 + hmm_base_d 1列 + cross 対称/二原点不一致 21列 = +39。"
             " ★最重要特徴は abs(warp_sg - hmm_sg)。"
             " ★分散フロア(fold間 sd 1.57)のため単発 run で判断しないこと。",
    ),
    2: Stage(
        2, "gate_scheme2", "Step 3 Scheme2 側 = アンカー exp249 統一 + margin 緩和",
        heavy=False,
        needs=["targets", "oof", "lowo", "caches", "costs", "expected", "gatelib",
               "hmm", "warp", "warp_ens", "f249_oof"],
        runner=GATE_LAB,
        args=["--mode", "scheme2"],
        note="repro pack のみで完結。EXP2 golden 7.10173859007076 の 1e-5 再現ゲート必須。"
             " ★zscore_costs は全井プール正規化なので、候補を足すと既存候補の z も動く"
             " = 『HMM を足しただけ』の純粋 A/B にならない。margin 再スイープと併せて見ること。",
    ),
    3: Stage(
        3, "gate_pair", "Step 3 Pair 側 = 救済をアンカー強度と別軸にする",
        heavy=False,
        needs=["targets", "oof", "lowo", "caches", "costs", "expected", "gatelib",
               "hmm", "warp", "warp_ens", "f249_oof"],
        runner=GATE_LAB,
        args=["--mode", "pair"],
        note="EXP1 golden 6.9571191792834135 の 1e-5 再現ゲート必須。"
             " Pair は margin=gap=0 の実質 argmin なので閾値緩和では発火を戻せない。"
             " ★HMM は新 family (hmm_anchor) に置くこと — warp_anchor に入れると"
             " support_cost が HMM×WARP の不一致(相関0.259)を読めなくなる。",
    ),
}

ORDER = [2, 3, 0, 1]  # ★「安い順」= 設計書 §8 の順序ではなく、実行可能性で並べる
DESIGN_ORDER = [0, 1, 2, 3]  # 設計書 §8 の論理順序


# ---------------------------------------------------------------- reporting


def feasibility(st: Stage) -> tuple[str, list[str]]:
    """(status, blockers)"""
    blockers = []
    miss = missing(st.needs)
    if miss:
        blockers += [f"prereq欠落: {m.key} ({m.what}) → {m.howto}" for m in miss]
    if not st.runner_ok():
        blockers.append(
            f"runner 不在: {st.runner.name} (別エージェントが執筆中 / 未作成)")
    if not blockers:
        return "READY", []
    if any(b.startswith("prereq欠落") for b in blockers):
        return "BLOCKED", blockers
    return "NO_RUNNER", blockers


def print_plan(stages: list[Stage], allow_heavy: bool) -> None:
    print("=" * 78)
    print("exp262 run_all — 実行計画")
    print("=" * 78)
    print(f"repo      : {ROOT}")
    print(f"interp    : {PY}")
    print(f"numba env : {PY_NUMBA}  [{'ok' if PY_NUMBA.exists() else 'MISSING'}]"
          "   ← 249特徴生成専用 (py3.13 に numba は無い)")
    print(f"artifacts : {ART}")
    print()

    print("--- 前提 artifacts の実在 ---")
    for k, p in P.items():
        mark = "OK  " if p.ok() else "MISS"
        print(f"  [{mark}] {k:16s} {p.what}")
        if not p.ok():
            print(f"          → 先に: {p.howto}")
    print()

    print("--- stage 可否 (安い順) ---")
    for st in stages:
        status, blockers = feasibility(st)
        tier = "HEAVY" if st.heavy else "cheap"
        gate = ""
        if status == "READY" and st.heavy and not allow_heavy:
            gate = "  ※ --allow-heavy が必要"
        print(f"\n  stage {st.idx} [{tier}] {st.name}: {status}{gate}")
        print(f"    {st.desc}")
        if st.note:
            for line in st.note.split("\n"):
                print(f"    | {line.strip()}")
        if blockers:
            for b in blockers:
                print(f"    ✗ {b}")
        else:
            print(f"    $ {st.interp} {st.runner.name} {' '.join(st.args)}")
    print()
    print("--- 正直な現状評価 ---")
    for st in stages:
        status, _ = feasibility(st)
        verdict = {
            "READY": "実行できる",
            "NO_RUNNER": "前提は揃うが runner が未作成 — 実行できない",
            "BLOCKED": "前提が揃っていない — 実行できない",
        }[status]
        print(f"  stage {st.idx} ({st.name}): {verdict}")
    print("=" * 78)


# ---------------------------------------------------------------- run log


def append_log(rec: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    hist = []
    if RUN_LOG.exists():
        try:
            hist = json.loads(RUN_LOG.read_text())
            if not isinstance(hist, list):
                hist = [hist]
        except Exception:
            hist = []
    hist.append(rec)
    RUN_LOG.write_text(json.dumps(hist, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- execute


def run_stage(st: Stage, extra: list[str], allow_heavy: bool) -> dict:
    status, blockers = feasibility(st)
    t0 = time.time()
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stage": st.idx,
        "name": st.name,
        "heavy": st.heavy,
        "status": None,
        "blockers": blockers,
        "cmd": None,
        "returncode": None,
        "elapsed_sec": None,
    }
    if status != "READY":
        print(f"[stage {st.idx}] {status} — 実行しない")
        for b in blockers:
            print(f"    ✗ {b}")
        rec["status"] = status
        rec["elapsed_sec"] = round(time.time() - t0, 3)
        append_log(rec)
        return rec

    if st.heavy and not allow_heavy:
        print(f"[stage {st.idx}] HEAVY のため明示確認が必要です。"
              " --allow-heavy を付けて再実行してください。")
        print(f"    {st.note}")
        rec["status"] = "NEEDS_ALLOW_HEAVY"
        rec["elapsed_sec"] = round(time.time() - t0, 3)
        append_log(rec)
        return rec

    cmd = [str(st.interp), str(st.runner), *st.args, *extra]
    rec["cmd"] = cmd
    print(f"[stage {st.idx}] RUN: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(EXP))
    rec["returncode"] = proc.returncode
    rec["status"] = "OK" if proc.returncode == 0 else "FAILED"
    rec["elapsed_sec"] = round(time.time() - t0, 3)
    print(f"[stage {st.idx}] {rec['status']} ({rec['elapsed_sec']}s)")
    append_log(rec)
    return rec


# ---------------------------------------------------------------- alignment gate


def alignment_gate() -> dict:
    """arms.py があれば整列ゲート (arms.verify_alignment) を走らせる (任意)。

    arms.verify_alignment(strict=True) は行順・drift変換・既知RMSE の
    再現ゲートを内部で持つ。ここではその dict をそのまま run_log に残す。
    """
    if not (EXP / "arms.py").exists():
        return {"status": "SKIPPED", "reason": "arms.py が未作成"}
    sys.path.insert(0, str(EXP))
    try:
        import arms  # type: ignore

        rep = arms.verify_alignment(strict=True)
        out = {"status": "OK"}
        if isinstance(rep, dict):
            # 大きすぎる配列は落として要約だけ残す
            out.update({k: v for k, v in rep.items()
                        if isinstance(v, (int, float, str, bool, list, dict))})
        return out
    except Exception as e:  # pragma: no cover
        return {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="exp262 実行オーケストレータ (設計書 §8)")
    ap.add_argument("--stage", default="all",
                    choices=["0", "1", "2", "3", "all"],
                    help="実行する段。all は『安い順』で実行可能なものを回す")
    ap.add_argument("--dry-run", action="store_true",
                    help="実行計画と可否だけ表示して終了")
    ap.add_argument("--allow-heavy", action="store_true",
                    help="stage 0/1 (重い段) の実行を明示的に許可")
    ap.add_argument("--design-order", action="store_true",
                    help="--stage all で設計書 §8 の順序(0,1,2,3)を使う。既定は安い順(2,3,0,1)")
    ap.add_argument("--check-alignment", action="store_true",
                    help="arms.load_aligned() の整列ゲートを走らせる")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="以降を runner にそのまま渡す")
    a = ap.parse_args(argv)

    ART.mkdir(parents=True, exist_ok=True)

    if a.stage == "all":
        order = DESIGN_ORDER if a.design_order else ORDER
        stages = [STAGES[i] for i in order]
    else:
        stages = [STAGES[int(a.stage)]]

    if a.dry_run:
        print_plan(stages, a.allow_heavy)
        append_log({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stage": a.stage,
            "name": "dry-run",
            "status": "DRY_RUN",
            "feasibility": {st.name: feasibility(st)[0] for st in stages},
        })
        return 0

    if a.check_alignment:
        g = alignment_gate()
        print(f"[alignment] {g}")
        append_log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "stage": "-", "name": "alignment_gate", **g})

    t0 = time.time()
    results = []
    for st in stages:
        results.append(run_stage(st, a.extra, a.allow_heavy))

    print("\n=== summary ===")
    for r in results:
        el = r["elapsed_sec"]
        print(f"  stage {r['stage']:>3} {r['name']:20s} {r['status']:18s} {el:>8.1f}s")
    print(f"  total {time.time() - t0:.1f}s   log: {RUN_LOG}")

    return 0 if all(r["status"] in ("OK", "DRY_RUN") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

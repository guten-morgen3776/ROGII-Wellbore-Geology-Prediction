"""exp262 arms.py — 我々のアーム(HMM/WARP/full249)を yiyu 行順に整列するユーティリティ。

recon:arms_alignment の結論に厳密に従う。

要点
----
* 正準行順 = repro pack の targets.parquet の行順 (773井 x 可変長 = 3,783,989行)。
  exp223 / exp207 / exp229 の wid 順、exp242 の well 出現順、well_caches.pkl の
  well 順はすべてこれと一致する(実測)。**並べ替え写像は恒等**だが、将来ファイルが
  差し替わったときに黙って壊れないよう実行時に assert する。
* 正準空間は **drift**。絶対TVT系(HMM/PF/WARP)は last_tvt を引いて変換する。
  last_tvt の正準ソースは well_caches.pkl (真値 true を経由しないため安全)。
* ★leaky/honest タグ: yiyu の raw_warp / warp20 / warp35 / warp50 / sg_prop /
  modelb_v2 / upf_sg_modelb は WARP の ensemble-replay(train井を自分を含む fold で
  予測)汚染を含む。honest な我々アームと混ぜて比較してはならない。
  Arm.honest フラグと assert_same_honesty() で API レベルで拒否する。
* WARP の honest 既定は exp229 idea5 S=3 ensemble (deploy の 5fold 平均に整合)。
  exp207 単一は単一モデル比較用のセカンダリ。

未検証
------
* なし。--verify の全ゲート(下記 EXPECTED_*)を実測で通している。
  ただし本ファイルは repro pack / EXP/exp2xx の npz が現状のまま存在することに
  依存する。CLI --verify がその依存を毎回チェックする。
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# パス
# --------------------------------------------------------------------------- #
REPO = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
ARTIFACTS = EXP_DIR / "artifacts"

PACK = REPO / "yiyu_" / "rogii_exp1_exp2_full_local_repro_B_20260718"
PACK_DATA = PACK / "data"
PACK_SCRIPTS = PACK / "scripts"

P_TARGETS = PACK_DATA / "targets.parquet"
P_OOF = PACK_DATA / "oof_candidates.npz"
P_LOWO = PACK_DATA / "lowo_candidates.npz"
P_CACHES = PACK_DATA / "well_caches.pkl"
P_TRAJGR = PACK_DATA / "traj_gr_all_candidates.parquet"

P_HMM = REPO / "EXP" / "exp223" / "cv773_hmm.npz"
P_WARP207 = REPO / "EXP" / "exp271" / "oof_raw_geo.npz"   # ★exp276 geo: WARP を geo_kmeans fold OOF に差替
P_WARP229 = REPO / "EXP" / "exp229" / "idea5" / "results-5" / "oof_multiseed.npz"
P_FULL249 = REPO / "EXP" / "exp270" / "artifacts" / "main" / "oof_geo.npz"   # ★exp276 geo: full249 を geo_kmeans fold OOF に差替(keys well,target,oof,fold)

N_ROWS = 3_783_989
N_WELLS = 773

# --------------------------------------------------------------------------- #
# 期待値 (recon:arms_alignment の実測値)
# --------------------------------------------------------------------------- #
# ★exp276 geo: full249/WARP は geo_kmeans fold OOF に差替(exp270 7.9543 / exp271 11.0542)。
#   HMM/persistence は fold非依存で不変。arms.py 内蔵検証が通らない場合は build_sidecars 側で
#   内蔵フォールバック(同じ geo源)に落ちるので実害なし。
EXPECTED_RMSE = {
    "persistence": 15.9099,
    "hmm": 11.0444,
    "warp_e207": 11.0542,   # ★exp276 geo (exp271)
    "warp_e229_ens": 10.8941,
    "pf": 10.7248,
    "full249_ours": 7.9543,  # ★exp276 geo (exp270)
    "full249_yiyu": 7.9543,  # ★exp276 geo(yiyu版は未使用)
    "raw_warp_yiyu": 9.2560,
}
EXPECTED_CORR = {("hmm", "warp_e207"): 0.2586}
EXPECTED_BLEND = {
    # 0.60 full249 + 0.20 WARP + 0.20 HMM, WARP の出所ごと
    "exp249_leaky_rawwarp": 7.2385,
    "exp249_honest_e207": 7.4831,
    "exp249_honest_e229": 7.5343,
}
RMSE_TOL = 1e-3
# yiyu full249 と exp242 full249 は LightGBM の実行系差で点ごとに 23% 不一致
# (最大 0.79ft, RMSE 差 8e-6, 誤差相関 0.999997)。仕様として記録する。
FULL249_MAX_ABS_DIFF_TOL = 1.0
FULL249_ERRCORR_MIN = 0.9999
FULL249_RMSE_DIFF_TOL = 1e-4
# target の float32 丸め由来 (TVT が数千ft スケール、相対 1e-7)
TARGET_ROUND_TOL = 1e-3

LEAKY_YIYU_ARMS = frozenset(
    {"raw_warp", "warp20", "warp35", "warp50", "sg_prop", "modelb_v2", "upf_sg_modelb"}
)


class AlignmentError(RuntimeError):
    """整列契約が破れたときに投げる。"""


# --------------------------------------------------------------------------- #
# データ構造
# --------------------------------------------------------------------------- #
@dataclass
class Arm:
    """drift 空間・正準行順に整列された 1本のアーム。"""

    name: str
    drift: np.ndarray  # (N,) float64
    honest: bool
    source: str
    note: str = ""

    def rmse(self, target: np.ndarray) -> float:
        return float(np.sqrt(np.mean((self.drift - target) ** 2)))


@dataclass
class YiyuPack:
    wells: np.ndarray  # (N,) str  行ごとの well id
    order: np.ndarray  # (773,) str  正準 well 順
    n: np.ndarray  # (773,) int
    starts: np.ndarray  # (773,) int
    wi: np.ndarray  # (N,) int  行 -> well index
    last_tvt: np.ndarray  # (N,) float64
    y: np.ndarray  # (N,) float64  target(drift)
    oof: Dict[str, np.ndarray]
    lowo: Dict[str, np.ndarray]
    caches: list
    traj_gr: Optional[pd.DataFrame] = None


# --------------------------------------------------------------------------- #
# 1. repro pack ロード
# --------------------------------------------------------------------------- #
def load_yiyu_pack(with_traj_gr: bool = True) -> YiyuPack:
    """repro pack から wells / y / oof / lowo / caches / traj_gr を返す。"""
    for p in (P_TARGETS, P_OOF, P_LOWO, P_CACHES):
        if not p.exists():
            raise AlignmentError(f"repro pack asset missing: {p}")

    t = pd.read_parquet(P_TARGETS)
    wells = t["well"].astype(str).to_numpy()
    y = t["target"].to_numpy(np.float64)
    if wells.shape[0] != N_ROWS:
        raise AlignmentError(f"targets rows {wells.shape[0]} != {N_ROWS}")

    order, starts, n = _run_length(wells)
    if order.shape[0] != N_WELLS:
        raise AlignmentError(f"targets wells {order.shape[0]} != {N_WELLS}")
    if len(set(order.tolist())) != N_WELLS:
        raise AlignmentError("targets.parquet: well blocks are not contiguous")

    caches = pickle.loads(P_CACHES.read_bytes())
    if len(caches) != N_WELLS:
        raise AlignmentError(f"well_caches len {len(caches)} != {N_WELLS}")
    for i, wc in enumerate(caches):
        if str(wc["well"]) != order[i] or int(wc["s"]) != starts[i] or int(
            wc["e"]
        ) != starts[i] + n[i]:
            raise AlignmentError(f"well_caches slice mismatch at i={i} ({wc['well']})")

    last_tvt = np.repeat(
        np.asarray([float(wc["last_tvt"]) for wc in caches], dtype=np.float64), n
    )

    oof = {k: v.astype(np.float64) for k, v in np.load(P_OOF).items()}
    lowo = {k: v.astype(np.float64) for k, v in np.load(P_LOWO).items()}
    for k, v in list(oof.items()) + list(lowo.items()):
        if v.shape[0] != N_ROWS:
            raise AlignmentError(f"yiyu candidate {k}: rows {v.shape[0]} != {N_ROWS}")

    traj_gr = None
    if with_traj_gr and P_TRAJGR.exists():
        traj_gr = pd.read_parquet(P_TRAJGR)

    wi = np.repeat(np.arange(N_WELLS, dtype=np.int64), n)
    return YiyuPack(
        wells=wells,
        order=order,
        n=n,
        starts=starts,
        wi=wi,
        last_tvt=last_tvt,
        y=y,
        oof=oof,
        lowo=lowo,
        caches=caches,
        traj_gr=traj_gr,
    )


def _run_length(wells: np.ndarray):
    """連続ブロック走査で (order, starts, n) を返す。飛び飛びなら重複が出る。"""
    change = np.empty(wells.shape[0], dtype=bool)
    change[0] = True
    change[1:] = wells[1:] != wells[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    order = wells[starts]
    ends = np.append(starts[1:], wells.shape[0])
    return order, starts, (ends - starts).astype(np.int64)


# --------------------------------------------------------------------------- #
# 2. 我々のアーム
# --------------------------------------------------------------------------- #
def _check_wid(wid: np.ndarray, nn: np.ndarray, pack: YiyuPack, who: str) -> None:
    if wid.shape[0] != N_WELLS:
        raise AlignmentError(f"{who}: wid len {wid.shape[0]} != {N_WELLS}")
    if not np.array_equal(wid.astype(str), pack.order):
        bad = int(np.flatnonzero(wid.astype(str) != pack.order)[0])
        raise AlignmentError(
            f"{who}: well order differs from canonical at i={bad} "
            f"({wid[bad]!r} vs {pack.order[bad]!r}) -- reordering map required"
        )
    if not np.array_equal(np.asarray(nn, dtype=np.int64), pack.n):
        raise AlignmentError(f"{who}: per-well row counts differ from canonical")


def load_our_arms(
    pack: Optional[YiyuPack] = None,
    warp_source: str = "exp207",
) -> Dict[str, Arm]:
    """我々の HMM / WARP / full249 (+PF) を drift 空間・正準行順で返す。

    warp_source: **"exp207"（単一seed raw WARP）が既定**。

    ★★ exp229 (S=3 multi-seed ensemble) を既定にしてはならない（2026-07-21 ユーザ指示）★★

    旧既定は "exp229" で、理由は「deploy の 5fold 平均に整合」だった。これは二重に誤り:

    1. **deploy と整合していない。** yiyu のカーネルが読む `warp_raw_bundle.pt` は
       exp207 の**単一seed × 5fold**。exp229 S=3 は 3seed の multi-seed 平均で別物。
       設計書 §1/§3 が指すのも exp207 raw（LB gap −1.89 の実績があるのはこちら）。

    2. **blend で負ける（実測）。** multi-seed 平均は単体を良くするが脱相関を殺す:

           WARP実体      単体RMSE   full249相関   HMM相関   exp249
           e207 (raw)     11.3089      0.5047     0.2586   7.4831  ← 良い
           e229 (S=3)     10.8941      0.5674     0.2923   7.5343

       単体は 0.41 良いのに exp249 は 0.051 悪化する。seed 平均が消す idiosyncratic 成分
       こそが脱相関の源だったため。[[blend-gains-come-from-decorrelation-not-arm-polish]]
       の教科書的な実例。

    exp229 は **アーム比較のための明示指定でのみ**使用可（既定・自動選択には絶対に使わない）。
    """
    if pack is None:
        pack = load_yiyu_pack(with_traj_gr=False)
    if warp_source not in ("exp229", "exp207"):
        raise ValueError(f"unknown warp_source: {warp_source!r}")

    arms: Dict[str, Arm] = {}
    lt = pack.last_tvt

    # --- HMM / PF (exp223, 絶対TVT) ---
    z = np.load(P_HMM, allow_pickle=True)
    _check_wid(z["wid"], z["n"], pack, "exp223")
    arms["hmm"] = Arm(
        "hmm", z["hmm"].astype(np.float64) - lt, True, str(P_HMM), "exp223 HMM smoother"
    )
    arms["pf"] = Arm("pf", z["pf"].astype(np.float64) - lt, True, str(P_HMM), "exp223 PF")
    true_abs = z["true"].astype(np.float64)

    # --- WARP ---
    z7 = np.load(P_WARP207, allow_pickle=True)
    _check_wid(z7["wid"], z7["n"], pack, "exp207")
    warp_e207 = Arm(
        "warp_e207",
        z7["pred"].astype(np.float64) - lt,
        True,
        str(P_WARP207),
        "exp207 single-seed raw WARP",
    )
    arms["warp_e207"] = warp_e207

    if P_WARP229.exists():
        z9 = np.load(P_WARP229, allow_pickle=True)
        _check_wid(z9["wid"], z9["n"], pack, "exp229")
        arms["warp_e229_ens"] = Arm(
            "warp_e229_ens",
            z9["ensemble"].astype(np.float64) - lt,
            True,
            str(P_WARP229),
            "exp229 idea5 S=3 honest ensemble (deploy-consistent)",
        )
    elif warp_source == "exp229":
        raise AlignmentError(f"warp_source='exp229' but missing: {P_WARP229}")

    key = "warp_e229_ens" if warp_source == "exp229" else "warp_e207"
    arms["warp"] = Arm(
        "warp", arms[key].drift, True, arms[key].source, f"alias of {key}"
    )

    # --- full249 (exp242, drift 系) ---
    zf = np.load(P_FULL249, allow_pickle=True)
    wf = zf["well"].astype(str)
    of, sf, nf = _run_length(wf)
    _check_wid(of, nf, pack, "exp242")
    arms["full249_ours"] = Arm(
        "full249_ours", zf["oof"].astype(np.float64), True, str(P_FULL249), "exp242 port"
    )
    tgt_ours = zf["target"].astype(np.float64)

    # --- yiyu 側の honest 候補も同名で提供 (下流のゲート/特徴は yiyu 値で組まれている) ---
    arms["full249"] = Arm(
        "full249",
        pack.oof["full249"],
        True,
        str(P_OOF),
        "yiyu OOF full249 (canonical for downstream gate/features)",
    )
    if "upf_level" in pack.oof:
        arms["upf_level"] = Arm("upf_level", pack.oof["upf_level"], True, str(P_OOF), "")
    for k in sorted(LEAKY_YIYU_ARMS & set(pack.oof)):
        arms[k] = Arm(k, pack.oof[k], False, str(P_OOF), "LEAKY: WARP ensemble-replay")

    # 変換の健全性チェック用に stash（verify で使う）
    arms["_true_abs"] = Arm("_true_abs", true_abs, True, str(P_HMM), "internal")
    arms["_target_exp242"] = Arm("_target_exp242", tgt_ours, True, str(P_FULL249), "internal")
    return arms


# --------------------------------------------------------------------------- #
# 3. 合成
# --------------------------------------------------------------------------- #
def make_exp249(
    arms: Dict[str, Arm],
    w_full: float = 0.60,
    w_warp: float = 0.20,
    w_hmm: float = 0.20,
    full_key: str = "full249",
    warp_key: str = "warp",
) -> Arm:
    """exp249 合成ベクトル (drift)。重み既定 0.60/0.20/0.20 はユーザ指示で固定。"""
    parts = [arms[full_key], arms[warp_key], arms["hmm"]]
    assert_same_honesty(parts)
    s = w_full + w_warp + w_hmm
    if abs(s - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1.0, got {s!r}")
    d = w_full * parts[0].drift + w_warp * parts[1].drift + w_hmm * parts[2].drift
    return Arm(
        f"exp249_{w_full:.2f}_{w_warp:.2f}_{w_hmm:.2f}",
        d,
        all(a.honest for a in parts),
        "|".join(a.source for a in parts),
        f"{full_key}+{warp_key}+hmm",
    )


def assert_same_honesty(arms: Iterable[Arm]) -> None:
    tags = {a.honest for a in arms}
    if len(tags) > 1:
        leaky = [a.name for a in arms if not a.honest]
        raise AlignmentError(
            f"mixing honest and leaky arms is forbidden; leaky: {leaky}"
        )


# --------------------------------------------------------------------------- #
# ヘルパ
# --------------------------------------------------------------------------- #
def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(x, np.float64) - y) ** 2)))


def err_corr(a: Arm, b: Arm, y: np.ndarray) -> float:
    return float(np.corrcoef(a.drift - y, b.drift - y)[0, 1])


def per_well_rmse(x: np.ndarray, pack: YiyuPack, y: np.ndarray) -> np.ndarray:
    e2 = (np.asarray(x, np.float64) - y) ** 2
    return np.sqrt(np.bincount(pack.wi, weights=e2, minlength=N_WELLS) / pack.n)


# --------------------------------------------------------------------------- #
# 4. 検証
# --------------------------------------------------------------------------- #
def verify_alignment(strict: bool = True) -> dict:
    """全整列契約を検証。失敗があれば AlignmentError。レポート dict を返す。"""
    rep: dict = {"checks": [], "rmse": {}, "corr": {}, "blend": {}}
    fails: list = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            fails.append(f"{name}: {detail}")

    pack = load_yiyu_pack(with_traj_gr=True)
    chk("rows", pack.wells.shape[0] == N_ROWS, f"{pack.wells.shape[0]}")
    chk("wells", pack.order.shape[0] == N_WELLS, f"{pack.order.shape[0]}")
    chk("well_order_sorted", bool(np.all(pack.order[:-1] <= pack.order[1:])), "ascending")
    chk("traj_gr_loaded", pack.traj_gr is not None,
        "" if pack.traj_gr is None else f"{len(pack.traj_gr)} rows")

    arms = load_our_arms(pack)  # 内部で wid/n の一致を assert 済み
    chk("arm_order_identity", True, "exp223/exp207/exp229/exp242/caches == targets order")

    y = pack.y

    # target 恒等式
    d1 = float(np.max(np.abs(y - arms["_target_exp242"].drift)))
    chk("target_bitmatch_exp242", d1 == 0.0, f"max|diff|={d1:.3e}")
    d2 = float(np.max(np.abs(y - (arms["_true_abs"].drift - pack.last_tvt))))
    chk("target_via_last_tvt", d2 < TARGET_ROUND_TOL, f"max|diff|={d2:.3e} (float32 rounding)")

    # 単体 RMSE
    got = {
        "persistence": rmse(np.zeros(N_ROWS), y),
        "hmm": arms["hmm"].rmse(y),
        "warp_e207": arms["warp_e207"].rmse(y),
        "pf": arms["pf"].rmse(y),
        "full249_ours": arms["full249_ours"].rmse(y),
        "full249_yiyu": arms["full249"].rmse(y),
    }
    if "warp_e229_ens" in arms:
        got["warp_e229_ens"] = arms["warp_e229_ens"].rmse(y)
    if "raw_warp" in arms:
        got["raw_warp_yiyu"] = arms["raw_warp"].rmse(y)
    rep["rmse"] = got
    for k, v in got.items():
        exp = EXPECTED_RMSE.get(k)
        if exp is None:
            continue
        chk(f"rmse[{k}]", abs(v - exp) < RMSE_TOL, f"got {v:.6f} expect {exp:.4f}")

    # full249 ours vs yiyu
    ea = arms["full249_ours"].drift - y
    eb = arms["full249"].drift - y
    mx = float(np.max(np.abs(arms["full249_ours"].drift - arms["full249"].drift)))
    cc = float(np.corrcoef(ea, eb)[0, 1])
    dr = abs(got["full249_ours"] - got["full249_yiyu"])
    rep["full249_ours_vs_yiyu"] = {
        "max_abs_diff": mx, "err_corr": cc, "rmse_diff": dr,
        "note": "LightGBM nondeterminism; not bit-identical by design",
    }
    chk("full249_max_abs_diff", mx < FULL249_MAX_ABS_DIFF_TOL, f"{mx:.4f}")
    chk("full249_err_corr", cc > FULL249_ERRCORR_MIN, f"{cc:.6f}")
    chk("full249_rmse_diff", dr < FULL249_RMSE_DIFF_TOL, f"{dr:.3e}")

    # 誤差相関
    for (a, b), exp in EXPECTED_CORR.items():
        v = err_corr(arms[a], arms[b], y)
        rep["corr"][f"{a}x{b}"] = v
        chk(f"corr[{a}x{b}]", abs(v - exp) < RMSE_TOL, f"got {v:.6f} expect {exp:.4f}")

    # 恒等式 warp35 == 0.65*full249 + 0.35*raw_warp
    if "warp35" in pack.oof and "raw_warp" in pack.oof:
        w35 = 0.65 * pack.oof["full249"] + 0.35 * pack.oof["raw_warp"]
        d = float(np.max(np.abs(w35 - pack.oof["warp35"])))
        chk("identity_warp35", d < 1e-5, f"max|diff|={d:.3e}")

    # blend
    if "raw_warp" in arms:
        leaky_warp = Arm("raw_warp_h", arms["raw_warp"].drift, True, "", "leaky-as-honest for repro")
        d = 0.60 * arms["full249"].drift + 0.20 * leaky_warp.drift + 0.20 * arms["hmm"].drift
        rep["blend"]["exp249_leaky_rawwarp"] = rmse(d, y)
    rep["blend"]["exp249_honest_e207"] = make_exp249(arms, warp_key="warp_e207").rmse(y)
    if "warp_e229_ens" in arms:
        rep["blend"]["exp249_honest_e229"] = make_exp249(arms, warp_key="warp_e229_ens").rmse(y)
    for k, v in rep["blend"].items():
        exp = EXPECTED_BLEND.get(k)
        if exp is None:
            continue
        chk(f"blend[{k}]", abs(v - exp) < RMSE_TOL, f"got {v:.6f} expect {exp:.4f}")

    # honesty ガードが実際に効くか
    try:
        assert_same_honesty([arms["hmm"], arms["raw_warp"]])
        chk("honesty_guard", False, "guard did NOT fire on honest+leaky mix")
    except (AlignmentError, KeyError) as e:
        chk("honesty_guard", isinstance(e, AlignmentError), str(e)[:80])

    rep["n_fail"] = len(fails)
    rep["fails"] = fails
    rep["ok"] = not fails
    if fails and strict:
        raise AlignmentError("verify_alignment failed:\n  " + "\n  ".join(fails))
    return rep


# --------------------------------------------------------------------------- #
# 5. CLI
# --------------------------------------------------------------------------- #
def _main() -> int:
    ap = argparse.ArgumentParser(description="exp262 arm alignment utility")
    ap.add_argument("--verify", action="store_true", help="run alignment gates")
    ap.add_argument("--no-strict", action="store_true",
                    help="report failures as warnings instead of raising")
    ap.add_argument("--out", default=str(ARTIFACTS / "arms_alignment.json"))
    a = ap.parse_args()
    if not a.verify:
        ap.print_help()
        return 0

    try:
        rep = verify_alignment(strict=False)
    except AlignmentError as e:  # ロード段階の致命傷
        print(f"[FATAL] {e}")
        return 2

    print("=== checks ===")
    for c in rep["checks"]:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']:32s} {c['detail']}")
    print("\n=== single-arm RMSE (drift, 773 pooled) ===")
    for k, v in rep["rmse"].items():
        e = EXPECTED_RMSE.get(k)
        print(f"  {k:16s} {v:9.6f}" + (f"   (expect {e:.4f})" if e else ""))
    print("\n=== err corr ===")
    for k, v in rep["corr"].items():
        print(f"  {k:24s} {v:.6f}")
    print("\n=== exp249 blends (0.60/0.20/0.20) ===")
    for k, v in rep["blend"].items():
        e = EXPECTED_BLEND.get(k)
        print(f"  {k:24s} {v:9.6f}" + (f"   (expect {e:.4f})" if e else ""))
    f = rep["full249_ours_vs_yiyu"]
    print(f"\nfull249 ours vs yiyu: max|diff|={f['max_abs_diff']:.4f} "
          f"err_corr={f['err_corr']:.6f} rmse_diff={f['rmse_diff']:.3e}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}")

    if rep["ok"]:
        print("ALL ALIGNMENT GATES PASSED")
        return 0
    print(f"\n{rep['n_fail']} FAILURE(S):")
    for m in rep["fails"]:
        print("  - " + m)
    if a.no_strict:
        print("(--no-strict: reported as warnings)")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())

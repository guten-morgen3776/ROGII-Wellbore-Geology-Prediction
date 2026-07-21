#!/usr/bin/env python3
"""exp262 gate_lab — ⑨ゲート土台の差し替え実験室 (設計書 §4 Step3 / §5)。

repro pack (rogii_exp1_exp2_full_local_repro_B_20260718) のゲート実装をそのまま呼び出し、
アンカー(ゲート土台)を差し替えたときの挙動を A/B する。

モード
  --repro        : EXP1 / EXP2 を再現し expected_metrics.json と 1e-5 で一致検証（再現ゲート）
  --anchor-swap  : アンカー = full249 / warp20 / warp35 / warp50 / exp249(我々の合成) の A/B
                   PairGate(LOOSE_PAIR) と Scheme2(STRICT) の両方
  --margin-sweep : Scheme2 の margin を 0.0〜1.5 で振り、発火数と RMSE の曲線
  --rescue       : (a) exp168型 不一致検知による強制救済 / (b) exp221型 崩壊井だけ別ルール
  --all          : 上記すべて

出力: EXP/exp262/artifacts/gate_lab/ 配下に *.json / *.csv / *.png

★重要な設計上の注意（recon で確定した事実）
 1. S.zscore_costs は **全井プール** 正規化（per-well ではない）。候補プールを変えると
    既存候補の z も動くので、「アンカーだけ差し替えた」純粋 A/B にはならない。
    margin の実効的厳しさが変わる点に注意（--margin-sweep はこれを可視化するためにある）。
 2. traj_gr_all_candidates.parquet に無いアンカー(exp249 等)は well_caches から
    trajectory_cost / datum_cost を新規計算する。npz は float32 なので再計算値は
    parquet 版と ~3e-7 ズレる。--repro だけは必ず parquet 側キーのみを使う。
 3. yiyu の raw_warp / warp20/35/50 / modelb_v2 / sg_prop / upf_sg_modelb は
    **leaky (ensemble-replay)** な WARP を含む。我々の honest WARP と混ぜて比較すると
    HMM/exp249 が構造的に不利になる。そのため exp249 は
      exp249_leaky (raw_warp 使用 / warp35 と同じ土俵)
      exp249_honest(exp229 S=3 ens 使用)
    の 2 本を用意し、既定の A/B 比較は **exp249_leaky vs warp35**（土俵を揃える）で行う。
    honest 値は参考として同じ表に leak 印付きで併記する。

実行確認済み: --repro / --anchor-swap / --margin-sweep / --rescue の 4 モードすべて
  (~/.pyenv/versions/3.13.0/bin/python3, 773井フル)。--repro は ALL CHECKS PASSED。

未検証 / 注意:
  - arms.py（他エージェント作成中）は使っていない。アームは本ファイル内の
    load_our_arms() で直接ロードしている。common.setup_japanese_font は実在を確認し使用済み。
  - --repro の「REFERENCE PRED CHECK」(reference_outputs/*.npy との突合せ) は
    本ファイルには移植していない。必要なら pack 側の reproduce_exp1_exp2.py を使うこと。
  - ★--rescue の結果は「しきい値に内点最適が無い」= 全井救済(th=0)が最良、という
    形になった。これは救済が崩壊井を選べているのではなく、単に modelb_v2 へ
    近づいているだけであることを意味する。解釈時は必ず th=inf(救済なし) と
    th=0(全井) の両端を見ること。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PACK = REPO / "yiyu_" / "rogii_exp1_exp2_full_local_repro_B_20260718"
DATA = PACK / "data"
ART = HERE / "artifacts" / "gate_lab"

sys.path.insert(0, str(PACK / "scripts"))
sys.path.insert(0, str(HERE))
import scheme2_candidate_pool_experiments_20260716 as S  # noqa: E402

ARM_HMM = REPO / "EXP" / "exp223" / "cv773_hmm.npz"
ARM_WARP = REPO / "EXP" / "exp207" / "oof_raw.npz"
ARM_WARP_ENS = REPO / "EXP" / "exp229" / "idea5" / "results-5" / "oof_multiseed.npz"
ARM_F249 = REPO / "EXP" / "exp242" / "artifacts" / "full" / "oof_full249.npz"

LOOSE_PAIR = S.GateParams(
    alpha=1.0, cap=12.0, margin=0.0, gap=0.0, req_wins=1, w_traj=0.5, w_gr=1.0, w_support=0.2
)
SCHEME2 = S.GateParams(**S.SCHEME2_EXACT)

# exp249 の重み配分は据置（ユーザ指示・スコープ外）
EXP249_W = (0.60, 0.20, 0.20)  # full249 / WARP / HMM


# ---------------------------------------------------------------- font
def setup_font():
    try:
        from common import setup_japanese_font  # type: ignore

        setup_japanese_font()
        return
    except Exception:
        pass
    import matplotlib
    from matplotlib import font_manager

    for p in [
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages" / "japanize_matplotlib" / "fonts" / "ipaexg.ttf",
        Path.home() / ".pyenv/versions/3.13.0/lib/python3.13/site-packages/japanize_matplotlib/fonts/ipaexg.ttf",
        Path.home() / ".pyenv/versions/3.12.8/lib/python3.12/site-packages/japanize_matplotlib/fonts/ipaexg.ttf",
    ]:
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            matplotlib.rcParams["font.family"] = "IPAexGothic"
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- data
class Pack:
    def __init__(self):
        t = pd.read_parquet(DATA / "targets.parquet")
        self.wells = t["well"].astype(str).to_numpy()
        self.y = t["target"].to_numpy(np.float64)
        self.oof = {k: v.astype(np.float64) for k, v in np.load(DATA / "oof_candidates.npz").items()}
        self.lowo = {k: v.astype(np.float64) for k, v in np.load(DATA / "lowo_candidates.npz").items()}
        self.caches = pickle.loads((DATA / "well_caches.pkl").read_bytes())
        self.traj_gr = pd.read_parquet(DATA / "traj_gr_all_candidates.parquet")
        self.expected = json.loads((DATA / "expected_metrics.json").read_text())
        self.slices = list(S.well_slices(self.wells))
        self._check()
        self.last_tvt = self._last_tvt()
        self.full_lowo_rmse = {
            wid: float(np.sqrt(np.mean((self.lowo["full249"][s:e] - self.y[s:e]) ** 2)))
            for wid, s, e in self.slices
        }

    def _check(self):
        exp = self.expected
        assert len(self.wells) == exp["n_rows"], "row count mismatch"
        assert len(self.caches) == exp["n_wells"], "well count mismatch"
        assert len(self.slices) == exp["n_wells"], "slice count mismatch"
        for i, (wid, s, e) in enumerate(self.slices):
            wc = self.caches[i]
            assert wc["well"] == wid and wc["s"] == s and wc["e"] == e, "row-order contract broken"

    def _last_tvt(self):
        out = np.empty(len(self.wells), dtype=np.float64)
        for wc in self.caches:
            out[wc["s"]: wc["e"]] = wc["last_tvt"]
        return out


def load_our_arms(pk: Pack) -> dict[str, np.ndarray]:
    """我々のアームを drift 空間・yiyu 行順に揃えて返す（行順ゲート付き）。"""
    order = np.array([w for w, _, _ in pk.slices])
    arms: dict[str, np.ndarray] = {}

    hmm = np.load(ARM_HMM)
    assert np.array_equal(hmm["wid"].astype(str), order), "exp223 wid order != targets order"
    arms["hmm"] = hmm["hmm"].astype(np.float64) - pk.last_tvt
    arms["pf"] = hmm["pf"].astype(np.float64) - pk.last_tvt

    wp = np.load(ARM_WARP)
    assert np.array_equal(wp["wid"].astype(str), order), "exp207 wid order != targets order"
    arms["warp_honest"] = wp["pred"].astype(np.float64) - pk.last_tvt

    if ARM_WARP_ENS.exists():
        ens = np.load(ARM_WARP_ENS)
        if "ensemble" in ens:
            arms["warp_honest_ens"] = ens["ensemble"].astype(np.float64) - pk.last_tvt

    f = np.load(ARM_F249, allow_pickle=True)
    assert np.array_equal(
        pd.Series(f["well"].astype(str)).drop_duplicates().to_numpy(), order
    ), "exp242 well order != targets order"
    arms["full249_ours"] = f["oof"].astype(np.float64)
    return arms


def build_anchors(pk: Pack, arms: dict[str, np.ndarray]) -> dict[str, dict]:
    """アンカー候補: name -> dict(vec, key(parquet key or None), family, honest)"""
    w0, w1, w2 = EXP249_W
    f249 = pk.oof["full249"]
    exp249_leaky = w0 * f249 + w1 * pk.oof["raw_warp"] + w2 * arms["hmm"]
    # ★既定は exp207 raw。exp229(S=3 ens)は脱相関を殺し blend で負けるため既定にしない
    warp_h = arms["warp_honest"]
    exp249_honest = w0 * f249 + w1 * warp_h + w2 * arms["hmm"]
    return {
        "full249": dict(vec=f249, key="full249_oof", family="gbdt_anchor", honest=True),
        "warp20": dict(vec=pk.oof["warp20"], key="warp20_oof", family="warp_anchor", honest=False),
        "warp35": dict(vec=pk.oof["warp35"], key="warp35_oof", family="warp_anchor", honest=False),
        "warp50": dict(vec=pk.oof["warp50"], key="warp50_oof", family="warp_anchor", honest=False),
        "exp249_leaky": dict(vec=exp249_leaky, key=None, family="blend_anchor", honest=False),
        "exp249_honest": dict(vec=exp249_honest, key=None, family="blend_anchor", honest=True),
        "hmm_raw": dict(vec=arms["hmm"], key=None, family="hmm_anchor", honest=True),
    }


# ---------------------------------------------------------------- cost assembly
def subset_costs(traj_gr: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    parts = []
    for logical, key in mapping.items():
        sub = traj_gr.loc[traj_gr["candidate"] == key, ["well", "traj_cost", "gr_cost"]].copy()
        if len(sub) == 0:
            raise RuntimeError(f"missing traj_gr candidate key={key}")
        sub["candidate"] = logical
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def base_costs_for_pool(pk: Pack, pool: dict[str, dict], cache: dict) -> pd.DataFrame:
    """pool = {logical: dict(vec, key, family)}。key があれば parquet、無ければ新規計算。"""
    mapping = {k: v["key"] for k, v in pool.items() if v.get("key")}
    missing = {k: v["vec"] for k, v in pool.items() if not v.get("key")}
    parts = []
    if mapping:
        parts.append(subset_costs(pk.traj_gr, mapping))
    for name, vec in missing.items():
        ck = f"__computed__{name}"
        if ck not in cache:
            cache[ck] = S.compute_traj_gr(pk.caches, {name: vec})
        parts.append(cache[ck])
    return pd.concat(parts, ignore_index=True)


def run_gate(pk: Pack, pool: dict[str, dict], anchor: str, params: S.GateParams,
             cache: dict, tag: str, ref_name: str | None = None) -> tuple[dict, np.ndarray, pd.DataFrame]:
    order = tuple(pool.keys())
    cands = {k: v["vec"] for k, v in pool.items()}
    fams = {k: v["family"] for k, v in pool.items()}
    t0 = time.time()
    costs = S.add_support(base_costs_for_pool(pk, pool, cache), cands, fams, order, pk.caches)
    pred, diag = S.conservative_candidate_gate(
        pk.wells, cands, costs, families=fams, anchor_name=anchor,
        candidate_order=order, params=params,
    )
    met = S.diagnose(pk.wells, pk.y, pred)
    ref = cands[ref_name or anchor]
    _, buck = S.bucket_report(pk.wells, pk.y, ref, pred, pk.full_lowo_rmse)
    row = {
        "tag": tag,
        "anchor": anchor,
        "params": params.name,
        **met,
        "anchor_rmse": float(np.sqrt(np.mean((ref - pk.y) ** 2))),
        "applied_wells": int(diag["applied"].sum()),
        "top_is_challenger": int((diag["top_candidate"] != anchor).sum()),
        "good_bucket_delta": float(buck.loc[buck.bucket == "good_le5", "delta_mean_rmse"].iloc[0]),
        "very_bad_bucket_delta": float(buck.loc[buck.bucket == "very_bad_gt12", "delta_mean_rmse"].iloc[0]),
        "choice_counts": json.dumps(diag["chosen"].value_counts().to_dict(), sort_keys=True),
        **{f"p_{k}": v for k, v in asdict(params).items()},
        "elapsed_s": round(time.time() - t0, 2),
    }
    return row, pred, diag


# ---------------------------------------------------------------- pools
def pair_pool(pk: Pack, anchors: dict, anchor: str, protocol: str) -> dict:
    suf = "oof" if protocol == "oof" else "lowo"
    a = anchors[anchor]
    key = a["key"]
    if protocol != "oof" and key:
        key = key.replace("_oof", f"_{suf}")
    vec = a["vec"] if protocol == "oof" else _proto_vec(pk, anchor, a, protocol)
    return {
        anchor: dict(vec=vec, key=key, family=a["family"]),
        "modelb_v2": dict(vec=(pk.oof if protocol == "oof" else pk.lowo)["modelb_v2"],
                          key=f"modelb_v2_{suf}", family="gbdt_sgmember_warp"),
    }


def _proto_vec(pk: Pack, name: str, a: dict, protocol: str) -> np.ndarray:
    if protocol == "oof":
        return a["vec"]
    if name in pk.lowo:
        return pk.lowo[name]
    return a["vec"]  # 我々の合成アンカーは LOWO 版が無いので OOF を流用（proxy）


def scheme2_pool(pk: Pack, anchors: dict, anchor: str, protocol: str) -> dict:
    suf = "oof" if protocol == "oof" else "lowo"
    a = anchors[anchor]
    key = a["key"]
    if protocol != "oof" and key:
        key = key.replace("_oof", f"_{suf}")
    v = pk.oof if protocol == "oof" else pk.lowo
    return {
        anchor: dict(vec=_proto_vec(pk, anchor, a, protocol), key=key, family=a["family"]),
        "upf_level": dict(vec=v["upf_level"], key="upf_level", family="pf_level"),
        "sg_prop": dict(vec=v["sg_prop"], key=f"sg_prop_{suf}", family="sg_path"),
        "upf_sg_modelb": dict(vec=v["upf_sg_modelb"], key="upf_sg_modelb", family="gbdt_pf_sg"),
        "modelb_v2": dict(vec=v["modelb_v2"], key=f"modelb_v2_{suf}", family="gbdt_sgmember_warp"),
    }


# ---------------------------------------------------------------- mode: repro
def mode_repro(pk: Pack, out: Path) -> bool:
    """EXP1/EXP2 を再現し expected と 1e-5 で照合。parquet コストのみを使う。"""
    cache: dict = {}
    rows = []
    for protocol in ("oof", "lowo_proxy"):
        v = pk.oof if protocol == "oof" else pk.lowo
        suf = "oof" if protocol == "oof" else "lowo"
        # EXP1: loose pair, anchor slot は歴史的に "full249" という論理名で warp35 の値
        pool = {
            "full249": dict(vec=v["warp35"], key=f"warp35_{suf}", family="warp_anchor"),
            "modelb_v2": dict(vec=v["modelb_v2"], key=f"modelb_v2_{suf}", family="gbdt_sgmember_warp"),
        }
        r, _, _ = run_gate(pk, pool, "full249", LOOSE_PAIR, cache, f"EXP1_loose_pair_warp35/{protocol}")
        r["experiment"], r["protocol"] = "EXP1_loose_pair_warp35", protocol
        rows.append(r)

        pool = {
            "full249": dict(vec=v["warp35"], key=f"warp35_{suf}", family="warp_anchor"),
            "upf_level": dict(vec=v["upf_level"], key="upf_level", family="pf_level"),
            "sg_prop": dict(vec=v["sg_prop"], key=f"sg_prop_{suf}", family="sg_path"),
            "upf_sg_modelb": dict(vec=v["upf_sg_modelb"], key="upf_sg_modelb", family="gbdt_pf_sg"),
            "modelb_v2": dict(vec=v["modelb_v2"], key=f"modelb_v2_{suf}", family="gbdt_sgmember_warp"),
        }
        r, _, _ = run_gate(pk, pool, "full249", SCHEME2, cache, f"EXP2_scheme2_warp35_modelb/{protocol}")
        r["experiment"], r["protocol"] = "EXP2_scheme2_warp35_modelb", protocol
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out / "repro_summary.csv", index=False)
    tol = float(pk.expected.get("tolerance_rmse", 1e-5))
    ok = True
    print("\n=== EXPECTED CHECK ===")
    checks = []
    for name, protos in pk.expected.items():
        if not isinstance(protos, dict) or "oof" not in protos:
            continue
        for protocol, want in protos.items():
            got = float(df.loc[(df.experiment == name) & (df.protocol == protocol), "rmse"].iloc[0])
            d = abs(got - float(want))
            st = "OK" if d <= tol else "FAIL"
            ok &= st == "OK"
            print(f"[{st}] {name}/{protocol}: got={got:.8f} want={want:.8f} |Δ|={d:.2e}")
            checks.append(dict(experiment=name, protocol=protocol, got=got, want=float(want),
                               delta=d, status=st))
    (out / "repro_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("\n[repro] " + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return ok


# ---------------------------------------------------------------- mode: anchor swap
def mode_anchor_swap(pk: Pack, anchors: dict, out: Path, anchor_names: list[str]) -> pd.DataFrame:
    cache: dict = {}
    rows = []
    for name in anchor_names:
        for gate_name, params, mk in [
            ("PairGate", LOOSE_PAIR, pair_pool),
            ("Scheme2", SCHEME2, scheme2_pool),
        ]:
            pool = mk(pk, anchors, name, "oof")
            r, pred, diag = run_gate(pk, pool, name, params, cache, f"{gate_name}/{name}")
            r["gate"] = gate_name
            r["honest"] = anchors[name]["honest"]
            rows.append(r)
            np.save(out / f"pred_{gate_name}_{name}.npy", pred.astype(np.float32))
            diag.to_csv(out / f"diag_{gate_name}_{name}.csv", index=False)
            print(f"[{gate_name}/{name}] anchor_rmse={r['anchor_rmse']:.4f} -> gate_rmse={r['rmse']:.4f} "
                  f"applied={r['applied_wells']}/773 (top!=anchor {r['top_is_challenger']}) "
                  f"level={r['level']:.4f} swing={r['swing']:.4f} goodΔ={r['good_bucket_delta']:+.4f} "
                  f"vbadΔ={r['very_bad_bucket_delta']:+.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "anchor_swap.csv", index=False)
    (out / "anchor_swap.json").write_text(df.to_json(orient="records", indent=2) + "\n")
    _plot_anchor_swap(df, out)
    return df


def _plot_anchor_swap(df: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, gate in zip(axes, ["PairGate", "Scheme2"]):
        g = df[df.gate == gate].sort_values("rmse")
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["anchor_rmse"], width=0.4, label="アンカー単体", color="#9aa4b2")
        ax.bar(x + 0.2, g["rmse"], width=0.4, label="ゲート後", color="#2f6fb5")
        for i, (a, b, n) in enumerate(zip(g["anchor_rmse"], g["rmse"], g["applied_wells"])):
            ax.text(i + 0.2, b + 0.02, f"{b:.3f}\n発火{n}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(g["anchor"], rotation=30, ha="right")
        ax.set_ylabel("OOF RMSE (drift, ft)")
        ax.set_title(f"{gate}: アンカー差し替え A/B")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    fig.suptitle("exp262 ⑨ ゲート土台の差し替え（773井 OOF）")
    fig.tight_layout()
    fig.savefig(out / "anchor_swap.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- mode: margin sweep
def mode_margin_sweep(pk: Pack, anchors: dict, out: Path,
                      names: list[str], margins: list[float]) -> pd.DataFrame:
    cache: dict = {}
    rows = []
    for name in names:
        pool = scheme2_pool(pk, anchors, name, "oof")
        for m in margins:
            p = S.GateParams(**{**S.SCHEME2_EXACT, "margin": float(m)})
            r, _, diag = run_gate(pk, pool, name, p, cache, f"margin/{name}/m{m:.2f}")
            r["gate"] = "Scheme2"
            r["margin"] = float(m)
            # 素点勝者 = margin/gap/req_wins を課す前に top が挑戦者だった井
            r["raw_winner_challenger"] = int((diag["top_candidate"] != name).sum())
            r["rejected"] = r["raw_winner_challenger"] - r["applied_wells"]
            rows.append(r)
            print(f"[margin {name} m={m:.2f}] rmse={r['rmse']:.4f} applied={r['applied_wells']} "
                  f"raw_winner={r['raw_winner_challenger']} rejected={r['rejected']}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "margin_sweep.csv", index=False)
    (out / "margin_sweep.json").write_text(df.to_json(orient="records", indent=2) + "\n")
    _plot_margin(df, out)
    return df


def _plot_margin(df: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, g in df.groupby("anchor"):
        g = g.sort_values("margin")
        axes[0].plot(g["margin"], g["rmse"], marker="o", label=name)
        axes[1].plot(g["margin"], g["applied_wells"], marker="o", label=f"{name} 発火")
        axes[1].plot(g["margin"], g["rejected"], marker="x", ls="--", label=f"{name} 却下")
    axes[0].axvline(0.75, color="crimson", ls=":", label="Scheme2 既定 0.75")
    axes[1].axvline(0.75, color="crimson", ls=":")
    axes[0].set_xlabel("margin"); axes[0].set_ylabel("OOF RMSE (ft)")
    axes[0].set_title("margin と RMSE"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("margin"); axes[1].set_ylabel("井数")
    axes[1].set_title("発火井数 / 却下井数（素点勝者のうち）")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    fig.suptitle("exp262 Scheme2 margin スイープ")
    fig.tight_layout()
    fig.savefig(out / "margin_sweep.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- mode: rescue
def _disagreement(pk: Pack, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """井ごとのアーム不一致（中央絶対差, ft）。exp168 型の崩壊検知シグナル。"""
    return np.array([float(np.nanmedian(np.abs(a[s:e] - b[s:e]))) for _, s, e in pk.slices])


def mode_rescue(pk: Pack, anchors: dict, out: Path, anchor: str, baseline: str) -> pd.DataFrame:
    """アンカーを強くすると発火が減る問題に対し、救済を別軸で作る 2 案。

    (a) exp168型: 候補間の不一致が大きい井を「崩壊候補」とみなし、ゲート閾値に関わらず
        挑戦者(modelb_v2)を強制採用（LOOSE_PAIR と同じ alpha=1.0/cap=12.0 の移動量）。
    (b) exp221型: 崩壊候補の井だけ Scheme2 の 5候補プールから素点 argmin を採用し、
        非崩壊井は通常の PairGate のまま（救済経路だけ別ルール）。
    """
    cache: dict = {}
    rows = []

    # 比較基準: baseline アンカー(warp35)の PairGate
    bpool = pair_pool(pk, anchors, baseline, "oof")
    b_row, b_pred, _ = run_gate(pk, bpool, baseline, LOOSE_PAIR, cache, f"base/{baseline}")
    b_row.update(scheme="baseline_pairgate", anchor=baseline, threshold=np.nan, rescued=0)
    rows.append(b_row)
    print(f"[baseline PairGate/{baseline}] rmse={b_row['rmse']:.4f} applied={b_row['applied_wells']}")

    # アンカー側の素の PairGate
    apool = pair_pool(pk, anchors, anchor, "oof")
    a_row, a_pred, a_diag = run_gate(pk, apool, anchor, LOOSE_PAIR, cache, f"base/{anchor}")
    a_row.update(scheme="pairgate", anchor=anchor, threshold=np.nan, rescued=0)
    rows.append(a_row)
    print(f"[PairGate/{anchor}] rmse={a_row['rmse']:.4f} applied={a_row['applied_wells']}")

    anc = anchors[anchor]["vec"]
    chal = pk.oof["modelb_v2"]
    dis = _disagreement(pk, anc, chal)

    # Scheme2 プールの素点 argmin（(b) 用）
    spool = scheme2_pool(pk, anchors, anchor, "oof")
    order = tuple(spool.keys())
    scosts = S.add_support(base_costs_for_pool(pk, spool, cache),
                           {k: v["vec"] for k, v in spool.items()},
                           {k: v["family"] for k, v in spool.items()}, order, pk.caches)
    scosts["score"] = (0.5 * scosts["traj_cost_z"] + 1.0 * scosts["gr_cost_z"]
                       + 0.2 * scosts["support_cost_z"])
    argmin_by_well = (scosts.sort_values(["score", "candidate"])
                      .groupby("well", sort=False)["candidate"].first().to_dict())

    thresholds = [np.inf, 12.0, 10.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    for th in thresholds:
        for scheme in ("a_force_challenger", "b_pool_argmin"):
            pred = a_pred.copy()
            n_res = 0
            for i, (wid, s, e) in enumerate(pk.slices):
                if not np.isfinite(th) or dis[i] < th:
                    continue
                if scheme == "a_force_challenger":
                    src = chal
                else:
                    pick = argmin_by_well[wid]
                    if pick == anchor:
                        continue
                    src = spool[pick]["vec"]
                mv = np.clip(src[s:e] - anc[s:e], -12.0, 12.0)
                pred[s:e] = anc[s:e] + mv
                n_res += 1
            met = S.diagnose(pk.wells, pk.y, pred)
            _, buck = S.bucket_report(pk.wells, pk.y, anc, pred, pk.full_lowo_rmse)
            rows.append({
                "tag": f"rescue/{scheme}/th{th}", "scheme": scheme, "anchor": anchor,
                "threshold": float(th), "rescued": n_res, **met,
                "anchor_rmse": float(np.sqrt(np.mean((anc - pk.y) ** 2))),
                "applied_wells": int(a_row["applied_wells"]),
                "good_bucket_delta": float(buck.loc[buck.bucket == "good_le5", "delta_mean_rmse"].iloc[0]),
                "very_bad_bucket_delta": float(buck.loc[buck.bucket == "very_bad_gt12", "delta_mean_rmse"].iloc[0]),
                "beats_baseline": bool(met["rmse"] < b_row["rmse"]),
            })
            print(f"[rescue {scheme} th={th}] rmse={met['rmse']:.4f} rescued={n_res} "
                  f"(baseline {baseline}={b_row['rmse']:.4f})")

    df = pd.DataFrame(rows)
    df.to_csv(out / "rescue.csv", index=False)
    (out / "rescue.json").write_text(df.to_json(orient="records", indent=2) + "\n")
    _plot_rescue(df, out, b_row["rmse"], a_row["rmse"], baseline, anchor)
    return df


def _plot_rescue(df: pd.DataFrame, out: Path, base_rmse: float, anchor_rmse: float,
                 baseline: str, anchor: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = df[df.scheme.isin(["a_force_challenger", "b_pool_argmin"])].copy()
    g = g[np.isfinite(g["threshold"])]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for scheme, sub in g.groupby("scheme"):
        sub = sub.sort_values("threshold")
        lbl = "(a) exp168型 挑戦者強制" if scheme == "a_force_challenger" else "(b) exp221型 プール argmin"
        ax.plot(sub["threshold"], sub["rmse"], marker="o", label=lbl)
        for x, y, n in zip(sub["threshold"], sub["rmse"], sub["rescued"]):
            ax.annotate(f"{int(n)}", (x, y), fontsize=7, textcoords="offset points", xytext=(0, 5))
    ax.axhline(base_rmse, color="crimson", ls="--", label=f"{baseline} PairGate = {base_rmse:.4f}")
    ax.axhline(anchor_rmse, color="green", ls=":", label=f"{anchor} PairGate = {anchor_rmse:.4f}")
    ax.set_xlabel("不一致しきい値 (ft, これ以上を崩壊候補とみなす)")
    ax.set_ylabel("OOF RMSE (ft)")
    ax.set_title(f"exp262 救済スキーム: {anchor} アンカー + 救済 は {baseline} 単体を超えるか\n"
                 "（点の数字 = 救済した井数）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rescue.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="exp262 gate lab")
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--anchor-swap", action="store_true")
    ap.add_argument("--margin-sweep", action="store_true")
    ap.add_argument("--rescue", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path, default=ART)
    ap.add_argument("--anchors", type=str,
                    default="full249,warp20,warp35,warp50,exp249_leaky,exp249_honest")
    ap.add_argument("--sweep-anchors", type=str, default="warp35,exp249_leaky")
    ap.add_argument("--rescue-anchor", type=str, default="exp249_leaky")
    ap.add_argument("--rescue-baseline", type=str, default="warp35")
    args = ap.parse_args()

    if not any([args.repro, args.anchor_swap, args.margin_sweep, args.rescue, args.all]):
        ap.error("モードを1つ以上指定してください (--repro/--anchor-swap/--margin-sweep/--rescue/--all)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_font()

    t0 = time.time()
    pk = Pack()
    print(f"[pack] rows={len(pk.wells)} wells={len(pk.caches)} ({time.time()-t0:.1f}s)")
    # 集計の正しさの検算: persistence(drift=0) = 15.9099
    pers = float(np.sqrt(np.mean(pk.y ** 2)))
    print(f"[gate] persistence(drift=0) RMSE = {pers:.4f} (expect 15.9099)")
    assert abs(pers - 15.9099) < 1e-3, "harness aggregation mismatch"

    ok = True
    if args.repro or args.all:
        ok &= mode_repro(pk, out)

    need_arms = args.anchor_swap or args.margin_sweep or args.rescue or args.all
    if need_arms:
        arms = load_our_arms(pk)
        anchors = build_anchors(pk, arms)
        for nm, a in anchors.items():
            print(f"[anchor] {nm:14s} rmse={np.sqrt(np.mean((a['vec']-pk.y)**2)):.4f} "
                  f"honest={a['honest']}")

    if args.anchor_swap or args.all:
        mode_anchor_swap(pk, anchors, out, [s for s in args.anchors.split(",") if s])
    if args.margin_sweep or args.all:
        mode_margin_sweep(pk, anchors, out,
                          [s for s in args.sweep_anchors.split(",") if s],
                          [0.0, 0.1, 0.25, 0.4, 0.55, 0.75, 0.9, 1.1, 1.3, 1.5])
    if args.rescue or args.all:
        mode_rescue(pk, anchors, out, args.rescue_anchor, args.rescue_baseline)

    print(f"\n[done] {time.time()-t0:.1f}s -> {out}")
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

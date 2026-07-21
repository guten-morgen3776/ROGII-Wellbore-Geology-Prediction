#!/usr/bin/env python3
"""exp262 final_integration — 学習済 ModelB 変種 × アンカー × ゲート の最終構成マトリクス。

設計書 §4 Step1(⑦b HMM sg pass) で学習した ModelB 変種の OOF を、§4 Step3 の
ゲート実験（gate_lab.py）に挑戦者として投入し、最終構成の 773井 honest CV を測る。

測る軸
------
  挑戦者 : modelb_v2(yiyu, 参照) / v2repro / v3base / v4 / ablation_no_warpsg
  アンカー: warp35_honest / exp249_honest   （WARP 実体 e229(学習と同一) と e207 の両族）
  ゲート  : none_direct        … ゲート無し = ModelB 直出し   ★FINDINGS §4 で「選択は無選択に負ける」
            none_capped       … ゲート無し + アンカーから ±12ft cap（= 全井強制採用）
            PairGate          … LOOSE_PAIR (margin=0 の素点 argmin)
            Scheme2@0.75      … 現行 5候補プール
            Scheme2@0.00      … FINDINGS §3 の最小点

★比較基準
  現行相当 = warp35 アンカー + modelb_v2 + Scheme2(margin 0.75) = repro pack EXP2 = 7.10173859
  最良候補 = exp249 アンカー + v4 + Scheme2(margin 0.00)

再現ゲート（必ず先に通す）
  1. persistence(drift=0) = 15.90985287
  2. 本ファイル独自のプール構築で EXP1/EXP2 を再現 → 6.9571191788 / 7.1017385894 と 1e-6 一致
     （gate_lab の pair_pool/scheme2_pool は挑戦者が modelb_v2 固定なので、挑戦者を
       差し替えられる版を本ファイルで再実装している。その再実装が正しいことの担保。）

使い方
------
  python final_integration.py --gate-check          # 再現ゲートのみ（速い）
  python final_integration.py --run                 # 本番マトリクス
  python final_integration.py --run --anchor-family e229   # 片族だけ
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import gate_lab as G
import scheme2_candidate_pool_experiments_20260716 as S

HERE = Path(__file__).resolve().parent
MODELB = HERE / "artifacts" / "modelb"
OUT = HERE / "artifacts" / "final"

# repro pack の期待値（挑戦者差し替え版プールの再現ゲート）
EXPECT_EXP1 = 6.9571191792834135
EXPECT_EXP2 = 7.10173859007076

WARP35_W = (0.65, 0.35)  # full249 / WARP
CAP = 12.0

# ModelB 変種: ラベル -> artifacts/modelb 配下のディレクトリ名（候補、先に見つかった方を使う）
# ★ablation は別セッションの runner が生成するためタグ名が2通りありうる。両方受ける。
VARIANTS = {
    "v2repro": ["v2repro_full773"],
    "v3base": ["v3base_full773"],
    "v4": ["v4_full773"],
    "ablation_no_warpsg": ["ablation_no_warpsg_full773", "ablation_full773"],
}


# ---------------------------------------------------------------- loading
def load_variants(pk: G.Pack, only: list[str] | None = None) -> dict[str, dict]:
    """学習済 ModelB 変種の OOF を読む。存在しないものは skip（走らなかったものは報告で明示）。"""
    out: dict[str, dict] = {}
    for label, dirnames in VARIANTS.items():
        if only and label not in only:
            continue
        d = next((MODELB / n for n in dirnames if (MODELB / n / "oof.npy").exists()), None)
        if d is None:
            print(f"[variant] {label:<20} MISSING (tried {dirnames}) -> skip")
            continue
        f = d / "oof.npy"
        vec = np.load(f).astype(np.float64)
        if len(vec) != len(pk.y):
            raise RuntimeError(f"{label}: row count {len(vec)} != {len(pk.y)}")
        summ = {}
        sj = d / "summary.json"
        if sj.exists():
            summ = json.loads(sj.read_text())
        out[label] = dict(
            vec=vec,
            rmse=float(np.sqrt(np.mean((vec - pk.y) ** 2))),
            n_features=summ.get("n_features"),
            train_rmse=summ.get("rmse"),
            elapsed_s=summ.get("elapsed_s"),
        )
        print(f"[variant] {label:<20} rmse={out[label]['rmse']:.6f} "
              f"n_features={out[label]['n_features']} (train reported {out[label]['train_rmse']})")
    return out


def build_anchor_families(pk: G.Pack, arms: dict[str, np.ndarray]) -> dict[str, dict]:
    """WARP 実体ごとに warp35 / exp249 のアンカーを作る。

    e229 = exp229 S=3 ens (10.894) … ★ModelB 学習時の warp_oof.npy と同一実体
    e207 = exp207 raw     (11.309) … FINDINGS §5 の blend_decomposition が使った実体
    """
    w0, w1, w2 = G.EXP249_W
    a0, a1 = WARP35_W
    f249 = pk.oof["full249"]
    hmm = arms["hmm"]
    fams: dict[str, dict] = {}
    for tag, warp in [("e229", arms.get("warp_honest_ens", arms["warp_honest"])),
                      ("e207", arms["warp_honest"])]:
        fams[f"warp35_honest/{tag}"] = dict(
            vec=a0 * f249 + a1 * warp, key=None, family="warp_anchor", honest=True, wimpl=tag)
        fams[f"exp249_honest/{tag}"] = dict(
            vec=w0 * f249 + w1 * warp + w2 * hmm, key=None, family="blend_anchor",
            honest=True, wimpl=tag)
    # leaky 側の現行構成（比較基準の再現用）
    fams["warp35_leaky/yiyu"] = dict(
        vec=pk.oof["warp35"], key="warp35_oof", family="warp_anchor", honest=False, wimpl="leaky")
    return fams


# ---------------------------------------------------------------- pools (challenger-parameterised)
def pair_pool_ch(anchor: str, a: dict, ch_name: str, ch: dict) -> dict:
    """LOOSE_PAIR 用 2候補プール。gate_lab.pair_pool の挑戦者可変版。"""
    return {
        anchor: dict(vec=a["vec"], key=a.get("key"), family=a["family"]),
        ch_name: dict(vec=ch["vec"], key=ch.get("key"), family="gbdt_sgmember_warp"),
    }


def scheme2_pool_ch(pk: G.Pack, anchor: str, a: dict, ch_name: str, ch: dict) -> dict:
    """Scheme2 用 5候補プール。挑戦者スロット(modelb_v2)だけ差し替える。

    ★候補順 (candidate_order) は repro pack と同一に保つこと。順序はタイブレークに効く。
    """
    v = pk.oof
    return {
        anchor: dict(vec=a["vec"], key=a.get("key"), family=a["family"]),
        "upf_level": dict(vec=v["upf_level"], key="upf_level", family="pf_level"),
        "sg_prop": dict(vec=v["sg_prop"], key="sg_prop_oof", family="sg_path"),
        "upf_sg_modelb": dict(vec=v["upf_sg_modelb"], key="upf_sg_modelb", family="gbdt_pf_sg"),
        ch_name: dict(vec=ch["vec"], key=ch.get("key"), family="gbdt_sgmember_warp"),
    }


# ---------------------------------------------------------------- gate-free variants
def no_gate_rows(pk: G.Pack, anchor: str, a: dict, ch_name: str, ch: dict) -> list[dict]:
    """ゲート無しの2形態。FINDINGS §4「選択は無選択に負ける」を全構成で再測する。"""
    y = pk.y
    anc = a["vec"]
    direct = ch["vec"]
    capped = anc + np.clip(direct - anc, -CAP, CAP)
    rows = []
    for gate, pred in [("none_direct", direct), ("none_capped", capped)]:
        met = S.diagnose(pk.wells, y, pred)
        _, buck = S.bucket_report(pk.wells, y, anc, pred, pk.full_lowo_rmse)
        rows.append({
            "gate": gate, "anchor": anchor, "challenger": ch_name,
            "rmse": met["rmse"], "level": met["level"], "swing": met["swing"],
            "anchor_rmse": float(np.sqrt(np.mean((anc - y) ** 2))),
            "challenger_rmse": float(np.sqrt(np.mean((direct - y) ** 2))),
            "applied_wells": 0 if gate == "none_direct" else 773,
            "margin": np.nan,
            "good_bucket_delta": float(buck.loc[buck.bucket == "good_le5", "delta_mean_rmse"].iloc[0]),
            "very_bad_bucket_delta": float(
                buck.loc[buck.bucket == "very_bad_gt12", "delta_mean_rmse"].iloc[0]),
            "elapsed_s": 0.0,
        })
    return rows


# ---------------------------------------------------------------- repro gate
def gate_check(pk: G.Pack) -> bool:
    """本ファイル独自のプール構築で EXP1/EXP2 を再現する。"""
    pers = float(np.sqrt(np.mean(pk.y ** 2)))
    print(f"[gate] persistence(drift=0) = {pers:.8f} (expect 15.90985287)")
    assert abs(pers - 15.90985287) < 1e-6, "harness aggregation mismatch"

    cache: dict = {}
    ok = True
    a = dict(vec=pk.oof["warp35"], key="warp35_oof", family="warp_anchor")
    ch = dict(vec=pk.oof["modelb_v2"], key="modelb_v2_oof")

    pool = pair_pool_ch("full249", a, "modelb_v2", ch)
    r, _, _ = G.run_gate(pk, pool, "full249", G.LOOSE_PAIR, cache, "gatecheck/EXP1")
    d1 = abs(r["rmse"] - EXPECT_EXP1)
    st = "OK" if d1 <= 1e-6 else "FAIL"
    ok &= st == "OK"
    print(f"[{st}] EXP1 loose_pair : got={r['rmse']:.10f} want={EXPECT_EXP1:.10f} |Δ|={d1:.2e}")

    pool = scheme2_pool_ch(pk, "full249", a, "modelb_v2", ch)
    r, _, _ = G.run_gate(pk, pool, "full249", G.SCHEME2, cache, "gatecheck/EXP2")
    d2 = abs(r["rmse"] - EXPECT_EXP2)
    st = "OK" if d2 <= 1e-6 else "FAIL"
    ok &= st == "OK"
    print(f"[{st}] EXP2 scheme2    : got={r['rmse']:.10f} want={EXPECT_EXP2:.10f} |Δ|={d2:.2e}")
    print("[gate] " + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return ok


# ---------------------------------------------------------------- main matrix
def run_matrix(pk: G.Pack, anchors: dict, variants: dict, families: list[str],
               margins: list[float], out: Path) -> pd.DataFrame:
    cache: dict = {}
    rows: list[dict] = []
    part = out / "matrix_partial.csv"

    anchor_names = [n for n in anchors
                    if anchors[n]["wimpl"] in families or anchors[n]["wimpl"] == "leaky"]
    # 参照として yiyu modelb_v2 も挑戦者に含める
    ch_all = dict(variants)
    ch_all["modelb_v2_yiyu"] = dict(
        vec=pk.oof["modelb_v2"], key="modelb_v2_oof",
        rmse=float(np.sqrt(np.mean((pk.oof["modelb_v2"] - pk.y) ** 2))),
        n_features=None, train_rmse=None, elapsed_s=None)

    total = len(anchor_names) * len(ch_all) * (2 + 1 + len(margins))
    done = 0
    t0 = time.time()
    for aname in anchor_names:
        a = anchors[aname]
        for ch_name, ch in ch_all.items():
            base = dict(anchor=aname, challenger=ch_name,
                        wimpl=a["wimpl"], anchor_honest=a["honest"],
                        challenger_n_features=ch.get("n_features"))
            # --- ゲート無し
            for r in no_gate_rows(pk, aname, a, ch_name, ch):
                rows.append({**base, **r})
            done += 2

            # --- PairGate
            pool = pair_pool_ch(aname, a, ch_name, ch)
            r, _, _ = G.run_gate(pk, pool, aname, G.LOOSE_PAIR, cache,
                                 f"final/PairGate/{aname}/{ch_name}")
            rows.append({**base, **r, "gate": "PairGate", "margin": 0.0,
                         "challenger_rmse": ch["rmse"]})
            done += 1

            # --- Scheme2 (margin sweep)
            pool = scheme2_pool_ch(pk, aname, a, ch_name, ch)
            for m in margins:
                p = S.GateParams(**{**S.SCHEME2_EXACT, "margin": float(m)})
                r, _, diag = G.run_gate(pk, pool, aname, p, cache,
                                        f"final/Scheme2m{m:.2f}/{aname}/{ch_name}")
                rows.append({**base, **r, "gate": f"Scheme2@{m:.2f}", "margin": float(m),
                             "challenger_rmse": ch["rmse"],
                             "raw_winner_challenger": int((diag["top_candidate"] != aname).sum())})
                done += 1

            pd.DataFrame(rows).to_csv(part, index=False)  # 冪等/再開用
            el = time.time() - t0
            print(f"  [{done}/{total}] {aname} x {ch_name} done "
                  f"({el:.0f}s elapsed, ~{el/max(done,1)*(total-done):.0f}s left)")

    df = pd.DataFrame(rows)
    df.to_csv(out / "matrix.csv", index=False)
    return df


# ---------------------------------------------------------------- reporting
def make_report(df: pd.DataFrame, out: Path) -> str:
    keep = ["anchor", "challenger", "gate", "margin", "rmse", "anchor_rmse",
            "challenger_rmse", "applied_wells", "level", "swing",
            "good_bucket_delta", "very_bad_bucket_delta"]
    t = df[[c for c in keep if c in df.columns]].copy().sort_values("rmse")
    t.to_csv(out / "matrix_sorted.csv", index=False)

    lines = ["# exp262 最終構成マトリクス（773井 honest OOF, drift 空間 RMSE）", ""]
    lines.append(f"- 行数 {len(df)} / 生成 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## 全構成（RMSE 昇順）")
    lines.append("")
    lines.append("| # | アンカー | 挑戦者 | ゲート | RMSE | アンカー単体 | 挑戦者単体 | 発火 | good Δ | very_bad Δ |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for i, (_, r) in enumerate(t.iterrows(), 1):
        lines.append(
            f"| {i} | {r['anchor']} | {r['challenger']} | {r['gate']} | **{r['rmse']:.4f}** | "
            f"{r['anchor_rmse']:.4f} | {r['challenger_rmse']:.4f} | {int(r['applied_wells'])} | "
            f"{r['good_bucket_delta']:+.3f} | {r['very_bad_bucket_delta']:+.3f} |")
    txt = "\n".join(lines) + "\n"
    (out / "REPORT.md").write_text(txt, encoding="utf-8")
    return txt


def make_plots(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G.setup_font()

    d = df[df["anchor"] != "warp35_leaky/yiyu"].copy()
    if len(d) == 0:
        return
    gates = [g for g in ["none_direct", "none_capped", "PairGate"] if g in set(d["gate"])]
    gates += sorted([g for g in set(d["gate"]) if g.startswith("Scheme2")])
    chs = sorted(set(d["challenger"]))
    ancs = sorted(set(d["anchor"]))

    fig, axes = plt.subplots(1, len(ancs), figsize=(7.2 * len(ancs), 6), squeeze=False)
    for ax, an in zip(axes[0], ancs):
        sub = d[d["anchor"] == an]
        x = np.arange(len(gates))
        w = 0.8 / max(len(chs), 1)
        for j, ch in enumerate(chs):
            ys = [sub.loc[(sub.gate == g) & (sub.challenger == ch), "rmse"].mean() for g in gates]
            ax.bar(x + j * w - 0.4 + w / 2, ys, width=w, label=ch)
        arm = sub["anchor_rmse"].iloc[0]
        ax.axhline(arm, color="crimson", ls="--", lw=1,
                   label=f"アンカー単体 {arm:.3f}")
        ax.axhline(7.10173859, color="black", ls=":", lw=1, label="現行 EXP2 = 7.1017")
        # ★0 起点だと差が潰れて読めないので、全構成が入る最小レンジに絞る
        lo = float(d["rmse"].min()) - 0.15
        hi = float(d["rmse"].max()) + 0.15
        ax.set_ylim(lo, hi)
        ax.set_xticks(x)
        ax.set_xticklabels(gates, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("773井 OOF RMSE (drift, ft)")
        ax.set_title(an)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("exp262 最終構成: ModelB 変種 × アンカー × ゲート（773井 honest OOF）")
    fig.tight_layout()
    fig.savefig(out / "final_matrix.png", dpi=140)
    plt.close(fig)

    # v4 vs v3base の A/B（本 exp の中心）
    # ★中心 A/B: ゲート無し(利得が出る) と ゲート後(吸収される) を左右に分けて描く
    ab = df[df["challenger"].isin(["v3base", "v4"])]
    if len(set(ab["challenger"])) == 2:
        allg = ["none_direct", "none_capped"] + \
               [g for g in ["PairGate"] if g in set(ab["gate"])] + \
               sorted([g for g in set(ab["gate"]) if g.startswith("Scheme2")])
        recs = []
        for an in sorted(set(ab["anchor"])):
            for g in allg:
                s3 = ab.loc[(ab.anchor == an) & (ab.gate == g) & (ab.challenger == "v3base"), "rmse"]
                s4 = ab.loc[(ab.anchor == an) & (ab.gate == g) & (ab.challenger == "v4"), "rmse"]
                if len(s3) and len(s4):
                    recs.append((f"{an} | {g}", float(s4.iloc[0] - s3.iloc[0]),
                                 g.startswith("none")))
        gated = [(l, v) for l, v, ng in recs if not ng]
        free = [(l, v) for l, v, ng in recs if ng]
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5),
                                 gridspec_kw={"width_ratios": [len(free), len(gated)]})
        for ax, data, ttl in [(axes[0], free, "ゲート無し（ModelB 直出し / capped）"),
                              (axes[1], gated, "ゲート後（PairGate / Scheme2）")]:
            labs = [l for l, _ in data]
            vals = [v for _, v in data]
            ax.bar(np.arange(len(vals)), vals,
                   color=["#2f6fb5" if v < 0 else "#c0504d" for v in vals])
            ax.axhline(0, color="k", lw=1)
            ax.set_xticks(np.arange(len(vals)))
            ax.set_xticklabels(labs, fontsize=6.5, rotation=60, ha="right")
            lo = min([0.0] + vals) * 1.15 - 0.01
            hi = max([0.0] + vals) * 1.30 + 0.01
            ax.set_ylim(lo, hi)
            ax.set_title(ttl, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("Δ RMSE (v4 − v3base, ft)  ← 負なら hmm_sg が有効")
        fig.suptitle("exp262 中心 A/B: hmm_sg(⑦b) の有無だけが違う v4 vs v3base\n"
                     "standalone の −0.375 はゲートを通すと ≈0 に吸収される", fontsize=12)
        fig.tight_layout()
        fig.savefig(out / "v4_vs_v3base.png", dpi=140)
        plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="exp262 final integration matrix")
    ap.add_argument("--gate-check", action="store_true", help="再現ゲートのみ")
    ap.add_argument("--run", action="store_true", help="本番マトリクス")
    ap.add_argument("--plots-only", action="store_true",
                    help="既存 matrix.csv から図とレポートだけ再生成（再計算しない）")
    ap.add_argument("--anchor-family", default="e229,e207",
                    help="WARP 実体 e229(学習と同一) / e207")
    ap.add_argument("--variants", default="", help="カンマ区切りで絞る（既定=存在する全部）")
    ap.add_argument("--margins", default="0.0,0.1,0.75")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if not (args.gate_check or args.run or args.plots_only):
        ap.error("--gate-check / --run / --plots-only のいずれかを指定してください")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    G.setup_font()

    if args.plots_only:
        df = pd.read_csv(out / "matrix.csv")
        make_plots(df, out)
        print(f"[plots-only] {len(df)} 行から図を再生成 -> {out}")
        return

    t0 = time.time()
    pk = G.Pack()
    print(f"[pack] rows={len(pk.wells)} wells={len(pk.caches)} ({time.time()-t0:.1f}s)")

    if not gate_check(pk):
        raise SystemExit(2)
    if not args.run:
        return

    arms = G.load_our_arms(pk)
    anchors = build_anchor_families(pk, arms)
    print("\n=== アンカー単体 RMSE ===")
    for n, a in anchors.items():
        print(f"  {n:<26}{np.sqrt(np.mean((a['vec']-pk.y)**2)):.6f}  honest={a['honest']}")
    print()

    only = [s for s in args.variants.split(",") if s] or None
    variants = load_variants(pk, only)
    if not variants:
        raise SystemExit("学習済 ModelB 変種が1つも見つかりません")

    fams = [s for s in args.anchor_family.split(",") if s]
    margins = [float(s) for s in args.margins.split(",") if s]
    df = run_matrix(pk, anchors, variants, fams, margins, out)
    txt = make_report(df, out)
    make_plots(df, out)

    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_rows_matrix": len(df),
        "persistence": float(np.sqrt(np.mean(pk.y ** 2))),
        "repro_gate": {"EXP1": EXPECT_EXP1, "EXP2": EXPECT_EXP2, "status": "PASSED"},
        "variants_found": {k: v["rmse"] for k, v in variants.items()},
        "variants_missing": [k for k in VARIANTS if k not in variants],
        "anchor_rmse": {n: float(np.sqrt(np.mean((a["vec"] - pk.y) ** 2)))
                        for n, a in anchors.items()},
        "best": df.loc[df["rmse"].idxmin()].to_dict(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                   encoding="utf-8")
    print("\n" + txt)
    print(f"[done] {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()

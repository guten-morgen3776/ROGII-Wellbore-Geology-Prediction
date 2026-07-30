#!/usr/bin/env python3
"""exp262 Phase4 留保3 — 固定iter版(n_estimators=1200 / early stopping 無効)での有意性検定.

★このスクリプトは *_fixed1200 の run だけを使う。ES版と混ぜない（条件が違うため）。

主 A/B : v4 vs v3base           = ⑦b HMM sg pass の効果
副 A/B : v3base vs ablation     = ⑦a WARP sg pass の効果

出力: artifacts/final/significance_fixed.{json,csv} + PNG 3枚
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ART = HERE / "artifacts"
MODELB = ART / "modelb"
FINAL = ART / "final"
XY = Path(
    "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp242/artifacts/full/Xy.parquet"
)

N_BOOT = 10000
BOOT_SEED = 20260721
N_SPLITS = 5

# tag -> label。固定iter版が主。★ES版も *_es として読み、補助比較に使う。
#
# ★なぜ ES 版も要るか（実測に基づく）:
#   ES版の ablation の best_iter は fold1..5 = 295/197/424/453/100 で、
#   全 fold が 1200 を大きく下回る。つまり固定1200 は ablation を最適点の
#   3〜12倍まで過学習させる。一方 v3base の best_iter は 2959/177/2298/529/106 と
#   1200 を跨いでおり、過学習ペナルティが両者で非対称になる。
#   → 副A/B(⑦a WARP sg) を固定1200 だけで測ると効果量が上振れする。両方報告する。
VARIANTS = [
    ("v4_full773_fixed1200", "v4"),
    ("v3base_full773_fixed1200", "v3base"),
    ("ablation_no_warpsg_full773_fixed1200", "ablation_no_warpsg"),
    ("v2repro_full773_fixed1200", "v2repro"),
    ("v4_full773", "v4_es"),
    ("v3base_full773", "v3base_es"),
    ("ablation_full773", "ablation_no_warpsg_es"),
]
PRIMARY = ("v4", "v3base")        # ⑦b HMM sg pass
SECONDARY = ("v3base", "ablation_no_warpsg")  # ⑦a WARP sg pass
# 補助（ES版・過学習ペナルティ非対称を避けた条件）
PRIMARY_ES = ("v4_es", "v3base_es")
SECONDARY_ES = ("v3base_es", "ablation_no_warpsg_es")


# ---------------------------------------------------------------- 読み込み
def load_variants() -> tuple[dict[str, np.ndarray], list[dict]]:
    """存在する oof.npy だけを読む。欠けているものは理由付きで記録する。"""
    preds, status = {}, []
    for tag, label in VARIANTS:
        d = MODELB / tag
        p = d / "oof.npy"
        if p.exists():
            arr = np.load(p)
            preds[label] = arr
            summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
            status.append({
                "label": label, "tag": tag, "loaded": True, "path": str(p),
                "n_rows": int(arr.size),
                "n_features": summ.get("n_features"),
                "rmse_reported": summ.get("rmse"),
                "level_reported": summ.get("level_resid"),
                "swing_reported": summ.get("swing_resid"),
            })
        else:
            partial = (d / "oof_partial.npy").exists()
            status.append({
                "label": label, "tag": tag, "loaded": False, "path": str(p),
                "reason": ("run 進行中（oof_partial.npy のみ）" if partial
                           else "ディレクトリごと未完了 / oof.npy 未生成"),
                "dir_exists": d.exists(),
            })
    return preds, status


def load_truth() -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(XY, columns=["well", "target"])
    return df["well"].astype(str).to_numpy(), df["target"].to_numpy(np.float64)


def fold_ids(wells: np.ndarray, y: np.ndarray) -> np.ndarray:
    """train_modelb.py と同一の GroupKFold(5, groups=well) を再現する。"""
    from sklearn.model_selection import GroupKFold
    n = wells.size
    fid = np.zeros(n, np.int32)
    for f, (_, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(np.arange(n), y, wells), 1):
        fid[va] = f
    return fid


# ---------------------------------------------------------------- 指標
def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def level_swing(codes: np.ndarray, n_well: int, y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """train_modelb.diagnose_level_shape と同一定義（井内平均で分解）."""
    cnt = np.bincount(codes, minlength=n_well).astype(np.float64)
    my = np.bincount(codes, weights=y, minlength=n_well) / cnt
    mp = np.bincount(codes, weights=p, minlength=n_well) / cnt
    lev = mp[codes] - my[codes]
    swi = (p - mp[codes]) - (y - my[codes])
    return float(np.sqrt(np.mean(lev ** 2))), float(np.sqrt(np.mean(swi ** 2)))


def per_well_stats(codes: np.ndarray, n_well: int, y: np.ndarray, p: np.ndarray) -> dict:
    """井ごとに SSE / n を集計。bootstrap はこの集計量だけで回せる。"""
    cnt = np.bincount(codes, minlength=n_well).astype(np.float64)
    sse = np.bincount(codes, weights=(y - p) ** 2, minlength=n_well)
    my = np.bincount(codes, weights=y, minlength=n_well) / cnt
    mp = np.bincount(codes, weights=p, minlength=n_well) / cnt
    # level は井内で定数 → SSE_level = n * (mp-my)^2
    sse_lev = cnt * (mp - my) ** 2
    sse_swi = sse - sse_lev            # 直交分解（井内平均で中心化しているため厳密）
    return {"n": cnt, "sse": sse, "sse_level": sse_lev, "sse_swing": np.maximum(sse_swi, 0.0)}


def boot_delta(A: dict, B: dict, key: str, idx: np.ndarray) -> np.ndarray:
    """復元抽出インデックス idx (n_boot, n_well) で ΔRMSE を一括計算."""
    nA = A["n"][idx].sum(1)
    ra = np.sqrt(A[key][idx].sum(1) / nA)
    rb = np.sqrt(B[key][idx].sum(1) / nA)
    return ra - rb


def summarize(d: np.ndarray, point: float) -> dict:
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {
        "point": point,
        "boot_mean": float(d.mean()),
        "ci95_lo": float(lo), "ci95_hi": float(hi),
        "p_improve": float((d < 0).mean()),   # P(A < B)
        "ci_excludes_zero": bool(lo < 0 and hi < 0) or bool(lo > 0 and hi > 0),
    }


# ---------------------------------------------------------------- 本体
def main() -> int:
    FINAL.mkdir(parents=True, exist_ok=True)
    preds, status = load_variants()

    print("=" * 72)
    print("読み込んだ OOF（固定iter版のみ）")
    print("=" * 72)
    for s in status:
        if s["loaded"]:
            print(f"  ✅ {s['label']:20s} rows={s['n_rows']:,} feats={s['n_features']} "
                  f"rmse(report)={s['rmse_reported']:.6f}")
        else:
            print(f"  ❌ {s['label']:20s} MISSING — {s['reason']}")
    print()

    if not preds:
        print("読める OOF が1つも無い。中止。")
        return 1

    wells, y = load_truth()
    codes, uniq = pd.factorize(wells)
    n_well = uniq.size
    print(f"[truth] rows={y.size:,} wells={n_well}")
    for lab, p in preds.items():
        if p.size != y.size:
            raise SystemExit(f"{lab}: 行数不一致 {p.size} != {y.size}")
        if not np.isfinite(p).all():
            raise SystemExit(f"{lab}: 非有限値あり")

    fid = fold_ids(wells, y)
    # 井 → fold（井は必ず単一 fold に属する）
    well_fold = np.zeros(n_well, np.int32)
    well_fold[codes] = fid

    # --- pooled 指標の再計算（summary.json と一致するか検算） ---
    stats, pooled = {}, {}
    for lab, p in preds.items():
        stats[lab] = per_well_stats(codes, n_well, y, p)
        lev, swi = level_swing(codes, n_well, y, p)
        pooled[lab] = {"rmse": rmse(y, p), "level": lev, "swing": swi,
                       "folds": {int(f): rmse(y[fid == f], p[fid == f]) for f in range(1, N_SPLITS + 1)}}

    print("\n[検算] 再計算 vs summary.json")
    for s in status:
        if not s["loaded"]:
            continue
        lab = s["label"]
        d = abs(pooled[lab]["rmse"] - (s["rmse_reported"] or np.nan))
        print(f"  {lab:20s} recomputed={pooled[lab]['rmse']:.6f} reported={s['rmse_reported']:.6f} |Δ|={d:.2e}")
        if d > 1e-6:
            print("    ⚠ 不一致 — 行順 / target 定義を疑うこと")

    # --- bootstrap インデックス（全比較で共有 = 対応のあるブートストラップ） ---
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n_well, size=(N_BOOT, n_well))
    print(f"\n[bootstrap] 井別復元抽出 n_boot={N_BOOT} seed={BOOT_SEED} "
          f"（全比較で同一 index = paired）")

    results, boot_store = {}, {}
    COMPARISONS = (("primary", PRIMARY), ("secondary", SECONDARY),
                   ("primary_es", PRIMARY_ES), ("secondary_es", SECONDARY_ES))
    for name, (a, b) in COMPARISONS:
        if a not in preds or b not in preds:
            miss = [x for x in (a, b) if x not in preds]
            results[name] = {"pair": [a, b], "status": "SKIPPED", "missing": miss}
            print(f"\n[{name}] {a} vs {b} — SKIP（未完了: {miss}）")
            continue

        A, B = stats[a], stats[b]
        r = {"pair": [a, b], "status": "OK",
             "rmse": {a: pooled[a]["rmse"], b: pooled[b]["rmse"]},
             "level": {a: pooled[a]["level"], b: pooled[b]["level"]},
             "swing": {a: pooled[a]["swing"], b: pooled[b]["swing"]}}

        for key, tag in (("sse", "rmse"), ("sse_level", "level"), ("sse_swing", "swing")):
            point = pooled[a][tag] - pooled[b][tag]
            d = boot_delta(A, B, key, idx)
            r[f"delta_{tag}"] = summarize(d, point)
            if tag == "rmse":
                boot_store[name] = d

        # fold 別
        fr = {}
        for f in range(1, N_SPLITS + 1):
            m = fid == f
            ra, rb = rmse(y[m], preds[a][m]), rmse(y[m], preds[b][m])
            fr[int(f)] = {a: ra, b: rb, "delta": ra - rb}
        r["folds"] = fr
        dv = np.array([fr[f]["delta"] for f in fr])
        # ★fold を独立標本とみなした対応のある t 検定（bootstrap とは独立な2本目の証拠）
        sd_d = float(dv.std(ddof=1))
        se = sd_d / np.sqrt(dv.size)
        tstat = float(dv.mean() / se) if se > 0 else float("inf")
        try:
            from scipy import stats as _st
            pval = float(_st.t.sf(abs(tstat), dv.size - 1) * 2)
        except Exception:
            pval = None
        r["fold_delta_stats"] = {
            "mean": float(dv.mean()), "sd": sd_d,
            "min": float(dv.min()), "max": float(dv.max()),
            "n_negative": int((dv < 0).sum()), "n_folds": int(dv.size),
            "all_same_sign": bool((dv < 0).all() or (dv > 0).all()),
            "paired_t": tstat, "paired_t_pvalue_2sided": pval,
            # 差の大きさ vs fold 間 RMSE の散らばり（分散フロア比）
            "abs_mean_over_fold_rmse_sd": float(abs(dv.mean()) /
                                                max(np.std([fr[f][b] for f in fr], ddof=1), 1e-12)),
        }
        # ★この exp 自体の fold間 sd（分散フロアの実測）
        r["fold_rmse_sd"] = {
            a: float(np.std([fr[f][a] for f in fr], ddof=1)),
            b: float(np.std([fr[f][b] for f in fr], ddof=1)),
        }
        # 井別の勝敗
        na = A["n"]
        wa = np.sqrt(A["sse"] / na)
        wb = np.sqrt(B["sse"] / na)
        r["per_well"] = {
            "n_wells_A_better": int((wa < wb).sum()),
            "n_wells_B_better": int((wa > wb).sum()),
            "median_delta_well_rmse": float(np.median(wa - wb)),
        }
        results[name] = r

        s = r["delta_rmse"]
        print(f"\n[{name}] {a} vs {b}")
        print(f"  RMSE {a}={pooled[a]['rmse']:.6f}  {b}={pooled[b]['rmse']:.6f}")
        print(f"  ΔRMSE = {s['point']:+.6f}  95%CI [{s['ci95_lo']:+.6f}, {s['ci95_hi']:+.6f}]  "
              f"P({a}<{b})={s['p_improve']:.4f}")
        print(f"  fold Δ: " + " ".join(f"{fr[f]['delta']:+.4f}" for f in fr)
              + f"  (sd={r['fold_delta_stats']['sd']:.4f}, 同符号={r['fold_delta_stats']['all_same_sign']})")
        print(f"  fold間 RMSE sd: {a}={r['fold_rmse_sd'][a]:.4f}  {b}={r['fold_rmse_sd'][b]:.4f}")
        print(f"  level Δ={r['delta_level']['point']:+.6f}  swing Δ={r['delta_swing']['point']:+.6f}")
        print(f"  井別: {a} 勝ち={r['per_well']['n_wells_A_better']}/{n_well}")

    # --- 2効果量の比較（固定iter版 と ES版 の両方で） ---
    def compare(pname: str, sname: str) -> dict:
        if (results.get(pname, {}) or {}).get("status") != "OK" or \
           (results.get(sname, {}) or {}).get("status") != "OK":
            return {"status": "SKIPPED"}
        diff = boot_store[pname] - boot_store[sname]   # 同一 index = paired
        lo, hi = np.percentile(diff, [2.5, 97.5])
        return {
            "status": "OK",
            "hmm_sg_effect": results[pname]["delta_rmse"]["point"],
            "warp_sg_effect": results[sname]["delta_rmse"]["point"],
            "ratio_abs": abs(results[pname]["delta_rmse"]["point"]) /
                         max(abs(results[sname]["delta_rmse"]["point"]), 1e-12),
            "paired_diff_point": float(results[pname]["delta_rmse"]["point"]
                                       - results[sname]["delta_rmse"]["point"]),
            "paired_diff_ci95": [float(lo), float(hi)],
            "p_hmm_stronger": float((diff < 0).mean()),
        }

    cmp = compare("primary", "secondary")
    cmp_es = compare("primary_es", "secondary_es")

    # --- ★プロトコル交絡の定量化: 固定1200 が各変種に課す過学習ペナルティ ---
    # ES版 best_iter（各 run の summary.json から実測で読む）
    def best_iters(tag: str) -> list | None:
        f = MODELB / tag / "summary.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        fl = d.get("folds") or []
        out = []
        for row in fl:
            if isinstance(row, dict) and row.get("fold"):
                bi = row.get("best_iter", row.get("best_iteration"))
                if bi is not None:
                    out.append(int(bi))
        return out or None

    PAIRS = [("v4", "v4_es", "v4_full773"),
             ("v3base", "v3base_es", "v3base_full773"),
             ("ablation_no_warpsg", "ablation_no_warpsg_es", "ablation_full773"),
             ("v2repro", "v2repro_es", "v2repro_full773")]
    penalty = {}
    for fx, es, es_tag in PAIRS:
        if fx not in pooled:
            continue
        # v2repro の ES 版は VARIANTS に入れていないので summary から直読み
        if es in pooled:
            r_es = pooled[es]["rmse"]
        else:
            f = MODELB / es_tag / "summary.json"
            if not f.exists():
                continue
            r_es = json.loads(f.read_text()).get("rmse")
            if r_es is None:
                continue
        penalty[fx] = {
            "rmse_es": float(r_es),
            "rmse_fixed1200": pooled[fx]["rmse"],
            "overtrain_penalty": pooled[fx]["rmse"] - float(r_es),
            "es_best_iters": best_iters(es_tag),
        }
    print("\n" + "=" * 72)
    print("[プロトコル交絡] 固定1200 が各変種に課す過学習ペナルティ")
    for k, v in penalty.items():
        bi = v["es_best_iters"]
        print(f"  {k:20s} ES={v['rmse_es']:.4f} → 固定1200={v['rmse_fixed1200']:.4f} "
              f"(ペナルティ {v['overtrain_penalty']:+.4f})  ES best_iter={bi}")
    if "ablation_no_warpsg" in penalty and "v3base" in penalty:
        infl = penalty["ablation_no_warpsg"]["overtrain_penalty"] - penalty["v3base"]["overtrain_penalty"]
        print(f"  → 非対称ペナルティ(ablation − v3base) = {infl:+.4f}")
        print(f"    副A/B: ES {results['secondary_es']['delta_rmse']['point']:+.4f} "
              f"+ 非対称 {-infl:+.4f} ≈ 固定1200 {results['secondary']['delta_rmse']['point']:+.4f}"
              if results.get("secondary_es", {}).get("status") == "OK" else "")
        penalty["_asymmetry_ablation_minus_v3base"] = float(infl)
    print("\n" + "=" * 72)
    for tag, c in (("固定iter版", cmp), ("ES版(補助)", cmp_es)):
        if c["status"] != "OK":
            print(f"[効果量比較 {tag}] SKIP（片方の A/B が未完了）")
            continue
        print(f"[効果量比較 {tag}] HMM sg={c['hmm_sg_effect']:+.6f}  "
              f"WARP sg={c['warp_sg_effect']:+.6f}  倍率={c['ratio_abs']:.2f}x")
        print(f"  差(HMM−WARP)={c['paired_diff_point']:+.6f} "
              f"95%CI [{c['paired_diff_ci95'][0]:+.6f}, {c['paired_diff_ci95'][1]:+.6f}]  "
              f"P(HMM の方が強い)={c['p_hmm_stronger']:.4f}")

    out = {
        "meta": {"n_boot": N_BOOT, "boot_seed": BOOT_SEED, "n_wells": n_well,
                 "n_rows": int(y.size), "xy": str(XY),
                 "note": "固定iter版(n_estimators=1200, early stopping 無効)のみ。ES版と絶対値比較不可。"},
        "variants_loaded": status,
        "pooled": pooled,
        "primary": results.get("primary"),
        "secondary": results.get("secondary"),
        "primary_es": results.get("primary_es"),
        "secondary_es": results.get("secondary_es"),
        "effect_comparison": cmp,
        "effect_comparison_es": cmp_es,
        "overtrain_penalty": penalty,
        "caveat_secondary": (
            "副A/B を固定1200 だけで読むな。ES版の ablation の best_iter は "
            "295/197/424/453/100 で全 fold が 1200 未満、v3base は 2959/177/2298/529/106 と "
            "1200 を跨ぐ。固定1200 は ablation 側だけを最適点の 3〜12倍まで過学習させるため "
            "⑦a の効果量が上振れする。ES版(secondary_es)を併読すること。"
        ),
    }
    (FINAL / "significance_fixed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    rows = []
    for name in ("primary", "secondary", "primary_es", "secondary_es"):
        r = results.get(name)
        if not r or r["status"] != "OK":
            continue
        for tag in ("rmse", "level", "swing"):
            s = r[f"delta_{tag}"]
            rows.append({"comparison": name, "pair": f"{r['pair'][0]} vs {r['pair'][1]}",
                         "metric": tag, "delta": s["point"],
                         "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"],
                         "p_improve": s["p_improve"]})
    pd.DataFrame(rows).to_csv(FINAL / "significance_fixed.csv", index=False)
    print(f"\n保存: {FINAL/'significance_fixed.json'}\n      {FINAL/'significance_fixed.csv'}")

    make_plots(results, boot_store, cmp, cmp_es, pooled)
    plot_confound(penalty, results)
    return 0


def plot_confound(penalty: dict, results: dict) -> None:
    """★固定1200 が変種ごとに違う過学習ペナルティを課すことを示す図."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import setup_japanese_font
    setup_japanese_font(verbose=False)

    items = [(k, v) for k, v in penalty.items() if not k.startswith("_")]
    if not items:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    labels = [k for k, _ in items]
    pens = [v["overtrain_penalty"] for _, v in items]
    ax1.bar(labels, pens, color=["#d62728" if p > 0.1 else "#7f7f7f" for p in pens], alpha=0.88)
    ax1.axhline(0, color="k", lw=1)
    for i, (lab, v) in enumerate(items):
        bi = v["es_best_iters"]
        ax1.text(i, v["overtrain_penalty"] + 0.012, f"{v['overtrain_penalty']:+.4f}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
        if bi:
            ax1.text(i, -0.045, f"ES best_iter\nmed={int(np.median(bi))}\n{bi}",
                     ha="center", va="top", fontsize=7, color="#333")
    ax1.axhline(0.0, color="k", lw=1)
    ax1.set_ylabel("固定1200 − ES版 の RMSE (ft)")
    ax1.set_title("固定1200 が課す過学習ペナルティ（変種ごとに非対称）\n"
                  "★ablation だけ best_iter が全 fold 1200 未満 → 3〜12倍の過学習",
                  fontsize=11)
    ax1.margins(y=0.35)
    ax1.tick_params(axis="x", labelsize=8, rotation=12)

    # 右: 副A/B の効果量が交絡でどう膨らむか
    if results.get("secondary", {}).get("status") == "OK" and \
       results.get("secondary_es", {}).get("status") == "OK":
        es = results["secondary_es"]["delta_rmse"]["point"]
        fx = results["secondary"]["delta_rmse"]["point"]
        asym = penalty.get("_asymmetry_ablation_minus_v3base", fx - es)
        ax2.bar(["ES版\n(真の⑦a効果)", "非対称ペナルティ\n(交絡)", "固定1200\n(観測値)"],
                [es, -asym, fx],
                color=["#2ca02c", "#d62728", "#1f77b4"], alpha=0.88)
        ax2.axhline(0, color="k", lw=1)
        for i, v in enumerate([es, -asym, fx]):
            ax2.text(i, v - 0.02, f"{v:+.4f}", ha="center", va="top",
                     fontsize=11, fontweight="bold")
        ax2.set_ylabel("ΔRMSE (ft)")
        ax2.set_title(f"副A/B の効果量分解\n観測 {fx:+.4f} = 真の効果 {es:+.4f} + 交絡 {-asym:+.4f}"
                      f"（交絡が {abs(asym/es):.1f} 倍）", fontsize=11)
        ax2.margins(y=0.25)
    fig.suptitle("★プロトコル交絡: 固定iter版だけで副A/Bを読んではいけない", fontsize=13)
    fig.tight_layout()
    fig.savefig(FINAL / "significance_fixed_confound.png", dpi=140)
    plt.close(fig)
    print(f"図: {FINAL}/significance_fixed_confound.png")


# ---------------------------------------------------------------- 図
def make_plots(results, boot_store, cmp, cmp_es, pooled):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import setup_japanese_font
    setup_japanese_font(verbose=False)

    ok = [n for n in ("primary", "secondary", "primary_es", "secondary_es")
          if results.get(n) and results[n]["status"] == "OK"]
    if not ok:
        print("図: 描ける比較が無い")
        return
    C = {"primary": "#1f77b4", "secondary": "#d62728",
         "primary_es": "#7fb3d5", "secondary_es": "#e8817f"}
    T = {"primary": "主A/B: v4 − v3base\n(⑦b HMM sg・固定1200)",
         "secondary": "副A/B: v3base − ablation\n(⑦a WARP sg・固定1200 ★上振れ)",
         "primary_es": "主A/B (ES版・補助)",
         "secondary_es": "副A/B (ES版・補助 ★こちらが妥当)"}

    # 図1 bootstrap 分布
    fig, axes = plt.subplots(1, len(ok), figsize=(6.5 * len(ok), 4.6), squeeze=False)
    for ax, n in zip(axes[0], ok):
        d, s = boot_store[n], results[n]["delta_rmse"]
        ax.hist(d, bins=80, color=C[n], alpha=0.75, edgecolor="none")
        ax.axvline(0, color="k", lw=1.4, ls="--", label="Δ=0")
        ax.axvline(s["point"], color="darkorange", lw=2, label=f"点推定 {s['point']:+.4f}")
        ax.axvspan(s["ci95_lo"], s["ci95_hi"], color="gray", alpha=0.22,
                   label=f"95%CI [{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]")
        ax.set_title(f"{T[n]}\nP(改善)={s['p_improve']:.4f}", fontsize=11)
        ax.set_xlabel("ΔRMSE (ft) ／ 負 = 改善")
        ax.set_ylabel("bootstrap 頻度")
        ax.legend(fontsize=8)
    fig.suptitle("井別 bootstrap (773井 復元抽出 ×10000) — 固定iter版", fontsize=13)
    fig.tight_layout()
    fig.savefig(FINAL / "significance_fixed_bootstrap.png", dpi=140)
    plt.close(fig)

    # 図2 fold 別
    fig, axes = plt.subplots(1, len(ok), figsize=(6.5 * len(ok), 4.6), squeeze=False)
    for ax, n in zip(axes[0], ok):
        r = results[n]
        a, b = r["pair"]
        f = sorted(r["folds"])
        dv = [r["folds"][k]["delta"] for k in f]
        bars = ax.bar([f"fold{k}" for k in f], dv,
                      color=["#2ca02c" if v < 0 else "#d62728" for v in dv], alpha=0.85)
        ax.axhline(0, color="k", lw=1)
        ax.axhline(r["delta_rmse"]["point"], color="darkorange", ls="--", lw=1.6,
                   label=f"pooled {r['delta_rmse']['point']:+.4f}")
        for bb, v in zip(bars, dv):
            ax.text(bb.get_x() + bb.get_width() / 2,
                    v + (0.012 if v >= 0 else -0.012), f"{v:+.3f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
        sd = r["fold_delta_stats"]["sd"]
        ax.set_title(f"{T[n]}\nfoldΔ sd={sd:.4f} / 同符号={r['fold_delta_stats']['all_same_sign']}",
                     fontsize=11)
        ax.set_ylabel("ΔRMSE (ft)")
        ax.legend(fontsize=8)
        ax.margins(y=0.22)
    fig.suptitle("fold 別の差 — 符号が揃っているか", fontsize=13)
    fig.tight_layout()
    fig.savefig(FINAL / "significance_fixed_folds.png", dpi=140)
    plt.close(fig)

    # 図3 level/swing 分解（固定iter版のみ）+ 効果量比較（両プロトコル）
    ok_fixed = [n for n in ("primary", "secondary") if n in ok]
    fig, axes = plt.subplots(1, len(ok_fixed) + 1, figsize=(5.6 * (len(ok_fixed) + 1), 4.6),
                             squeeze=False)
    for ax, n in zip(axes[0], ok_fixed):
        r = results[n]
        xs = ["RMSE", "level", "swing"]
        pts = [r[f"delta_{t}"]["point"] for t in ("rmse", "level", "swing")]
        los = [r[f"delta_{t}"]["ci95_lo"] for t in ("rmse", "level", "swing")]
        his = [r[f"delta_{t}"]["ci95_hi"] for t in ("rmse", "level", "swing")]
        err = np.array([np.array(pts) - np.array(los), np.array(his) - np.array(pts)])
        ax.bar(xs, pts, color=C[n], alpha=0.8, yerr=err, capsize=6)
        ax.axhline(0, color="k", lw=1)
        for i, v in enumerate(pts):
            ax.text(i, v * 1.02, f"{v:+.4f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        ax.set_title(T[n], fontsize=11)
        ax.set_ylabel("Δ (ft) ／ 負 = 改善")
        ax.margins(y=0.25)
    # 右端: 効果量の直接比較（固定iter版 と ES版 を並置）
    ax = axes[0][-1]
    if cmp.get("status") == "OK":
        x = np.arange(2)
        w = 0.36
        ax.bar(x - w / 2, [cmp["hmm_sg_effect"], cmp["warp_sg_effect"]], w,
               color=["#1f77b4", "#d62728"], alpha=0.9, label="固定1200")
        if cmp_es.get("status") == "OK":
            ax.bar(x + w / 2, [cmp_es["hmm_sg_effect"], cmp_es["warp_sg_effect"]], w,
                   color=["#7fb3d5", "#e8817f"], alpha=0.9, label="ES版")
        ax.axhline(0, color="k", lw=1)
        for xi, v in zip(x - w / 2, [cmp["hmm_sg_effect"], cmp["warp_sg_effect"]]):
            ax.text(xi, v * 1.02, f"{v:+.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        if cmp_es.get("status") == "OK":
            for xi, v in zip(x + w / 2, [cmp_es["hmm_sg_effect"], cmp_es["warp_sg_effect"]]):
                ax.text(xi, v * 1.02, f"{v:+.3f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(["⑦b HMM sg", "⑦a WARP sg"])
        t = f"効果量比較（固定1200 倍率 {cmp['ratio_abs']:.2f}x）\nP(HMM>WARP)={cmp['p_hmm_stronger']:.4f}"
        if cmp_es.get("status") == "OK":
            t += f" / ES版 {cmp_es['ratio_abs']:.2f}x"
        ax.set_title(t, fontsize=10)
        ax.set_ylabel("ΔRMSE (ft)")
        ax.legend(fontsize=8)
        ax.margins(y=0.25)
    else:
        ax.text(0.5, 0.5, "効果量比較 SKIP\n（副A/B 未完了）", ha="center", va="center",
                fontsize=12, transform=ax.transAxes)
        ax.axis("off")
    fig.suptitle("level / swing 分解と効果量比較 — 固定iter版", fontsize=13)
    fig.tight_layout()
    fig.savefig(FINAL / "significance_fixed_decomp.png", dpi=140)
    plt.close(fig)
    print(f"図: {FINAL}/significance_fixed_{{bootstrap,folds,decomp}}.png")


if __name__ == "__main__":
    raise SystemExit(main())

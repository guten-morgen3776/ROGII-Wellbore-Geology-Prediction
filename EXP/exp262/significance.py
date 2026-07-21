#!/usr/bin/env python3
"""exp262 Step1 ⑦b の効果検定 — v4 (hmm_sg あり) vs v3base (なし).

「差が本物か分散か」を判定する。判断材料は4つ:
  1. fold 別 RMSE の符号と大きさ（fold 間 sd と比較）
  2. 井別 bootstrap（773井を復元抽出 × 1000）で差の CI と P(v4 < v3base)
  3. 誤差の level / swing 分解（改善がどちらに乗ったか）
  4. v4 の新規特徴（hmm_sg_*, warp_sg_minus_hmm_sg）の gain 順位と使用実績

★重要な限界（結論に必ず併記すること）:
  この bootstrap は「井のサンプリング分散」だけを測る。学習の分散（seed / 特徴サブサンプル /
  early stopping の揺れ）は測っていない。両変種は seed=42 の単発 run なので、
  bootstrap CI は真の A/B 不確実性の *下限* である。
  → [WARP A/B の分散フロア] の教訓（fold間 sd 1.57 / 設定間 0.59）を踏まえ、
     bootstrap CI が 0 を跨がなくても fold 符号が割れていれば「分散」と読むべき。

出力: artifacts/final/step1_significance.{json,csv} と PNG 3枚。
冪等: 走っている変種だけを使い、無いものは "not_run" と記録する。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
MODELB = ART / "modelb"
FINAL = ART / "final"
XY = Path(
    "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp242/artifacts/full/Xy.parquet"
)

N_BOOT = 1000
BOOT_SEED = 20260720

# 比較する変種。(tag, ラベル)
VARIANTS = [
    ("v4_full773", "v4"),
    ("v3base_full773", "v3base"),
    ("v2repro_full773", "v2repro"),
    ("ablation_full773", "ablation_no_warpsg"),
]
# 中心的 A/B
PRIMARY = ("v4", "v3base")

# v4 の新規特徴は「v4 の特徴集合 − v3base の特徴集合」で厳密に定義する（名前の当て推量をしない）。
# 下のカテゴリは報告時の分類にのみ使う。
def classify_new(name: str) -> str:
    if name.startswith("hmm_sg_"):
        return "hmm_sg_sidecar"          # ⑦b の sg pass 本体
    if name == "hmm_base_d":
        return "hmm_anchor"              # 生 HMM アンカー
    if "warp" in name and "hmm" in name:
        return "cross_warp_x_hmm"        # ★二原点不一致（設計書が最重要とした4列）
    if "tri" in name:
        return "tri_blend"
    if "hmm" in name:
        return "cross_hmm_other"
    return "other"


# ---------------------------------------------------------------- 読み込み


def load_variant(tag: str) -> dict | None:
    """完了した run だけを返す。未完了/未実行は None。"""
    d = MODELB / tag
    oof_p, sm_p = d / "oof.npy", d / "summary.json"
    if not (oof_p.exists() and sm_p.exists()):
        return None
    oof = np.load(oof_p)
    if not np.isfinite(oof).all():
        return None  # 途中結果
    sm = json.loads(sm_p.read_text(encoding="utf-8"))
    imp_p = d / "feature_importances.csv"
    imp = pd.read_csv(imp_p) if imp_p.exists() else None
    return {"tag": tag, "dir": d, "oof": oof, "summary": sm, "imp": imp}


def load_truth() -> tuple[np.ndarray, np.ndarray]:
    """well と target のみ読む（RAM 16GB 制約: 252列を読むな）."""
    df = pd.read_parquet(XY, columns=["well", "target"])
    return df["well"].astype(str).to_numpy(), df["target"].to_numpy(np.float64)


# ---------------------------------------------------------------- 指標


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - np.asarray(p, np.float64)) ** 2)))


def level_swing(codes: np.ndarray, n_wells: int, y: np.ndarray, p: np.ndarray) -> dict:
    """train_modelb.diagnose_level_shape と同一定義（井平均=level / 残り=swing）."""
    p = np.asarray(p, np.float64)
    cnt = np.bincount(codes, minlength=n_wells).astype(np.float64)
    mp = np.bincount(codes, weights=p, minlength=n_wells) / cnt
    mt = np.bincount(codes, weights=y, minlength=n_wells) / cnt
    lp, lt = mp[codes], mt[codes]
    return {
        "level_resid": float(np.sqrt(np.mean((lp - lt) ** 2))),
        "swing_resid": float(np.sqrt(np.mean(((p - lp) - (y - lt)) ** 2))),
    }


def per_well_stats(codes: np.ndarray, n_wells: int, y: np.ndarray, p: np.ndarray) -> dict:
    """bootstrap 用の井別十分統計量。

    pooled RMSE は sqrt(Σ SSE / Σ n) なので、井別の (SSE, n) があれば
    井の復元抽出は行列を触らずに再計算できる。
    level/swing も井別に分解できるので同時に持つ。
    """
    p = np.asarray(p, np.float64)
    e = p - y
    n = np.bincount(codes, minlength=n_wells).astype(np.float64)
    sse = np.bincount(codes, weights=e * e, minlength=n_wells)
    # level: 井平均誤差の二乗を、その井の行数で重み付けしたもの
    mean_e = np.bincount(codes, weights=e, minlength=n_wells) / n
    sse_level = n * mean_e**2
    sse_swing = sse - sse_level  # 恒等式: SSE = n*mean_e^2 + Σ(e-mean_e)^2
    return {"n": n, "sse": sse, "sse_level": sse_level, "sse_swing": sse_swing,
            "mean_e": mean_e, "rmse_w": np.sqrt(sse / n)}


# ---------------------------------------------------------------- bootstrap


def bootstrap_diff(sa: dict, sb: dict, n_boot: int, seed: int) -> dict:
    """井を復元抽出して RMSE 差 (a - b) の分布を作る。両変種で同じ再抽出を使う（対応あり）."""
    rng = np.random.default_rng(seed)
    n_wells = len(sa["n"])
    idx = rng.integers(0, n_wells, size=(n_boot, n_wells))

    def pooled(s, key="sse"):
        num = s[key][idx].sum(axis=1)
        den = s["n"][idx].sum(axis=1)
        return np.sqrt(num / den)

    ra, rb = pooled(sa), pooled(sb)
    d = ra - rb
    la, lb = pooled(sa, "sse_level"), pooled(sb, "sse_level")
    wa, wb = pooled(sa, "sse_swing"), pooled(sb, "sse_swing")
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "point_estimate": float(np.sqrt(sa["sse"].sum() / sa["n"].sum())
                                - np.sqrt(sb["sse"].sum() / sb["n"].sum())),
        "boot_mean": float(d.mean()),
        "boot_sd": float(d.std(ddof=1)),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "ci90": [float(np.percentile(d, 5.0)), float(np.percentile(d, 95.0))],
        "p_a_better": float((d < 0).mean()),
        "level_diff_point": float(np.sqrt(sa["sse_level"].sum() / sa["n"].sum())
                                  - np.sqrt(sb["sse_level"].sum() / sb["n"].sum())),
        "level_diff_ci95": [float(np.percentile(la - lb, 2.5)),
                            float(np.percentile(la - lb, 97.5))],
        "p_a_better_level": float(((la - lb) < 0).mean()),
        "swing_diff_point": float(np.sqrt(sa["sse_swing"].sum() / sa["n"].sum())
                                  - np.sqrt(sb["sse_swing"].sum() / sb["n"].sum())),
        "swing_diff_ci95": [float(np.percentile(wa - wb, 2.5)),
                            float(np.percentile(wa - wb, 97.5))],
        "p_a_better_swing": float(((wa - wb) < 0).mean()),
        "_draws": d,
    }


def sign_test(sa: dict, sb: dict) -> dict:
    """井別 RMSE の符号検定（bootstrap とは独立な補助指標）."""
    d = sa["rmse_w"] - sb["rmse_w"]
    n_better = int((d < 0).sum())
    n_worse = int((d > 0).sum())
    n = n_better + n_worse
    # 正規近似の両側 p（n が大きいので十分）
    if n:
        z = (n_better - n / 2) / np.sqrt(n / 4)
        from math import erfc, sqrt
        p = float(erfc(abs(z) / sqrt(2)))
    else:
        z, p = 0.0, 1.0
    return {"n_wells_a_better": n_better, "n_wells_b_better": n_worse,
            "frac_a_better": float(n_better / max(n, 1)),
            "z": float(z), "p_two_sided": p,
            "median_per_well_delta": float(np.median(d)),
            "mean_per_well_delta": float(d.mean())}


# ---------------------------------------------------------------- 特徴


def feature_list(v: dict) -> list[str]:
    """その run が実際に使った特徴名の並び（features.json を優先、無ければ importances）."""
    p = v["dir"] / "features.json"
    if p.exists():
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            for k in ("features", "feats", "columns"):
                if k in obj and isinstance(obj[k], list):
                    return [str(x) for x in obj[k]]
        elif isinstance(obj, list):
            return [str(x) for x in obj]
    if v["imp"] is not None:
        return v["imp"].iloc[:, 0].astype(str).tolist()
    return []


def new_feature_report(va: dict, vb: dict | None) -> dict:
    """v4 の新規特徴 = v4 の特徴集合 − v3base の特徴集合。gain 順位と使用実績を出す."""
    imp = va["imp"]
    if imp is None:
        return {"status": "no_feature_importances"}
    df = imp.copy()
    fcol = "feature" if "feature" in df.columns else df.columns[0]
    gcol = "gain" if "gain" in df.columns else df.columns[1]
    scol = "split" if "split" in df.columns else None
    df[fcol] = df[fcol].astype(str)
    df = df.sort_values(gcol, ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    total = float(df[gcol].sum())
    df["gain_pct"] = 100.0 * df[gcol] / total if total > 0 else 0.0

    fa = set(feature_list(va)) or set(df[fcol])
    fb = set(feature_list(vb)) if vb is not None else set()
    if fb:
        new_names = fa - fb
        basis = "set_difference_v4_minus_v3base"
    else:  # 対照が無い場合のフォールバック（名前規則）
        new_names = {n for n in fa if classify_new(n) != "other"}
        basis = "name_rule_fallback_v3base_missing"

    new = df[df[fcol].isin(new_names)]
    rows = []
    for _, r in new.iterrows():
        used = bool((r[scol] if scol else r[gcol]) > 0)
        rows.append({
            "feature": r[fcol], "category": classify_new(r[fcol]),
            "rank": int(r["rank"]), "gain_pct": float(r["gain_pct"]),
            "split": int(r[scol]) if scol else None, "used": used,
        })
    rows.sort(key=lambda x: x["rank"])

    by_cat: dict[str, dict] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"n": 0, "n_used": 0, "gain_pct": 0.0,
                                              "best_rank": 10**9})
        c["n"] += 1
        c["n_used"] += int(r["used"])
        c["gain_pct"] += r["gain_pct"]
        c["best_rank"] = min(c["best_rank"], r["rank"])

    n_used = sum(1 for r in rows if r["used"])
    return {
        "basis": basis,
        "n_features_total": int(len(df)),
        "n_new_features": len(rows),
        "n_new_missing_from_importances": int(len(new_names) - len(rows)),
        "n_used": n_used, "n_dead": len(rows) - n_used,
        "total_gain_pct": float(new["gain_pct"].sum()),
        "best_rank": int(new["rank"].min()) if len(new) else None,
        "by_category": by_cat,
        "features": rows,
    }


# ---------------------------------------------------------------- 図


def make_plots(res: dict, boot: dict | None, sa: dict | None, sb: dict | None,
               a_lbl: str, b_lbl: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE))
    try:
        from common import setup_japanese_font
        setup_japanese_font(verbose=False)
    except Exception as e:  # フォント不在でも図は出す
        print(f"[warn] 日本語フォント設定に失敗: {e}", flush=True)

    out = []
    FINAL.mkdir(parents=True, exist_ok=True)

    # --- 図1: fold 別 RMSE と差
    folds = res.get("fold_table", [])
    if folds:
        fdf = pd.DataFrame(folds)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        x = np.arange(len(fdf))
        w = 0.38
        ax[0].bar(x - w / 2, fdf["rmse_a"], w, label=a_lbl, color="#3b7dd8")
        ax[0].bar(x + w / 2, fdf["rmse_b"], w, label=b_lbl, color="#d8763b")
        ax[0].set_xticks(x); ax[0].set_xticklabels([f"fold{int(f)}" for f in fdf["fold"]])
        ax[0].set_ylabel("RMSE (ft)"); ax[0].legend()
        ax[0].set_title(f"fold別 RMSE（fold間 sd={fdf['rmse_b'].std(ddof=1):.3f}）")
        cols = ["#2a9d5c" if v < 0 else "#c0392b" for v in fdf["delta"]]
        ax[1].bar(x, fdf["delta"], color=cols)
        ax[1].axhline(0, color="k", lw=1)
        ax[1].set_xticks(x); ax[1].set_xticklabels([f"fold{int(f)}" for f in fdf["fold"]])
        ax[1].set_ylabel(f"Δ RMSE ({a_lbl} − {b_lbl})")
        ax[1].set_title("fold別の差（緑=v4が良い）")
        fig.suptitle(f"exp262 ⑦b: {a_lbl} vs {b_lbl} — fold別分解", fontsize=13)
        fig.tight_layout()
        p = FINAL / "step1_fold_delta.png"
        fig.savefig(p, dpi=130); plt.close(fig); out.append(str(p))

    # --- 図2: bootstrap 分布
    if boot is not None:
        d = boot["_draws"]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.hist(d, bins=60, color="#3b7dd8", alpha=0.85)
        ax.axvline(0, color="k", lw=1.5, label="差なし")
        ax.axvline(boot["point_estimate"], color="#c0392b", lw=2,
                   label=f"点推定 {boot['point_estimate']:+.4f}")
        ax.axvline(boot["ci95"][0], color="#555", ls="--", lw=1)
        ax.axvline(boot["ci95"][1], color="#555", ls="--", lw=1,
                   label=f"95%CI [{boot['ci95'][0]:+.4f}, {boot['ci95'][1]:+.4f}]")
        ax.set_xlabel(f"Δ pooled RMSE ({a_lbl} − {b_lbl})  ft")
        ax.set_ylabel("頻度")
        ax.set_title(f"井別bootstrap {boot['n_boot']}回 — P({a_lbl}<{b_lbl})={boot['p_a_better']:.3f}")
        ax.legend(fontsize=9)
        fig.tight_layout()
        p = FINAL / "step1_bootstrap.png"
        fig.savefig(p, dpi=130); plt.close(fig); out.append(str(p))

    # --- 図3: level/swing 分解 + 井別デルタ
    if sa is not None and sb is not None:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ls = res.get("level_swing", {})
        keys = ["rmse", "level_resid", "swing_resid"]
        va = [ls.get(a_lbl, {}).get(k, np.nan) for k in keys]
        vb = [ls.get(b_lbl, {}).get(k, np.nan) for k in keys]
        x = np.arange(3); w = 0.38
        ax[0].bar(x - w / 2, va, w, label=a_lbl, color="#3b7dd8")
        ax[0].bar(x + w / 2, vb, w, label=b_lbl, color="#d8763b")
        for i, (p1, p2) in enumerate(zip(va, vb)):
            ax[0].text(i, max(p1, p2) * 1.02, f"{p1 - p2:+.4f}", ha="center", fontsize=9)
        ax[0].set_xticks(x); ax[0].set_xticklabels(["pooled RMSE", "level", "swing"])
        ax[0].set_ylabel("ft"); ax[0].legend(); ax[0].set_title("誤差分解（数値は差）")

        d = sa["rmse_w"] - sb["rmse_w"]
        ax[1].hist(d, bins=60, color="#7a5cc0", alpha=0.85)
        ax[1].axvline(0, color="k", lw=1.5)
        ax[1].axvline(np.median(d), color="#c0392b", lw=2,
                      label=f"中央値 {np.median(d):+.4f}")
        ax[1].set_xlabel(f"井別 RMSE 差 ({a_lbl} − {b_lbl}) ft")
        ax[1].set_ylabel("井数"); ax[1].legend()
        ax[1].set_title(f"井別デルタ（{int((d < 0).sum())}/{len(d)} 井で {a_lbl} が良い）")
        fig.suptitle(f"exp262 ⑦b: {a_lbl} vs {b_lbl} — level/swing と井別分布", fontsize=13)
        fig.tight_layout()
        p = FINAL / "step1_level_swing.png"
        fig.savefig(p, dpi=130); plt.close(fig); out.append(str(p))

    return out


# ---------------------------------------------------------------- main


def main() -> int:
    FINAL.mkdir(parents=True, exist_ok=True)
    loaded, missing = {}, []
    for tag, lbl in VARIANTS:
        v = load_variant(tag)
        if v is None:
            missing.append(lbl)
            print(f"[skip] {lbl} ({tag}): 未完了または未実行", flush=True)
        else:
            loaded[lbl] = v
            print(f"[ok]   {lbl} ({tag}): rmse={v['summary']['rmse']:.6f}", flush=True)

    res: dict = {
        "experiment": "exp262 Step1 ⑦b significance",
        "primary_ab": {"a": PRIMARY[0], "b": PRIMARY[1]},
        "variants_loaded": sorted(loaded),
        "variants_not_run": missing,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
    }

    if not loaded:
        res["status"] = "NO_RUNS_COMPLETE"
        (FINAL / "step1_significance.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("完了した run が無い。学習の終了を待て。", flush=True)
        return 1

    print("[load] Xy.parquet から well/target のみ読む …", flush=True)
    wells, y = load_truth()
    uniq, codes = np.unique(wells, return_inverse=True)
    n_wells = len(uniq)
    res["n_rows"], res["n_wells"] = int(len(y)), int(n_wells)
    print(f"[load] rows={len(y):,} wells={n_wells}", flush=True)

    # 全変種の指標
    stats, ls_tbl = {}, {}
    for lbl, v in loaded.items():
        oof = v["oof"]
        if len(oof) != len(y):
            raise SystemExit(f"{lbl}: 行数不一致 oof={len(oof)} y={len(y)}")
        stats[lbl] = per_well_stats(codes, n_wells, y, oof)
        ls = level_swing(codes, n_wells, y, oof)
        ls["rmse"] = rmse(y, oof)
        ls["rmse_from_summary"] = float(v["summary"]["rmse"])
        ls["recompute_delta"] = ls["rmse"] - ls["rmse_from_summary"]
        ls_tbl[lbl] = ls
    res["level_swing"] = ls_tbl

    a_lbl, b_lbl = PRIMARY
    boot = None
    if a_lbl in loaded and b_lbl in loaded:
        # 1. fold 別
        fa = {f["fold"]: f for f in loaded[a_lbl]["summary"]["folds"]}
        fb = {f["fold"]: f for f in loaded[b_lbl]["summary"]["folds"]}
        ftab = []
        for k in sorted(set(fa) & set(fb)):
            if k == 0:
                continue  # 0 = pooled
            ftab.append({
                "fold": int(k),
                "rmse_a": fa[k]["rmse"], "rmse_b": fb[k]["rmse"],
                "delta": fa[k]["rmse"] - fb[k]["rmse"],
                "sign": "a_better" if fa[k]["rmse"] < fb[k]["rmse"] else "b_better",
                "level_a": fa[k].get("level_resid"), "level_b": fb[k].get("level_resid"),
                "swing_a": fa[k].get("swing_resid"), "swing_b": fb[k].get("swing_resid"),
                "best_iter_a": fa[k].get("best_iteration"),
                "best_iter_b": fb[k].get("best_iteration"),
            })
        res["fold_table"] = ftab
        if ftab:
            dl = np.array([r["delta"] for r in ftab])
            rb = np.array([r["rmse_b"] for r in ftab])
            res["fold_summary"] = {
                "n_folds": len(ftab),
                "n_folds_a_better": int((dl < 0).sum()),
                "n_folds_b_better": int((dl > 0).sum()),
                "delta_mean": float(dl.mean()), "delta_sd": float(dl.std(ddof=1)),
                "delta_min": float(dl.min()), "delta_max": float(dl.max()),
                "fold_rmse_sd_b": float(rb.std(ddof=1)),
                "signal_to_fold_noise": float(abs(dl.mean()) / rb.std(ddof=1)),
            }

        # 2. bootstrap
        print(f"[boot] 井別 bootstrap {N_BOOT}回 …", flush=True)
        boot = bootstrap_diff(stats[a_lbl], stats[b_lbl], N_BOOT, BOOT_SEED)
        res["bootstrap"] = {k: v for k, v in boot.items() if k != "_draws"}
        res["sign_test"] = sign_test(stats[a_lbl], stats[b_lbl])

        # 井別の外れ値（どの井が動いたか）
        dw = stats[a_lbl]["rmse_w"] - stats[b_lbl]["rmse_w"]
        order = np.argsort(dw)
        res["top_wells_a_better"] = [
            {"well": str(uniq[i]), "delta": float(dw[i]),
             "rmse_a": float(stats[a_lbl]["rmse_w"][i]),
             "rmse_b": float(stats[b_lbl]["rmse_w"][i]),
             "n": int(stats[a_lbl]["n"][i])} for i in order[:10]]
        res["top_wells_b_better"] = [
            {"well": str(uniq[i]), "delta": float(dw[i]),
             "rmse_a": float(stats[a_lbl]["rmse_w"][i]),
             "rmse_b": float(stats[b_lbl]["rmse_w"][i]),
             "n": int(stats[a_lbl]["n"][i])} for i in order[::-1][:10]]

    # 4. v4 の新規特徴（v3base との集合差で厳密に定義）
    if a_lbl in loaded:
        res["new_features_v4"] = new_feature_report(loaded[a_lbl], loaded.get(b_lbl))

    # 他変種との位置関係（参考）
    res["all_variant_rmse"] = {lbl: ls_tbl[lbl]["rmse"] for lbl in sorted(ls_tbl)}

    # --- 結論の自動判定
    if boot is not None:
        fs = res.get("fold_summary", {})
        ci = boot["ci95"]
        ci_excludes_zero = ci[0] * ci[1] > 0
        folds_consistent = fs.get("n_folds_a_better", 0) in (0, fs.get("n_folds", 5))
        snr = fs.get("signal_to_fold_noise", 0.0)
        if ci_excludes_zero and folds_consistent:
            verdict, conf = "REAL", "bootstrap CI が0を跨がず、fold の符号も全一致"
        elif ci_excludes_zero and not folds_consistent:
            verdict, conf = "LIKELY_REAL_BUT_FOLD_SPLIT", (
                "bootstrap CI は0を跨がないが fold 符号が割れる。"
                "bootstrap は井サンプリング分散のみで学習分散を含まないため過小評価。"
                "WARP A/B の分散フロアの教訓に照らすと確定はできない")
        elif not ci_excludes_zero and folds_consistent:
            verdict, conf = "INCONCLUSIVE", "fold 符号は一致するが bootstrap CI が0を跨ぐ"
        else:
            verdict, conf = "NOISE", "CI が0を跨ぎ fold 符号も割れる＝分散と区別できない"
        res["verdict"] = {
            "call": verdict, "reason": conf,
            "point_estimate": boot["point_estimate"],
            "ci95": ci,
            "p_a_better": boot["p_a_better"],
            "ci_excludes_zero": bool(ci_excludes_zero),
            "folds_consistent": bool(folds_consistent),
            "signal_to_fold_noise": snr,
            "caveat": ("bootstrap は井の再抽出のみ。seed/学習分散は未測定。"
                       "両変種とも seed=42 の単発 run なので CI は不確実性の下限。"),
        }

    # --- 保存
    (FINAL / "step1_significance.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")

    csv_rows = []
    for lbl in sorted(ls_tbl):
        csv_rows.append({"variant": lbl, "scope": "pooled",
                         "rmse": ls_tbl[lbl]["rmse"],
                         "level_resid": ls_tbl[lbl]["level_resid"],
                         "swing_resid": ls_tbl[lbl]["swing_resid"]})
    for r in res.get("fold_table", []):
        csv_rows.append({"variant": f"{a_lbl}-vs-{b_lbl}", "scope": f"fold{r['fold']}",
                         "rmse": r["delta"], "level_resid": None, "swing_resid": None})
    pd.DataFrame(csv_rows).to_csv(FINAL / "step1_significance.csv", index=False)

    pngs = make_plots(res, boot, stats.get(a_lbl), stats.get(b_lbl), a_lbl, b_lbl)
    res["figures"] = pngs

    # --- コンソール要約
    print("\n" + "=" * 66)
    print("exp262 Step1 ⑦b — v4 vs v3base 有意性")
    print("=" * 66)
    for lbl in sorted(ls_tbl):
        m = ls_tbl[lbl]
        print(f"  {lbl:20s} rmse={m['rmse']:.6f}  level={m['level_resid']:.6f}  "
              f"swing={m['swing_resid']:.6f}")
    if boot is not None:
        print(f"\n  点推定 Δ({a_lbl}−{b_lbl}) = {boot['point_estimate']:+.6f} ft")
        print(f"  95%CI [{boot['ci95'][0]:+.6f}, {boot['ci95'][1]:+.6f}]  "
              f"90%CI [{boot['ci90'][0]:+.6f}, {boot['ci90'][1]:+.6f}]")
        print(f"  P({a_lbl} < {b_lbl}) = {boot['p_a_better']:.4f}   boot_sd={boot['boot_sd']:.6f}")
        st = res["sign_test"]
        print(f"  井別符号: {st['n_wells_a_better']}/{st['n_wells_a_better'] + st['n_wells_b_better']} "
              f"で {a_lbl} 優位 (p={st['p_two_sided']:.4g})")
        print(f"  fold: {res['fold_summary']}")
        print(f"  判定: {res['verdict']['call']} — {res['verdict']['reason']}")
    if "new_features_v4" in res:
        nf = res["new_features_v4"]
        print(f"\n  v4 新規特徴 ({nf.get('basis')}): n={nf.get('n_new_features')} "
              f"使用={nf.get('n_used')} 死={nf.get('n_dead')} "
              f"合計gain={nf.get('total_gain_pct', 0):.3f}%  最高順位={nf.get('best_rank')}")
        for c, s in sorted(nf.get("by_category", {}).items(),
                           key=lambda kv: -kv[1]["gain_pct"]):
            print(f"    {c:20s} n={s['n']:3d} used={s['n_used']:3d} "
                  f"gain={s['gain_pct']:.3f}%  best_rank={s['best_rank']}")
        for r in nf.get("features", [])[:12]:
            print(f"      #{r['rank']:<4d} {r['feature']:38s} gain={r['gain_pct']:.4f}% "
                  f"split={r['split']}")
        pd.DataFrame(nf.get("features", [])).to_csv(
            FINAL / "step1_new_features_v4.csv", index=False)
    if missing:
        print(f"\n  ⚠ 未走: {missing}")
    print(f"\n  出力: {FINAL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

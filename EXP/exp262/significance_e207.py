#!/usr/bin/env python3
"""exp262 Phase4 — e207(raw WARP, 単一seed)版での有意性検定.

★背景: これまでの exp262 学習成果物は exp229(S=3 multi-seed ens)WARP で作られていた。
   これは誤り(exp229 は blend で負ける: multi-seed 平均が脱相関を殺す)。
   本スクリプトは exp207 raw WARP で全部作り直した ES版 OOF を検定する。

★プロトコル(FINDINGS §6.4 の交絡教訓): 全変種 ES版(early_stopping 有効)で読む。
   固定1200 は ablation を過学習させ副A/Bに交絡を生むため e207 では作らない。

主 A/B : v4 − v3base        = ⑦b HMM sg pass の効果
副 A/B : v3base − ablation  = ⑦a WARP sg pass の効果

比較基準: exp229 版(退避済み _e229_archive/modelb/*_full773 の ES版 OOF)を
          同一ハーネスで**再計算**して並べる(FINDINGS §6 の数値の転記でなく実測)。

出力: artifacts/final/significance_e207.{json,csv,png}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ART = HERE / "artifacts"
MODELB = ART / "modelb"
ARCHIVE = ART / "_e229_archive" / "modelb"
FINAL = ART / "final"
XY = Path(
    "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp242/artifacts/full/Xy.parquet"
)

N_BOOT = 10000
BOOT_SEED = 20260720          # ★task 指定(e229 版の 20260721 とは別)
N_SPLITS = 5

# e207 ES版の出力先候補(Phase3 が --tag で作る。新しい ES dir を解決する)
E207_VARIANTS = {
    "v4":       ["v4_full773"],
    "v3base":   ["v3base_full773"],
    "ablation": ["ablation_full773", "ablation_no_warpsg_full773"],
    "v2repro":  ["v2repro_full773"],   # ★full249 アンカー=WARP 非関与。無傷で流用
}
# exp229 版(退避済み)。ES版のみ。
E229_VARIANTS = {
    "v4":       "v4_full773",
    "v3base":   "v3base_full773",
    "ablation": "ablation_full773",
}


def _resolve_e207(names: list[str]) -> Path | None:
    """modelb/ から ES版(fixed1200/smoke を除く)の oof.npy を解決。最新 mtime を返す。"""
    cands = []
    for nm in names:
        d = MODELB / nm
        p = d / "oof.npy"
        if "fixed1200" in nm or "smoke" in nm:
            continue
        if p.exists():
            cands.append(p)
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def load_oofs() -> tuple[dict, dict, list]:
    """e207 と e229 の OOF を読む。存在するものだけ。"""
    e207, e229, status = {}, {}, []
    for label, names in E207_VARIANTS.items():
        p = _resolve_e207(names)
        if p is not None:
            arr = np.load(p)
            e207[label] = arr
            sp = p.parent / "summary.json"
            summ = json.loads(sp.read_text()) if sp.exists() else {}
            status.append({"gen": "e207", "label": label, "loaded": True,
                           "path": str(p), "n_rows": int(arr.size),
                           "n_features": summ.get("n_features"),
                           "rmse_reported": summ.get("rmse"),
                           "mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                                                  time.localtime(p.stat().st_mtime))})
        else:
            status.append({"gen": "e207", "label": label, "loaded": False,
                           "reason": f"未生成 (探索: {names})",
                           "searched": [str(MODELB / n) for n in names]})
    for label, nm in E229_VARIANTS.items():
        p = ARCHIVE / nm / "oof.npy"
        if p.exists():
            e229[label] = np.load(p)
            status.append({"gen": "e229", "label": label, "loaded": True, "path": str(p)})
        else:
            status.append({"gen": "e229", "label": label, "loaded": False,
                           "reason": "退避 e229 OOF が無い", "path": str(p)})
    return e207, e229, status


def load_truth() -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(XY, columns=["well", "target"])
    return df["well"].astype(str).to_numpy(), df["target"].to_numpy(np.float64)


def fold_ids(wells: np.ndarray, y: np.ndarray) -> np.ndarray:
    from sklearn.model_selection import GroupKFold
    n = wells.size
    fid = np.zeros(n, np.int32)
    for f, (_, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(np.arange(n), y, wells), 1):
        fid[va] = f
    return fid


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def level_swing(codes, n_well, y, p):
    cnt = np.bincount(codes, minlength=n_well).astype(np.float64)
    my = np.bincount(codes, weights=y, minlength=n_well) / cnt
    mp = np.bincount(codes, weights=p, minlength=n_well) / cnt
    lev = mp[codes] - my[codes]
    swi = (p - mp[codes]) - (y - my[codes])
    return float(np.sqrt(np.mean(lev ** 2))), float(np.sqrt(np.mean(swi ** 2)))


def per_well_stats(codes, n_well, y, p):
    cnt = np.bincount(codes, minlength=n_well).astype(np.float64)
    sse = np.bincount(codes, weights=(y - p) ** 2, minlength=n_well)
    my = np.bincount(codes, weights=y, minlength=n_well) / cnt
    mp = np.bincount(codes, weights=p, minlength=n_well) / cnt
    sse_lev = cnt * (mp - my) ** 2
    sse_swi = sse - sse_lev
    return {"n": cnt, "sse": sse, "sse_level": sse_lev, "sse_swing": np.maximum(sse_swi, 0.0)}


def boot_delta(A, B, key, idx):
    nA = A["n"][idx].sum(1)
    ra = np.sqrt(A[key][idx].sum(1) / nA)
    rb = np.sqrt(B[key][idx].sum(1) / nA)
    return ra - rb


def summarize(d, point):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"point": point, "boot_mean": float(d.mean()),
            "ci95_lo": float(lo), "ci95_hi": float(hi),
            "p_improve": float((d < 0).mean()),
            "ci_excludes_zero": bool(lo < 0 and hi < 0) or bool(lo > 0 and hi > 0)}


def run_ab(a_lab, b_lab, preds, stats, pooled, fid, y, idx, n_well):
    A, B = stats[a_lab], stats[b_lab]
    r = {"pair": [a_lab, b_lab], "status": "OK",
         "rmse": {a_lab: pooled[a_lab]["rmse"], b_lab: pooled[b_lab]["rmse"]}}
    for key, tag in (("sse", "rmse"), ("sse_level", "level"), ("sse_swing", "swing")):
        point = pooled[a_lab][tag] - pooled[b_lab][tag]
        d = boot_delta(A, B, key, idx)
        r[f"delta_{tag}"] = summarize(d, point)
        if tag == "rmse":
            r["_boot"] = d
    fr = {}
    for f in range(1, N_SPLITS + 1):
        m = fid == f
        ra, rb = rmse(y[m], preds[a_lab][m]), rmse(y[m], preds[b_lab][m])
        fr[int(f)] = {a_lab: ra, b_lab: rb, "delta": ra - rb}
    r["folds"] = fr
    dv = np.array([fr[f]["delta"] for f in fr])
    sd_d = float(dv.std(ddof=1)); se = sd_d / np.sqrt(dv.size)
    tstat = float(dv.mean() / se) if se > 0 else float("inf")
    try:
        from scipy import stats as _st
        pval = float(_st.t.sf(abs(tstat), dv.size - 1) * 2)
    except Exception:
        pval = None
    r["fold_delta_stats"] = {"mean": float(dv.mean()), "sd": sd_d,
                             "min": float(dv.min()), "max": float(dv.max()),
                             "n_negative": int((dv < 0).sum()), "n_folds": int(dv.size),
                             "all_same_sign": bool((dv < 0).all() or (dv > 0).all()),
                             "paired_t": tstat, "paired_t_pvalue_2sided": pval}
    r["fold_rmse_sd"] = {a_lab: float(np.std([fr[f][a_lab] for f in fr], ddof=1)),
                         b_lab: float(np.std([fr[f][b_lab] for f in fr], ddof=1))}
    na = A["n"]; wa = np.sqrt(A["sse"] / na); wb = np.sqrt(B["sse"] / na)
    r["per_well"] = {"n_wells_A_better": int((wa < wb).sum()),
                     "n_wells_B_better": int((wa > wb).sum()),
                     "median_delta_well_rmse": float(np.median(wa - wb))}
    return r


def build_stats(preds, codes, n_well, y, fid):
    stats, pooled = {}, {}
    for lab, p in preds.items():
        stats[lab] = per_well_stats(codes, n_well, y, p)
        lev, swi = level_swing(codes, n_well, y, p)
        pooled[lab] = {"rmse": rmse(y, p), "level": lev, "swing": swi,
                       "folds": {int(f): rmse(y[fid == f], p[fid == f])
                                 for f in range(1, N_SPLITS + 1)}}
    return stats, pooled


def main() -> int:
    FINAL.mkdir(parents=True, exist_ok=True)
    e207, e229, status = load_oofs()

    print("=" * 74)
    print("読み込んだ OOF")
    print("=" * 74)
    for s in status:
        if s["loaded"]:
            extra = (f" feats={s.get('n_features')} rmse(report)={s.get('rmse_reported')}"
                     f" mtime={s.get('mtime','-')}" if s["gen"] == "e207" else "")
            print(f"  ✅ [{s['gen']}] {s['label']:10s} {s['path']}{extra}")
        else:
            print(f"  ❌ [{s['gen']}] {s['label']:10s} MISSING — {s.get('reason')}")
    print()

    need = ["v4", "v3base", "ablation"]
    missing = [k for k in need if k not in e207]
    if missing:
        print(f"★ e207 の必須 OOF が未生成: {missing} — 検定を実行できない。中止。")
        (FINAL / "significance_e207_STATUS.json").write_text(
            json.dumps({"status": "BLOCKED", "missing_e207": missing,
                        "detail": status}, indent=2, ensure_ascii=False))
        return 2

    wells, y = load_truth()
    codes, uniq = pd.factorize(wells)
    n_well = uniq.size
    fid = fold_ids(wells, y)
    print(f"[truth] rows={y.size:,} wells={n_well}  Xy={XY}")

    all_preds = {}
    for lab, arr in e207.items():
        if arr.size != y.size:
            raise SystemExit(f"e207 {lab}: 行数不一致 {arr.size} != {y.size}")
        if not np.isfinite(arr).all():
            raise SystemExit(f"e207 {lab}: 非有限値あり")
        all_preds[lab] = arr

    # 健全性ゲート: 再計算 RMSE vs summary.json
    print("\n[健全性ゲート] 再計算 RMSE vs summary.json")
    gate = {}
    for s in status:
        if s["gen"] != "e207" or not s["loaded"]:
            continue
        lab = s["label"]; rc = rmse(y, all_preds[lab]); rep = s.get("rmse_reported")
        d = abs(rc - rep) if rep is not None else None
        gate[lab] = {"recomputed": rc, "reported": rep, "abs_delta": d}
        flag = "OK" if (d is not None and d < 1e-6) else ("? summary無" if d is None else "⚠不一致")
        print(f"  {lab:10s} recomputed={rc:.6f} reported={rep} |Δ|={d if d is None else f'{d:.2e}'}  {flag}")

    # bootstrap インデックス(全比較で共有=paired)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n_well, size=(N_BOOT, n_well))
    print(f"\n[bootstrap] 井別復元抽出 n_boot={N_BOOT} seed={BOOT_SEED} (全比較で同一index=paired)")

    stats207, pooled207 = build_stats(all_preds, codes, n_well, y, fid)

    print("\n[e207 standalone RMSE]")
    for lab in ("ablation", "v2repro", "v3base", "v4"):
        if lab in pooled207:
            pp = pooled207[lab]
            print(f"  {lab:10s} rmse={pp['rmse']:.4f}  level={pp['level']:.4f}  swing={pp['swing']:.4f}")

    primary = run_ab("v4", "v3base", all_preds, stats207, pooled207, fid, y, idx, n_well)
    secondary = run_ab("v3base", "ablation", all_preds, stats207, pooled207, fid, y, idx, n_well)

    def show(name, r):
        s = r["delta_rmse"]
        a, b = r["pair"]
        print(f"\n[{name}] {a} − {b}  (e207, ES版)")
        print(f"  RMSE {a}={r['rmse'][a]:.6f}  {b}={r['rmse'][b]:.6f}")
        print(f"  ΔRMSE = {s['point']:+.6f}  95%CI [{s['ci95_lo']:+.6f}, {s['ci95_hi']:+.6f}]  "
              f"P({a}<{b})={s['p_improve']:.4f}")
        fr = r["folds"]
        print("  fold Δ: " + " ".join(f"{fr[f]['delta']:+.4f}" for f in sorted(fr))
              + f"  (sd={r['fold_delta_stats']['sd']:.4f}, "
                f"同符号={r['fold_delta_stats']['all_same_sign']}, "
                f"neg={r['fold_delta_stats']['n_negative']}/5)")
        print(f"  fold間RMSE sd: {a}={r['fold_rmse_sd'][a]:.4f}  {b}={r['fold_rmse_sd'][b]:.4f}")
        print(f"  paired-t={r['fold_delta_stats']['paired_t']:.3f} "
              f"(p={r['fold_delta_stats']['paired_t_pvalue_2sided']})")
        print(f"  level Δ={r['delta_level']['point']:+.6f} "
              f"[{r['delta_level']['ci95_lo']:+.4f},{r['delta_level']['ci95_hi']:+.4f}]  "
              f"swing Δ={r['delta_swing']['point']:+.6f} "
              f"[{r['delta_swing']['ci95_lo']:+.4f},{r['delta_swing']['ci95_hi']:+.4f}]")
        print(f"  井別: {a} 勝ち={r['per_well']['n_wells_A_better']}/{n_well}")

    show("主A/B ⑦b HMM sg", primary)
    show("副A/B ⑦a WARP sg", secondary)

    # ------- e229 版(退避)を同一ハーネスで再計算して並べる -------
    e229_res = {"status": "SKIPPED"}
    if all(k in e229 for k in need):
        p229 = {k: e229[k] for k in need}
        for lab, arr in p229.items():
            if arr.size != y.size:
                raise SystemExit(f"e229 {lab}: 行数不一致")
        st229, pl229 = build_stats(p229, codes, n_well, y, fid)
        pr229 = run_ab("v4", "v3base", p229, st229, pl229, fid, y, idx, n_well)
        se229 = run_ab("v3base", "ablation", p229, st229, pl229, fid, y, idx, n_well)
        e229_res = {"status": "OK",
                    "standalone": {k: pl229[k]["rmse"] for k in need},
                    "primary": {k: v for k, v in pr229.items() if k != "_boot"},
                    "secondary": {k: v for k, v in se229.items() if k != "_boot"}}
        print("\n" + "=" * 74)
        print("[e229 版(退避)を同一ハーネスで再計算]")
        print(f"  standalone: v4={pl229['v4']['rmse']:.4f} v3base={pl229['v3base']['rmse']:.4f} "
              f"ablation={pl229['ablation']['rmse']:.4f}")
        print(f"  主A/B v4−v3base = {pr229['delta_rmse']['point']:+.4f} "
              f"CI[{pr229['delta_rmse']['ci95_lo']:+.4f},{pr229['delta_rmse']['ci95_hi']:+.4f}] "
              f"P={pr229['delta_rmse']['p_improve']:.4f}")
        print(f"  副A/B v3base−ablation = {se229['delta_rmse']['point']:+.4f} "
              f"CI[{se229['delta_rmse']['ci95_lo']:+.4f},{se229['delta_rmse']['ci95_hi']:+.4f}] "
              f"P={se229['delta_rmse']['p_improve']:.4f}")

    # ------- e207 vs e229 の結論異同 -------
    verdict = {
        "primary_e207": primary["delta_rmse"]["point"],
        "primary_e229_recomputed": (e229_res["primary"]["delta_rmse"]["point"]
                                    if e229_res["status"] == "OK" else None),
        "primary_e229_findings_es": -0.3758,   # FINDINGS §6.2 ES版(参考)
        "secondary_e207": secondary["delta_rmse"]["point"],
        "secondary_e229_recomputed": (e229_res["secondary"]["delta_rmse"]["point"]
                                      if e229_res["status"] == "OK" else None),
        "secondary_e229_findings_es": -0.0745, # FINDINGS §6.4 ES版(参考)
        "primary_conclusion_unchanged": bool(
            primary["delta_rmse"]["ci_excludes_zero"] and primary["delta_rmse"]["point"] < 0),
        "secondary_ci_excludes_zero": bool(secondary["delta_rmse"]["ci_excludes_zero"]),
    }

    out = {
        "meta": {"generation": "e207_raw_warp_single_seed",
                 "protocol": "ES版のみ(early_stopping有効, n_estimators上限5000)。固定1200は作らない。",
                 "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                 "n_wells": n_well, "n_rows": int(y.size), "xy": str(XY)},
        "oof_status": status,
        "sanity_gate": gate,
        "e207_standalone": {k: pooled207[k] for k in pooled207},
        "primary_e207": {k: v for k, v in primary.items() if k != "_boot"},
        "secondary_e207": {k: v for k, v in secondary.items() if k != "_boot"},
        "e229_recomputed": e229_res,
        "verdict_e207_vs_e229": verdict,
    }
    (FINAL / "significance_e207.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    rows = []
    for name, r in (("primary", primary), ("secondary", secondary)):
        for tag in ("rmse", "level", "swing"):
            s = r[f"delta_{tag}"]
            rows.append({"gen": "e207", "comparison": name,
                         "pair": f"{r['pair'][0]} - {r['pair'][1]}", "metric": tag,
                         "delta": s["point"], "ci95_lo": s["ci95_lo"],
                         "ci95_hi": s["ci95_hi"], "p_improve": s["p_improve"]})
    if e229_res["status"] == "OK":
        for name in ("primary", "secondary"):
            s = e229_res[name]["delta_rmse"]
            rows.append({"gen": "e229_recomputed", "comparison": name,
                         "pair": f"{e229_res[name]['pair'][0]} - {e229_res[name]['pair'][1]}",
                         "metric": "rmse", "delta": s["point"], "ci95_lo": s["ci95_lo"],
                         "ci95_hi": s["ci95_hi"], "p_improve": s["p_improve"]})
    pd.DataFrame(rows).to_csv(FINAL / "significance_e207.csv", index=False)
    print(f"\n保存: {FINAL/'significance_e207.json'}\n      {FINAL/'significance_e207.csv'}")

    make_plots(primary, secondary, pooled207, e229_res, verdict)
    return 0


def make_plots(primary, secondary, pooled, e229_res, verdict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import setup_japanese_font
    setup_japanese_font(verbose=False)

    fig = plt.figure(figsize=(16.5, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30)

    # (0,0)(0,1) bootstrap 分布
    for col, (name, r, ttl) in enumerate((
            ("primary", primary, "主A/B: v4 − v3base (⑦b HMM sg)"),
            ("secondary", secondary, "副A/B: v3base − ablation (⑦a WARP sg)"))):
        ax = fig.add_subplot(gs[0, col])
        d = r["_boot"]; s = r["delta_rmse"]
        ax.hist(d, bins=80, color="#1f77b4" if col == 0 else "#d62728",
                alpha=0.75, edgecolor="none")
        ax.axvline(0, color="k", lw=1.4, ls="--")
        ax.axvline(s["point"], color="darkorange", lw=2, label=f"点推定 {s['point']:+.4f}")
        ax.axvspan(s["ci95_lo"], s["ci95_hi"], color="gray", alpha=0.22,
                   label=f"95%CI [{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]")
        ax.set_title(f"{ttl}\ne207 ES / P(改善)={s['p_improve']:.4f}", fontsize=10.5)
        ax.set_xlabel("ΔRMSE (ft) ／ 負=改善"); ax.set_ylabel("bootstrap 頻度")
        ax.legend(fontsize=8)

    # (0,2) level/swing 分解
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(3); w = 0.38
    for i, (name, r, c) in enumerate((("v4−v3base", primary, "#1f77b4"),
                                      ("v3base−abl", secondary, "#d62728"))):
        pts = [r[f"delta_{t}"]["point"] for t in ("rmse", "level", "swing")]
        los = [r[f"delta_{t}"]["ci95_lo"] for t in ("rmse", "level", "swing")]
        his = [r[f"delta_{t}"]["ci95_hi"] for t in ("rmse", "level", "swing")]
        err = np.array([np.array(pts) - los, np.array(his) - pts])
        ax.bar(x + (i - 0.5) * w, pts, w, color=c, alpha=0.85, yerr=err, capsize=4, label=name)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(["RMSE", "level", "swing"])
    ax.set_ylabel("Δ (ft) ／ 負=改善"); ax.legend(fontsize=8)
    ax.set_title("level / swing 分解 (e207 ES)", fontsize=10.5)

    # (1,0)(1,1) fold 別
    for col, (r, ttl) in enumerate(((primary, "主A/B fold別"), (secondary, "副A/B fold別"))):
        ax = fig.add_subplot(gs[1, col])
        fr = r["folds"]; fs = sorted(fr); dv = [fr[k]["delta"] for k in fs]
        bars = ax.bar([f"fold{k}" for k in fs], dv,
                      color=["#2ca02c" if v < 0 else "#d62728" for v in dv], alpha=0.85)
        ax.axhline(0, color="k", lw=1)
        ax.axhline(r["delta_rmse"]["point"], color="darkorange", ls="--", lw=1.6,
                   label=f"pooled {r['delta_rmse']['point']:+.4f}")
        for bb, v in zip(bars, dv):
            ax.text(bb.get_x() + bb.get_width() / 2, v + (0.01 if v >= 0 else -0.01),
                    f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
        ax.set_title(f"{ttl}  sd={r['fold_delta_stats']['sd']:.4f} "
                     f"同符号={r['fold_delta_stats']['all_same_sign']}", fontsize=10.5)
        ax.set_ylabel("ΔRMSE (ft)"); ax.legend(fontsize=8); ax.margins(y=0.2)

    # (1,2) e229 vs e207 比較
    ax = fig.add_subplot(gs[1, 2])
    labels = ["主A/B\nv4−v3base", "副A/B\nv3base−abl"]
    e207v = [verdict["primary_e207"], verdict["secondary_e207"]]
    e229v = [verdict["primary_e229_recomputed"], verdict["secondary_e229_recomputed"]]
    x = np.arange(2); w = 0.38
    ax.bar(x - w / 2, e229v, w, color="#9467bd", alpha=0.85, label="e229 (退避・再計算)")
    ax.bar(x + w / 2, e207v, w, color="#ff7f0e", alpha=0.9, label="e207 (今回)")
    ax.axhline(0, color="k", lw=1)
    for xi, v in zip(x - w / 2, e229v):
        if v is not None:
            ax.text(xi, v - 0.008, f"{v:+.4f}", ha="center", va="top", fontsize=9)
    for xi, v in zip(x + w / 2, e207v):
        ax.text(xi, v - 0.008, f"{v:+.4f}", ha="center", va="top", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("ΔRMSE (ft) ／ 負=改善"); ax.legend(fontsize=8)
    ax.set_title("e229 版 vs e207 版（同一ハーネス再計算）", fontsize=10.5)
    ax.margins(y=0.2)

    fig.suptitle("exp262 Phase4: e207(raw WARP 単一seed)版 有意性検定 — 井別bootstrap n=10000, seed=20260720",
                 fontsize=13.5)
    fig.savefig(FINAL / "significance_e207.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"図: {FINAL}/significance_e207.png")


if __name__ == "__main__":
    raise SystemExit(main())

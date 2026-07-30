#!/usr/bin/env python3
"""exp283 STEP4 — 学習マトリクスの評価(★設計監査の指摘を反映した改訂版)。

初版からの変更(監査で指摘された点):
  (a) seed は variant 間で共有なので **paired Δ** で語る(unpaired の sd を並べない)
  (b) MDE は exp282 の 0.0132(64run 要因計画由来)を流用せず、**その比較の paired sd から算出**
  (c) 分散成分を分けて示す: seed SE(=同じ773井での実装再現性)と
      井 bootstrap SE(=別の井集合=private への外挿)。採否は後者で判断する
  (d) pooled Δ が少数井に集中していないかを **jackknife 影響度 / 改善井割合 / 中央値** で示す
  (e) 層別は n を「行数」でなく「寄与した井数」で出し、**井クラスタ bootstrap CI** を付ける
  (f) 線形の壁は 1本に固定せず {凍結(in-sample) / fold-honest} の **2×2 表**で出す
  (g) 対照 v6ctl を評価対象に含め、列名は中立(`new_cols_pct`)にする
      ★v6ctl の3列は M2 を一切含まない(死列 src_stack_* の修理のみ)
  (h) `P_improve` は p 値ではないので `P_boot` に改名して注記
  (i) 結論に効く比較(v6arm−v6ctl / v6full−v6arm / v6arm−v6mat)の bootstrap を追加

出力: artifacts/eval/eval_m2.json + 標準出力
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
ART = EXP_DIR / "artifacts"
MODELB = ART / "modelb"
OUT = ART / "eval"
XY = REPO / "EXP" / "exp242" / "artifacts" / "full" / "Xy.parquet"

VARIANTS = ["v5na", "v6ctl", "v6mat", "v6arm", "v6full"]
FOLDOUT = ["v6mat_foldout", "v6arm_foldout"]
SEEDS = [42, 43, 44]
BOOT_N = 10000
BOOT_STRAT = 2000
BOOT_SEED = 20260727
T95_DF2 = 4.302653   # t_{0.975, df=2}


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.asarray(e, np.float64) ** 2)))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tb = pds.dataset(str(XY), format="parquet").to_table(columns=["well", "target"])
    well = tb.column("well").to_numpy(zero_copy_only=False).astype(str)
    y = tb.column("target").to_numpy(zero_copy_only=False).astype(np.float64)
    uw, gidx = np.unique(well, return_inverse=True)
    nw, n = len(uw), len(y)
    cnt_all = np.bincount(gidx, minlength=nw).astype(np.float64)
    print(f"[data] rows={n:,} wells={nw}  persistence={rmse(y):.4f} (期待 15.9099)")
    assert abs(rmse(y) - 15.9099) < 1e-3

    def levswing(p):
        mp = np.bincount(gidx, weights=p, minlength=nw) / cnt_all
        mt = np.bincount(gidx, weights=y, minlength=nw) / cnt_all
        return rmse(mp[gidx] - mt[gidx]), rmse((p - mp[gidx]) - (y - mt[gidx]))

    # ---- OOF ----
    oofs: dict[str, np.ndarray] = {}
    for v in VARIANTS + FOLDOUT:
        for s in SEEDS:
            p = MODELB / f"{v}_s{s}" / "oof.npy"
            if p.exists():
                a = np.load(p).astype(np.float64)
                assert len(a) == n, f"{p}: rows {len(a)} != {n}"
                oofs[f"{v}_s{s}"] = a
    print(f"[oof] {len(oofs)} runs: {sorted(oofs)}")
    res: dict = {"persistence": rmse(y), "n_rows": n, "n_wells": nw, "per_run": {}}

    # ---- 1. per-run ----
    print("\n=== 1. per-run: pooled RMSE / level / swing (773 honest, geo fold) ===")
    print(f"{'run':24s} {'RMSE':>8s} {'level':>7s} {'swing':>7s}")
    for k in sorted(oofs):
        lv, sw = levswing(oofs[k])
        res["per_run"][k] = {"rmse": rmse(oofs[k] - y), "level": lv, "swing": sw}
        print(f"{k:24s} {res['per_run'][k]['rmse']:8.4f} {lv:7.3f} {sw:7.3f}")

    # ---- 2. variant 集約 ----
    print("\n=== 2. variant 集約(seed 3本) ===")
    print(f"{'variant':16s} {'mean':>8s} {'sd':>8s} {'n':>3s}  ens3seed   level   swing")
    agg: dict = {}
    for v in VARIANTS + FOLDOUT:
        runs = [f"{v}_s{s}" for s in SEEDS if f"{v}_s{s}" in oofs]
        if not runs:
            continue
        vals = [res["per_run"][r]["rmse"] for r in runs]
        ensp = np.mean([oofs[r] for r in runs], axis=0)
        lv, sw = levswing(ensp)
        agg[v] = {"rmse_mean": float(np.mean(vals)),
                  "rmse_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                  "n_seeds": len(vals), "per_seed": vals, "rmse_ens": rmse(ensp - y),
                  "level_mean": float(np.mean([res["per_run"][r]["level"] for r in runs])),
                  "swing_mean": float(np.mean([res["per_run"][r]["swing"] for r in runs]))}
        d = agg[v]
        print(f"{v:16s} {d['rmse_mean']:8.4f} "
              f"{'   n/a' if d['rmse_sd'] is None else format(d['rmse_sd'], '8.4f')} "
              f"{d['n_seeds']:3d}  {d['rmse_ens']:.4f}  {d['level_mean']:6.3f}  {d['swing_mean']:6.3f}")
    res["agg"] = agg
    print("  ⚠ variant 間の sd の大小は n=3 では区別できない(σ の 95%CI は [0.52ŝ, 6.29ŝ])。"
          "順序をそのまま性質の差として読まないこと。")

    # ---- 3. ★paired Δ ----
    print("\n=== 3. ★paired Δ(seed 対応。unpaired の sd を引き算しない) ===")
    print(f"{'比較':34s} {'Δ':>9s} {'sd_p':>8s} {'SE':>8s} {'t(df2)':>8s}  {'CI95':>22s}  paired MDE")
    PAIRS = [("v6ctl", "v5na", "対照: 死列修理のみ(M2 不使用)"),
             ("v6mat", "v5na", "材料15列"),
             ("v6arm", "v5na", "予測値+cross(合計)"),
             ("v6full", "v5na", "全部"),
             ("v6arm", "v6ctl", "★M2 の正味(修理を差し引く)"),
             ("v6full", "v6arm", "sg pass+M3 の上積み"),
             ("v6arm", "v6mat", "予測値 vs 材料"),
             ("v6arm_foldout", "v6arm", "★fold-out M2(leak-free 検算)"),
             ("v6mat_foldout", "v6mat", "fold-out M2(材料版)")]
    res["paired"] = {}
    for a, b, note in PAIRS:
        ra = [res["per_run"].get(f"{a}_s{s}", {}).get("rmse") for s in SEEDS]
        rb = [res["per_run"].get(f"{b}_s{s}", {}).get("rmse") for s in SEEDS]
        pairs = [(x, z) for x, z in zip(ra, rb) if x is not None and z is not None]
        if not pairs:
            continue
        d = np.array([x - z for x, z in pairs])
        m = float(d.mean())
        if len(d) > 1:
            sd = float(d.std(ddof=1)); se = sd / np.sqrt(len(d))
            t = m / se if se > 0 else float("nan")
            ci = (m - T95_DF2 * se, m + T95_DF2 * se)
            mde = T95_DF2 * se     # ★この比較で検出可能な最小差(exp282 の 0.0132 を流用しない)
        else:
            sd = se = t = mde = float("nan"); ci = (float("nan"), float("nan"))
        res["paired"][f"{a}_vs_{b}"] = {"delta": m, "sd_paired": sd, "se": se, "t": t,
                                        "ci95": list(ci), "paired_mde": mde,
                                        "n_seeds": len(d), "note": note}
        print(f"{a+' − '+b:34s} {m:+9.4f} {sd:8.4f} {se:8.4f} {t:8.2f}  "
              f"[{ci[0]:+.4f},{ci[1]:+.4f}]  {mde:.4f}   {note}")

    # ---- 4. ★帰属分解 ----
    if "v6arm_vs_v5na" in res["paired"] and "v6ctl_vs_v5na" in res["paired"]:
        tot = res["paired"]["v6arm_vs_v5na"]["delta"]
        rep = res["paired"]["v6ctl_vs_v5na"]["delta"]
        net = res["paired"]["v6arm_vs_v6ctl"]["delta"]
        res["attribution"] = {"total": tot, "dead_col_repair": rep, "m2_net": net,
                              "repair_pct": 100 * rep / tot, "m2_pct": 100 * net / tot}
        print("\n=== 4. ★帰属分解(v6arm の総利得を2つに割る) ===")
        print(f"  総利得 v6arm − v5na             = {tot:+.4f} ft")
        print(f"    ├ 死列 src_stack_* の修理     = {rep:+.4f} ft ({100*rep/tot:5.1f}%) "
              f"★M2 を一切使わない対照 v6ctl で実測")
        print(f"    └ M2 の正味寄与               = {net:+.4f} ft ({100*net/tot:5.1f}%)")
        print("  背景: v5na の src_stack_{quad,tri,warp_sg}_* 9列は gain=0/split=0 の死列。"
              "原因は stack に含まれる sc_ens_d が drift スケールでない(mean −132/min −1155)。")

    # ---- 5. 井単位 paired bootstrap + 分散成分 ----
    print(f"\n=== 5. 井単位 paired bootstrap (B={BOOT_N}, seed={BOOT_SEED}) ===")
    print("  ★P_boot は『bootstrap 分布の左側面積』であって p 値ではない。")
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, nw, size=(BOOT_N, nw))

    def well_sse(e):
        return np.bincount(gidx, weights=e ** 2, minlength=nw)

    def boot_delta(a, b):
        sa, sb = well_sse(a - y), well_sse(b - y)
        SA = sa[boot_idx].sum(1); SB = sb[boot_idx].sum(1); C = cnt_all[boot_idx].sum(1)
        return np.sqrt(SA / C) - np.sqrt(SB / C)

    res["bootstrap"] = {}
    BPAIRS = [(f"{a}_s42", f"{b}_s42") for a, b, _ in PAIRS]
    for a, b in BPAIRS:
        if a not in oofs or b not in oofs:
            continue
        d = boot_delta(oofs[a], oofs[b])
        obs = rmse(oofs[a] - y) - rmse(oofs[b] - y)
        lo, hi = np.percentile(d, [2.5, 97.5])
        res["bootstrap"][f"{a}_vs_{b}"] = {"observed": obs, "ci95": [float(lo), float(hi)],
                                           "se": float(d.std(ddof=1)), "P_boot": float((d < 0).mean())}
        print(f"  {a:24s} vs {b:20s} Δ={obs:+.4f} CI95=[{lo:+.4f},{hi:+.4f}] "
              f"SE={d.std(ddof=1):.4f} P_boot={float((d<0).mean()):.3f}")

    key = "v6arm_s42_vs_v5na_s42"
    if key in res["bootstrap"] and "v6arm_vs_v5na" in res["paired"]:
        se_w = res["bootstrap"][key]["se"]
        se_s = res["paired"]["v6arm_vs_v5na"]["se"]
        res["variance_components"] = {"well_bootstrap_se": se_w, "seed_se": se_s,
                                      "ratio": se_w / se_s if se_s else None}
        print(f"\n  ★分散成分: 井 bootstrap SE={se_w:.4f} / seed SE={se_s:.4f} "
              f"= 井側が {se_w/se_s:.0f}倍")
        print("    2つは別の問いに答える。seed SE=同じ773井での実装再現性、"
              "井 bootstrap=別の井集合(private)への外挿。★採否判断に使うのは後者。")

    # ---- 6. 影響度(pooled Δ は代表値か) ----
    print("\n=== 6. 影響度: pooled Δ は少数井に集中していないか ===")
    res["influence"] = {}
    for a, b in [("v6arm_s42", "v5na_s42"), ("v6mat_s42", "v5na_s42"), ("v6ctl_s42", "v5na_s42")]:
        if a not in oofs or b not in oofs:
            continue
        sa, sb = well_sse(oofs[a] - y), well_sse(oofs[b] - y)
        red = sb - sa                                   # 井ごとの SSE 減少(正=改善)
        order = np.argsort(-red)
        tot_red = red.sum()
        base = rmse(oofs[a] - y) - rmse(oofs[b] - y)
        jk = {}
        for k in (1, 5, 10, 20):
            keep = np.ones(nw, bool); keep[order[:k]] = False
            jk[k] = float(np.sqrt(sa[keep].sum() / cnt_all[keep].sum())
                          - np.sqrt(sb[keep].sum() / cnt_all[keep].sum()))
        pw = np.sqrt(sa / cnt_all) - np.sqrt(sb / cnt_all)
        d = {"pooled_delta": base, "top5_pct_of_reduction": float(100 * red[order[:5]].sum() / tot_red),
             "top20_pct": float(100 * red[order[:20]].sum() / tot_red),
             "n_improved": int((pw < 0).sum()), "frac_improved": float((pw < 0).mean()),
             "median_well_delta": float(np.median(pw)), "jackknife_drop_topk": jk}
        res["influence"][f"{a}_vs_{b}"] = d
        print(f"  {a} vs {b}: pooled={base:+.4f} 中央値={d['median_well_delta']:+.4f} "
              f"改善井={d['n_improved']}/{nw}({100*d['frac_improved']:.1f}%)")
        print(f"      SSE減少の top5井={d['top5_pct_of_reduction']:.1f}% / top20={d['top20_pct']:.1f}%  "
              f"jackknife(top1/5/10/20 除外)={jk[1]:+.4f}/{jk[5]:+.4f}/{jk[10]:+.4f}/{jk[20]:+.4f}")

    # ---- 7. 線形の壁(2×2) ----
    lin_p = ART / "linear" / "blend_linear.json"
    if lin_p.exists():
        lin = json.loads(lin_p.read_text())
        res["linear"] = lin
        fz4, fz5 = lin["frozen"]["base4"]["rmse"], lin["frozen"]["base4+M2"]["rmse"]
        fh4 = lin["results"]["base4"]["rmse_foldhonest"]
        fh5 = lin["results"]["base4+M2"]["rmse_foldhonest"]
        print("\n=== 7. 線形の壁 — ★1本に固定せず2通り併記 ===")
        print(f"{'':24s} {'M2なし':>10s} {'M2あり':>10s}  {'M2 の効果':>10s}")
        print(f"{'凍結重み(全773で最適化)':24s} {fz4:10.4f} {fz5:10.4f}  {fz5-fz4:+10.4f}  ←線形側に有利(in-sample)")
        print(f"{'fold-honest(fold毎に再fit)':24s} {fh4:10.4f} {fh5:10.4f}  {fh5-fh4:+10.4f}  ←exp277 の固定重み優位で不利")
        print(f"  exp265 凍結アンカー = {lin['anchor_exp265_frozen']:.4f}")
        print(f"\n  GBDT 側(3seed 平均)と壁の差:")
        for v in VARIANTS:
            if v not in agg:
                continue
            print(f"    {v:8s} {agg[v]['rmse_mean']:.4f}  vs 凍結壁 {agg[v]['rmse_mean']-fz5:+.4f}  "
                  f"/ vs fold-honest壁 {agg[v]['rmse_mean']-fh5:+.4f}")
        print("  ★どちらの壁でも v6arm/v6full は勝ち、v6mat は凍結壁に負け fold-honest壁に勝つ(符号反転)。")
        print("  ★アーム追加の Δ で比較するのが公平: 線形 −0.1511(凍結)/−0.1430(honest) vs "
              f"GBDT v6arm {res['paired']['v6arm_vs_v5na']['delta']:+.4f}"
              f"(うち M2 正味 {res['paired']['v6arm_vs_v6ctl']['delta']:+.4f})")

    # ---- 8. gain シェア(中立名) ----
    print("\n=== 8. feature importance の gain シェア(★v5na との列差集合で厳密に取る) ===")
    res["gain"] = {}
    base_feats = set(json.loads((MODELB / "v5na_s42" / "features.json").read_text()))
    for v in VARIANTS:
        f = MODELB / f"{v}_s42" / "feature_importances.csv"
        if not f.exists():
            continue
        imp = pd.read_csv(f)
        tot = imp["gain"].sum()
        newc = sorted(set(json.loads((MODELB / f"{v}_s42" / "features.json").read_text())) - base_feats)
        is_new = imp["feature"].isin(newc)
        dead = imp["feature"].str.startswith("src_stack") & (imp["gain"] == 0)
        d = {"n_new_cols": len(newc),
             "new_cols_pct": float(100 * imp.loc[is_new, "gain"].sum() / tot),
             "anchor_copy_pct": float(100 * imp.loc[imp["feature"].isin(["sg_base_d", "memb_base_d"]),
                                                    "gain"].sum() / tot),
             "n_dead_src_stack": int(dead.sum()),
             "new_top": imp[is_new].nlargest(5, "gain")[["feature", "gain_pct"]].to_dict("records"),
             "top5": imp.nlargest(5, "gain")[["feature", "gain_pct"]].to_dict("records")}
        res["gain"][v] = d
        print(f"  {v:8s} 新規{d['n_new_cols']:3d}列 gain={d['new_cols_pct']:5.2f}%  "
              f"アンカー実値コピー={d['anchor_copy_pct']:5.2f}%  死んだsrc_stack列={d['n_dead_src_stack']}")
        if d["new_top"]:
            print(f"           新規 top: {[(r['feature'], round(r['gain_pct'],2)) for r in d['new_top'][:3]]}")
    print("  ⚠ gain は相関列間で恣意的に分配されるので**因果分解ではない**。"
          "帰属は §4 の対照実験(v6ctl)で行うこと。")

    # ---- 9. 層別(井数 n + 井クラスタ CI) ----
    matp = ART / "m2_row_features.parquet"
    if matp.exists():
        print(f"\n=== 9. 層別(★n は寄与した井数 / 井クラスタ bootstrap CI B={BOOT_STRAT}) ===")
        mat = pd.read_parquet(matp, columns=["m2_donor_dist", "m2_gated"])
        dd = mat["m2_donor_dist"].to_numpy(np.float64)
        bidx = rng.integers(0, nw, size=(BOOT_STRAT, nw))
        res["strat"] = {}
        for TGT in ("v6ctl", "v6mat", "v6arm"):
            if f"{TGT}_s42" not in oofs:
                continue
            a, b = oofs[f"{TGT}_s42"], oofs["v5na_s42"]
            ea2, eb2 = (a - y) ** 2, (b - y) ** 2
            S = {"donor_dist": [], "decile": []}
            print(f"  [{TGT} − v5na] ドナー距離ビン")
            for lo, hi in [(0, 500), (500, 750), (750, 1000), (1000, 1500), (1500, 2500), (2500, 1e18)]:
                m = (dd >= lo) & (dd < hi)
                if m.sum() < 1000:
                    continue
                sa = np.bincount(gidx, weights=np.where(m, ea2, 0.0), minlength=nw)
                sb = np.bincount(gidx, weights=np.where(m, eb2, 0.0), minlength=nw)
                c = np.bincount(gidx, weights=m.astype(np.float64), minlength=nw)
                nwell = int((c > 0).sum())
                SA = sa[bidx].sum(1); SB = sb[bidx].sum(1); C = c[bidx].sum(1)
                dist = np.sqrt(SA / C) - np.sqrt(SB / C)
                lo_, hi_ = np.percentile(dist, [2.5, 97.5])
                delta = float(np.sqrt(sa.sum() / c.sum()) - np.sqrt(sb.sum() / c.sum()))
                S["donor_dist"].append({"lo": lo, "hi": None if hi > 1e9 else hi, "n_wells": nwell,
                                        "n_rows": int(m.sum()), "delta": delta,
                                        "ci95": [float(lo_), float(hi_)]})
                print(f"    {lo:>5.0f}-{hi if hi<1e9 else 99999:<6.0f}ft  井数={nwell:>3d} "
                      f"(行 {m.sum():>8d})  Δ={delta:+.4f}  CI=[{lo_:+.4f},{hi_:+.4f}]"
                      f"{'' if lo_*hi_>0 else '  ←0跨ぎ'}")
            res["strat"][TGT] = S
        print("  ⚠ m2_donor_dist の分散は大半が井間なので、行数の n は実効標本ではない。"
              "6ビン×3variant = 18比較を多重補正なしで見ていることにも注意(探索的)。")

    (OUT / "eval_m2.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(f"\n[out] {OUT/'eval_m2.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

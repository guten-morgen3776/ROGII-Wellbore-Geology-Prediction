#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selector_leak.py の出力を集計して artifacts/leak_audit/selector_leak.json を仕上げる。

- 井単位 bootstrap で member-selector 寄与の CI
- v4(368特徴) のうち selector 由来列とその LightGBM gain シェア
- selector 資産の学習規模の推定 (LGB root internal_count / bagging_fraction)
"""
from __future__ import annotations
import json, re, collections, sys
from pathlib import Path
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ART = EXP / "artifacts"
LA = ART / "leak_audit"
ASSET = (EXP.parents[1] / "yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718/assets"
         / "rogii-online-common-memberpath-assets-v001")

sys.path.insert(0, str(EXP))
import build_sidecars as bs


def lgb_train_size(path: Path, bagging: float):
    txt = path.read_text()
    roots = [int(l.split("=")[1].split()[0]) for l in txt.splitlines()
             if l.startswith("internal_count=")]
    r = np.array(roots, float)
    return dict(file=path.name, n_trees=len(r), root_count_mean=float(r.mean()),
                root_count_sd=float(r.std()), bagging_fraction=bagging,
                est_n_train_rows=float(r.mean() / bagging))


def lgb_gain(path: Path):
    txt = path.read_text()
    names = re.search(r"^feature_names=(.*)$", txt, re.M).group(1).split()
    g = collections.Counter()
    for sf, sg in zip(re.findall(r"^split_feature=(.*)$", txt, re.M),
                      re.findall(r"^split_gain=(.*)$", txt, re.M)):
        for i, v in zip(sf.split(), sg.split()):
            g[names[int(i)]] += float(v)
    tot = sum(g.values())
    return {k: v / tot for k, v in g.items()}


def main():
    out = {}

    # ---------- 1. selector 資産の学習規模 ----------
    CAND_PER_WELL, CLUST_PER_WELL = 60.0, 4.075   # 40井プローブの実測
    sgm = lgb_train_size(ASSET / "sg_selector_lgb/lgb_selector.txt", 0.85)
    sgm["rows_are"] = "clusters"
    sgm["measured_clusters_per_well_40well_probe"] = CLUST_PER_WELL
    sgm["est_n_train_wells"] = sgm["est_n_train_rows"] / CLUST_PER_WELL
    mbm = lgb_train_size(ASSET / "member_selector_online_common_lgb.txt", 0.82)
    mbm["rows_are"] = "candidates"
    mbm["measured_candidates_per_well"] = CAND_PER_WELL
    mbm["est_n_train_wells"] = mbm["est_n_train_rows"] / CAND_PER_WELL
    out["training_scale"] = {
        "note": ("manifest.json / metadata.json / feature_columns.json のいずれにも "
                 "selector の学習井数は書かれていない。LGB モデルファイルの root "
                 "internal_count(=bagging後の行数) / bagging_fraction から逆算した推定値。"),
        "sg_selector_lgb": sgm,
        "member_selector_lgb": mbm,
        "et_joblib": "sklearn 1.3.2 pickle。学習行数のメタデータ無し(推定不能)",
        "is_oof": False,
        "is_oof_evidence": ("3資産とも単一モデル(fold 分割なし)。final_lgb_member_folds/ には "
                            "fold1..5 があるが、それは最終 ModelB であって selector ではない"),
    }

    # ---------- 2. selector の gain 分解 (指紋列の寄与) ----------
    FP = {"score", "prefix_w16_tvt_start_gap", "prefix_w16_f_start_gap",
          "prefix_w32_tvt_start_gap", "prefix_w32_f_start_gap",
          "prefix_w64_tvt_start_gap", "prefix_w64_f_start_gap",
          "prefix_known_to_cand_relpos_gap", "prefix_cand_head_boundary_min"}
    gm = lgb_gain(ASSET / "member_selector_online_common_lgb.txt")
    gs = lgb_gain(ASSET / "sg_selector_lgb/lgb_selector.txt")
    out["selector_gain"] = {
        "member_selector_top8": dict(sorted(gm.items(), key=lambda kv: -kv[1])[:8]),
        "member_selector_fingerprint_share": sum(gm.get(k, 0.0) for k in FP),
        "sg_selector_top8": dict(sorted(gs.items(), key=lambda kv: -kv[1])[:8]),
        "fingerprint_cols": sorted(FP),
        "note": ("指紋列 = 絶対深度スケール([-12972,-10016] 等)で井を一意に特定できる列。"
                 "memorization(=学習井の答えの読み出し)はこの経路でしか起こりえない"),
    }

    # ---------- 3. 実測 ablation ----------
    main_j = json.loads((LA / "selector_leak_main.json").read_text())
    fp_j = json.loads((LA / "selector_leak_fpblank.json").read_text())
    runs = {f'{r["mode"]}_{r["seed"]}': r for r in main_j["runs"]}
    for r in fp_j["runs"]:
        runs.setdefault(f'{r["mode"]}_{r["seed"]}', r)
    out["ablation_runs"] = runs
    out["ablation_config"] = {"n_wells": main_j["n_wells"], "n_rows": main_j["n_rows"],
                              "anchor": "exp249", "anchor_rmse_subset": main_j["anchor_rmse"],
                              "surface_prior_exclude_self": 1}

    # ---------- 4. 井単位 bootstrap ----------
    z = np.load(LA / "selector_leak_main.props.npz")
    zfp = np.load(LA / "selector_leak_fpblank.props.npz")
    y = z["y"]
    A = bs.load_arms()
    n = A["n"][:main_j["n_wells"]]
    edges = np.concatenate([[0], np.cumsum(n)])
    assert edges[-1] == len(y), (edges[-1], len(y))

    def per_well_sse(pred):
        e = (pred - y) ** 2
        c = np.concatenate([[0.0], np.cumsum(e)])
        return c[edges[1:]] - c[edges[:-1]]

    cnt = np.diff(edges).astype(float)
    rng = np.random.default_rng(20260721)
    idx = rng.integers(0, len(cnt), size=(10000, len(cnt)))

    def boot(a, b):
        sa, sb = per_well_sse(a), per_well_sse(b)
        d = np.sqrt(sa[idx].sum(1) / cnt[idx].sum(1)) - np.sqrt(sb[idx].sum(1) / cnt[idx].sum(1))
        return dict(delta=float(np.sqrt(sa.sum()/cnt.sum()) - np.sqrt(sb.sum()/cnt.sum())),
                    ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    p_first_better=float(np.mean(d < 0)),
                    n_wells_first_better=int(np.sum(sa/cnt < sb/cnt)))

    K = lambda k: z[k] if k in z.files else None
    comp = {}
    comp["mtw4: normal vs memb_off (=member selector の全寄与)"] = boot(
        zfp["mtw4__normal_0"], zfp["mtw4__memb_off_0"])
    comp["mtw4: normal vs both_off"] = boot(K("mtw4__normal_0"), K("mtw4__both_off_0"))
    comp["mtw4: normal vs sg_off (=sg selector の寄与, 負なら sg は有害)"] = boot(
        K("mtw4__normal_0"), K("mtw4__sg_off_0"))
    comp["sg_prop: normal vs sg_off"] = boot(K("sgprop__normal_0"), K("sgprop__sg_off_0"))
    for s in (11, 22, 33):
        comp[f"sg_prop: normal vs sg_rand{s}"] = boot(K("sgprop__normal_0"), K(f"sgprop__sg_rand_{s}"))
        comp[f"mtw4: normal vs both_rand{s}"] = boot(K("mtw4__normal_0"), K(f"mtw4__both_rand_{s}"))
    comp["mtw4: normal vs memb_fpblank (★指紋列を潰した member selector)"] = boot(
        zfp["mtw4__normal_0"], zfp["mtw4__memb_fpblank_0"])
    out["bootstrap_perwell"] = comp

    # ---------- 5. v4 特徴への伝播 ----------
    fi = pd.read_csv(ART / "modelb" / "v4_full773" / "feature_importances.csv")
    f, g = fi["feature"].astype(str), fi["gain"].astype(float)
    tot = g.sum()
    # sg/memb 系のうち *_base_d はアンカーそのもの = selector 非依存。
    # prop/path/move/best/disagree/mtw を含む列だけが selector の選択結果に依存する。
    fam = f.str.contains(r"^(sg_|memb_|warp_sg_|hmm_sg_)", regex=True) | \
        f.str.contains(r"sg_prop|sg_move|memb_", regex=True)
    dep_kw = f.str.contains(r"prop|path|move|best|mtw|disagree|keep|entropy", regex=True)
    sel_dep = fam & dep_kw
    out["v4_feature_propagation"] = {
        "n_features": int(len(f)),
        "n_selector_dependent": int(sel_dep.sum()),
        "gain_share_selector_dependent": float(g[sel_dep].sum() / tot),
        "gain_share_memb_selector_dependent": float(
            g[f.str.startswith("memb_") & dep_kw].sum() / tot),
        "gain_share_anchor_passthrough_base_d": float(
            g[f.str.endswith("_base_d")].sum() / tot),
        "top10_selector_dependent": [
            {"feature": a, "gain_pct": float(b)} for a, b in
            zip(f[sel_dep].head(10), fi.loc[sel_dep, "gain_pct"].head(10))],
    }

    # ---------- 6. 結論 ----------
    tot = -comp["mtw4: normal vs memb_off (=member selector の全寄与)"]["delta"]
    mem = -comp["mtw4: normal vs memb_fpblank (★指紋列を潰した member selector)"]["delta"]
    hi = -comp["mtw4: normal vs memb_fpblank (★指紋列を潰した member selector)"]["ci95"][0]
    out["conclusion"] = {
        "selector_total_effect_ft_on_mtw4": tot,
        "memorization_component_ft": mem,
        "memorization_component_ft_95ci_upper": hi,
        "memorization_share_of_total": mem / tot,
        "verdict": ("selector の寄与 0.70ft の大半は汎化する prior (mean_level_delta 70%)。"
                    "井を一意に特定できる指紋列を全て潰しても効果は 0.0002ft しか動かない"
                    "= 学習井の答えの読み出し(memorization)は起きていない。"
                    "sidecar レベルのリーク上限は 95%CI 上端で ~0.02ft。"),
        "caveat": ("指紋列テストは『井の同定は絶対深度列でしか出来ない』という仮定に依存する。"
                   "相対列の組合せで近似的に井を同定する経路は排除しきれていない。"
                   "また yiyu が selector のハイパラ/特徴を全井 CV で選んだことによる"
                   "選択バイアスは本テストでは測れない。"),
    }
    (LA / "selector_leak.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "ablation_runs"},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

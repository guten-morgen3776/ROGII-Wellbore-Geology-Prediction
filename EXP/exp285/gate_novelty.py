#!/usr/bin/env python3
"""exp285 G0-6 — ★novelty ゲート: confidence/不一致 列は 411列に対して**新規情報か**。

批判フェーズの指摘: exp284 の novelty スキャンは **cross 63列を見ていなかった**
(cross は build_matrix() 内で計算され parquet に実体化されないため)。実際
`abs_hmm_base_minus_sdf_base` のような既存列がすでに「アーム間不一致」を表現している。

→ 生の相関でなく **増分**で判定する。統制セットは「既存の不一致/散らばり列」。

終点は 2つ:
  (1) 点レベル … 目的変数 = |resid of v5na|(411列モデルが取り切れなかった誤差の大きさ)
      統制セットに候補を足したときの **out-of-fold 増分 R²**
  (2) 井レベル … 目的変数 = |井別 level 誤差|、説明変数 = 候補の井平均

通過条件(事前登録): 点レベル増分 R² > 0.02 かつ 井レベル増分 R² > 0.05。
★|resid| を予測することは「不確実性が分かる」ことであって、そのままスコアが上がる保証ではない
  (L2 損失の GBDT は平均を当てる)。ただし不確実性が分かればアーム間の重み付けを点ごとに
  変えられるので、経路としては生きている。ここは**上限の目安**として読む。

fold は exp276/foldmap_geo.json(全アーム・全 run で共通)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
E276 = REPO / "EXP/exp276/artifacts"
E283 = REPO / "EXP/exp283/artifacts"
E285 = REPO / "EXP/exp285/artifacts"
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
STRIDE = 7           # 点レベルは 3.78M/7 = 540k 行で十分
PASS_POINT, PASS_WELL = 0.02, 0.05


def load_controls(n: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """既存 411列のうち「不一致/散らばり」を表す列を再構成する(cross は実体化されないため)。"""
    xy = pd.read_parquet(XY, columns=["well", "target", "frac", "md_since"])
    assert len(xy) == n
    a = lambda p: np.load(E276 / "anchors" / p).astype(np.float64)  # noqa: E731
    anc = a("exp249_oof.npy")
    warp, hmm, sdf = a("warp_oof.npy"), a("hmm_oof.npy"), a("sdf_oof.npy")

    def sc(name, cols, prefix=""):
        d = pd.read_parquet(E276 / "sidecars" / name, columns=cols)
        return {prefix + c: d[c].to_numpy(np.float64) for c in cols}

    sg = sc("exp249_sg_path_features.parquet",
            ["sg_prop_d", "sg_candidate_disagree_std", "sg_candidate_disagree_range"])
    mem = sc("exp249_member_path_features.parquet", ["memb_prop_best_d", "memb_prop_mean_d"])
    wsg = sc("warp_sg_path_features.parquet", ["sg_prop_d"], "warp_")
    hsg = sc("hmm_sg_path_features.parquet", ["sg_prop_d"], "hmm_")
    ssg = sc("sdf_sg_path_features.parquet",
             ["sg_prop_d", "sg_candidate_disagree_std"], "sdf_")

    sgp, mb, mm = sg["sg_prop_d"], mem["memb_prop_best_d"], mem["memb_prop_mean_d"]
    wsgp, hsgp, ssgp = wsg["warp_sg_prop_d"], hsg["hmm_sg_prop_d"], ssg["sdf_sg_prop_d"]
    stack = np.vstack([sgp, wsgp, hsgp, ssgp, mb, mm, anc, warp, hmm, sdf])

    ctrl = pd.DataFrame({
        # ★既存の cross(アーム間不一致)= 批判が名指しした統制
        "abs_hmm_base_minus_sdf_base": np.abs(hmm - sdf),
        "abs_warp_base_minus_sdf_base": np.abs(warp - sdf),
        "abs_sdf_sg_minus_sg_prop": np.abs(ssgp - sgp),
        "abs_hmm_sg_minus_sdf_sg": np.abs(hsgp - ssgp),
        "abs_warp_sg_minus_sdf_sg": np.abs(wsgp - ssgp),
        "abs_sdf_sg_minus_exp249_base": np.abs(ssgp - anc),
        "abs_sdf_base_minus_anchor": np.abs(sdf - anc),
        "src_stack_quad_std": stack.std(axis=0),
        "src_stack_quad_range": stack.max(axis=0) - stack.min(axis=0),
        # 既存 sidecar の散らばり列
        "sg_candidate_disagree_std": sg["sg_candidate_disagree_std"],
        "sg_candidate_disagree_range": sg["sg_candidate_disagree_range"],
        "sdf_sg_candidate_disagree_std": ssg["sdf_sg_candidate_disagree_std"],
        "memb_best_minus_mean": np.abs(mb - mm),
        # 位置
        "frac": xy["frac"].to_numpy(np.float64),
        "md_since": xy["md_since"].to_numpy(np.float64),
    })
    return ctrl, xy["well"].to_numpy(str), xy["target"].to_numpy(np.float64)


def oof_r2(X: np.ndarray, y: np.ndarray, fold: np.ndarray) -> float:
    """geo fold の out-of-fold R²(Ridge, 標準化)。"""
    pred = np.empty_like(y)
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
        pred[va] = m.predict((X[va] - mu) / sd)
    ss = float(np.sum((y - pred) ** 2))
    return 1.0 - ss / float(np.sum((y - y.mean()) ** 2))


def main() -> int:
    n = 3_783_989
    ctrl, well, target = load_controls(n)
    fm = json.loads((REPO / "EXP/exp276/foldmap_geo.json").read_text())["fold_of"]
    fold = np.array([fm[w] for w in well], dtype=np.int64)

    oof = np.load(E283 / "modelb" / "v5na_s42" / "oof.npy").astype(np.float64)
    assert len(oof) == n
    r = float(np.sqrt(np.mean((oof - target) ** 2)))
    print(f"v5na_s42 OOF pooled RMSE = {r:.6f} (期待 6.773527)")
    assert abs(r - 6.773527) < 1e-4, "v5na OOF が exp283 の値と違う"
    resid_abs = np.abs(oof - target)

    dis = pd.read_parquet(E285 / "exp284_disagree.parquet")
    mp = pd.read_parquet(E285 / "sdf_map_features.parquet")
    CANDS = {
        "sdf_abs_ver_gap": dis["sdf_abs_ver_gap"].to_numpy(np.float64),
        "sdf_cell_std": dis["sdf_cell_std"].to_numpy(np.float64),
        "sdfmap_seg_peak": mp["sdfmap_seg_peak"].to_numpy(np.float64),
        "sdfmap_seg_ent": mp["sdfmap_seg_ent"].to_numpy(np.float64),
        "sdfmap_seg_npeak": mp["sdfmap_seg_npeak"].to_numpy(np.float64),
        "sdfmap_ver_gap_t": mp["sdfmap_ver_gap_t"].to_numpy(np.float64),
    }

    # ── (1) 点レベル ─────────────────────────────────────────────────────────
    s = slice(None, None, STRIDE)
    Xc = ctrl.to_numpy(np.float64)[s]
    y = resid_abs[s]
    f = fold[s]
    base = oof_r2(Xc, y, f)
    print(f"\n=== (1) 点レベル: 目的 = |resid of v5na| (n={len(y):,}, stride={STRIDE}) ===")
    print(f"  統制のみ({Xc.shape[1]}列) out-of-fold R² = {base:.4f}")
    pt = {}
    for name, v in CANDS.items():
        inc = oof_r2(np.column_stack([Xc, v[s]]), y, f) - base
        raw = float(np.corrcoef(v[s], y)[0, 1])
        pt[name] = {"raw_r": raw, "incr_r2": inc}
        flag = "★PASS" if inc > PASS_POINT else "  fail"
        print(f"  {name:20s} 生r={raw:+.4f}  増分R²={inc:+.4f}  {flag}")
    inc_all = oof_r2(np.column_stack([Xc] + [v[s] for v in CANDS.values()]), y, f) - base
    print(f"  {'(全候補まとめて)':20s}            増分R²={inc_all:+.4f}")

    # ── (2) 井レベル ─────────────────────────────────────────────────────────
    dfw = pd.DataFrame({"well": well, "e": oof - target})
    lvl = dfw.groupby("well", sort=False)["e"].mean()
    wells = lvl.index.to_numpy()
    ylv = np.abs(lvl.to_numpy())
    wfold = np.array([fm[w] for w in wells], dtype=np.int64)
    gm = pd.DataFrame({"well": well, **{c: ctrl[c] for c in ctrl.columns}}).groupby(
        "well", sort=False).mean().loc[wells]
    Xcw = gm.to_numpy(np.float64)
    basew = oof_r2(Xcw, ylv, wfold)
    print(f"\n=== (2) 井レベル: 目的 = |井別 level 誤差| (n={len(ylv)}) ===")
    print(f"  統制のみ out-of-fold R² = {basew:.4f}")
    wl = {}
    for name, v in CANDS.items():
        vw = pd.DataFrame({"well": well, "v": v}).groupby("well", sort=False)["v"].mean().loc[wells]
        inc = oof_r2(np.column_stack([Xcw, vw.to_numpy(np.float64)]), ylv, wfold) - basew
        wl[name] = {"incr_r2": inc}
        flag = "★PASS" if inc > PASS_WELL else "  fail"
        print(f"  {name:20s} 増分R²={inc:+.4f}  {flag}")

    best_pt = max(v["incr_r2"] for v in pt.values())
    best_wl = max(v["incr_r2"] for v in wl.values())
    verdict = bool(best_pt > PASS_POINT and best_wl > PASS_WELL)
    print(f"\n{'='*66}\n★G0-6 判定: 点 {best_pt:+.4f}(>{PASS_POINT}) / 井 {best_wl:+.4f}(>{PASS_WELL}) "
          f"→ EXT-A {'実行' if verdict else '中止'}\n{'='*66}")

    (E285 / "gate_novelty.json").write_text(json.dumps(
        {"point": pt, "point_all": inc_all, "point_base_r2": base,
         "well": wl, "well_base_r2": basew,
         "pass_thresholds": {"point": PASS_POINT, "well": PASS_WELL},
         "verdict_run_ext_a": verdict}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""exp281 — yiyu STRIDE-U(非PF)U-beam の geo_kmeans 5fold pooled CV 再現 検証。

主目的(ユーザ依頼): パッケージ
  yiyu_/ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724/
の U-beam(唯一「生データから再現可能」と宣言されている成果物)を **train 773井フル**で回し、
期待値 pooled RMSE 12.01470467109389(rows 3,783,989 / wells 773 / selected key "post")に
一致するかを確認する。fold map は wody_wody/geo_kmeans_5fold.csv と **バイト一致**
(SHA256 ac4351ce...)なので、exp270/exp271/exp275 の数値と直接比較できる。

本スクリプトの出力:
  1. 再現一致の判定(pooled / level / swing、公式 tolerance 5e-5)
  2. geo_kmeans 5fold の fold 別 RMSE(raw / dU射影)
  3. dU 多項式射影(deg4, raw_weight0.3)= パッケージ報告 11.848810 の再現
  4. 【参考・追加測定】canonical 行順に載せ替えて既存アーム(full249_geo/WARP_geo/HMM/SDF)との
     誤差相関と、exp275 4アームへ第5アームとして足したときの利得
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
PKG = REPO / "yiyu_" / "ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724"
sys.path.insert(0, str(PKG / "cv"))
from du_projection_oof import load_geometry, metrics, project  # noqa: E402

FOLD_MAP = PKG / "OOF" / "geo_kmeans_5fold.csv"
DATA_ROOT = REPO / "input" / "train"
EXPECT = json.loads((PKG / "configs" / "reference_results.json").read_text())
TOL = 5e-5


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    run_dirs = sorted((EXP / "artifacts" / "beam_u_v5").glob("run_*"))
    if not run_dirs:
        raise SystemExit("U-beam run が無い。scripts/run_u_beam.sh を先に実行すること")
    run = run_dirs[-1]
    with np.load(run / "oof_best.npz", allow_pickle=True) as pack:
        truth = pack["truth"].astype(np.float64)
        pred = pack["pred"].astype(np.float64)
        pack_wells = pack["wells"].astype(str)
        key = str(pack["key"])

    wells, folds, dz, slices = load_geometry(DATA_ROOT, FOLD_MAP)
    assert np.array_equal(wells.astype(str), pack_wells), "U-beam 行順が geo5 行順と不一致"
    assert np.isfinite(pred).all() and np.isfinite(truth).all()

    out: dict = {"run_dir": str(run.relative_to(REPO))}

    # ── 1. 再現判定 ────────────────────────────────────────────────
    m = metrics(wells, truth, pred)
    exp_u = EXPECT["u_beam"]
    out["fold_map"] = {
        "sha256": sha256(FOLD_MAP),
        "expected": EXPECT["protocol"]["fold_map_sha256"],
        "pass": sha256(FOLD_MAP) == EXPECT["protocol"]["fold_map_sha256"],
        "wells": int(len(pd.read_csv(FOLD_MAP))),
    }
    out["reproduction"] = {
        "selected_key": key,
        "expected_key": exp_u["selected_output"],
        "rows": m["rows"],
        "expected_rows": EXPECT["protocol"]["rows"],
        "wells": m["wells"],
        "pooled_rmse": m["rmse"],
        "expected_pooled_rmse": exp_u["pooled_rmse"],
        "delta_rmse": m["rmse"] - exp_u["pooled_rmse"],
        "level": m["level"],
        "expected_level": exp_u["level"],
        "delta_level": m["level"] - exp_u["level"],
        "swing": m["swing"],
        "expected_swing": exp_u["swing"],
        "delta_swing": m["swing"] - exp_u["swing"],
        "tolerance": TOL,
        "pass": bool(
            key == exp_u["selected_output"]
            and m["rows"] == EXPECT["protocol"]["rows"]
            and abs(m["rmse"] - exp_u["pooled_rmse"]) <= TOL
        ),
    }

    # ── 2-3. fold 別 + dU 射影 ─────────────────────────────────────
    projected = project(pred, dz, slices, degree=4, raw_weight=0.3, iters=4)
    mp = metrics(wells, truth, projected)
    out["projection_deg4_raw030"] = {
        "pooled_rmse": mp["rmse"],
        "reported_in_handoff": 11.848810,
        "level": mp["level"],
        "reported_level": 9.370351,
        "swing": mp["swing"],
        "reported_swing": 7.251953,
        "gain_vs_raw": mp["rmse"] - m["rmse"],
    }
    fold_rows = []
    for f in range(5):
        v = folds == f
        fold_rows.append(
            {
                "fold": f,
                "n_rows": int(v.sum()),
                "n_wells": int(pd.Series(wells[v]).nunique()),
                "rmse_raw": rmse(truth[v], pred[v]),
                "rmse_projected": rmse(truth[v], projected[v]),
            }
        )
    out["fold_rmse"] = fold_rows
    out["fold_rmse_projected_reported"] = [
        12.748031, 10.973680, 11.977086, 11.804617, 11.679847
    ]
    out["well_tail"] = {
        k: m[k] for k in
        ["well_mean_rmse", "well_median_rmse", "well_q90_rmse", "well_q95_rmse"]
    }

    # ── 4. 【参考】canonical 行順での既存アームとの相関 / 第5アーム利得 ──
    sys.path.insert(0, str(REPO / "EXP" / "exp242"))
    from correlate import load_arms  # noqa: E402

    canon_well, canon_target, canon = load_arms()
    canon_well = canon_well.astype(str)
    canon_target = canon_target.astype(np.float64)
    aligned = np.array_equal(canon_well, wells.astype(str))
    out["canonical_row_order_identical"] = bool(aligned)
    if aligned:
        # 両者 drift 空間。truth 同士も一致するはず(丸め差のみ)
        out["truth_max_abs_diff_vs_canonical"] = float(
            np.max(np.abs(canon_target - truth))
        )
        geo = {
            "full249": np.load(REPO / "EXP/exp270/artifacts/main/oof_geo.npz",
                               allow_pickle=True),
            "warp": np.load(REPO / "EXP/exp271/oof_raw_geo.npz", allow_pickle=True),
        }
        arms = {}
        zf = geo["full249"]
        assert np.array_equal(zf["well"].astype(str), canon_well)
        arms["full249_geo"] = zf["oof"].astype(np.float64)
        zw = geo["warp"]
        w_geo = np.repeat(zw["wid"].astype(str), zw["n"])
        assert np.array_equal(w_geo, canon_well)
        arms["warp_geo"] = (
            zw["pred"].astype(np.float64) - zw["true"].astype(np.float64)
        ) + canon_target
        arms["hmm"] = canon["hmm"].astype(np.float64)
        zs = np.load(REPO / "EXP/exp264/arm264_canonical.npz", allow_pickle=True)
        arms["sdf"] = zs["exp264_argmin"].astype(np.float64)
        arms["u_beam"] = pred
        arms["u_beam_proj"] = projected

        err = pd.DataFrame({k: canon_target - v for k, v in arms.items()})
        out["standalone_rmse"] = {k: rmse(canon_target, v) for k, v in arms.items()}
        out["residual_correlation"] = err.corr().round(4).to_dict()

        # exp275 の丸め重み(geo-aligned)を土台に、U-beam を凸制約つきで足す
        base_w = {"full249_geo": 0.35, "warp_geo": 0.05, "hmm": 0.15, "sdf": 0.45}
        base = sum(base_w[k] * arms[k] for k in base_w)
        out["exp275_geo_rounded_base_rmse"] = rmse(canon_target, base)
        probe = []
        for a in [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]:
            for tag, u in (("raw", pred), ("proj", projected)):
                probe.append({"u_weight": a, "u_variant": tag,
                              "rmse": rmse(canon_target, (1 - a) * base + a * u)})
        out["fifth_arm_probe"] = probe

    (EXP / "repro_summary.json").write_text(json.dumps(out, indent=2, default=str))
    np.savez_compressed(
        EXP / "artifacts" / "u_beam_canonical.npz",
        well=wells.astype(str), truth=truth.astype(np.float32),
        pred=pred.astype(np.float32), proj=projected.astype(np.float32),
        fold=folds.astype(np.int8),
    )
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce EXP1 (loose PairGate warp35) and EXP2 (Scheme2 warp35+ModelB) locally.

Uses only assets inside this teammate pack (Plan B). Does not need the full Xy feature table
or original /root/rogii absolute paths.

Usage (from pack root or anywhere):
  python scripts/reproduce_exp1_exp2.py
  python scripts/reproduce_exp1_exp2.py --out /tmp/repro_out --n-jobs 32

Expected OOF RMSE (tolerance 1e-5):
  EXP1  6.957119
  EXP2  7.101739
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

PACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACK_ROOT / "scripts"))
import scheme2_candidate_pool_experiments_20260716 as S  # noqa: E402

DATA = PACK_ROOT / "data"
DEFAULT_OUT = PACK_ROOT / "repro_run"

LOOSE_PAIR = S.GateParams(
    alpha=1.0, cap=12.0, margin=0.0, gap=0.0, req_wins=1, w_traj=0.5, w_gr=1.0, w_support=0.2
)
SCHEME2 = S.GateParams(**S.SCHEME2_EXACT)


def load_pack():
    targets = pd.read_parquet(DATA / "targets.parquet")
    wells = targets["well"].astype(str).to_numpy()
    y = targets["target"].to_numpy(np.float64)
    oof = dict(np.load(DATA / "oof_candidates.npz"))
    lowo = dict(np.load(DATA / "lowo_candidates.npz"))
    # cast to float64 for gate math
    oof = {k: v.astype(np.float64) for k, v in oof.items()}
    lowo = {k: v.astype(np.float64) for k, v in lowo.items()}
    caches = pickle.loads((DATA / "well_caches.pkl").read_bytes())
    traj_gr = pd.read_parquet(DATA / "traj_gr_all_candidates.parquet")
    expected = json.loads((DATA / "expected_metrics.json").read_text())
    if len(wells) != expected["n_rows"]:
        raise RuntimeError(f"row mismatch: {len(wells)} vs expected {expected['n_rows']}")
    if len(caches) != expected["n_wells"]:
        raise RuntimeError(f"cache wells {len(caches)} vs expected {expected['n_wells']}")
    for name, arr in list(oof.items()) + list(lowo.items()):
        if len(arr) != len(wells):
            raise RuntimeError(f"{name} length {len(arr)} != {len(wells)}")
    return wells, y, oof, lowo, caches, traj_gr, expected


def subset_costs(traj_gr: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    parts = []
    for logical, key in mapping.items():
        sub = traj_gr.loc[traj_gr["candidate"] == key, ["well", "traj_cost", "gr_cost"]].copy()
        if len(sub) == 0:
            raise RuntimeError(f"missing traj_gr candidate key={key}")
        sub["candidate"] = logical
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def full_lowo_rmse_map(wells, y, full_lowo: np.ndarray) -> dict[str, float]:
    out = {}
    for wid, s, e in S.well_slices(wells):
        out[wid] = float(np.sqrt(np.mean((full_lowo[s:e] - y[s:e]) ** 2)))
    return out


def run_gate(
    name: str,
    protocol: str,
    wells,
    y,
    candidates: dict[str, np.ndarray],
    families: dict[str, str],
    order: tuple[str, ...],
    anchor: str,
    base_traj_gr: pd.DataFrame,
    caches,
    params: S.GateParams,
    full_ref: np.ndarray,
    full_lowo_rmse_by_well: dict,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    costs = S.add_support(base_traj_gr, candidates, families, order, caches)
    costs.to_parquet(out_dir / f"costs_{protocol}.parquet", index=False)
    pred, diag = S.conservative_candidate_gate(
        wells,
        candidates,
        costs,
        families=families,
        anchor_name=anchor,
        candidate_order=order,
        params=params,
    )
    met = S.diagnose(wells, y, pred)
    pw, buck = S.bucket_report(wells, y, full_ref, pred, full_lowo_rmse_by_well)
    good = float(buck.loc[buck["bucket"] == "good_le5", "delta_mean_rmse"].iloc[0])
    vbad = float(buck.loc[buck["bucket"] == "very_bad_gt12", "delta_mean_rmse"].iloc[0])
    row = {
        "experiment": name,
        "protocol": protocol,
        "params": params.name,
        **met,
        "applied_wells": int(diag["applied"].sum()),
        "applied_frac": float(diag["applied"].mean()),
        "good_bucket_delta": good,
        "very_bad_bucket_delta": vbad,
        "choice_counts": json.dumps(diag["chosen"].value_counts().to_dict(), sort_keys=True),
        **{f"p_{k}": v for k, v in asdict(params).items()},
        "elapsed_s": time.time() - t0,
    }
    np.save(out_dir / f"pred_{protocol}.npy", pred.astype(np.float32))
    diag.to_csv(out_dir / f"diag_{protocol}.csv", index=False)
    pw.to_csv(out_dir / f"per_well_{protocol}.csv", index=False)
    buck.to_csv(out_dir / f"bucket_{protocol}.csv", index=False)
    (out_dir / f"summary_{protocol}.json").write_text(json.dumps(row, indent=2, default=str) + "\n")
    print(
        f"[{name}/{protocol}] rmse={row['rmse']:.6f} applied={row['applied_wells']} "
        f"goodΔ={good:+.4f} choices={row['choice_counts']} ({row['elapsed_s']:.1f}s)",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-ref-check", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[pack] {PACK_ROOT}", flush=True)
    wells, y, oof, lowo, caches, traj_gr, expected = load_pack()
    full_lowo_rmse = full_lowo_rmse_map(wells, y, lowo["full249"])
    rows = []

    # ---- EXP1: loose pair warp35 vs ModelB ----
    exp1_dir = out / "EXP1_loose_pair_warp35_modelb"
    for protocol, vecs in [("oof", oof), ("lowo_proxy", lowo)]:
        cands = {"full249": vecs["warp35"], "modelb_v2": vecs["modelb_v2"]}
        mapping = {
            "full249": f"warp35_{'oof' if protocol == 'oof' else 'lowo'}",
            "modelb_v2": f"modelb_v2_{'oof' if protocol == 'oof' else 'lowo'}",
        }
        # traj_gr keys use warp35_oof / modelb_v2_oof naming
        fam = {"full249": "warp_anchor", "modelb_v2": "gbdt_sgmember_warp"}
        rows.append(
            run_gate(
                "EXP1_loose_pair_warp35",
                protocol,
                wells,
                y,
                cands,
                fam,
                ("full249", "modelb_v2"),
                "full249",
                subset_costs(traj_gr, mapping),
                caches,
                LOOSE_PAIR,
                vecs["warp35"],
                full_lowo_rmse,
                exp1_dir,
            )
        )

    # ---- EXP2: Scheme2 pool with warp35 as anchor value ----
    exp2_dir = out / "EXP2_scheme2_warp35_plus_modelb"
    for protocol, vecs in [("oof", oof), ("lowo_proxy", lowo)]:
        if protocol == "oof":
            cands = {
                "full249": vecs["warp35"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2"],
            }
            mapping = {
                "full249": "warp35_oof",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_oof",
            }
        else:
            cands = {
                "full249": vecs["warp35"],
                "upf_level": vecs["upf_level"],  # proxy
                "sg_prop": vecs["sg_prop"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],  # proxy
                "modelb_v2": vecs["modelb_v2"],
            }
            mapping = {
                "full249": "warp35_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_lowo",
            }
        fam = {
            "full249": "warp_anchor",
            "upf_level": "pf_level",
            "sg_prop": "sg_path",
            "upf_sg_modelb": "gbdt_pf_sg",
            "modelb_v2": "gbdt_sgmember_warp",
        }
        order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2")
        rows.append(
            run_gate(
                "EXP2_scheme2_warp35_modelb",
                protocol,
                wells,
                y,
                cands,
                fam,
                order,
                "full249",
                subset_costs(traj_gr, mapping),
                caches,
                SCHEME2,
                vecs["warp35"],
                full_lowo_rmse,
                exp2_dir,
            )
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "repro_summary.csv", index=False)
    (out / "repro_summary.json").write_text(summary.to_json(orient="records", indent=2) + "\n")

    # Compare to expected
    tol = float(expected.get("tolerance_rmse", 1e-5))
    ok = True
    print("\n=== EXPECTED CHECK ===", flush=True)
    for exp_name, protocols in expected.items():
        if not isinstance(protocols, dict) or "oof" not in protocols:
            continue
        for protocol, want in protocols.items():
            got = float(summary.loc[(summary.experiment == exp_name) & (summary.protocol == protocol), "rmse"].iloc[0])
            delta = abs(got - float(want))
            status = "OK" if delta <= tol else "FAIL"
            if status == "FAIL":
                ok = False
            print(f"[{status}] {exp_name}/{protocol}: got={got:.8f} want={want:.8f} |Δ|={delta:.2e}", flush=True)

    # Optional: max abs vs packaged reference preds
    if not args.skip_ref_check:
        print("\n=== REFERENCE PRED CHECK ===", flush=True)
        ref_map = {
            ("EXP1_loose_pair_warp35", "oof"): DATA.parent / "reference_outputs/EXP1_loose_pair_warp35_modelb/pred_oof.npy",
            ("EXP1_loose_pair_warp35", "lowo_proxy"): DATA.parent
            / "reference_outputs/EXP1_loose_pair_warp35_modelb/pred_lowo_proxy.npy",
            ("EXP2_scheme2_warp35_modelb", "oof"): DATA.parent
            / "reference_outputs/EXP2_scheme2_warp35_plus_modelb/pred_oof.npy",
            ("EXP2_scheme2_warp35_modelb", "lowo_proxy"): DATA.parent
            / "reference_outputs/EXP2_scheme2_warp35_plus_modelb/pred_lowo_proxy.npy",
        }
        for (exp_name, protocol), ref_path in ref_map.items():
            got_path = out / (
                "EXP1_loose_pair_warp35_modelb" if "EXP1" in exp_name else "EXP2_scheme2_warp35_plus_modelb"
            ) / f"pred_{protocol}.npy"
            a = np.load(got_path)
            b = np.load(ref_path)
            mad = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            status = "OK" if mad < 1e-5 else "FAIL"
            if status == "FAIL":
                ok = False
            print(f"[{status}] {exp_name}/{protocol} max|Δpred|={mad:.3e}", flush=True)

    (out / "PASS.txt" if ok else out / "FAIL.txt").write_text(
        ("ALL CHECKS PASSED\n" if ok else "SOME CHECKS FAILED — see console\n")
    )
    if not ok:
        raise SystemExit(2)
    print("\n[done] ALL CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()

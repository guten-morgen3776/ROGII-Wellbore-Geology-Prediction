#!/usr/bin/env python3
"""keep=60 ModelB-f family matrix: train f1 (reuse f2/f3) + gate cells 4–9.

Naming (KEEP=60):
  ModelB-f1 = full249 features + full249-anchor sg/member          (profile modelb_v1)
  ModelB-f2 = full249 + warp sg + cross                            (reuse keep60 ModelB-v2)
  ModelB-f3 = exp249-anchor sg/member + warp sg + cross            (reuse keep60 ModelB-v3)

Anchors for gates:
  full249      = raw full249 OOF
  full249_warp = WARP35 = 0.65*full249 + 0.35*WARP
  exp249       = 0.60*full249 + 0.20*WARP + 0.20*HMM-exp224

Each of steps 4–9 runs both loose PairGate and strict Scheme2.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
CV = ROOT / "cv"
OUT = ROOT / "cv/artifacts/keep60_modelb_f_matrix_20260719"
KEEP60 = ROOT / "cv/artifacts/keep60_full_scheme2_20260718"
KEEP60_V3 = ROOT / "cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719"
SCHEME2_ART = ROOT / "cv/artifacts/scheme2_candidate_pool_20260716"
EXP249_COST = ROOT / "cv/artifacts/exp249_anchor_scheme2_pairgate_20260718/exp249_anchor_traj_gr.parquet"
HMM = ROOT / "cv/artifacts/exp249_full249_warp_hmm_cv_20260718/hmm_exp224_oof.npy"
ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"

F2_SRC = KEEP60 / "modelb_v2_keep60/run_20260718_160203/modelb_v2_warpsg_rel"
F3_SRC = KEEP60_V3 / "run_20260719_033014/modelb_v3_exp249_sgmember_warpsg_rel"
F2_OOF = F2_SRC / "oof.npy"
F3_OOF = F3_SRC / "oof.npy"
SG_KEEP60 = KEEP60 / "sg_prop_keep60.npy"
FULL249_SG = KEEP60 / "full249_anchor_sg_path_features.parquet"
FULL249_MEMB = KEEP60 / "full249_anchor_member_path_features.parquet"
WARP_SG = KEEP60 / "warp_anchor_sg_path_features.parquet"

VENV_PY = ROOT / ".venv_gbdt/bin/python"
PY = str(VENV_PY if VENV_PY.exists() else sys.executable)

sys.path.insert(0, str(CV))
for p in [ROOT / ".python_pkgs", ROOT / ".venv_gbdt/lib/python3.12/site-packages"]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def diagnose(wells, y, pred):
    import scheme2_candidate_pool_experiments_20260716 as S

    return S.diagnose(wells, y, pred)


def mark(name: str) -> Path:
    return OUT / f"_done_{name}"


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def stage_rename_assets() -> dict:
    """Alias keep60 ModelB runs as ModelB-f2 / ModelB-f3; reserve f1 dir."""
    f1 = OUT / "modelb_f1_full249_sgmember"
    f2 = OUT / "modelb_f2_full249_warp"
    f3 = OUT / "modelb_f3_exp249"
    f1.mkdir(parents=True, exist_ok=True)
    link_or_copy(F2_SRC, f2 / "modelb_f2_warpsg_rel")
    link_or_copy(F3_SRC, f3 / "modelb_f3_exp249_warpsg_rel")
    # also alias uploaded keep60 v3 dataset folder if present
    ds_v3 = ROOT / "datasets_upload/rogii-modelb-v3-exp249-keep60-warpsg-assets-v001"
    ds_f3 = ROOT / "datasets_upload/rogii-modelb-f3-exp249-keep60-warpsg-assets-v001"
    if ds_v3.exists() and not ds_f3.exists():
        link_or_copy(ds_v3, ds_f3)
    meta = {
        "keep": 60,
        "aliases": {
            "modelb_f2": str(f2 / "modelb_f2_warpsg_rel"),
            "modelb_f3": str(f3 / "modelb_f3_exp249_warpsg_rel"),
            "modelb_f2_source": str(F2_SRC),
            "modelb_f3_source": str(F3_SRC),
            "modelb_f1_out": str(f1),
        },
        "definitions": {
            "f1": "full249 + full249-anchor sg/member (no warp sg)",
            "f2": "full249 + full249-anchor sg/member + warp sg + cross (= keep60 ModelB-v2)",
            "f3": "exp249-anchor sg/member + warp sg + cross (= keep60 ModelB-v3)",
        },
    }
    (OUT / "ASSET_ALIASES.json").write_text(json.dumps(meta, indent=2))
    mark("aliases").write_text(json.dumps(meta, indent=2))
    return meta


def stage_train_f1(n_jobs: int) -> Path:
    """Train ModelB-f1 = modelb_v1 profile on keep60 full249 sidecars."""
    f1_root = OUT / "modelb_f1_full249_sgmember"
    existing = sorted(f1_root.glob("run_*/modelb_v1/oof.npy"))
    if mark("train_f1").exists() and existing:
        print(f"[f1] reuse {existing[-1]}", flush=True)
        return existing[-1]

    if not FULL249_SG.exists() or not FULL249_MEMB.exists():
        raise FileNotFoundError("missing keep60 full249 sg/member sidecars")

    # modelb_v2 trainer requires a warp sidecar path even for modelb_v1 profile
    cmd = [
        PY,
        str(CV / "public_train19_sgpath_member_warp_modelb_v2.py"),
        "--sg-sidecar",
        str(FULL249_SG),
        "--member-sidecar",
        str(FULL249_MEMB),
        "--warp-sg-sidecar",
        str(WARP_SG),
        "--out-root",
        str(f1_root),
        "--profiles",
        "modelb_v1",
        "--lgb-jobs",
        str(n_jobs),
    ]
    print("[f1] training modelb_v1 keep60…", flush=True)
    print(" ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = ":".join(
        [str(CV), str(ROOT / ".python_pkgs"), env.get("PYTHONPATH", "")]
    )
    subprocess.check_call(cmd, env=env)
    oofs = sorted(f1_root.glob("run_*/modelb_v1/oof.npy"))
    if not oofs:
        raise FileNotFoundError("f1 train finished but oof missing")
    oof = oofs[-1]
    # symlink friendly name
    link_or_copy(oof.parent, f1_root / "modelb_f1_sgmember")
    xy = pd.read_parquet(ART / "full_train19_cache/Xy.parquet", columns=["well", "target"])
    met = diagnose(xy["well"].astype(str).to_numpy(), xy["target"].to_numpy(np.float64), np.load(oof))
    mark("train_f1").write_text(json.dumps({"oof": str(oof), **met}, indent=2))
    print(f"[f1] direct OOF={met}", flush=True)
    return oof


def load_anchor_bank():
    import scheme2_candidate_pool_experiments_20260716 as S

    vecs = S.load_vectors()
    hmm = np.load(HMM).astype(np.float64)
    full = vecs["full249_oof"].astype(np.float64)
    warp = vecs["warp"].astype(np.float64)
    warp35 = vecs["warp35_oof"].astype(np.float64)
    exp249 = (0.60 * full + 0.20 * warp + 0.20 * hmm).astype(np.float64)
    # inject keep60 sg_prop
    if SG_KEEP60.exists():
        sp = np.load(SG_KEEP60).astype(np.float64)
        assert len(sp) == len(full)
        vecs["sg_prop_oof"] = sp
    return {
        "full249": full,
        "full249_warp": warp35,
        "exp249": exp249,
        "vecs": vecs,
        "hmm": hmm,
    }


def ensure_model_costs(name: str, arr: np.ndarray, n_jobs: int) -> pd.DataFrame:
    path = OUT / f"{name}_traj_gr.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import scheme2_candidate_pool_experiments_20260716 as S
    from modelb_v3_gate_factorial_ablation_20260718 import compute_traj_gr_parallel

    caches = pickle.loads((SCHEME2_ART / "well_caches.pkl").read_bytes())
    print(f"[cost] {name} traj/gr n_jobs={n_jobs}", flush=True)
    costs = compute_traj_gr_parallel(caches, {name: arr}, n_jobs=n_jobs)
    costs.to_parquet(path, index=False)
    return costs


def build_cost_table(mapping: dict[str, str], model_cost_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """mapping: logical_slot -> source candidate name in cost tables."""
    base = pd.read_parquet(SCHEME2_ART / "traj_gr_all_candidates.parquet")
    # overlay keep60 modelb_v2 / sg_prop if present
    keep60_traj = KEEP60 / "traj_gr_with_keep60.parquet"
    if keep60_traj.exists():
        base = pd.read_parquet(keep60_traj)
    exp249_costs = pd.read_parquet(EXP249_COST) if EXP249_COST.exists() else None
    v3_keep = KEEP60_V3 / "modelb_v3_keep60_traj_gr.parquet"

    parts = []
    for logical, source in mapping.items():
        if source in model_cost_tables:
            table = model_cost_tables[source]
        elif source.startswith("modelb_f") or source.startswith("modelb_v3") or source == "modelb_f3_oof":
            # search known tables
            table = None
            for t in model_cost_tables.values():
                if source in set(t["candidate"].unique()):
                    table = t
                    break
            if table is None and v3_keep.exists() and "v3" in source:
                table = pd.read_parquet(v3_keep)
                # rename candidate column values if needed
            if table is None:
                raise RuntimeError(f"no cost table for {source}")
        elif source.startswith("exp249") and exp249_costs is not None:
            table = exp249_costs
        else:
            table = base
        sub = table.loc[table["candidate"] == source, ["well", "traj_cost", "gr_cost"]].copy()
        if len(sub) == 0 and source == "modelb_v3_oof" and v3_keep.exists():
            table = pd.read_parquet(v3_keep)
            sub = table.loc[table["candidate"] == "modelb_v3_oof", ["well", "traj_cost", "gr_cost"]].copy()
        if len(sub) == 0:
            raise RuntimeError(f"missing costs for source={source} logical={logical}")
        sub["candidate"] = logical
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def run_gates(n_jobs: int) -> pd.DataFrame:
    import scheme2_candidate_pool_experiments_20260716 as S
    import warp35_anchor_modelb_experiments_20260717 as E

    bank = load_anchor_bank()
    vecs = bank["vecs"]
    df = pd.read_parquet(S.CACHE / "Xy.parquet", columns=["well", "id", "target", "md_since", "dz", "gr", "last_tvt"])
    wells = df["well"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)

    f1 = np.load(sorted((OUT / "modelb_f1_full249_sgmember").glob("run_*/modelb_v1/oof.npy"))[-1]).astype(np.float64)
    f2 = np.load(F2_OOF).astype(np.float64)
    f3 = np.load(F3_OOF).astype(np.float64)
    assert len(f1) == len(y) == len(f2) == len(f3)

    models = {"modelb_f1": f1, "modelb_f2": f2, "modelb_f3": f3}
    direct_rows = []
    for name, arr in [
        ("full249", bank["full249"]),
        ("full249_warp", bank["full249_warp"]),
        ("exp249", bank["exp249"]),
        ("modelb_f1", f1),
        ("modelb_f2", f2),
        ("modelb_f3", f3),
        ("sg_prop_keep60", vecs["sg_prop_oof"]),
    ]:
        met = diagnose(wells, y, arr)
        direct_rows.append({"stage": f"direct/{name}", "gate": "none", "anchor": None, "model": name, **met})
        print(f"[direct] {name} rmse={met['rmse']:.6f}", flush=True)
    pd.DataFrame(direct_rows).to_csv(OUT / "direct_baselines.csv", index=False)

    # costs
    f1_costs = ensure_model_costs("modelb_f1_oof", f1, n_jobs)
    # reuse keep60 f2 costs from traj_gr_with_keep60 (candidate modelb_v2_oof)
    # f3 from modelb_v3_keep60_traj_gr
    model_tables = {
        "modelb_f1_oof": f1_costs,
    }
    # alias f2 costs: copy modelb_v2_oof rows as modelb_f2_oof into a small table
    base_keep = pd.read_parquet(KEEP60 / "traj_gr_with_keep60.parquet")
    f2_costs = base_keep.loc[base_keep["candidate"] == "modelb_v2_oof"].copy()
    f2_costs["candidate"] = "modelb_f2_oof"
    f2_costs.to_parquet(OUT / "modelb_f2_oof_traj_gr.parquet", index=False)
    model_tables["modelb_f2_oof"] = f2_costs

    v3p = KEEP60_V3 / "modelb_v3_keep60_traj_gr.parquet"
    f3_costs = pd.read_parquet(v3p).copy()
    f3_costs["candidate"] = "modelb_f3_oof"
    # original has modelb_v3_oof
    if "modelb_v3_oof" in set(pd.read_parquet(v3p)["candidate"].unique()):
        f3_costs = pd.read_parquet(v3p).copy()
        f3_costs = f3_costs.loc[f3_costs["candidate"] == "modelb_v3_oof"].copy()
        f3_costs["candidate"] = "modelb_f3_oof"
    f3_costs.to_parquet(OUT / "modelb_f3_oof_traj_gr.parquet", index=False)
    model_tables["modelb_f3_oof"] = f3_costs

    # also need full249 / warp35 / exp249 / sg in unified lookup via build_cost_table
    caches = pickle.loads((SCHEME2_ART / "well_caches.pkl").read_bytes())
    full_lowo_rmse_by_well = {}
    for wid, s, e in S.well_slices(wells):
        err = vecs["full249_lowo"][s:e] - y[s:e]
        full_lowo_rmse_by_well[wid] = float(np.sqrt(np.mean(err**2)))

    PAIR = E.LOOSE_PAIR
    SCHEME = S.GateParams(**S.SCHEME2_EXACT)
    scheme_order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2")
    pair_order = ("full249", "modelb_v2")
    families_pair = {"full249": "warp_anchor", "modelb_v2": "gbdt_sgmember_warp"}
    families_scheme = {
        "full249": "warp_anchor",
        "upf_level": "physical",
        "sg_prop": "sg_path",
        "upf_sg_modelb": "blend",
        "modelb_v2": "gbdt_sgmember_warp",
    }
    # fix family for raw full249 anchor cells
    # still use warp_anchor family label historically when slot is full249; OK for support

    cells = [
        # step, name, gate, anchor_key, model_key
        (4, "PAIR_full249_f1", "pair", "full249", "modelb_f1"),
        (4, "SCHEME2_full249_f1", "scheme2", "full249", "modelb_f1"),
        (5, "PAIR_full249_f2", "pair", "full249", "modelb_f2"),
        (5, "SCHEME2_full249_f2", "scheme2", "full249", "modelb_f2"),
        (6, "PAIR_full249_f3", "pair", "full249", "modelb_f3"),
        (6, "SCHEME2_full249_f3", "scheme2", "full249", "modelb_f3"),
        (7, "PAIR_full249_warp_f2", "pair", "full249_warp", "modelb_f2"),
        (7, "SCHEME2_full249_warp_f2", "scheme2", "full249_warp", "modelb_f2"),
        (8, "PAIR_full249_warp_f3", "pair", "full249_warp", "modelb_f3"),
        (8, "SCHEME2_full249_warp_f3", "scheme2", "full249_warp", "modelb_f3"),
        (9, "PAIR_exp249_f3", "pair", "exp249", "modelb_f3"),
        (9, "SCHEME2_exp249_f3", "scheme2", "exp249", "modelb_f3"),
    ]

    anchor_cost_name = {
        "full249": "full249_oof",
        "full249_warp": "warp35_oof",
        "exp249": "exp249_oof",
    }
    model_cost_name = {
        "modelb_f1": "modelb_f1_oof",
        "modelb_f2": "modelb_f2_oof",
        "modelb_f3": "modelb_f3_oof",
    }

    # ensure exp249 costs exist under candidate name exp249_oof
    if EXP249_COST.exists():
        ec = pd.read_parquet(EXP249_COST)
        print(f"[cost] exp249 candidates={sorted(ec['candidate'].unique())}", flush=True)

    rows = list(direct_rows)
    for step, name, gate, anchor_key, model_key in cells:
        out_dir = OUT / name
        summary_path = out_dir / "summary_oof.json"
        if summary_path.exists() and mark(name).exists():
            row = json.loads(summary_path.read_text())
            rows.append(
                {
                    "stage": f"step{step}/{name}",
                    "step": step,
                    "gate": gate,
                    "anchor": anchor_key,
                    "model": model_key,
                    "rmse": row["rmse"],
                    "level": row.get("level"),
                    "swing": row.get("swing"),
                    "applied_wells": row.get("applied_wells"),
                    "choice_counts": row.get("choice_counts"),
                    "reused": True,
                }
            )
            print(f"[reuse] {name} rmse={row['rmse']:.6f}", flush=True)
            continue

        anchor = bank[anchor_key]
        model = models[model_key]
        if gate == "pair":
            order = pair_order
            fam = dict(families_pair)
            # family label for raw full249
            if anchor_key == "full249":
                fam["full249"] = "tabular_full249"
            elif anchor_key == "exp249":
                fam["full249"] = "exp249_anchor"
            params = PAIR
            mapping = {
                "full249": anchor_cost_name[anchor_key],
                "modelb_v2": model_cost_name[model_key],
            }
            cands = {"full249": anchor, "modelb_v2": model}
        else:
            order = scheme_order
            fam = dict(families_scheme)
            if anchor_key == "full249":
                fam["full249"] = "tabular_full249"
            elif anchor_key == "exp249":
                fam["full249"] = "exp249_anchor"
            params = SCHEME
            mapping = {
                "full249": anchor_cost_name[anchor_key],
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": model_cost_name[model_key],
            }
            cands = {
                "full249": anchor,
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": model,
            }

        # merge model cost tables into a lookup for build
        # For sg_prop_oof / full249_oof / warp35 use keep60 traj overlay
        costs = build_cost_table(mapping, model_tables)
        # validate well count
        n_wells = pd.Series(wells).nunique()
        for logical in mapping:
            n = int((costs["candidate"] == logical).sum())
            if n != n_wells:
                raise RuntimeError(f"{name}: cost rows for {logical} = {n} != {n_wells}")

        print(f"[gate] step{step} {name}…", flush=True)
        row = E.run_one(
            name,
            "oof",
            wells,
            y,
            cands,
            fam,
            order,
            "full249",
            costs,
            caches,
            params,
            bank["full249_warp"],  # bucket ref vs WARP35 as usual
            full_lowo_rmse_by_well,
            out_dir,
        )
        mark(name).write_text(json.dumps(row, indent=2, default=str))
        rows.append(
            {
                "stage": f"step{step}/{name}",
                "step": step,
                "gate": gate,
                "anchor": anchor_key,
                "model": model_key,
                "rmse": row["rmse"],
                "level": row.get("level"),
                "swing": row.get("swing"),
                "applied_wells": row.get("applied_wells"),
                "choice_counts": row.get("choice_counts"),
                "reused": False,
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "STAGE_CV_TABLE.csv", index=False)
    return table


def write_reports(table: pd.DataFrame) -> None:
    # compact markdown
    lines = [
        "# keep=60 ModelB-f matrix — stage CV",
        "",
        "## Definitions",
        "",
        "- **ModelB-f1**: full249 + full249-anchor sg/member (no warp sg)",
        "- **ModelB-f2**: full249 + warp sg + cross (= prior keep60 ModelB-v2) — reused",
        "- **ModelB-f3**: exp249-anchor + warp sg + cross (= prior keep60 ModelB-v3) — reused",
        "- **full249_warp**: WARP35 = 0.65*full249 + 0.35*WARP",
        "- **exp249**: 0.60*full249 + 0.20*WARP + 0.20*HMM",
        "",
        "## Direct OOF",
        "",
        "| path | RMSE |",
        "|------|-----:|",
    ]
    for _, r in table[table["gate"] == "none"].iterrows():
        lines.append(f"| {r['stage']} | {r['rmse']:.6f} |")
    lines += ["", "## Gate matrix (Pair + Scheme2)", "", "| step | cell | gate | anchor | model | RMSE | applied |", "|-----:|------|------|--------|-------|-----:|--------:|"]
    gated = table[table["gate"] != "none"].sort_values(["step", "gate", "stage"])
    for _, r in gated.iterrows():
        lines.append(
            f"| {int(r['step'])} | {r['stage'].split('/')[-1]} | {r['gate']} | {r['anchor']} | {r['model']} | {r['rmse']:.6f} | {r.get('applied_wells','')} |"
        )
    (OUT / "STAGE_CV_TABLE.md").write_text("\n".join(lines) + "\n")
    (OUT / "FINAL_REPORT.json").write_text(
        json.dumps(
            {
                "keep": 60,
                "out": str(OUT),
                "n_rows": len(table),
                "direct": table[table["gate"] == "none"][["stage", "rmse"]].to_dict(orient="records"),
                "gates": gated[["step", "stage", "gate", "anchor", "model", "rmse", "applied_wells", "choice_counts"]].to_dict(
                    orient="records"
                ),
            },
            indent=2,
            default=str,
        )
    )
    print("\n======== STAGE CV ========", flush=True)
    print(table.to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=128)
    ap.add_argument("--gates-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    stage_rename_assets()
    if not args.gates_only:
        stage_train_f1(args.n_jobs)
    else:
        oofs = sorted((OUT / "modelb_f1_full249_sgmember").glob("run_*/modelb_v1/oof.npy"))
        if not oofs:
            raise FileNotFoundError("f1 missing; run without --gates-only")

    table = run_gates(args.n_jobs)
    write_reports(table)
    print(f"[done] elapsed={time.time()-t0:.1f}s out={OUT}", flush=True)


if __name__ == "__main__":
    main()

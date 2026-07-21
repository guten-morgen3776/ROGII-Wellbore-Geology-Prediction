#!/usr/bin/env python3
"""Diversity TOPK ablation on live-v2 (no family expansion). 2026-07-18.

Reuse the 80-well sample from candidate_pool_improvement_ablation_20260718.
For each well: generate A0 raw pool once, then apply diversity at K∈{20,30,60}
(+ raw = no truncate as reference).

Reports pooled oracle / soft / hard / cover5/8 and contrasts vs K=60.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
CACHE = ART / "full_train19_cache"
PREV = ROOT / "cv/artifacts/candidate_pool_improvement_ablation_20260718"
OUT = ROOT / "cv/artifacts/diversity_topk_ablation_20260718"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
PSEUDO = ROOT / "cv/artifacts/_pseudo_root_candidate_pool_ablation"
FULL249 = ART / "full_lgb5fold/oof.npy"
ASSET = ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"

sys.path.insert(0, str(ROOT / "cv"))
sys.path.insert(0, str(ASSET))

import live_v2_candidate_generator as livevp  # noqa: E402
import sg_path_online_lib as sg  # noqa: E402

_ORIG_DIVERSE = livevp._select_diverse_candidates
KS_DEFAULT = (20, 30, 60)


def soft_from_posterior(paths: np.ndarray, post: np.ndarray) -> np.ndarray:
    w = np.asarray(post, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        return np.mean(paths, axis=0)
    return np.average(paths, axis=0, weights=w / w.sum())


def pack(P, truth, base, scores, post) -> dict:
    rmses = np.sqrt(np.mean((P - truth[None, :]) ** 2, axis=1))
    mae = np.mean(np.abs(P - truth[None, :]), axis=1)
    oi = int(np.argmin(rmses))
    soft = soft_from_posterior(P, post)
    hi = int(np.nanargmin(scores))
    soft_rmse = float(np.sqrt(np.mean((soft - truth) ** 2)))
    hard_rmse = float(rmses[hi])
    base_rmse = float(np.sqrt(np.mean((base - truth) ** 2)))
    return {
        "n_cand": int(len(rmses)),
        "oracle_rmse": float(rmses[oi]),
        "oracle_mae": float(mae[oi]),
        "cover5": int(float(mae[oi]) <= 5.0),
        "cover8": int(float(mae[oi]) <= 8.0),
        "soft_rmse": soft_rmse,
        "hard_rmse": hard_rmse,
        "base_rmse": base_rmse,
        "soft_minus_base": soft_rmse - base_rmse,
        "hard_minus_base": hard_rmse - base_rmse,
        "oracle_minus_base": float(rmses[oi]) - base_rmse,
        "signed_base": float(np.mean(base - truth)),
        "signed_soft": float(np.mean(soft - truth)),
        "signed_oracle": float(np.mean(P[oi] - truth)),
    }


def extract(records, paths, n, lt0):
    path_list, score_list, post_list = [], [], []
    for _, row in records.iterrows():
        ci = int(row["candidate_idx"])
        if ci not in paths:
            continue
        p_abs = np.asarray(paths[ci], dtype=np.float64)
        if len(p_abs) != n:
            continue
        path_list.append(p_abs - float(lt0))
        score_list.append(float(row["score"]))
        post_list.append(float(row.get("posterior", np.nan)))
    if not path_list:
        return None
    return (
        np.stack(path_list, axis=0),
        np.asarray(score_list, dtype=np.float64),
        np.asarray(post_list, dtype=np.float64),
    )


def diversify(records, paths, k: int):
    livevp.VP_DIVERSE_TOPK = int(k)
    rec, pths = _ORIG_DIVERSE(records, paths)
    if "posterior" in rec.columns and len(rec):
        p = rec["posterior"].to_numpy(np.float64)
        if np.isfinite(p).any() and float(np.nansum(p)) > 0:
            rec = rec.copy()
            rec["posterior"] = p / float(np.nansum(p))
    return rec, pths


def eval_one(payload: dict) -> dict:
    wid = payload["wid"]
    n = int(len(payload["well_y"]))
    out = {"well": wid, "n": n, "error": ""}
    # disable diversity during generate
    livevp._select_diverse_candidates = lambda r, p: (r.copy(), p)
    try:
        base = np.asarray(payload["well_base"], dtype=np.float64)
        truth = np.asarray(payload["well_y"], dtype=np.float64)
        lt = np.asarray(payload["well_last_tvt"], dtype=np.float64)
        grp = pd.DataFrame(
            {
                "id": payload["well_ids"],
                "well": wid,
                "last_tvt": lt,
                "_row_idx": sg._row_index_from_id(pd.Series(payload["well_ids"])),
                "tvt": lt + base,
            }
        )
        records_raw, paths_raw = livevp.candidate_records_for_well(
            wid, grp, data_root=Path(payload["pseudo"])
        )
        packed = extract(records_raw, paths_raw, n, float(lt[0]))
        if packed is None:
            out["error"] = "empty_raw"
            return out
        P, scores, post = packed
        raw_m = pack(P, truth, base, scores, post)
        for k, v in raw_m.items():
            out[f"raw_{k}"] = v

        for k in payload["ks"]:
            rec_k, paths_k = diversify(records_raw, paths_raw, int(k))
            packed_k = extract(rec_k, paths_k, n, float(lt[0]))
            if packed_k is None:
                continue
            Pk, sk, pk = packed_k
            mk = pack(Pk, truth, base, sk, pk)
            for name, val in mk.items():
                out[f"k{k}_{name}"] = val
        return out
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    finally:
        livevp._select_diverse_candidates = _ORIG_DIVERSE
        livevp.VP_DIVERSE_TOPK = 60


def pooled_rmse(df: pd.DataFrame, col: str) -> float:
    ok = df[df["error"].astype(str) == ""].copy() if "error" in df else df
    sse, nn = 0.0, 0.0
    for _, r in ok.iterrows():
        if not np.isfinite(r.get(col, np.nan)):
            continue
        sse += float(r[col]) ** 2 * float(r["n"])
        nn += float(r["n"])
    return float(np.sqrt(sse / nn)) if nn > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--ks", default="20,30,60")
    args = ap.parse_args()
    ks = tuple(int(x) for x in args.ks.split(",") if x.strip())
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    from public_train19_sgpath_cheapbase_v002 import ensure_pseudo_root

    ensure_pseudo_root(DATA, PSEUDO, force=False)
    sample = pd.read_csv(PREV / "well_sample.csv")
    df = pd.read_parquet(CACHE / "Xy.parquet", columns=["well", "id", "target", "last_tvt"])
    wells = df["well"].astype(str).to_numpy()
    ids = df["id"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)
    last_tvt = df["last_tvt"].to_numpy(np.float64)
    full249 = np.load(FULL249).astype(np.float64)

    payloads = []
    for r in sample.itertuples(index=False):
        s, e = int(r.s), int(r.e)
        payloads.append(
            dict(
                wid=r.well,
                well_ids=ids[s:e].copy(),
                well_last_tvt=last_tvt[s:e].copy(),
                well_y=y[s:e].copy(),
                well_base=full249[s:e].copy(),
                pseudo=str(PSEUDO),
                ks=ks,
            )
        )
    print(f"[run] wells={len(payloads)} ks={ks} jobs={args.n_jobs}", flush=True)

    rows = []
    if args.n_jobs <= 1:
        for i, p in enumerate(payloads):
            rows.append(eval_one(p))
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futs = [ex.submit(eval_one, p) for p in payloads]
            done = 0
            for fut in as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 10 == 0 or done == len(payloads):
                    print(f"  done {done}/{len(payloads)}", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_well.csv", index=False)
    ok = per[per["error"].astype(str) == ""].copy()

    summary_rows = []
    # raw row
    summary_rows.append(
        {
            "setting": "raw",
            "k": -1,
            "n_wells": int(len(ok)),
            "mean_n_cand": float(ok["raw_n_cand"].mean()),
            "oracle_rmse": pooled_rmse(ok, "raw_oracle_rmse"),
            "soft_rmse": pooled_rmse(ok, "raw_soft_rmse"),
            "hard_rmse": pooled_rmse(ok, "raw_hard_rmse"),
            "base_rmse": pooled_rmse(ok, "raw_base_rmse"),
            "cover5": float(ok["raw_cover5"].mean()),
            "cover8": float(ok["raw_cover8"].mean()),
            "mean_soft_minus_base": float(ok["raw_soft_minus_base"].mean()),
            "mean_oracle_minus_base": float(ok["raw_oracle_minus_base"].mean()),
            "corr_signed_soft_base": float(np.corrcoef(ok["raw_signed_soft"], ok["raw_signed_base"])[0, 1])
            if len(ok) > 2
            else np.nan,
        }
    )
    for k in ks:
        prefix = f"k{k}_"
        summary_rows.append(
            {
                "setting": f"topk{k}",
                "k": int(k),
                "n_wells": int(len(ok)),
                "mean_n_cand": float(ok[f"{prefix}n_cand"].mean()),
                "oracle_rmse": pooled_rmse(ok, f"{prefix}oracle_rmse"),
                "soft_rmse": pooled_rmse(ok, f"{prefix}soft_rmse"),
                "hard_rmse": pooled_rmse(ok, f"{prefix}hard_rmse"),
                "base_rmse": pooled_rmse(ok, f"{prefix}base_rmse"),
                "cover5": float(ok[f"{prefix}cover5"].mean()),
                "cover8": float(ok[f"{prefix}cover8"].mean()),
                "mean_soft_minus_base": float(ok[f"{prefix}soft_minus_base"].mean()),
                "mean_oracle_minus_base": float(ok[f"{prefix}oracle_minus_base"].mean()),
                "corr_signed_soft_base": float(
                    np.corrcoef(ok[f"{prefix}signed_soft"], ok[f"{prefix}signed_base"])[0, 1]
                )
                if len(ok) > 2
                else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print("\n=== summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)

    # contrasts vs k60
    if 60 in ks:
        base_row = summary[summary["k"] == 60].iloc[0]
        contrasts = []
        for _, r in summary.iterrows():
            contrasts.append(
                {
                    "setting": r["setting"],
                    "k": r["k"],
                    "d_oracle_vs_k60": float(r["oracle_rmse"] - base_row["oracle_rmse"]),
                    "d_soft_vs_k60": float(r["soft_rmse"] - base_row["soft_rmse"]),
                    "d_hard_vs_k60": float(r["hard_rmse"] - base_row["hard_rmse"]),
                    "d_cover5_vs_k60": float(r["cover5"] - base_row["cover5"]),
                    "d_n_cand_vs_k60": float(r["mean_n_cand"] - base_row["mean_n_cand"]),
                }
            )
        cdf = pd.DataFrame(contrasts)
        cdf.to_csv(OUT / "contrasts_vs_k60.csv", index=False)
        print("\n=== vs K=60 ===", flush=True)
        print(cdf.to_string(index=False), flush=True)

    # well-level: how often k20/k30 oracle worse than k60
    if 60 in ks:
        detail = {"n": int(len(ok))}
        for k in ks:
            if k == 60:
                continue
            d = ok[f"k{k}_oracle_rmse"] - ok["k60_oracle_rmse"]
            detail[f"k{k}_oracle_worse_than_k60"] = int((d > 1e-12).sum())
            detail[f"k{k}_oracle_better_than_k60"] = int((d < -1e-12).sum())
            detail[f"k{k}_oracle_equal_k60"] = int((np.abs(d) <= 1e-12).sum())
            detail[f"k{k}_mean_d_oracle"] = float(d.mean())
            # retention: is raw oracle still in diverse set? proxy via cover5 loss
            detail[f"k{k}_cover5_lost_vs_raw"] = int(((ok["raw_cover5"] == 1) & (ok[f"k{k}_cover5"] == 0)).sum())
        detail["k60_cover5_lost_vs_raw"] = int(((ok["raw_cover5"] == 1) & (ok["k60_cover5"] == 0)).sum())
        (OUT / "well_level_detail.json").write_text(json.dumps(detail, indent=2))
        print("\n=== well-level ===", flush=True)
        print(json.dumps(detail, indent=2), flush=True)

    meta = {
        "elapsed_s": time.time() - t0,
        "n_wells": int(len(sample)),
        "ks": list(ks),
        "sample": str(PREV / "well_sample.csv"),
        "out": str(OUT),
        "note": "No family expansion; only VP_DIVERSE_TOPK changed (SCORE_HEAD/FAMILY_QUOTA unchanged).",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[done] {OUT} elapsed={meta['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

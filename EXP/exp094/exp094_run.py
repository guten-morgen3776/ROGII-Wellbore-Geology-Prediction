"""
exp094 — 現状best(exp075 blend, honest CV 8.2582)の出力に lb7295 公開NB の後処理
(SavGol / projection deg-4 / apply_pp 再適用 / Gold prefix-cal honest)を適用し、
honest 773井プール RMSE で改善幅を測る。

入力(全て Δ空間, 評価点 3,783,989 / 773井 / typewell 5-fold):
  EXP/exp093/analysis_bundle.npz : d41(exp041Δ), sub75(exp075 sub_1Δ), target, well, fold, group
  EXP/exp059/sub1_features.parquet : last_known_tvt, md_since, z, dz  (npz と厳密整列)
  input/train/*__horizontal_well.csv : Gold の可視prefix(MD/Z/TVT_input)

blend = 0.85*d41 + 0.15*sub75  → pooled 8.2582(README/cv_lb_scores と一致を assert)。

usage: EXP/exp008/.venv/bin/python EXP/exp094/exp094_run.py
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
import postproc as PP
import combiner as C  # exp041: boot_pgain 再利用

W_BLEND = 0.85   # exp075 blend の最適 w(exp041)
BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
TRAIN_DIR = os.path.join(ROOT, "input", "train")
GEOM_CACHE = os.path.join(HERE, "gold_geom_cache.npz")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_data():
    ab = np.load(BUNDLE, allow_pickle=True)
    well = ab["well"].astype(str)
    tgt = ab["target"].astype(np.float64)
    blend = W_BLEND * ab["d41"] + (1 - W_BLEND) * ab["sub75"]
    group = ab["group"].astype(int)
    df = pq.read_table(PARQUET, columns=["well", "last_known_tvt", "md_since", "z", "dz"]).to_pandas()
    assert np.array_equal(df["well"].to_numpy().astype(str), well), "parquet not aligned to bundle"
    md_since = df["md_since"].to_numpy(np.float64)
    z = df["z"].to_numpy(np.float64)
    dz = df["dz"].to_numpy(np.float64)
    last = df["last_known_tvt"].to_numpy(np.float64)
    return dict(well=well, tgt=tgt, blend=blend, group=group,
                md_since=md_since, z=z, dz=dz, last=last)


def pooled(delta, tgt):
    return float(np.sqrt(np.mean((delta - tgt) ** 2)))


def sse_and_n_by_well(delta, tgt, well):
    e2 = (delta - tgt) ** 2
    sse = pd.Series(e2).groupby(well, sort=False).sum().to_numpy()
    n = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    return sse, n


def build_gold_geom(well, md_since):
    """各 well の可視prefix(MD/Z/TVT)と eval(MD/Z)を CSV から取得し npz 順に整列・キャッシュ。"""
    if os.path.exists(GEOM_CACHE):
        log("loading gold geom cache", GEOM_CACHE)
        z = np.load(GEOM_CACHE, allow_pickle=True)
        return z["per_well"].item()
    log("building gold geom from raw CSV (773 wells) ...")
    bounds = PP.well_bounds(well)
    per_well = {}
    for bi, (s, e) in enumerate(bounds):
        wid = well[s]
        hw = pd.read_csv(os.path.join(TRAIN_DIR, f"{wid}__horizontal_well.csv"),
                         usecols=["MD", "Z", "TVT_input"])
        kn = hw[hw["TVT_input"].notna()]
        ev = hw[hw["TVT_input"].isna()]
        assert len(ev) == (e - s), f"{wid}: csv eval {len(ev)} != npz {e-s}"
        # eval MD は md_since(=MD-ps_md) と整合する絶対 MD を CSV から取得
        per_well[wid] = dict(
            known_md=kn["MD"].to_numpy(np.float64),
            known_z=kn["Z"].to_numpy(np.float64),
            known_tvt=kn["TVT_input"].to_numpy(np.float64),
            eval_md=ev["MD"].to_numpy(np.float64),
            eval_z=ev["Z"].to_numpy(np.float64),
            last_known_tvt=float(kn["TVT_input"].iloc[-1]),
        )
        if (bi + 1) % 100 == 0:
            log(f"  geom {bi+1}/{len(bounds)}")
    np.savez_compressed(GEOM_CACHE, per_well=np.array(per_well, dtype=object))
    log("cached gold geom ->", GEOM_CACHE)
    return per_well


def run_gold(D, geom, profile):
    """全 well に Gold honest を適用し final Δ を返す。"""
    out = D["blend"].copy()
    bounds = PP.well_bounds(D["well"])
    stats = {"applied": 0, "gated": 0, "skip": 0, "p95_reject": 0}
    moved_pts = 0
    for (s, e) in bounds:
        wid = D["well"][s]
        g = geom[wid]
        fin, info = PP.gold_honest_well(
            g["known_md"], g["known_z"], g["known_tvt"], g["eval_md"], g["eval_z"],
            D["blend"][s:e], g["last_known_tvt"], profile=profile)
        out[s:e] = fin
        st = info["status"]
        if st == "applied":
            stats["applied"] += 1
            moved_pts += e - s
        elif st == "gated":
            stats["gated"] += 1
        elif st == "p95_reject":
            stats["p95_reject"] += 1
        else:
            stats["skip"] += 1
    return out, stats, moved_pts


def main():
    t0 = time.time()
    D = load_data()
    well, tgt, blend = D["well"], D["tgt"], D["blend"]
    n_well_total = len(np.unique(well))
    log(f"points={len(tgt):,} wells={n_well_total}")

    flat = float(np.sqrt(np.mean(tgt ** 2)))
    base = pooled(blend, tgt)
    log(f"flat persistence pooled = {flat:.4f} (expect 15.9099)")
    log(f"exp075 blend pooled     = {base:.4f} (expect 8.2582)")
    assert abs(flat - 15.9099) < 1e-3, "flat mismatch — aggregation bug"
    assert abs(base - 8.2582) < 2e-3, "blend mismatch — input bug"

    sse_base, n_well = sse_and_n_by_well(blend, tgt, well)
    g_well = pd.Series(D["group"]).groupby(well, sort=False).first().to_numpy()

    rows = []   # (method, params, pooled, dpooled, P_gain, ci_lo, ci_hi)

    def record(method, params, delta):
        p = pooled(delta, tgt)
        sse_m, _ = sse_and_n_by_well(delta, tgt, well)
        pg, ci = C.boot_pgain(sse_m, sse_base, n_well, g_well)
        rows.append(dict(method=method, params=params, pooled=round(p, 4),
                         d_pooled=round(p - base, 4), P_gain=round(pg, 3),
                         ci_lo=round(ci[0], 3), ci_hi=round(ci[1], 3)))
        log(f"  {method:22s} {params:22s} pooled={p:.4f}  Δ={p-base:+.4f}  "
            f"P(gain)={pg:.2f}  CIΔ=[{ci[0]:+.3f},{ci[1]:+.3f}]")
        return p

    rows.append(dict(method="baseline", params="exp075_blend", pooled=round(base, 4),
                     d_pooled=0.0, P_gain=0.5, ci_lo=0.0, ci_hi=0.0))

    # ---------------- ① SavGol ----------------
    log("\n=== ① SavGol (win sweep, poly=3) ===")
    for win in [11, 17, 31, 61, 101]:
        record("savgol", f"win{win}", PP.savgol_blend(blend, well, win=win, poly=3))

    # ---------------- ② projection ----------------
    log("\n=== ② projection (deg × raw_w sweep) ===")
    for deg in [2, 3, 4, 5]:
        for raw_w in [0.0, 0.1, 0.25, 0.4, 0.45, 0.5]:
            record("projection", f"deg{deg}_raw{raw_w}",
                   PP.projection(blend, well, D["md_since"], D["dz"], deg=deg, raw_w=raw_w))

    # ---------------- ③ apply_pp 再適用 ----------------
    log("\n=== ③ apply_pp re-apply (alpha × tau sweep) ===")
    for alpha in [0.92, 0.95, 0.97, 1.0, 1.03, 1.05]:
        record("applypp_alpha", f"a{alpha}_noTau",
               PP.applypp_redamp(blend, D["md_since"], alpha=alpha, tau=None))
    for tau in [150, 300, 600]:
        record("applypp_tau", f"a1.0_tau{tau}",
               PP.applypp_redamp(blend, D["md_since"], alpha=1.0, tau=tau))

    # ---------------- ④ Gold prefix-cal honest ----------------
    log("\n=== ④ Gold prefix-cal honest (poly cand, persistence default) ===")
    geom = build_gold_geom(well, D["md_since"])
    for profile in ["conservative", "balanced", "aggressive"]:
        gout, gstats, mpts = run_gold(D, geom, profile)
        p = record("gold_honest", profile, gout)
        log(f"     [{profile}] applied={gstats['applied']} gated={gstats['gated']} "
            f"p95rej={gstats['p95_reject']} skip={gstats['skip']} moved_pts={mpts:,} "
            f"({100*mpts/len(tgt):.1f}%)")

    # ---------------- ⑤ 良い後処理の組合せ ----------------
    log("\n=== ⑤ combined (best projection ∘ best savgol ∘ gold) ===")
    # 個別 best を拾う
    df = pd.DataFrame(rows)
    def best_of(method):
        sub = df[df.method == method]
        return sub.loc[sub["pooled"].idxmin()] if len(sub) else None
    proj_best = best_of("projection")
    if proj_best is not None and proj_best["pooled"] < base:
        deg = int(proj_best["params"].split("_")[0].replace("deg", ""))
        raw_w = float(proj_best["params"].split("raw")[1])
        proj_delta = PP.projection(blend, well, D["md_since"], D["dz"], deg=deg, raw_w=raw_w)
        record("proj+savgol", f"deg{deg}_raw{raw_w}+sg17",
               PP.savgol_blend(proj_delta, well, win=17, poly=3))
        gout_c, _, _ = run_gold(dict(D, blend=proj_delta), geom, "conservative")
        record("proj+gold", f"deg{deg}_raw{raw_w}+goldC", gout_c)

    # ---------------- save ----------------
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "exp094_results.csv"), index=False)
    log("\nsaved exp094_results.csv")
    log(f"\nbest overall: {out.loc[out['pooled'].idxmin()].to_dict()}")
    log(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

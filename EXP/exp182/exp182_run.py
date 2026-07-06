"""
exp182 — Gold prefix-cal honest を「水平ラテラルのみ」で較正する版で再計測。

背景: exp094 の Gold honest は prefix を TVT_input 既知の**全行**(垂直ビルド区間 65% + 水平
ラテラル 35%)で取っていた(exp094_run.py:78 `kn = hw[hw["TVT_input"].notna()]`)。
評価ゾーンは 100% 水平([[data-preps-includes-build-and-lateral]] PS時点77%が完全水平)なのに、
ビルドの急な u=TVT+Z トレンドが (a) poly fit を歪め (b) backtest の cut(0.55/0.70/0.84·全既知長)
がビルド区間内に落ち、holdout backtest が実 eval タスク(PSからの水平外挿)に相似しない。
= exp174 が online-training aug で踏んで潰した「ビルド汚染」と同型([[exp174-online-training-nogo-for-hgb]])。

本 exp: exp094 の Gold ハーネス(postproc.gold_honest_well・profiles・cut・candidate)を**完全据え置き**、
prefix(known_md/z/tvt)だけを exp174 と同一の incl>=85° 水平ラテラルに制限して honest 773 で再計測。
control(full-prefix, exp094 の cache 再現)vs treatment(horizontal-only)の A/B。

anchor(last_known_tvt = PS点値)は不変。leak なし(採否は可視prefixのみ、target は評価にのみ使用)。

usage: EXP/exp008/.venv/bin/python EXP/exp182/exp182_run.py
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
import postproc as PP          # exp094: gold_honest_well / well_bounds
import combiner as C           # exp041: boot_pgain

W_BLEND = 0.85
BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
TRAIN_DIR = os.path.join(ROOT, "input", "train")
GEOM_FULL = os.path.join(ROOT, "EXP", "exp094", "gold_geom_cache.npz")   # control(full prefix)
GEOM_HOR = os.path.join(HERE, "gold_geom_hor_cache.npz")                  # treatment(horizontal only)
HOR_THRESH = 85.0   # incl>=85° = 水平(exp174 lateral_split_ks と同一)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def incl_deg(df):
    """exp174 build_aug_feats.incl_deg と厳密同一。~0°=垂直, ~90°=水平。"""
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def load_data():
    ab = np.load(BUNDLE, allow_pickle=True)
    well = ab["well"].astype(str)
    tgt = ab["target"].astype(np.float64)
    blend = W_BLEND * ab["d41"] + (1 - W_BLEND) * ab["sub75"]
    group = ab["group"].astype(int)
    df = pq.read_table(PARQUET, columns=["well", "last_known_tvt", "md_since", "z", "dz"]).to_pandas()
    assert np.array_equal(df["well"].to_numpy().astype(str), well), "parquet not aligned to bundle"
    return dict(well=well, tgt=tgt, blend=blend, group=group,
                md_since=df["md_since"].to_numpy(np.float64),
                z=df["z"].to_numpy(np.float64),
                dz=df["dz"].to_numpy(np.float64),
                last=df["last_known_tvt"].to_numpy(np.float64))


def pooled(delta, tgt):
    return float(np.sqrt(np.mean((delta - tgt) ** 2)))


def sse_by_well(delta, tgt, well):
    e2 = (delta - tgt) ** 2
    return pd.Series(e2).groupby(well, sort=False).sum().to_numpy()


def build_geom_horizontal(well):
    """可視prefix を incl>=85° の水平ラテラルに制限した geom を CSV から構築・キャッシュ。
    eval(MD/Z)と anchor(last_known_tvt=PS点値)は不変。lat 統計も収集。"""
    if os.path.exists(GEOM_HOR):
        log("loading horizontal geom cache", GEOM_HOR)
        z = np.load(GEOM_HOR, allow_pickle=True)
        return z["per_well"].item(), z["lat_stats"].item()
    log(f"building horizontal geom from raw CSV (incl>={HOR_THRESH}) ...")
    bounds = PP.well_bounds(well)
    per_well = {}
    n_full_known, n_lat_known, n_short_lat = [], [], 0
    for bi, (s, e) in enumerate(bounds):
        wid = well[s]
        hw = pd.read_csv(os.path.join(TRAIN_DIR, f"{wid}__horizontal_well.csv"),
                         usecols=["MD", "X", "Y", "Z", "TVT_input"])
        incl = incl_deg(hw).values                      # full-well 行毎 inclination
        ti = hw["TVT_input"].to_numpy(np.float64)
        cal = np.where(np.isfinite(ti))[0]              # 既知(prefix)行 index = full well 座標
        ev = np.where(~np.isfinite(ti))[0]              # eval 行 index
        assert len(ev) == (e - s), f"{wid}: csv eval {len(ev)} != npz {e-s}"
        hor = incl >= HOR_THRESH
        il = int(np.argmax(hor)) if hor.any() else len(hw)   # 最初の水平行(full well index)
        lat_start = int(np.searchsorted(cal, il))            # known 配列内での水平開始 position
        kn_lat = cal[lat_start:]                              # 水平ラテラルに属する既知行 index
        n_full_known.append(len(cal)); n_lat_known.append(len(kn_lat))
        if len(kn_lat) < 40:
            n_short_lat += 1
        MD = hw["MD"].to_numpy(np.float64); Z = hw["Z"].to_numpy(np.float64)
        per_well[wid] = dict(
            known_md=MD[kn_lat], known_z=Z[kn_lat], known_tvt=ti[kn_lat],
            eval_md=MD[ev], eval_z=Z[ev],
            last_known_tvt=float(ti[cal[-1]]),   # PS anchor = 全既知の最後(不変)
        )
        if (bi + 1) % 100 == 0:
            log(f"  geom {bi+1}/{len(bounds)}")
    lat_stats = dict(
        n_full_known_median=float(np.median(n_full_known)),
        n_lat_known_median=float(np.median(n_lat_known)),
        lat_frac_median=float(np.median(np.array(n_lat_known) / np.maximum(1, np.array(n_full_known)))),
        n_short_lat=int(n_short_lat),
    )
    np.savez_compressed(GEOM_HOR, per_well=np.array(per_well, dtype=object),
                        lat_stats=np.array(lat_stats, dtype=object))
    log("cached horizontal geom ->", GEOM_HOR)
    return per_well, lat_stats


def run_gold(D, geom, profile):
    out = D["blend"].copy()
    bounds = PP.well_bounds(D["well"])
    stats = {"applied": 0, "gated": 0, "skip": 0, "p95_reject": 0}
    moved_pts = 0
    applied_wells = []   # (wid, s, e) で per-well 改善/悪化を後で測る
    for (s, e) in bounds:
        wid = D["well"][s]
        g = geom[wid]
        fin, info = PP.gold_honest_well(
            g["known_md"], g["known_z"], g["known_tvt"], g["eval_md"], g["eval_z"],
            D["blend"][s:e], g["last_known_tvt"], profile=profile)
        out[s:e] = fin
        st = info["status"]
        stats[st if st in stats else "skip"] += 1
        if st == "applied":
            moved_pts += e - s
            applied_wells.append((wid, s, e))
    return out, stats, moved_pts, applied_wells


def main():
    t0 = time.time()
    D = load_data()
    well, tgt, blend = D["well"], D["tgt"], D["blend"]
    flat = float(np.sqrt(np.mean(tgt ** 2)))
    base = pooled(blend, tgt)
    log(f"points={len(tgt):,} wells={len(np.unique(well))}")
    log(f"flat persistence pooled = {flat:.4f} (expect 15.9099)")
    log(f"exp075 blend pooled     = {base:.4f} (expect 8.2582)")
    assert abs(flat - 15.9099) < 1e-3, "flat mismatch — aggregation bug"
    assert abs(base - 8.2582) < 2e-3, "blend mismatch — input bug"

    sse_base = sse_by_well(blend, tgt, well)
    n_well = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    g_well = pd.Series(D["group"]).groupby(well, sort=False).first().to_numpy()

    rows = []

    def record(method, params, delta, applied=None):
        p = pooled(delta, tgt)
        sse_m = sse_by_well(delta, tgt, well)
        pg, ci = C.boot_pgain(sse_m, sse_base, n_well, g_well)
        # applied 井の per-well 悪化率
        worse_txt = ""
        if applied:
            worse = 0; movesum = 0.0
            for (wid, s, e) in applied:
                rb = np.sqrt(np.mean((blend[s:e] - tgt[s:e]) ** 2))
                rm = np.sqrt(np.mean((delta[s:e] - tgt[s:e]) ** 2))
                if rm > rb:
                    worse += 1
                movesum += (rm - rb)
            na = len(applied)
            worse_txt = f"  applied={na} worse={worse}({100*worse/max(1,na):.1f}%) mean_dRMSE={movesum/max(1,na):+.3f}"
        rows.append(dict(method=method, params=params, pooled=round(p, 4),
                         d_pooled=round(p - base, 4), P_gain=round(pg, 3),
                         ci_lo=round(ci[0], 3), ci_hi=round(ci[1], 3)))
        log(f"  {method:16s} {params:14s} pooled={p:.4f}  Δ={p-base:+.4f}  "
            f"P(gain)={pg:.2f}  CIΔ=[{ci[0]:+.3f},{ci[1]:+.3f}]{worse_txt}")
        return p

    rows.append(dict(method="baseline", params="exp075_blend", pooled=round(base, 4),
                     d_pooled=0.0, P_gain=0.5, ci_lo=0.0, ci_hi=0.0))

    # ---------- control: full-prefix Gold(exp094 再現)----------
    log("\n=== control: full-prefix Gold (exp094 cache 再現) ===")
    geom_full = np.load(GEOM_FULL, allow_pickle=True)["per_well"].item()
    for profile in ["conservative", "balanced", "aggressive"]:
        gout, gs, mp, aw = run_gold(D, geom_full, profile)
        record("gold_full", profile, gout, aw)
        log(f"     [{profile}] applied={gs['applied']} gated={gs['gated']} "
            f"p95rej={gs['p95_reject']} skip={gs['skip']} moved={mp:,}({100*mp/len(tgt):.1f}%)")

    # ---------- treatment: horizontal-only Gold ----------
    log(f"\n=== treatment: horizontal-only Gold (prefix=incl>={HOR_THRESH}) ===")
    geom_hor, lat_stats = build_geom_horizontal(well)
    log(f"  lat_stats: full_known_med={lat_stats['n_full_known_median']:.0f} "
        f"lat_known_med={lat_stats['n_lat_known_median']:.0f} "
        f"lat_frac_med={lat_stats['lat_frac_median']:.3f} short_lat(<40)={lat_stats['n_short_lat']}")
    for profile in ["conservative", "balanced", "aggressive"]:
        gout, gs, mp, aw = run_gold(D, geom_hor, profile)
        record("gold_hor", profile, gout, aw)
        log(f"     [{profile}] applied={gs['applied']} gated={gs['gated']} "
            f"p95rej={gs['p95_reject']} skip={gs['skip']} moved={mp:,}({100*mp/len(tgt):.1f}%)")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "exp182_results.csv"), index=False)
    log("\nsaved exp182_results.csv")
    log(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

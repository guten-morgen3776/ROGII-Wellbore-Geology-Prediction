"""
exp119 / recompute_uk_aug.py
exp117 augment-UK(augment_k4_a1 = 距離K=4近傍 + 同typewell-group最近傍を1本追加)の
per-point eval deviation を全773井で再計算し、bundle(analysis_bundle.npz)点順に整列。

手順:
  - exp117 group_uk.py の harness(build_reference/fit_global_variograms/load_groups/predict_well_grp)を再利用。
  - bundle の well ブロック順に各井を処理し、dist-k4 と augment-k4-a1 の eval deviation(pred−anchor)を取得。
  - dist-k4 が bundle の uk を再現することを検証(整列 + 数値忠実)。
  - uk_aug = bundle_uk + (aug − dist)  ← 変化は同group井が追加された境界井のみ(他は厳密に 0)。

出力: uk_aug_aligned.npz (uk_aug, uk_dist_recon, changed_wells, well)
usage: EXP/exp008/.venv/bin/python EXP/exp119/recompute_uk_aug.py
"""
import os, sys, time, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp117"))
import group_uk as G

BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
INPUT = os.path.join(ROOT, "input")

SP_DIST = dict(mode="distance", k=4)
SP_AUG = dict(mode="augment", k=4, n_aug=1)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def eval_dev(df, w, ref, cloud, vgm, sp):
    """predict_well_grp → eval-zone deviation (pred − anchor) in CSV row order."""
    out = G.predict_well_grp(df, w, ref, cloud, vgm, sp)
    if out is None:
        return None
    pred, anchor, kn = out
    ev = ~kn
    return (pred[ev] - anchor).astype(np.float64)


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str)
    uk_bundle = b["uk"].astype(np.float64)
    tgt = b["target"].astype(np.float64)

    # bundle の well ブロック → (wid, start, end)
    uniq, starts = np.unique(well, return_index=True)
    order = np.argsort(starts)
    blocks = []
    s_sorted = np.sort(starts)
    for i, st in enumerate(s_sorted):
        en = s_sorted[i + 1] if i + 1 < len(s_sorted) else len(well)
        blocks.append((well[st], st, en))
    log(f"bundle wells={len(blocks)} points={len(well):,}")

    # harness build (exp117 と同一)
    files = sorted(glob.glob(os.path.join(INPUT, "train", "*__horizontal_well.csv")))
    log(f"building reference/variogram from {len(files)} wells ...")
    ref, cloud, clouds = G.build_reference(files)
    vgm = G.fit_global_variograms(ref, clouds, verbose=False)
    groups = G.load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    log(f"groups attached: {ref.grp.nunique()} groups, {(ref.grp==-999).sum()} ungrouped")

    file_by_wid = {os.path.basename(f).split("__")[0]: f for f in files}

    uk_dist = np.full(len(well), np.nan)
    uk_aug = np.full(len(well), np.nan)
    changed = []
    n_missing = 0
    for bi, (wid, st, en) in enumerate(blocks):
        f = file_by_wid.get(wid)
        if f is None:
            n_missing += 1
            continue
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        dd = eval_dev(df, wid, ref, cloud, vgm, SP_DIST)
        da = eval_dev(df, wid, ref, cloud, vgm, SP_AUG)
        if dd is None or da is None:
            n_missing += 1
            continue
        n = en - st
        assert len(dd) == n, f"{wid}: dist eval {len(dd)} != bundle {n}"
        assert len(da) == n, f"{wid}: aug  eval {len(da)} != bundle {n}"
        uk_dist[st:en] = dd
        uk_aug[st:en] = da
        if np.max(np.abs(da - dd)) > 1e-9:
            changed.append((wid, float(np.max(np.abs(da - dd))), int(n)))
        if (bi + 1) % 150 == 0:
            log(f"  {bi+1}/{len(blocks)} processed")

    log(f"missing/none wells: {n_missing}")
    assert n_missing == 0, "some wells failed — investigate"
    assert np.isfinite(uk_dist).all() and np.isfinite(uk_aug).all(), "NaN remained"

    # --- 検証: dist-k4 が bundle uk を再現するか ---
    dmax = float(np.max(np.abs(uk_dist - uk_bundle)))
    dmean = float(np.mean(np.abs(uk_dist - uk_bundle)))

    def pooled(d):
        return float(np.sqrt(np.mean((d - tgt) ** 2)))
    log("=== dist-k4 reproduce bundle uk ===")
    log(f"  max|Δ|={dmax:.3e}  mean|Δ|={dmean:.3e}")
    log(f"  pooled uk_dist_recon={pooled(uk_dist):.4f}  bundle uk={pooled(uk_bundle):.4f}  (expect ~10.64*? deviation)")

    # --- uk_aug = bundle_uk + (aug - dist): 変化は境界井のみ、他は厳密 0 ---
    delta = uk_aug - uk_dist
    uk_aug_final = uk_bundle + delta
    log(f"changed wells (augment added a same-group nbr): {len(changed)}")
    for wid, mx, n in sorted(changed, key=lambda x: -x[1])[:30]:
        log(f"    {wid}  max|aug-dist|={mx:8.3f}  n_eval={n}")
    n_changed_pts = int(np.sum(np.abs(delta) > 1e-9))
    log(f"changed eval points: {n_changed_pts:,} / {len(well):,} ({100*n_changed_pts/len(well):.2f}%)")
    log(f"pooled uk_aug_final deviation = {pooled(uk_aug_final):.4f}")

    np.savez_compressed(os.path.join(HERE, "uk_aug_aligned.npz"),
                        well=well, uk_aug=uk_aug_final, uk_dist_recon=uk_dist,
                        uk_bundle=uk_bundle, delta=delta,
                        changed_wells=np.array([c[0] for c in changed]))
    log(f"saved uk_aug_aligned.npz  (done {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

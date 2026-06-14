"""
exp059b — artifacts 同梱の **学習済み Trainer(LGB×3+CB×2)** の `.oof_preds`(GroupKFold=well-fold)を
そのまま使い、Ridge(positive) メタ + apply_pp で **忠実 sub_1 OOF** を即再現 → exp041 と出力線形結合。

★OOF は **well-fold**(typewell-fold でない)= 重複型井で微楽観の可能性。
  → exp059_run.py(--models lgb1, tw-fold)の単一LGB tw-OOF と pretrained lightgbm-1 の well-fold
    overall_score を比較して楽観量を定量化する(README に併記)。
"""
import os, sys, io, types, zipfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import exp059_run as R  # guarded main; reuse build_exp041_oof / apply_pp / sg_per_well / PP
import joblib

ZIP = os.path.join(ROOT, "pub_nb", "wellbore-geology-prediction-artifacts.zip")


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def stub_koolbox():
    for p in ["koolbox", "koolbox.trainer", "koolbox.trainer.trainer"]:
        m = types.ModuleType(p); _c = {}
        def __getattr__(attr, _c=_c):
            if attr not in _c: _c[attr] = type(attr, (object,), {})
            return _c[attr]
        m.__getattr__ = __getattr__; sys.modules[p] = m


def load_pretrained_oof():
    stub_koolbox()
    z = zipfile.ZipFile(ZIP)
    order = ["lightgbm-1", "lightgbm-2", "lightgbm-3", "catboost-1", "catboost-2"]
    oof = {}; scores = {}
    for tag in order:
        n = [x for x in z.namelist() if tag in x and x.endswith(".pkl")][0]
        t = joblib.load(io.BytesIO(z.read(n)))
        oof[tag] = np.asarray(t.oof_preds, dtype=np.float64)
        scores[tag] = float(t.overall_score)
        log(f"{tag}: well-fold overall_score={scores[tag]:.4f}  oof.shape={oof[tag].shape}")
    return pd.DataFrame(oof), scores


def main():
    # 1) canonical points + exp041 OOF
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    aw, bw, group_map, fmap_tw, pooled41 = R.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 per-point OOF pooled = {r41:.4f}")

    # 2) pretrained well-fold OOF -> ridge meta -> apply_pp  (need md_since, pf_ancc_delta, last from parquet)
    oof_df, scores = load_pretrained_oof()
    import pyarrow.parquet as pq
    cols = ["well", "target", "md_since", "pf_ancc_delta", "last_known_tvt"]
    aux = pq.read_table(R.PARQUET, columns=cols).to_pandas()
    assert np.array_equal(aux["well"].to_numpy().astype(str), well), "parquet/npz well order mismatch"
    assert np.abs(aux["target"].to_numpy(np.float64) - tgt).max() < 0.5, "target mismatch"

    # raw boosters' own OOF pooled (well-fold) for reference
    for tag in oof_df.columns:
        rr = float(np.sqrt(np.mean((oof_df[tag].to_numpy() - tgt) ** 2)))
        log(f"  {tag}: recomputed well-fold OOF pooled = {rr:.4f} (trainer says {scores[tag]:.4f})")

    model_delta = R.ridge_meta(oof_df, tgt)
    md_since = aux["md_since"].to_numpy(np.float64)
    pf_delta = aux["pf_ancc_delta"].to_numpy(np.float64)
    last = aux["last_known_tvt"].to_numpy(np.float64)
    d_sub1 = R.apply_pp(md_since, model_delta, pf_delta, **R.PP)
    d_sub1_sg = R.sg_per_well(last + d_sub1, well) - last
    r_sub1 = float(np.sqrt(np.mean((d_sub1 - tgt) ** 2)))
    r_sub1_sg = float(np.sqrt(np.mean((d_sub1_sg - tgt) ** 2)))
    log(f"sub_1 (pretrained, well-fold) OOF pooled = {r_sub1:.4f} (apply_pp) | +SavGol {r_sub1_sg:.4f}")

    # 3) blend sweep
    def pooled(dd): return float(np.sqrt(np.mean((dd - tgt) ** 2)))
    log("\n  w(exp041) | blend pooled | +SavGol")
    ws = np.round(np.arange(0.0, 1.0001, 0.05), 2); rows = []
    for w in ws:
        b = pooled(w * d41 + (1 - w) * d_sub1); bsg = pooled(w * d41 + (1 - w) * d_sub1_sg)
        rows.append((w, b, bsg))
        mark = "  <-- exp041 alone" if abs(w - 1) < 1e-9 else ("  <-- sub_1 alone" if w < 1e-9 else "")
        log(f"   {w:4.2f}    | {b:10.4f}  | {bsg:8.4f}{mark}")
    rows = np.array(rows); ib = int(np.argmin(rows[:, 1]))
    log(f"\nbest blend = {rows[ib,1]:.4f} at w(exp041)={rows[ib,0]:.2f}  (exp041 alone {r41:.4f}, Δ={rows[ib,1]-r41:+.4f})")

    # 4) honest typewell-group bootstrap at exp041-heavy fixed weights + argmin
    groups_arr = np.array([group_map[w] for w in well])
    def sse_by_well(dd):
        return pd.Series((dd - tgt) ** 2).groupby(well, sort=False).sum().to_numpy()
    n_well = pd.Series(np.ones(len(well))).groupby(well, sort=False).sum().to_numpy()
    g_well = pd.Series(groups_arr).groupby(well, sort=False).first().to_numpy()
    sse_41 = sse_by_well(d41)
    for wfix in sorted(set([round(rows[ib, 0], 2), 0.80, 0.85, 0.90])):
        sse_b = sse_by_well(wfix * d41 + (1 - wfix) * d_sub1)
        pg, ci = R.C.boot_pgain(sse_b, sse_41, n_well, g_well)
        log(f"[boot] w={wfix:.2f}: blend={np.sqrt(sse_b.sum()/n_well.sum()):.4f}  "
            f"P(blend<exp041)={pg:.2f}  Δpooled CI95=[{ci[0]:+.3f},{ci[1]:+.3f}]")

    np.savez_compressed(os.path.join(HERE, "blend_sweep_pretrained.npz"),
                        ws=rows[:, 0], blend=rows[:, 1], blend_sg=rows[:, 2],
                        r41=r41, r_sub1=r_sub1, r_sub1_sg=r_sub1_sg)
    log("saved blend_sweep_pretrained.npz")


if __name__ == "__main__":
    main()

"""
exp218 CB チューニング用の学習マトリクスを 1 ファイルに固めて Kaggle にアップロードできる形にする。

中身は exp218_run.py の学習入力を **点順・fold・ES holdout まで含めて完全固定**したもの:
  - X            : aug_top50 の 50 特徴(float32) ※aug_top30 は aug_top50[:30] の prefix
  - target/well  : 773 井 3.78M 点(exp034 点順)
  - folds        : typewell 5-fold の test fold id(int8)
  - es_wells_f{f}: fold f の早期停止 well-holdout(exp218 と bit 同一の default_rng(0) 抽選済)
  - d41          : exp041 per-point OOF(blend 評価用)
  - aug30/aug50  : 特徴名リスト
これ 1 つ Kaggle に上げれば、ノートは 2GB parquet も exp041 combiner も要らず GPU CatBoost の
honest tw-fold OOF を exp218 と同一プロトコルで回せる(engine=GPU の差だけが変数)。

  EXP/exp008/.venv/bin/python EXP/exp218/build_tuning_matrix.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075")); from build_exp070_feats import EXP070_FEATS
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp218")); import exp218_run as R

FS202_JSON = os.path.join(ROOT, "EXP", "exp202", "feature_sets_exp202.json")
FEATS_NPZ = os.path.join(ROOT, "EXP", "exp202", "exp202_feats.npz")
EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
OUT = os.path.join(HERE, "exp218_tuning_matrix.npz")


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001 flat=15.9099)")

    aw, bw, group_map, fmap_tw, _ = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    log(f"exp041 OOF pooled = {np.sqrt(np.mean((d41-tgt)**2)):.4f}")

    df = E.load_aligned(well, tgt)
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well)
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    zf = np.load(FEATS_NPZ, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well)
    assert np.abs(zf["target"].astype(np.float64) - tgt).max() < 0.5
    for c in R.NEW_ALL:
        df[c] = zf[c].astype(np.float32)

    fs202 = json.load(open(FS202_JSON))
    aug50 = fs202["aug_topK"]["50"]; aug30 = fs202["aug_topK"]["30"]
    assert aug50[:30] == aug30, "aug_top30 must be aug_top50 prefix"
    for c in aug50:
        assert c in df.columns, f"missing {c}"
    assert "md_since" in aug50 and "pf_ancc_delta" in aug50, "apply_pp cols must be in feature list"
    log(f"aug50 feats = {len(aug50)} (aug30 = prefix 30). md_since idx={aug50.index('md_since')} "
        f"pf_ancc_delta idx={aug50.index('pf_ancc_delta')}")

    X = df[aug50].to_numpy(np.float32)
    folds = np.array([fmap_tw[w] for w in well], dtype=np.int8)

    # exp218 と bit 同一の fold+ES 分割 → es wells を抽出
    masks = R._fold_es_masks(folds, np.asarray(well))
    es_dict = {}
    for f, (te, fit_mask, es_mask) in enumerate(masks):
        esw = np.unique(well[es_mask])
        es_dict[f"es_wells_f{f}"] = esw.astype(str)
        # sanity: es wells は fold f の train 井であること
        assert np.all(folds[np.isin(well, esw)] != f)
        log(f"  fold{f}: test_pts={int(te.sum()):>8,} fit={int(fit_mask.sum()):>8,} "
            f"es={int(es_mask.sum()):>7,} es_wells={len(esw)}")

    log(f"saving {OUT} ...")
    np.savez_compressed(
        OUT,
        X=X, feats=np.array(aug50), target=tgt.astype(np.float32), well=well,
        folds=folds, d41=d41.astype(np.float64),
        aug30=np.array(aug30), aug50=np.array(aug50),
        **es_dict,
    )
    mb = os.path.getsize(OUT) / 1e6
    log(f"done. {OUT} = {mb:.0f} MB  X.shape={X.shape} dtype={X.dtype}")


if __name__ == "__main__":
    main()

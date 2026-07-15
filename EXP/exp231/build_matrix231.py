"""
exp231 — Kaggle GPU ノート 1 本で完結させるための学習マトリクスを作る(ローカル実行)。

exp218/build_tuning_matrix.py の拡張版。exp218 と **同一の点集合・fold・ES holdout・d41** に加えて、
「PF 特徴を Kaggle 上で GPU 版に作り直して差し替える」ために必要なメタを同梱する:

  [exp218 と同じ]
    X(union 特徴, float32) / feats / target / well / folds(typewell 5-fold) / es_wells_f{f} / d41
    + 各 config の列 index(cfg_<name>)
  [exp231 で追加]
    wells / w_start / w_end   : 井ごとの点スライス(exp034 点順。GPU PF の per-well 出力を散布するため)
    last                      : 井ごと persistence(last_known_tvt)。Kaggle 側 prep_well との照合ゲート用
    beam_d                    : 点ごと (beam − last)。exp023 run_beam_ensemble は **RNG 無しの決定論**なので
                                ローカルで一度だけ計算して同梱 = CPU/GPU 両アームで **ビット同一**を保証
                                (pf_selector_d の beam 成分。PF ではないので GPU 差替の対象外)
    sel_scale/sel_beam_w/sel_hold_w : 井ごと selector 変種の係数(exp023 selector_well_code/parse。幾何のみ=leak-free)
    pf_cols                   : GPU で作り直す 7 列の名前(X 内の該当列を Kaggle で上書きする)

★ ゲート(このスクリプト内で実行):
    cached pf_selector_d ==(再構成)== (1−hold)·[(1−bw)·base_s_d + bw·beam_d]
  が一致すれば「beam / selector 係数 / 合成式」が正しいことの証明になり、Kaggle 側で
  base_s_d を GPU 版に差し替えるだけで selector を正しく作れることが保証される。

  EXP/exp008/.venv/bin/python EXP/exp231/build_matrix231.py            # full 773(beam 計算 ~数分/8並列)
  EXP/exp008/.venv/bin/python EXP/exp231/build_matrix231.py --limit 8  # smoke
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075")); from build_exp070_feats import EXP070_FEATS
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp218")); import exp218_run as R
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp023")); import exp023_cv as SEL
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp160")); from pf_common import load_well, train_dir

FS202_JSON = os.path.join(ROOT, "EXP", "exp202", "feature_sets_exp202.json")
SETS75_JSON = os.path.join(ROOT, "EXP", "exp075", "feature_sets.json")
FEATS_NPZ = os.path.join(ROOT, "EXP", "exp202", "exp202_feats.npz")
EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
OUT = os.path.join(HERE, "exp231_matrix.npz")
WF = os.path.join(HERE, "wf_beam"); os.makedirs(WF, exist_ok=True)

# GPU で作り直す PF 列(= exp170 が exp160 CPU PF で作った 7 列)
PF_COLS = ["pf_base_d", "pf_lik_s3_d", "pf_lik_s8_d", "pf_lik_s12_d",
           "pf_combined_d", "pf_selector_d", "pf_seedstd"]
# likpf のスケール → 対応する列(selector の base_s 再構成に使う)
SCALE2COL = {3.0: "pf_lik_s3_d", 5.0: "pf_base_d", 8.0: "pf_lik_s8_d", 12.0: "pf_lik_s12_d"}
N_PROC = 8


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- beam(決定論・PF非依存)
def _beam_one(wid):
    """1 井の beam(eval 点) と selector 係数を返す。RNG 不使用 = 完全決定論。"""
    cache = os.path.join(WF, f"{wid}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return wid, z["beam"], float(z["last"]), float(z["scale"]), float(z["beam_w"]), float(z["hold_w"])
    hw, tw = load_well(wid, train_dir())
    ev_mask = hw["TVT_input"].isna().values
    kn = hw[hw["TVT_input"].notna()]
    if ev_mask.sum() == 0 or len(kn) < 5:
        return wid, None, np.nan, np.nan, np.nan, np.nan
    last = float(kn.iloc[-1]["TVT_input"])
    beam = SEL.run_beam_ensemble(hw, tw)[ev_mask].astype(np.float64)   # exp170 と同一呼び出し
    _code, variant, _n_eval, _z = SEL.selector_well_code(hw)
    scale_v, beam_w, hold_w = SEL.parse_selector_variant(variant)
    np.savez_compressed(cache, beam=beam, last=last, scale=scale_v, beam_w=beam_w, hold_w=hold_w)
    return wid, beam, last, float(scale_v), float(beam_w), float(hold_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="smoke: 先頭 N 井のみ beam を計算(npz は書かない)")
    args = ap.parse_args()

    # ---- 1) canonical 点集合 + exp041 OOF(exp218 と同一) ----
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel_d = d["sel_delta"].astype(np.float64); uk_d = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001 flat=15.9099)")

    aw, bw, _gm, fmap_tw, _p = E.build_exp041_oof()
    d41 = np.array([aw[w] for w in well]) * sel_d + np.array([bw[w] for w in well]) * uk_d
    log(f"exp041 OOF pooled = {np.sqrt(np.mean((d41 - tgt) ** 2)):.4f}")

    # ---- 2) 特徴 pool(exp218 build_tuning_matrix と同一手順) ----
    df = E.load_aligned(well, tgt)
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well)
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    zf = np.load(FEATS_NPZ, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well)
    assert np.abs(zf["target"].astype(np.float64) - tgt).max() < 0.5
    for c in R.NEW_ALL:                       # exp195_d + 7 PF(CPU 版 = 差し替え前の基準)
        df[c] = zf[c].astype(np.float32)

    # ---- 3) config(exp218 と完全同一の 3 セット) ----
    fs202 = json.load(open(FS202_JSON)); sets75 = json.load(open(SETS75_JSON))
    CONFIGS = {
        "aug_top30":       fs202["aug_topK"]["30"],
        "aug_top50":       fs202["aug_topK"]["50"],
        "top50+exp195+pf": sets75["combined_top50"] + R.NEW_ALL,
    }
    union = list(dict.fromkeys([c for f in CONFIGS.values() for c in f]))
    for c in union:
        assert c in df.columns, f"missing column: {c}"
    assert "md_since" in union and "pf_ancc_delta" in union, "apply_pp cols must be inside the matrix"
    npf = {k: sum(c in v for c in PF_COLS) for k, v in CONFIGS.items()}
    log(f"union feats = {len(union)}  configs: " +
        ", ".join(f"{k}({len(v)} feats, PF列 {npf[k]})" for k, v in CONFIGS.items()))

    X = df[union].to_numpy(np.float32)
    folds = np.array([fmap_tw[w] for w in well], dtype=np.int8)

    # ---- 4) fold + ES holdout(exp218 _fold_es_masks と bit 同一) ----
    masks = R._fold_es_masks(folds, np.asarray(well))
    es_dict = {}
    for f, (te, fit_mask, es_mask) in enumerate(masks):
        esw = np.unique(well[es_mask])
        es_dict[f"es_wells_f{f}"] = esw.astype(str)
        assert np.all(folds[np.isin(well, esw)] != f)
        log(f"  fold{f}: test={int(te.sum()):>8,} fit={int(fit_mask.sum()):>8,} "
            f"es={int(es_mask.sum()):>7,} es_wells={len(esw)}")

    # ---- 5) 井スライス(exp034 点順。well は連続ブロックであること) ----
    chg = np.flatnonzero(np.r_[True, well[1:] != well[:-1]])
    wells = well[chg]
    w_start = chg.astype(np.int64)
    w_end = np.r_[chg[1:], len(well)].astype(np.int64)
    assert len(np.unique(wells)) == len(wells), "well blocks are not contiguous in exp034 order"
    log(f"wells={len(wells)}  (点順の連続ブロック確認 OK)")

    # ---- 6) beam + selector 係数(決定論。PF 非依存なので両アーム共通) ----
    todo = list(wells[: args.limit] if args.limit else wells)
    t0 = time.time()
    beam_d = np.full(len(well), np.nan, np.float32)
    last_w = np.full(len(wells), np.nan, np.float64)
    sc_w = np.full(len(wells), np.nan, np.float64)
    bw_w = np.full(len(wells), np.nan, np.float64)
    hw_w = np.full(len(wells), np.nan, np.float64)
    idx_of = {w: i for i, w in enumerate(wells)}
    log(f"beam(exp023 run_beam_ensemble) を {len(todo)} 井 × {N_PROC} プロセスで計算中 ...")
    with ProcessPoolExecutor(max_workers=N_PROC) as ex:
        for k, (wid, beam, last, sc, bwv, hwv) in enumerate(ex.map(_beam_one, todo, chunksize=4), 1):
            i = idx_of[wid]
            if beam is None:
                log(f"  [skip] {wid}: no eval zone"); continue
            a, b = w_start[i], w_end[i]
            assert (b - a) == len(beam), f"{wid}: beam len {len(beam)} != slice {b-a}"
            beam_d[a:b] = (beam - last).astype(np.float32)
            last_w[i], sc_w[i], bw_w[i], hw_w[i] = last, sc, bwv, hwv
            if k % 100 == 0:
                el = time.time() - t0
                log(f"  {k}/{len(todo)} ({el:.0f}s, {el/k:.2f}s/well)")
    log(f"beam done ({time.time()-t0:.0f}s)")

    # ---- 7) ★ゲート: cached pf_selector_d を beam + likpf 列から再構成して一致確認 ----
    #   selector = (1−hold)·[(1−bw)·base_s + bw·beam] + hold·last
    #   ⇒ selector − last = (1−hold)·[(1−bw)·(base_s − last) + bw·(beam − last)]
    #   (base_s は井ごとの selector scale に対応する likpf 列。scale∉{3,5,8,12} なら 5 にフォールバック)
    done = np.isfinite(last_w)
    if done.sum() >= 5:
        rec = np.full(len(well), np.nan, np.float64)
        for i in np.flatnonzero(done):
            a, b = w_start[i], w_end[i]
            s = float(round(sc_w[i]))
            col = SCALE2COL.get(s, "pf_base_d")
            base_s_d = df[col].to_numpy(np.float64)[a:b]
            rec[a:b] = (1 - hw_w[i]) * ((1 - bw_w[i]) * base_s_d + bw_w[i] * beam_d[a:b])
        m = np.isfinite(rec)
        cached = df["pf_selector_d"].to_numpy(np.float64)
        amax = float(np.nanmax(np.abs(rec[m] - cached[m])))
        log(f"[GATE] pf_selector_d 再構成 max|Δ| = {amax:.3e}  ({int(m.sum()):,} 点)")
        assert amax < 2e-3, ("selector 再構成が cached と一致しない = beam/係数/式のどれかが違う。"
                             f"max|Δ|={amax:.3e}")
        log("[GATE] OK — beam・selector 係数・合成式は cached と整合(GPU 差替は base_s のみで足りる)")
    else:
        log("[GATE] skip (smoke)")

    if args.limit:
        log("smoke 完了(--limit 指定のため npz は書きません)")
        return

    assert np.isfinite(last_w).all(), f"beam 未計算の井が {int((~np.isfinite(last_w)).sum())} 本"
    assert np.isfinite(beam_d).all(), "beam_d に NaN が残っている"

    # ---- 8) 保存 ----
    cfg_idx = {f"cfg_{k}": np.array([union.index(c) for c in v], dtype=np.int32)
               for k, v in CONFIGS.items()}
    log(f"saving {OUT} ...")
    np.savez_compressed(
        OUT,
        X=X, feats=np.array(union), target=tgt.astype(np.float32), well=well,
        folds=folds, d41=d41.astype(np.float64),
        wells=wells, w_start=w_start, w_end=w_end, last=last_w,
        beam_d=beam_d, sel_scale=sc_w, sel_beam_w=bw_w, sel_hold_w=hw_w,
        pf_cols=np.array(PF_COLS), cfg_names=np.array(list(CONFIGS.keys())),
        **cfg_idx, **es_dict,
    )
    mb = os.path.getsize(OUT) / 1e6
    log(f"done. {OUT} = {mb:.0f} MB  X.shape={X.shape} dtype={X.dtype}")
    log(f"  configs = {list(CONFIGS.keys())}")
    log(f"  GPU で作り直す列 = {PF_COLS}")


if __name__ == "__main__":
    main()

"""exp260 prefix-cut augmentation: train 井の既知ゾーンを lateral 内で早めに打ち切り、
捨てた cal-tail を「人工的な隠れ尾」として追加学習サンプルにする。

★これが exp260 の脱相関の主源。既存アーム(full249/HMM/WARP/CB)はどれも行レベルの
  prefix-cut を持たない — exp174 が GBDT 表向けに実装したのが唯一で、系列モデル用は無い。
  (注: exp202/218/234 の "aug_top50" の aug は **特徴プール拡張**であって
   prefix-cut ではない。語の衝突に注意。)

★★lateral 限定は必須。exp174 実測で、cal zone 全体から素朴に切ると 59% がビルド区間に
  落ち、合成ターゲットの |Δ| 平均が 546.7ft(実 eval は 11.2ft)= 50倍の分布外ラベル汚染に
  なり CV を +1.41 悪化させた。lateral 内なら ~5ft で実 eval と同レジーム。

切り方は exp174 lateral_split_ks を踏襲(決定的 linspace, ランダムではない)。
"""
import os
import shutil

import numpy as np
import pandas as pd


def incl_deg(df):
    """MD/Z から傾斜角(度)。~0=垂直, ~90=水平。exp174 build_aug_feats.py:122 と同一定義。"""
    md = df["MD"].to_numpy(float)
    z = df["Z"].to_numpy(float)
    dmd = np.gradient(md)
    dz = np.gradient(z)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.clip(np.abs(dz) / np.maximum(np.abs(dmd), 1e-9), 0.0, 1.0)
    return pd.Series(np.degrees(np.arccos(c)), index=df.index)


def cal_indices(hw):
    """既知(TVT_input notna)行の index。評価ゾーンは NaN。"""
    return np.where(hw["TVT_input"].notna().values)[0]


def lateral_split_ks(hw, cal, n_cal, n_splits, min_known):
    """cal zone の lateral 部分(incl>=85)でのみ打ち切り位置を返す。exp174:209 と同一。

    lo = lateral 開始 + max(20, lat_len//3)  … 既知側に lateral 較正を残す
    lat_len < 40 の井は [] (=augment 不可)。
    """
    if n_cal < min_known + 5:
        return []
    incl = incl_deg(hw).values
    hor = incl >= 85.0
    il = int(np.argmax(hor)) if hor.any() else n_cal
    lat_start = int(np.searchsorted(cal, il))
    lat_len = n_cal - lat_start
    if lat_len < 40:
        return []
    lo = max(min_known, lat_start + max(20, lat_len // 3))
    hi = n_cal - 2
    if lo > hi:
        return []
    ks = np.unique(np.linspace(lo, hi, n_splits).astype(int))
    return [int(k) for k in ks if lo <= k <= hi]


def make_truncated(hw, k, cal):
    """cal-position k で打ち切った horizontal well を返す。

    cut_row 以降の TVT_input を NaN にするだけ — MD/X/Y/Z/GR は全行そのまま残す
    (それらは test でも隠れゾーンで既知なので、合法性が保たれる)。
    TVT 列(正解)は残す: 合成ターゲットの供給元。
    """
    cut_row = int(cal[k])
    hw_t = hw.copy()
    hw_t.loc[hw_t.index >= cut_row, "TVT_input"] = np.nan
    return hw_t, cut_row


def write_trunc(base_dir, wid, hw_trunc, tw_src_path):
    """truncated 井を CSV 材料化。★PF/HMM は必ずこの CSV から再計算すること。
    親井の特徴を流用すると cut 後の真値が漏れる。"""
    os.makedirs(base_dir, exist_ok=True)
    hp = os.path.join(base_dir, f"{wid}__horizontal_well.csv")
    tp = os.path.join(base_dir, f"{wid}__typewell.csv")
    hw_trunc.to_csv(hp, index=False)
    if not os.path.exists(tp):
        try:
            os.symlink(tw_src_path, tp)
        except Exception:
            shutil.copy(tw_src_path, tp)
    return hp, tp


def build_cut_set(train_base, out_base, wids, n_splits=1, min_known=20, verbose=True):
    """全 train 井を1回ずつ lateral 打ち切りして out_base に材料化。

    Returns: {wid: dict(k, cut_row, n_syn, n_orig_eval)}  augment できた井のみ
    """
    os.makedirs(out_base, exist_ok=True)
    info = {}
    skipped = []
    for i, wid in enumerate(wids):
        hp = os.path.join(train_base, f"{wid}__horizontal_well.csv")
        tp = os.path.join(train_base, f"{wid}__typewell.csv")
        hw = pd.read_csv(hp)
        cal = cal_indices(hw)
        n_cal = len(cal)
        ks = lateral_split_ks(hw, cal, n_cal, n_splits, min_known)
        if not ks:
            skipped.append(wid)
            continue
        k = ks[0] if n_splits == 1 else ks[len(ks) // 2]
        hw_t, cut_row = make_truncated(hw, k, cal)
        write_trunc(out_base, wid, hw_t, tp)
        n_syn = int(hw_t["TVT_input"].isna().sum())
        n_orig = int(hw["TVT_input"].isna().sum())
        info[wid] = dict(k=int(k), cut_row=int(cut_row), n_syn=n_syn, n_orig_eval=n_orig)
        if verbose and (i + 1) % 100 == 0:
            print(f"  cut {i+1}/{len(wids)} … ok={len(info)} skip={len(skipped)}", flush=True)
    if verbose:
        print(f"[cuts] augmented {len(info)}/{len(wids)} wells, skipped {len(skipped)} (lat_len<40 等)")
    return info, skipped


def sanity_report(train_base, out_base, info, n_check=50):
    """分布外汚染の検疫: 合成ターゲットの |Δ| が実 eval と同レジームか。
    exp174 実測では lateral ~5ft / 実 eval ~11.2ft / 素朴カット ~546.7ft。
    546 桁が出たら lateral 判定が壊れている。"""
    syn, real = [], []
    for wid in list(info)[:n_check]:
        hw = pd.read_csv(os.path.join(train_base, f"{wid}__horizontal_well.csv"))
        hw_t = pd.read_csv(os.path.join(out_base, f"{wid}__horizontal_well.csv"))
        kn_t = hw_t[hw_t["TVT_input"].notna()]
        if len(kn_t) == 0:
            continue
        last_t = float(kn_t["TVT_input"].iloc[-1])
        ev_t = hw_t["TVT_input"].isna().values
        syn.append(np.abs(hw["TVT"].values[ev_t] - last_t))
        kn = hw[hw["TVT_input"].notna()]
        last = float(kn["TVT_input"].iloc[-1])
        ev = hw["TVT_input"].isna().values
        real.append(np.abs(hw["TVT"].values[ev] - last))
    ms = float(np.mean(np.concatenate(syn)))
    mr = float(np.mean(np.concatenate(real)))
    print(f"[sanity] mean|target| synthetic={ms:.2f}ft  real_eval={mr:.2f}ft  ratio={ms/mr:.2f}")
    if ms > 10 * mr:
        raise RuntimeError(f"合成ターゲットが分布外(ratio={ms/mr:.1f}) — lateral 判定を確認せよ")
    return ms, mr

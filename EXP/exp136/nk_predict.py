"""
exp110 Neural Kriging — 予測アダプタ (nk_predict)

predict_well_nk : 学習済 NK で各行の form_all を作り、exp029 後段機構へ流す (§1.2 契約)。
predict_well_uk : UK-on-5fold 公平ベースライン (exp029 predict_well を verbatim 再現, 同一 tail)。
run_submit      : test から submission.csv (reference は train, exp029 と同一構造)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nk_common import (FORMS, MIN_NB_PTS, INPUT, _cap_idx, K_WELLS,
                       anchored_pred, combine_and_blend, krige_uk, well_id)


# =============================================================================
# NK 予測 (差し替え後の predict_well)
# =============================================================================
def predict_well_nk(df, ctx, model, device):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values

    # val/test 井は train-fold cloud に居ない → self_well=None で自動的に self 無し
    idx, dxn, dyn = ctx.neighbors(Xe, Ye, self_well=None)
    trend = ctx.trend_all(Xe, Ye, self_well=None)             # global平面 or local LOESS

    import torch
    preds, knerr = [], []
    model.eval()
    with torch.no_grad():
        for c in FORMS:
            feats = ctx.assemble(idx, dxn, dyn, c)            # (len(df), k_feat*3)
            ft = torch.from_numpy(feats).to(device)
            r_tilde = model(ft, c).detach().cpu().numpy()
            form_all = trend[c] + r_tilde * ctx.SR_f[c]        # ← UK の krige_uk を置換
            if not np.isfinite(form_all).all():               # 一部の地層が欠損の井 (exp029 同様にskip)
                continue
            p, ke = anchored_pred(form_all, Ze, kn, TVTin)
            if not np.isfinite(ke):
                continue
            preds.append(p); knerr.append(ke)
    pred, anchor = combine_and_blend(Xe, Ye, kn, TVTin, preds, knerr)
    pred = np.where(np.isfinite(pred), pred, anchor)          # 安全弁 (exp029 run_submit と同じ)
    return pred, anchor, kn


# =============================================================================
# UK-on-5fold ベースライン (exp029 predict_well を同一 tail で再現)
# =============================================================================
def predict_well_uk(df, w, ref, cloud, vgm):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:K_WELLS]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]

    preds, knerr = [], []
    if len(nX) >= MIN_NB_PTS:
        for c in FORMS:
            fv = cloud[c][sel]
            m = np.isfinite(fv)
            if m.sum() < MIN_NB_PTS:
                continue
            form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
            p, ke = anchored_pred(form_all, Ze, kn, TVTin)
            preds.append(p); knerr.append(ke)
    pred, anchor = combine_and_blend(Xe, Ye, kn, TVTin, preds, knerr)
    return pred, anchor, kn


# =============================================================================
# Submit
# =============================================================================
def run_submit(ctx, model, device, out, verbose=True):
    """ctx は全 train で構築した NKContext, model は全 train で学習した NK。"""
    from nk_common import test_files
    ids, vals = [], []
    for f in test_files():
        w = well_id(f)
        df = pd.read_csv(f)                       # 行 index は submission id 直結 -> 並べ替え禁止
        eval_idx = np.flatnonzero(df.TVT_input.isna().values)
        if eval_idx.size == 0:
            continue
        out_pred = predict_well_nk(df, ctx, model, device)
        if out_pred is None:
            continue
        pred, anchor, kn = out_pred
        p = pred[eval_idx]
        p = np.where(np.isfinite(p), p, anchor)
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(p.tolist())

    sub = pd.DataFrame({"id": ids, "tvt": vals})
    sample_path = INPUT / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = sample[["id"]].merge(sub, on="id", how="left")
        missing = int(sub["tvt"].isna().sum())
        if missing:
            print(f"[WARN] {missing} 件の id が欠損 -> 0 補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)
    sub.to_csv(out, index=False)
    if verbose:
        print(f"[SUBMIT] wrote {out}  rows={len(sub)}")
        print(sub.head().to_string(index=False))

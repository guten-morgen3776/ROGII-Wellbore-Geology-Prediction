"""
FormationCloudPlane — 公開NB に組み込む「点群ベース多地層平面」特徴(exp004/exp005 検証済 12.29)

公開NB の `FormationPlaneKNN`(各井 1 median 点平面, 単体18+)に対し、各井の地層トップを
**ダウンサンプル点群**として保持し、近傍 K 井の点群に距離重み平面を当てる(全6地層)。
exp005 で standalone pooled 12.29(NB median版 18+ を圧倒)、exp006 で GBDT スタックに
−0.8〜−1.0ft 上積みと確認した「主役レバー」を NB に正しく実装する。

NB 組み込み時の使い方(cell 4 build_well 内):
    _CP = FormationCloudPlane(train_wids, CFG.dataset_path / "train")   # FI/DI と並べて構築
    cp = _CP.well_features(hw, wid, is_train)   # hw: 1坑井の DataFrame(X,Y,Z,TVT_input)
    feats.update(cp)                            # cloud_comb_d / cloud_f{0..5}_d / cloud_best_kn

ローカル検証(本ファイル単体): exp005 の loader で standalone pooled ≈ 12.29 を再現する。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
CP_K = 3              # 近傍オフセット井数(exp004/exp005 で pooled 最小; U字の底)
CP_STEP = 25         # 点群ダウンサンプル間隔(行)
CP_BLEND_L = 40000.0  # 長距離外挿で flat へ戻すブレンド長(ft)
CP_DRIFT_CAP = 100.0  # アンカーからの |ドリフト| 上限(ft)
CP_MIN_PTS = 10       # 1地層の平面フィットに必要な最小点数


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


class FormationCloudPlane:
    """train 坑井のみから「各井のダウンサンプル地層点群 + median(X,Y)」を保持。"""

    def __init__(self, well_ids, data_dir, step=CP_STEP):
        mx, my, codes = [], [], []
        cX, cY = [], []
        cF = {c: [] for c in FORMATIONS}
        cCode = []
        self.wid_of_code = []
        code = 0
        for wid in well_ids:
            p = data_dir / f"{wid}__horizontal_well.csv"
            try:
                df = pd.read_csv(p, usecols=["X", "Y"] + FORMATIONS)
            except Exception:
                continue
            if len(df) == 0:
                continue
            mx.append(float(df.X.median())); my.append(float(df.Y.median()))
            codes.append(code)
            ds = df.iloc[::step]
            n = len(ds)
            cX.append(ds.X.values.astype(np.float64))
            cY.append(ds.Y.values.astype(np.float64))
            for c in FORMATIONS:
                cF[c].append(ds[c].values.astype(np.float64))
            cCode.append(np.full(n, code, np.int32))
            self.wid_of_code.append(wid)
            code += 1
        self.mx = np.array(mx); self.my = np.array(my)
        self.code = np.array(codes, np.int32)
        self.code_of_wid = {w: i for i, w in enumerate(self.wid_of_code)}
        self.cX = np.concatenate(cX); self.cY = np.concatenate(cY)
        self.cCode = np.concatenate(cCode)
        self.cF = {c: np.concatenate(cF[c]) for c in FORMATIONS}

    def _predict_all(self, Xe, Ye, Ze, kn, TVTin, self_wid, k, blend_l):
        """全行の cloud-plane TVT(結合)+ 地層別 + best_knerr + nbr_dist を返す。"""
        aidx = np.where(kn)[0][-1]
        anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
        tx, ty = float(np.median(Xe)), float(np.median(Ye))

        # K 近傍オフセット井(self 除外)
        d = np.hypot(self.mx - tx, self.my - ty)
        if self_wid in self.code_of_wid:
            d = d.copy(); d[self.code_of_wid[self_wid]] = np.inf
        order = np.argsort(d)
        sel = order[:k]
        nbr_dist = float(np.mean(d[sel])) if len(sel) else np.inf
        nb_codes = self.code[sel]
        mask = np.isin(self.cCode, nb_codes)
        nX = self.cX[mask]; nY = self.cY[mask]
        n = len(Xe)
        if len(nX) < CP_MIN_PTS:
            return (np.full(n, anchor), {c: np.full(n, anchor) for c in FORMATIONS},
                    99.0, nbr_dist, anchor, aidx)

        dd = np.hypot(nX - tx, nY - ty)
        pw = np.exp(-dd / (dd.std() + 1e-9))
        sw = np.sqrt(pw)
        A = np.c_[nX, nY, np.ones(len(nX))]

        per_form = {}
        preds, knerr = [], []
        for c in FORMATIONS:
            fv = self.cF[c][mask]
            m = np.isfinite(fv)
            if m.sum() < CP_MIN_PTS:
                per_form[c] = np.full(n, anchor)
                continue
            try:
                coef, *_ = np.linalg.lstsq((A * sw[:, None])[m], (fv * sw)[m], rcond=None)
            except np.linalg.LinAlgError:
                per_form[c] = np.full(n, anchor)
                continue
            form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            # 注: predict_fast(検証済12.29)と一致させるため地層別には cap しない(結合後のみ cap)
            per_form[c] = p
            preds.append(p); knerr.append(_rmse(p[kn], TVTin[kn]))
        if not preds:
            return (np.full(n, anchor), per_form, 99.0, nbr_dist, anchor, aidx)

        preds = np.array(preds); knerr = np.array(knerr)
        wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
        pred = (preds * wts[:, None]).sum(0)
        pred = anchor + np.clip(pred - anchor, -CP_DRIFT_CAP, CP_DRIFT_CAP)
        best_kn = float(knerr.min())
        damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
        dist_e = np.hypot(Xe - ax, Ye - ay)
        wgt = damp * np.exp(-dist_e / blend_l)
        pred = wgt * pred + (1.0 - wgt) * anchor
        return pred, per_form, best_kn, nbr_dist, anchor, aidx

    def well_features(self, hw, wid, is_train, k=CP_K, blend_l=CP_BLEND_L):
        """build_well 用: 評価ゾーンの cloud-plane 特徴 dict を返す(無効なら None)。"""
        kn = hw["TVT_input"].notna().values
        ev = ~kn
        if kn.sum() == 0 or ev.sum() == 0:
            return None
        Xe = hw["X"].values.astype(np.float64)
        Ye = hw["Y"].values.astype(np.float64)
        Ze = hw["Z"].values.astype(np.float64)
        TVTin = hw["TVT_input"].values
        self_wid = wid if is_train else None  # test 坑井は ref に不在 → 自動除外
        pred, per_form, best_kn, nbr_dist, anchor, aidx = self._predict_all(
            Xe, Ye, Ze, kn, TVTin, self_wid, k, blend_l)
        ne = int(ev.sum())
        out = {
            "cloud_comb_d": (pred[ev] - anchor).astype(np.float32),
            "cloud_best_kn": np.full(ne, best_kn, np.float32),
            "cloud_knn_dist": np.full(ne, nbr_dist, np.float32),
        }
        for i, c in enumerate(FORMATIONS):
            out[f"cloud_f{i}_d"] = (per_form[c][ev] - anchor).astype(np.float32)
        return out

# =============================================================================
# exp007 追記セル: 点群多地層平面(FormationCloudPlane)特徴を id で train_df/test_df にマージ
# -----------------------------------------------------------------------------
# 置き場所: 公開NB の「2. Data loading」セル(train_df / test_df / hw_paths / test_paths /
#           train_wids を定義するセル)の **直後** に、新しいコードセルとして丸ごと貼る。
# build_well は一切いじらない。最後に features / X / y / g / X_test を再導出するので、
# 以降の学習セル(LightGBM 等)はそのまま点群特徴入りで動く。
#
# 併せて CFG セルで artifacts を無効化すること(特徴が増えるため旧 artifacts はロード不可):
#     artifacts_path = Path("/kaggle/input/__no_artifacts__")   # 任意の存在しないパス
# これで train.csv 再構築 & 6モデル再学習が走る(GPU 設定はそのまま)。
# =============================================================================

CP_K = 3; CP_STEP = 25; CP_BLEND_L = 40000.0; CP_DRIFT_CAP = 100.0; CP_MIN_PTS = 10


def _cp_rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


class FormationCloudPlane:
    """各井の地層トップを ::CP_STEP 点群で保持し、近傍 K 井の点群に距離重み平面(全6地層)。
    PSアンカー + drift cap + knerr加重結合 + flatブレンド。検証済 standalone pooled 12.29。
    FORMATIONS / np / pd / Path は NB が定義済みのものを使う。"""

    def __init__(self, well_ids, data_dir, step=CP_STEP):
        mx, my, codes = [], [], []
        cX, cY, cCode = [], [], []
        cF = {c: [] for c in FORMATIONS}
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
        aidx = np.where(kn)[0][-1]
        anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
        tx, ty = float(np.median(Xe)), float(np.median(Ye))
        d = np.hypot(self.mx - tx, self.my - ty)
        if self_wid in self.code_of_wid:
            d = d.copy(); d[self.code_of_wid[self_wid]] = np.inf
        sel = np.argsort(d)[:k]
        nbr_dist = float(np.mean(d[sel])) if len(sel) else np.inf
        nb_codes = self.code[sel]
        mask = np.isin(self.cCode, nb_codes)
        nX = self.cX[mask]; nY = self.cY[mask]
        n = len(Xe)
        if len(nX) < CP_MIN_PTS:
            return (np.full(n, anchor), {c: np.full(n, anchor) for c in FORMATIONS},
                    99.0, nbr_dist, anchor)
        dd = np.hypot(nX - tx, nY - ty)
        sw = np.sqrt(np.exp(-dd / (dd.std() + 1e-9)))
        A = np.c_[nX, nY, np.ones(len(nX))]
        per_form = {}; preds, knerr = [], []
        for c in FORMATIONS:
            fv = self.cF[c][mask]; m = np.isfinite(fv)
            if m.sum() < CP_MIN_PTS:
                per_form[c] = np.full(n, anchor); continue
            try:
                coef, *_ = np.linalg.lstsq((A * sw[:, None])[m], (fv * sw)[m], rcond=None)
            except np.linalg.LinAlgError:
                per_form[c] = np.full(n, anchor); continue
            form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
            p = anchor + (-Ze + form_all) - (-Ze[aidx] + form_all[aidx])
            per_form[c] = p
            preds.append(p); knerr.append(_cp_rmse(p[kn], TVTin[kn]))
        if not preds:
            return (np.full(n, anchor), per_form, 99.0, nbr_dist, anchor)
        preds = np.array(preds); knerr = np.array(knerr)
        wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
        pred = (preds * wts[:, None]).sum(0)
        pred = anchor + np.clip(pred - anchor, -CP_DRIFT_CAP, CP_DRIFT_CAP)
        best_kn = float(knerr.min())
        damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
        wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / blend_l)
        pred = wgt * pred + (1.0 - wgt) * anchor
        return pred, per_form, best_kn, nbr_dist, anchor

    def well_features(self, hw, wid, is_train, k=CP_K, blend_l=CP_BLEND_L):
        kn = hw["TVT_input"].notna().values
        ev = ~kn
        if kn.sum() == 0 or ev.sum() == 0:
            return None
        Xe = hw["X"].values.astype(np.float64)
        Ye = hw["Y"].values.astype(np.float64)
        Ze = hw["Z"].values.astype(np.float64)
        TVTin = hw["TVT_input"].values
        self_wid = wid if is_train else None
        pred, per_form, best_kn, nbr_dist, anchor = self._predict_all(
            Xe, Ye, Ze, kn, TVTin, self_wid, k, blend_l)
        ne = int(ev.sum())
        out = {"cloud_comb_d": (pred[ev] - anchor).astype(np.float32),
               "cloud_best_kn": np.full(ne, best_kn, np.float32),
               "cloud_knn_dist": np.full(ne, nbr_dist, np.float32)}
        for i, c in enumerate(FORMATIONS):
            out[f"cloud_f{i}_d"] = (per_form[c][ev] - anchor).astype(np.float32)
        return out


# --- 点群特徴を id 付きで作って train_df / test_df にマージ ---------------------
_CP = FormationCloudPlane(train_wids, CFG.dataset_path / "train")


def _cloud_rows(paths, is_train):
    rows = []
    for p in paths:
        wid = Path(p).stem.replace("__horizontal_well", "")
        hw = pd.read_csv(p)                       # build_well と同じく dropna しない
        if "TVT_input" not in hw.columns:
            continue
        ev = hw[hw["TVT_input"].isna()]
        if len(ev) == 0:
            continue
        cpf = _CP.well_features(hw, wid, is_train)
        if cpf is None:
            continue
        d = {"id": [f"{wid}_{i}" for i in ev.index]}
        d.update(cpf)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


_cl_tr = _cloud_rows(hw_paths, True)
_cl_te = _cloud_rows(test_paths, False)
train_df = train_df.merge(_cl_tr, on="id", how="left")
test_df = test_df.merge(_cl_te, on="id", how="left")

# 特徴を再導出(cloud_* が自動で入る)
features = [c for c in train_df.columns if c not in {"well", "id", "target"}]
X = train_df[features]
y = train_df["target"]
g = train_df["well"]
X_test = test_df[features]
print("added cloud cols:", [c for c in _cl_tr.columns if c != "id"],
      "| n_features:", len(features))

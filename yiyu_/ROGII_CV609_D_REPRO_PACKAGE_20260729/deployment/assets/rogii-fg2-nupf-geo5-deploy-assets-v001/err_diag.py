#!/usr/bin/env python3
"""误差诊断小工具 — 任何模型的 OOF 一跑就知道卡在 level 还是 shape,离金牌差多少。

精确分解(交叉项=0): RMSE² = level_resid² + swing_resid²
  level_resid : per-well 均值 drift 误差(row-weighted)— 绝对纵向定位
  swing_resid : 井内去均值后误差 — 段内起伏
  level_corr  : 各井 (pred 均值 drift) vs (true 均值 drift) 的相关
  shape_corr  : 井内去均值 pred vs true 的 pooled 相关
全部在 DRIFT 空间(=pred−last_known);否则 level_corr 会被井间绝对 TVT 差异虚高到≈1。

用法:
  from err_diag import diagnose, diagnose_position_bins
  diagnose(well_id, pred_drift, true_drift, name="my_model")
  diagnose_position_bins(well_id, pred_drift, true_drift, position=md_since, name="my_model")
  python3 err_diag.py            # 在现有几个模型的 OOF 上演示对照
"""
from __future__ import annotations
import numpy as np, pandas as pd

GOLD = [6.5, 7.3]; SWING0 = 9.04; CONST_ORACLE = 9.04


def diagnose(well_id, pred_drift, true_drift, std_T=None, name="model", verbose=True):
    well_id = np.asarray(well_id); p = np.asarray(pred_drift, float); t = np.asarray(true_drift, float)
    df = pd.DataFrame({"w": well_id, "p": p, "t": t})
    g = df.groupby("w"); Pw = g["p"].transform("mean").to_numpy(); Tw = g["t"].transform("mean").to_numpy()
    n = len(df)
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    level_resid = float(np.sqrt(np.mean((Pw - Tw) ** 2)))          # row-weighted(每行带井均值)
    swing_resid = float(np.sqrt(np.mean(((p - Pw) - (t - Tw)) ** 2)))
    pw = g["p"].mean().to_numpy(); tw = g["t"].mean().to_numpy()
    level_corr = float(np.corrcoef(pw, tw)[0, 1]) if len(pw) > 2 else np.nan
    sd = (p - Pw); st = (t - Tw)
    shape_corr = float((sd * st).sum() / np.sqrt((sd * sd).sum() * (st * st).sum() + 1e-12))
    if std_T is None:
        std_T = float(tw.std())
    # 离金牌:固定当前另一分量,要达 target 需要的 corr
    def need_level(R):
        rem = R ** 2 - swing_resid ** 2
        if rem < 0: return None                                   # 当前 shape 下不可达
        lr = np.sqrt(rem); return float(np.sqrt(max(0, 1 - (lr / std_T) ** 2)))
    def need_shape(R):
        rem = R ** 2 - level_resid ** 2
        if rem < 0: return None
        sr = np.sqrt(rem); return float(np.sqrt(max(0, 1 - (sr / SWING0) ** 2)))
    res = dict(name=name, n_wells=len(pw), rmse=rmse, level_resid=level_resid,
               swing_resid=swing_resid, level_corr=level_corr, shape_corr=shape_corr,
               limited_by=("LEVEL" if level_resid >= swing_resid else "SHAPE"),
               rmse_if_level_perfect=swing_resid, rmse_if_shape_perfect=level_resid, std_T=std_T)
    if verbose:
        print(f"\n=== {name} ===  (n_wells={len(pw)}, std_T={std_T:.2f})")
        print(f"  RMSE={rmse:.3f}  =  √(level {level_resid:.2f}² + swing {swing_resid:.2f}²)  "
              f"[校验 {np.sqrt(level_resid**2+swing_resid**2):.3f}]")
        print(f"  level_corr={level_corr:+.3f}   shape_corr={shape_corr:+.3f}   → 卡在 {res['limited_by']}")
        print(f"  若 level 完美→RMSE {swing_resid:.2f} ;  若 shape 完美→RMSE {level_resid:.2f}")
        for R in GOLD:
            nl, ns = need_level(R), need_shape(R)
            sl = f"level_corr→{nl:.3f}" if nl is not None else "当前shape下不可达(需更好shape)"
            ss = f"shape_corr→{ns:.3f}" if ns is not None else "当前level下不可达(需更好level)"
            print(f"  达 RMSE {R}: 需 {sl}  或  {ss}")
    return res


def _default_position_frac(well_id):
    """Return per-well hidden-row order normalized to [0, 1]."""
    df = pd.DataFrame({"w": np.asarray(well_id)})
    frac = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby("w", sort=False).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        n = len(idx)
        if n <= 1:
            frac[idx] = 0.0
        else:
            frac[idx] = np.arange(n, dtype=float) / float(n - 1)
    return frac


def _position_to_frac(well_id, position):
    """Normalize a row-wise position (md_since/frac/row order) within each well."""
    if position is None:
        return _default_position_frac(well_id)
    w = np.asarray(well_id)
    pos = np.asarray(position, dtype=float)
    if len(pos) != len(w):
        raise ValueError("position must have the same length as well_id")
    out = np.zeros(len(w), dtype=float)
    df = pd.DataFrame({"w": w, "pos": pos})
    for _, idx in df.groupby("w", sort=False).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        vals = pos[idx]
        finite = np.isfinite(vals)
        if finite.sum() <= 1:
            out[idx] = _default_position_frac(w[idx])
            continue
        lo = float(np.nanmin(vals[finite])); hi = float(np.nanmax(vals[finite]))
        if hi <= lo:
            out[idx] = _default_position_frac(w[idx])
        else:
            out[idx] = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    return out


def diagnose_position_bins(well_id, pred_drift, true_drift, position=None, name="model", verbose=True):
    """Diagnose errors by hidden-segment progress bins: 0-20%, ..., 80-100%.

    `position` can be md_since, frac, row index, or any monotone row-wise hidden
    position. It is normalized per well before binning. If omitted, hidden row
    order is used.
    """
    w = np.asarray(well_id); p = np.asarray(pred_drift, float); t = np.asarray(true_drift, float)
    if not (len(w) == len(p) == len(t)):
        raise ValueError("well_id, pred_drift, and true_drift must have the same length")
    frac = _position_to_frac(w, position)
    edges = np.linspace(0.0, 1.0, 6)
    rows = []
    for i in range(5):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 4:
            m = (frac >= lo) & (frac <= hi)
        else:
            m = (frac >= lo) & (frac < hi)
        label = f"{int(lo * 100)}-{int(hi * 100)}%"
        if not np.any(m):
            rows.append(dict(bin=label, frac_lo=lo, frac_hi=hi, n_rows=0, n_wells=0,
                             rmse=np.nan, level_resid=np.nan, swing_resid=np.nan,
                             level_corr=np.nan, shape_corr=np.nan))
            continue
        r = diagnose(w[m], p[m], t[m], name=f"{name}:{label}", verbose=False)
        rows.append(dict(bin=label, frac_lo=lo, frac_hi=hi, n_rows=int(m.sum()),
                         n_wells=int(pd.Series(w[m]).nunique()),
                         rmse=r["rmse"], level_resid=r["level_resid"],
                         swing_resid=r["swing_resid"], level_corr=r["level_corr"],
                         shape_corr=r["shape_corr"]))
    out = pd.DataFrame(rows)
    if verbose:
        print(f"\n=== {name} position bins (prediction-start → final TVT) ===")
        cols = ["bin", "n_rows", "n_wells", "rmse", "level_resid", "swing_resid", "level_corr", "shape_corr"]
        print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return out


# ----------------------------------------------------------- 在现有 OOF 上演示
def _load_all():
    from cv_runner import DATA_ROOT, ART_DIR
    out = {}
    # thbdh OOF (NNLS blend), drift 空间
    try:
        from scipy.optimize import nnls
        ART = DATA_ROOT.parent / "thbdh5765_rogii_v10_fresh_artifacts" / "diagnostics"
        meta = pd.read_csv(ART / "oof_val_meta.csv"); z = np.load(ART / "oof_val_predictions.npz")
        P = z["predictions"].astype(float); y = z["target"].astype(float)
        wcoef, _ = nnls(P, y)
        out["thbdh_v10_blend"] = (meta["well"].to_numpy(), P @ wcoef, y)
        out["CF (drift=0)"] = (meta["well"].to_numpy(), np.zeros_like(y), y)
    except Exception as e:
        print("thbdh load skip:", e)
    # stage_c v1 / v2(我的 drift-GBDT)
    for f, nm in [("stage_c_oof.pkl", "stage_c_v1"), ("stage_c_v2_oof.pkl", "stage_c_v2")]:
        p = ART_DIR / f
        if p.exists():
            d = pd.read_pickle(p)
            out[nm] = (d["well_id"].to_numpy(), d["pred_drift"].to_numpy(), d["target"].to_numpy())
    return out


def main():
    data = _load_all()
    # 统一 std_T(用 thbdh 全集真值)
    std_T = None
    if "CF (drift=0)" in data:
        w, _, t = data["CF (drift=0)"]
        std_T = float(pd.DataFrame({"w": w, "t": t}).groupby("w")["t"].mean().std())
    rows = []
    for nm, (w, p, t) in data.items():
        r = diagnose(w, p, t, std_T=std_T, name=nm)
        diagnose_position_bins(w, p, t, name=nm)
        rows.append(r)
    print("\n================ 对照表 ================")
    tab = pd.DataFrame(rows)[["name", "rmse", "level_resid", "swing_resid", "level_corr", "shape_corr", "limited_by"]]
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()

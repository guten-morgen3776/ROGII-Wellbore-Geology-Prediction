"""
PF_viz データ/計算層 — predict_min.py の予測ロジックを「見える化」用に instrument したもの。

ねらい: わかりやすさ優先。PF(パーティクルフィルタ)の中身(粒子群の位置・GR尤度・
重み・リサンプリング)を1ステップずつ取り出してアプリで描けるようにする。
計算式・seed・ハイパラは [`EXP/exp011/predict_min.py`](../EXP/exp011/predict_min.py) と同一
(粒子数だけ既定を軽くしている。可視化目的なので厳密な提出値再現は exp011 が担当)。
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # viz/PF_viz/ -> リポジトリルート
INPUT = ROOT / "input"
TRAIN = INPUT / "train"
TEST = INPUT / "test"

# PF ハイパラ(predict_min.run_particle_filter と同一)
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


# ---------------------------------------------------------------- データ
def list_train_wells() -> list[str]:
    return sorted(Path(f).name.split("__")[0]
                  for f in glob.glob(str(TRAIN / "*__horizontal_well.csv")))


def load_well(wid: str, split: str = "train"):
    base = TRAIN if split == "train" else TEST
    hw = pd.read_csv(base / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(base / f"{wid}__typewell.csv")
    return hw, tw


def well_summary(hw: pd.DataFrame) -> dict:
    ev = hw["TVT_input"].isna()
    kn = ~ev
    ps_idx = int(np.where(kn.values)[0][-1]) if kn.any() else 0
    gr_nan = float(hw.loc[ev, "GR"].isna().mean()) if ev.any() else 0.0
    return dict(
        n_rows=len(hw), n_known=int(kn.sum()), n_eval=int(ev.sum()),
        ps_md=float(hw["MD"].iloc[ps_idx]), ps_idx=ps_idx,
        gr_nan_frac_eval=gr_nan,
        md_min=float(hw["MD"].min()), md_max=float(hw["MD"].max()),
    )


# ---------------------------------------------------------------- ベースライン
def persistence_pred(hw: pd.DataFrame) -> np.ndarray:
    """flat persistence: PS点の既知TVTを評価ゾーンへ横引き。全長配列で返す。"""
    out = hw["TVT_input"].values.astype(float).copy()
    kn = hw[hw["TVT_input"].notna()]
    last = float(kn.iloc[-1]["TVT_input"]) if len(kn) else 0.0
    out[hw["TVT_input"].isna().values] = last
    return out


# ---------------------------------------------------------------- 物理モデル
def physical_model(hw: pd.DataFrame, tw: pd.DataFrame, ref_col: str = "EGFDU") -> dict | None:
    """可視井用。TVT ≈ ref_tvt − (Z − hw[EGFDU]) + offset。中間量も返す。"""
    if ref_col not in hw.columns or "TVT" not in hw.columns:
        return None
    tw_g = tw.dropna(subset=["Geology"])
    if tw_g.empty:
        return None
    ref_tvt = tw_g[tw_g["Geology"] == ref_col]["TVT"].min()
    used = ref_col
    if np.isnan(ref_tvt):
        used = tw_g["Geology"].iloc[0]
        ref_tvt = tw_g[tw_g["Geology"] == used]["TVT"].min()
        ref_col = used
    surface = hw[ref_col].values.astype(float)        # 地層面の深度
    z = hw["Z"].values.astype(float)
    raw = ref_tvt - (z - surface)
    offset = float((hw["TVT"] - raw).mean())
    pred = raw + offset
    return dict(pred=pred.values if hasattr(pred, "values") else np.asarray(pred),
                ref_tvt=float(ref_tvt), ref_col=str(used), offset=offset,
                surface=surface, z=z)


# ---------------------------------------------------------------- PF(計装版)
def instrumented_pf(hw: pd.DataFrame, tw: pd.DataFrame,
                    n_particles: int = 300, seed: int = 0, n_snap: int = 140) -> dict:
    """
    1つの粒子群(seed)で評価ゾーンを追跡し、各ステップの内部状態を記録して返す。

    返り値の主なキー:
      tw_tvt, tw_gr          : Typewell の GR-vs-TVT カーブ(PFが照合する地図)
      gs                     : GR残差の標準偏差(尤度の幅)
      ev_md, ev_z, ev_gr     : 評価ゾーン各点の MD / Z / 観測GR
      tvt_true               : 評価ゾーンの真のTVT(train なら有り)
      pred                   : PF予測(重み付き平均TVT)= 提出に使う値
      p05..p95               : 各ステップの粒子TVT分布(帯)
      gr_exp                 : 予測位置での期待GR(観測GRと比べる用)
      n_eff, resampled       : 有効粒子数 / リサンプリング発生フラグ
      snaps                  : 抜粋ステップの粒子群スナップショット(雲アニメ用)
    """
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    base = dict(tw_tvt=tw_tvt, tw_gr=tw_gr, n_eval=n)
    if n == 0:
        return {**base, "empty": True}

    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])

    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))

    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N = n_particles
    rng = np.random.default_rng(seed)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N

    md_v = ev["MD"].values.astype(float)
    z_v = ev["Z"].values.astype(float)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    gr_raw = hw["GR"].values.astype(float)[ev.index]   # 補間前(欠損の可視化用)
    tvt_true = hw["TVT"].values.astype(float)[ev.index] if "TVT" in hw.columns else None

    pred = np.empty(n)
    p05 = np.empty(n); p25 = np.empty(n); p50 = np.empty(n); p75 = np.empty(n); p95 = np.empty(n)
    gr_exp = np.empty(n); neff = np.empty(n); resampled = np.zeros(n, dtype=bool)

    snap_steps = np.unique(np.linspace(0, n - 1, min(n_snap, n)).astype(int))
    snaps = []

    prev_MD = last_MD
    for i in range(n):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.0)), 1e-300)
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        ne = 1.0 / (w**2).sum()
        neff[i] = ne
        if ne < RESAMP * N:
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
            resampled[i] = True

        tvt_now = pos - z_v[i]
        # predict_min と同じ「重み付き平均TVT」。リサンプル後は w が均等なので単純平均に一致。
        pred[i] = float(np.dot(w, tvt_now))
        qs = np.percentile(tvt_now, [5, 25, 50, 75, 95])
        p05[i], p25[i], p50[i], p75[i], p95[i] = qs
        gr_exp[i] = float(np.interp(pred[i], tw_tvt, tw_gr))

        if i in snap_steps:
            snaps.append(dict(
                step=i, md=float(md_v[i]), z=float(z_v[i]),
                gr_obs=float(gr_v[i]), gr_obs_raw=float(gr_raw[i]),
                tvt_particles=tvt_now.copy(), weight=w.copy(),
                pred=pred[i], gr_exp=gr_exp[i],
                tvt_true=(float(tvt_true[i]) if tvt_true is not None else None),
                resampled=bool(resampled[i]), neff=float(ne),
            ))

        prev_MD = md_v[i]   # ★前進(これが無いと dm_step が増大し pos が発散する)

    return {
        **base, "empty": False, "gs": gs, "ir": ir, "n_particles": N, "seed": seed,
        "ev_md": md_v, "ev_z": z_v, "ev_gr": gr_v, "ev_gr_raw": gr_raw,
        "tvt_true": tvt_true, "pred": pred,
        "p05": p05, "p25": p25, "p50": p50, "p75": p75, "p95": p95,
        "gr_exp": gr_exp, "neff": neff, "resampled": resampled,
        "snaps": snaps, "ev_index": ev.index.values,
        "ps_tvt": last_tvt, "ps_md": last_MD,
        "known_md": kn["MD"].values.astype(float),
        "known_tvt": kn["TVT_input"].values.astype(float),
    }


def pf_ensemble_run(hw, tw, n_particles=300, n_seeds=16, scale=5.0):
    """尤度加重アンサンブル。各seedの全長予測・対数尤度・最終重みを返す(可視化用)。"""
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    if n == 0:
        return dict(empty=True)

    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    md_v = ev["MD"].values.astype(float)
    z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index] if "TVT" in hw.columns else None

    preds, liks = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        N = n_particles
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N)
        w = np.ones(N) / N
        out = np.empty(n)
        ll = 0.0
        prev_MD = last_MD
        for i in range(n):
            dm_step = max(md_v[i] - prev_MD, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dm_step + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
            pos = tvt_p + z_v[i]
            eg = np.interp(tvt_p, tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
            lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.0)), 1e-300)
            avg_lk = float((w * lk).sum())
            ll += np.log(max(avg_lk, 1e-300))
            w = w * lk
            ws = w.sum()
            w = w / ws if ws > 0 else np.ones(N) / N
            if 1.0 / (w**2).sum() < RESAMP * N:
                cum = np.cumsum(w)
                u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N)
                w = np.ones(N) / N
            out[i] = float(np.dot(w, pos - z_v[i]))
            prev_MD = md_v[i]
        preds.append(out); liks.append(ll)

    liks = np.array(liks)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    ensemble = (weights[:, None] * np.stack(preds, 0)).sum(0)
    return dict(empty=False, md=md_v, tvt_true=tvt_true,
                preds=np.stack(preds, 0), liks=liks, weights=weights,
                ensemble=ensemble, n_seeds=n_seeds)


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    e = np.asarray(pred) - np.asarray(true)
    return float(np.sqrt(np.mean(e**2)))

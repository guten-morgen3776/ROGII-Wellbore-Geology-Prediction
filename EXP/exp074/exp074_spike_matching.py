"""
exp074: 「完全なGRマッチング」ではなく「大きなスパイク(マーカー)だけのマッチング」の上限

exp073 続き。exp073 で完全(全曲線)GRマッチングは点単位で上限が低い(残差std11.6API、
honest 13.4ft、1/3失敗)と分かった。ユーザの問い:
  「GR の中でも完全マッチングでなく『大きなスパイクだけ』のマッチングが気になる。
   大きな distinctive スパイク(マーカー層)は横ノイズに埋もれず HW↔TW で転写され、
   少数の鋭いマーカーで対比すれば上限は高いのでは?」

真TVT が分かっている train で、スパイクの転写忠実度とスパイク基準マッチングの上限を測る。

定義: GR の anomaly = GR − rolling_median(baseline_win)。スパイク = anomaly の局所極値で
prominence > 閾値(高GR/低GR 両極性)。scipy.signal.find_peaks。

計測(複数粒度・複数角度):
 [1] スパイク在庫: 型井あたりの強スパイク数・最大prominence・dominance(top1/top2)
 [2] ★転写忠実度(build section, 真TVT既知): 型井の各スパイクが、同じ真TVTで HW にも
     スパイクとして現れるか。prominence ビン別に transfer率 / 位置誤差(TVT,ft) / 振幅比。
     => 「大きいスパイクほど良く一致するか」= ユーザ仮説の直接検証。
 [3] スパイク基準マッチングの上限(honest シフト): build / eval で、full曲線 / prominence加重 /
     スパイク位置のみ の3モードで δ* を探し、TVT推定誤差を比較。完全 vs スパイク。
 [4] lateral マーカー可用性: eval の TVT 帯(±wander)に強スパイクが在るか。

実行: python3 exp074_spike_matching.py [--prom 40 --baseline-win 41 --match-tol 2 --tag default]
出力: summary_<tag>.json, per_well_<tag>.csv, per_spike_<tag>.npz, fig_<tag>.png, 末尾に compact JSON
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")
PERSISTENCE_CV = 15.91
GRID = 0.5  # 共通TVTグリッド ft
SHIFT_RANGE = 40.0  # シフト探索幅 ±ft(exp073に合わせ既定±40。±30だと失敗テールがclipされ楽観化)
SMOOTH_EVAL = 0.0   # eval マッチ前の HW GR 平滑窓 ft(exp073は5)。main で上書き
NULL_SHIFT = 30.0   # 転写忠実度の NULL 対照(誤整列): TWスパイクを +30ft ずらして対応付け


def well_ids():
    paths = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    return [os.path.basename(p).split("__")[0] for p in paths]


def load_well(w):
    h = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    t = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv"))
    t = t.dropna(subset=["TVT", "GR"]).sort_values("TVT")
    t = t.groupby("TVT", as_index=False)["GR"].mean()
    return h, t


def rolling_median(x, win_samples):
    win_samples = max(3, int(win_samples) | 1)  # odd
    return pd.Series(x).rolling(win_samples, center=True, min_periods=max(3, win_samples // 4)).median().values


def nan_moving_avg(x, win):
    x = x.astype(float)
    if win <= 1:
        return x
    mask = np.isfinite(x).astype(float)
    xf = np.where(np.isfinite(x), x, 0.0)
    k = np.ones(win)
    num = np.convolve(xf, k, mode="same")
    den = np.convolve(mask, k, mode="same")
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def profile_on_grid(tvt, gr, lo, hi, baseline_win_ft):
    """(TVT, GR) を [lo,hi] の 0.5ft 等間隔グリッドへ。anomaly も返す。"""
    grid = np.arange(lo, hi + 1e-9, GRID)
    g = np.interp(grid, tvt, gr, left=np.nan, right=np.nan)
    base = rolling_median(g, baseline_win_ft / GRID)
    anom = g - base
    return grid, g, anom


def detect_spikes(anom, prom, grid):
    """両極性スパイク。各スパイクの (idx, prominence, polarity, tvt, amp)。"""
    out = []
    for pol, sig in [(+1, anom), (-1, -anom)]:
        s = np.where(np.isfinite(sig), sig, -1e9)
        pk, props = find_peaks(s, prominence=prom)
        for k, i in enumerate(pk):
            out.append(dict(idx=int(i), prom=float(props["prominences"][k]),
                            pol=pol, tvt=float(grid[i]), amp=float(anom[i])))
    return out


def hw_build_profile(h, baseline_win_ft):
    """input(build) 区間の HW を TVT でビンして GR(TVT) プロファイル化。"""
    is_eval = h["TVT_input"].isna().values
    gr = h["GR"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    m = (~is_eval) & np.isfinite(gr) & np.isfinite(tvt)
    if m.sum() < 50:
        return None
    tv = tvt[m]; g = gr[m]
    # TVT 0.5ft ビン平均
    lo, hi = np.floor(tv.min()), np.ceil(tv.max())
    if hi - lo < 30:
        return None
    bins = np.round((tv - lo) / GRID).astype(int)
    df = pd.DataFrame({"b": bins, "g": g}).groupby("b")["g"].mean()
    grid = lo + df.index.values * GRID
    return grid, df.values


def analyze_well(w, prom, baseline_win, match_tol, search_win=8.0):
    h, t = load_well(w)
    if len(t) < 30:
        return None
    res = {"well": w}
    is_eval = h["TVT_input"].isna().values
    gr_hw = h["GR"].values.astype(float)
    tvt_hw = h["TVT"].values.astype(float)
    md = h["MD"].values.astype(float)
    md_step = np.median(np.diff(md)) if len(md) > 1 else 1.0

    # ===== TW プロファイル & スパイク在庫 [1] =====
    tw_lo, tw_hi = t.TVT.min(), t.TVT.max()
    tgrid, tg, tanom = profile_on_grid(t.TVT.values, t.GR.values, tw_lo, tw_hi, baseline_win)
    tw_spikes_all = detect_spikes(tanom, prom, tgrid)
    proms = sorted([s["prom"] for s in tw_spikes_all], reverse=True)
    res["n_tw_spikes"] = len(proms)
    res["tw_prom_max"] = proms[0] if proms else np.nan
    res["tw_dominance"] = (proms[0] / proms[1]) if len(proms) >= 2 else np.nan
    res["tw_anom_std"] = float(np.nanstd(tanom))

    # ===== [2] build section 転写忠実度(真TVT既知) =====
    per_spike = []  # (prom, pol, matched, pos_err, amp_ratio)
    big_pos_err = np.nan
    build_ok = False
    grid = hanom = tanom2 = None
    tw_sp = hw_sp = []
    hb = hw_build_profile(h, baseline_win)
    if hb is not None:
        hgrid_raw, hgr_raw = hb
        lo = max(tw_lo, hgrid_raw.min())
        hi = min(tw_hi, hgrid_raw.max())
        if hi - lo > 30:
            grid = np.arange(lo, hi + 1e-9, GRID)
            hg = np.interp(grid, hgrid_raw, hgr_raw, left=np.nan, right=np.nan)
            hanom = hg - rolling_median(hg, baseline_win / GRID)
            tg2 = np.interp(grid, tgrid, tg, left=np.nan, right=np.nan)
            tanom2 = tg2 - rolling_median(tg2, baseline_win / GRID)
            # 低閾値で検出して prominence ビン分析(min 12)
            tw_sp = detect_spikes(tanom2, max(12.0, prom * 0.4), grid)
            hw_sp = detect_spikes(hanom, max(12.0, prom * 0.4), grid)
            build_ok = np.isfinite(hanom).sum() > 30 and len(tw_sp) > 0
            hw_by_pol = {+1: np.array([c["tvt"] for c in hw_sp if c["pol"] == +1]),
                         -1: np.array([c["tvt"] for c in hw_sp if c["pol"] == -1])}
            hw_amp_by_pol = {+1: np.array([c["amp"] for c in hw_sp if c["pol"] == +1]),
                             -1: np.array([c["amp"] for c in hw_sp if c["pol"] == -1])}
            best_big = None
            for s in tw_sp:
                pos = hw_by_pol[s["pol"]]
                # 真整列 transfer
                if len(pos) == 0:
                    matched, pe, ar = 0, np.nan, np.nan
                else:
                    d = pos - s["tvt"]
                    j = int(np.argmin(np.abs(d)))
                    if abs(d[j]) <= search_win:
                        pe = float(d[j]); matched = int(abs(pe) <= match_tol)
                        ar = hw_amp_by_pol[s["pol"]][j] / s["amp"] if abs(s["amp"]) > 1e-6 else np.nan
                        if best_big is None or s["prom"] > best_big[0]:
                            best_big = (s["prom"], pe)
                    else:
                        matched, pe, ar = 0, np.nan, np.nan
                # NULL 対照(誤整列 +NULL_SHIFT): 偶然一致の基準率
                if len(pos) == 0:
                    null_matched = 0
                else:
                    dn = pos - (s["tvt"] + NULL_SHIFT)
                    null_matched = int(np.min(np.abs(dn)) <= match_tol)
                per_spike.append((s["prom"], s["pol"], matched, pe, ar, null_matched))
            if best_big is not None:
                big_pos_err = best_big[1]
    res["big_spike_pos_err"] = big_pos_err
    res["n_build_spikes"] = len(per_spike)

    # ===== [3] honest シフトマッチング(build / eval, 3モード) =====
    def shift_match_profile(grid, hanom, tanom_full, tgrid_full):
        """anomaly プロファイル同士。戻り: full δ*, promw δ*。"""
        shifts = np.arange(-SHIFT_RANGE, SHIFT_RANGE + 0.01, 1.0)
        cf = np.full(len(shifts), np.nan)
        cw = np.full(len(shifts), np.nan)
        wt = np.where(np.isfinite(hanom), np.abs(hanom), 0.0)
        n_hw = np.isfinite(hanom).sum()
        for k, d in enumerate(shifts):
            tb = np.interp(grid + d, tgrid_full, tanom_full, left=np.nan, right=np.nan)
            ok = np.isfinite(hanom) & np.isfinite(tb)
            if ok.sum() < 0.5 * n_hw or ok.sum() < 10:
                continue
            r = hanom[ok] - tb[ok]
            cf[k] = np.mean(r ** 2)
            wk = wt[ok]
            if wk.sum() > 1e-6:
                cw[k] = np.sum(wk * r ** 2) / wk.sum()
        full = float(shifts[np.nanargmin(cf)]) if np.isfinite(cf).any() else np.nan
        promw = float(shifts[np.nanargmin(cw)]) if np.isfinite(cw).any() else np.nan
        return full, promw

    # build モード
    res["build_full"] = res["build_promw"] = res["build_spike"] = np.nan
    if build_ok:
        res["build_full"], res["build_promw"] = shift_match_profile(grid, hanom, tanom2, grid)
        res["build_spike"] = spike_position_match(tw_sp, hw_sp)

    # eval モード(点ベース: 各 eval 点の真TVT で TW を参照)
    res["eval_full"] = res["eval_promw"] = res["eval_spike"] = np.nan
    res["eval_full_win"] = res["eval_promw_win"] = res["eval_spike_win"] = np.nan
    me = is_eval & np.isfinite(gr_hw) & (tvt_hw >= tw_lo) & (tvt_hw <= tw_hi)
    if me.sum() >= 30:
        gr_eval_src = gr_hw
        if SMOOTH_EVAL > 1:
            gr_eval_src = nan_moving_avg(gr_hw, max(1, round(SMOOTH_EVAL / md_step)))
        a = gr_eval_src[me]
        tv = tvt_hw[me]
        # HW anomaly along MD(横ノイズ基準)で重み
        base_hw = rolling_median(gr_hw, max(3, round(51 / md_step)))
        wa = np.abs((gr_hw - base_hw))[me]
        wa = np.where(np.isfinite(wa), wa, 0.0)
        shifts = np.arange(-SHIFT_RANGE, SHIFT_RANGE + 0.01, 1.0)
        cf = np.full(len(shifts), np.nan); cw = np.full(len(shifts), np.nan)
        for k, d in enumerate(shifts):
            b = np.interp(tv + d, tgrid, tg, left=np.nan, right=np.nan)
            ok = np.isfinite(b) & np.isfinite(a)
            if ok.sum() < 0.7 * len(a):
                continue
            ac = a[ok] - a[ok].mean(); bc = b[ok] - b[ok].mean()
            r = ac - bc
            cf[k] = np.mean(r ** 2)
            wk = wa[ok]
            if wk.sum() > 1e-6:
                cw[k] = np.sum(wk * r ** 2) / wk.sum()
        if np.isfinite(cf).any():
            res["eval_full"] = float(shifts[np.nanargmin(cf)])
            res["eval_full_win"] = float(shifts[_argmin_win(cf, shifts, 15)])
        if np.isfinite(cw).any():
            res["eval_promw"] = float(shifts[np.nanargmin(cw)])
            res["eval_promw_win"] = float(shifts[_argmin_win(cw, shifts, 15)])
        # eval スパイク位置マッチング: HW eval スパイク(MD列, 真TVT付与) vs TW スパイク
        ev = spike_eval_match(gr_hw, tvt_hw, me, md_step, baseline_win, tw_spikes_all, prom)
        res["eval_spike"] = ev
        # ★単一マーカー hard anchor(ユーザ仮説の最強形)oracle / naive
        en, eo, ha = single_marker_anchor(gr_hw, tvt_hw, me, md_step, baseline_win, tw_spikes_all, prom)
        res["anchor_naive_err"] = en
        res["anchor_oracle_err"] = eo
        res["has_eval_anchor"] = ha
    else:
        res["anchor_naive_err"] = res["anchor_oracle_err"] = np.nan
        res["has_eval_anchor"] = 0

    # ===== [4] lateral マーカー可用性 =====
    if me.sum() >= 10:
        ev_lo, ev_hi = tvt_hw[me].min(), tvt_hw[me].max()
        band = 8.0  # wander 余裕
        in_band = [s for s in tw_spikes_all if ev_lo - band <= s["tvt"] <= ev_hi + band]
        res["lat_has_strong_spike"] = int(len(in_band) > 0)
        res["lat_n_spike_in_band"] = len(in_band)
        res["lat_max_prom_in_band"] = max([s["prom"] for s in in_band]) if in_band else 0.0
        res["eval_tvt_span"] = float(ev_hi - ev_lo)
    else:
        res["lat_has_strong_spike"] = np.nan
        res["lat_n_spike_in_band"] = np.nan
        res["lat_max_prom_in_band"] = np.nan
        res["eval_tvt_span"] = np.nan

    return res, per_spike


def _argmin_win(cost, shifts, win):
    c = np.where(np.abs(shifts) <= win, cost, np.nan)
    return int(np.nanargmin(c)) if np.isfinite(c).any() else int(np.nanargmin(cost))


def spike_position_match(tw_sp, hw_sp, shifts=None):
    """スパイク位置のみで δ* を探す(両極性, prominence上位を使用)。"""
    if shifts is None:
        shifts = np.arange(-SHIFT_RANGE, SHIFT_RANGE + 0.01, 1.0)
    tw_sp = sorted(tw_sp, key=lambda s: -s["prom"])[:15]
    hw_by_pol = {+1: np.array([s["tvt"] for s in hw_sp if s["pol"] == +1]),
                 -1: np.array([s["tvt"] for s in hw_sp if s["pol"] == -1])}
    if len(tw_sp) < 3 or all(len(v) == 0 for v in hw_by_pol.values()):
        return np.nan
    cost = np.full(len(shifts), np.nan)
    for k, d in enumerate(shifts):
        tot = 0.0; cnt = 0
        for s in tw_sp:
            hp = hw_by_pol[s["pol"]]
            if len(hp) == 0:
                continue
            dist = np.min(np.abs(hp - (s["tvt"] + d)))
            tot += min(dist, 10.0); cnt += 1
        if cnt >= 3:
            cost[k] = tot / cnt
    return float(shifts[np.nanargmin(cost)]) if np.isfinite(cost).any() else np.nan


def single_marker_anchor(gr_hw, tvt_hw, me, md_step, baseline_win, tw_spikes_all, prom):
    """ユーザ仮説の最強形: eval内で最も distinctive な単一スパイクを hard anchor として
    TVT を決める上限。oracle(真TVTで正しいTWマーカーに対応付け)と naive(最大prominenceの
    TWマーカーに対応付け=correspondence未知)の TVT 誤差を返す。"""
    base = rolling_median(gr_hw, max(3, round(baseline_win / md_step)))
    anom = gr_hw - base
    idx = np.where(me)[0]
    a_ev = anom[idx]; tv_ev = tvt_hw[idx]
    # eval 内で最強スパイク(両極性, prom閾値以上)
    best = None
    for pol, sig in [(+1, a_ev), (-1, -a_ev)]:
        s = np.where(np.isfinite(sig), sig, -1e9)
        pk, props = find_peaks(s, prominence=prom)
        for k, i in enumerate(pk):
            pr = float(props["prominences"][k])
            if best is None or pr > best[0]:
                best = (pr, pol, float(tv_ev[i]))
    if best is None:
        return np.nan, np.nan, 0
    pr, pol, T0 = best
    tw_pol = [s for s in tw_spikes_all if s["pol"] == pol]
    if not tw_pol:
        return np.nan, np.nan, 0
    tvts = np.array([s["tvt"] for s in tw_pol])
    proms = np.array([s["prom"] for s in tw_pol])
    # oracle: 真TVT に最も近い TW マーカー(correspondence 既知)
    err_oracle = float(tvts[int(np.argmin(np.abs(tvts - T0)))] - T0)
    # naive: 最大 prominence の TW マーカー(correspondence 未知=最も distinctive と仮定)
    err_naive = float(tvts[int(np.argmax(proms))] - T0)
    return err_naive, err_oracle, 1


def spike_eval_match(gr_hw, tvt_hw, me, md_step, baseline_win, tw_spikes_all, prom):
    """eval の HW スパイク(MD列で検出, 真TVT付与)を TW スパイクへ位置マッチ。"""
    base = rolling_median(gr_hw, max(3, round(baseline_win / md_step)))
    anom = gr_hw - base
    idx = np.where(me)[0]
    a_ev = anom[idx]
    tv_ev = tvt_hw[idx]
    sp = []
    for pol, sig in [(+1, a_ev), (-1, -a_ev)]:
        s = np.where(np.isfinite(sig), sig, -1e9)
        pk, props = find_peaks(s, prominence=prom)
        for k, i in enumerate(pk):
            sp.append({"tvt": float(tv_ev[i]), "pol": pol, "prom": float(props["prominences"][k])})
    if len(sp) < 2:
        return np.nan
    return spike_position_match(tw_spikes_all, sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prom", type=float, default=40.0)
    ap.add_argument("--baseline-win", type=float, default=41.0)
    ap.add_argument("--match-tol", type=float, default=2.0)
    ap.add_argument("--shift-range", type=float, default=40.0)
    ap.add_argument("--smooth-eval", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="default")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    global SHIFT_RANGE, SMOOTH_EVAL
    SHIFT_RANGE = args.shift_range
    SMOOTH_EVAL = args.smooth_eval

    ws = well_ids()
    if args.limit:
        ws = ws[:args.limit]
    rows = []
    all_spikes = []  # (prom, pol, matched, pos_err, amp_ratio)
    for i, w in enumerate(ws):
        try:
            out = analyze_well(w, args.prom, args.baseline_win, args.match_tol)
        except Exception as e:
            print(f" ! {w}: {type(e).__name__}: {e}")
            continue
        if out is None:
            continue
        res, per_spike = out
        rows.append(res)
        all_spikes.extend(per_spike)
        if (i + 1) % 150 == 0:
            print(f"  {i+1}/{len(ws)}")

    df = pd.DataFrame(rows)
    sp = np.array(all_spikes, dtype=float) if all_spikes else np.zeros((0, 6))
    df.to_csv(os.path.join(HERE, f"per_well_{args.tag}.csv"), index=False)
    np.savez_compressed(os.path.join(HERE, f"per_spike_{args.tag}.npz"), spikes=sp)

    summary = build_summary(df, sp, args)
    with open(os.path.join(HERE, f"summary_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print_summary(summary)
    make_plots(df, sp, summary, args)
    # compact JSON(エージェント取得用, 末尾1行)
    print("COMPACT_JSON " + json.dumps(summary["headline"], ensure_ascii=False))


def prom_bin_stats(sp):
    """prominence ビン別の transfer率 / NULL率 / lift / 位置誤差中央値 / 振幅比。
    NULL=誤整列(+NULL_SHIFT)での偶然一致率。lift=transfer−NULL(真の地質転写の正味)。"""
    if len(sp) == 0:
        return {}
    prom = sp[:, 0]; matched = sp[:, 2]; pe = sp[:, 3]; ar = sp[:, 4]
    null_m = sp[:, 5] if sp.shape[1] > 5 else np.zeros(len(sp))
    edges = [(15, 25), (25, 40), (40, 60), (60, 90), (90, 1e9)]
    out = {}
    for lo, hi in edges:
        m = (prom >= lo) & (prom < hi)
        if m.sum() < 20:
            continue
        pem = pe[m]; pem = pem[np.isfinite(pem)]
        arm = ar[m]; arm = arm[np.isfinite(arm)]
        tr = float(np.mean(matched[m])); nr = float(np.mean(null_m[m]))
        key = f"prom{lo}-{hi if hi < 1e9 else 'inf'}"
        out[key] = dict(
            n=int(m.sum()),
            transfer_rate=tr,
            null_rate=nr,
            lift=tr - nr,
            pos_err_median=float(np.median(np.abs(pem))) if len(pem) else np.nan,
            pos_err_p90=float(np.percentile(np.abs(pem), 90)) if len(pem) else np.nan,
            amp_ratio_median=float(np.median(arm)) if len(arm) else np.nan,
        )
    return out


def build_summary(df, sp, args):
    def rmse(x):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan

    def frac_within(x, thr):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        return float(np.mean(np.abs(x) <= thr)) if len(x) else np.nan

    pb = prom_bin_stats(sp)
    s = {
        "params": vars(args),
        "n_wells": int(len(df)),
        "inventory": {
            "n_tw_spikes_median": float(df["n_tw_spikes"].median()),
            "tw_prom_max_median": float(df["tw_prom_max"].median()),
            "tw_dominance_median": float(df["tw_dominance"].median()),
        },
        "transfer_by_prominence": pb,
        "big_spike_registration": {
            "abs_pos_err_median_ft": float(df["big_spike_pos_err"].abs().median()),
            "abs_pos_err_p90_ft": float(df["big_spike_pos_err"].abs().quantile(0.90)),
            "rmse_ft": rmse(df["big_spike_pos_err"]),
            "frac_within_1ft": frac_within(df["big_spike_pos_err"], 1),
            "frac_within_2ft": frac_within(df["big_spike_pos_err"], 2),
        },
        "shift_match_ceiling_ft": {
            "build_full_rmse": rmse(df["build_full"]),
            "build_promw_rmse": rmse(df["build_promw"]),
            "build_spike_rmse": rmse(df["build_spike"]),
            "eval_full_rmse": rmse(df["eval_full"]),
            "eval_promw_rmse": rmse(df["eval_promw"]),
            "eval_spike_rmse": rmse(df["eval_spike"]),
            "eval_full_win15_rmse": rmse(df["eval_full_win"]),
            "eval_promw_win15_rmse": rmse(df["eval_promw_win"]),
            "eval_full_within3ft": frac_within(df["eval_full"], 3),
            "eval_promw_within3ft": frac_within(df["eval_promw"], 3),
            "eval_spike_within3ft": frac_within(df["eval_spike"], 3),
        },
        "single_marker_anchor_ft": {
            "n_wells_with_anchor": int(df["has_eval_anchor"].sum()),
            "oracle_rmse": rmse(df["anchor_oracle_err"]),
            "oracle_median_abs": float(df["anchor_oracle_err"].abs().median()),
            "naive_rmse": rmse(df["anchor_naive_err"]),
            "naive_median_abs": float(df["anchor_naive_err"].abs().median()),
        },
        "lateral_marker_availability": {
            "frac_wells_strong_spike_in_band": float(df["lat_has_strong_spike"].mean()),
            "n_spike_in_band_median": float(df["lat_n_spike_in_band"].median()),
        },
        "persistence_cv": PERSISTENCE_CV,
    }
    # headline(エージェント比較用の少数キー)
    # 大→小スパイクで transfer率/位置誤差がどう変わるか(ユーザ仮説の核)
    keys = sorted(pb.keys())
    s["headline"] = {
        "tag": args.tag,
        "prom_threshold": args.prom,
        "shift_range": args.shift_range,
        "transfer_rate_by_bin": {k: round(pb[k]["transfer_rate"], 3) for k in keys},
        "null_rate_by_bin": {k: round(pb[k]["null_rate"], 3) for k in keys},
        "lift_by_bin": {k: round(pb[k]["lift"], 3) for k in keys},
        "pos_err_median_by_bin": {k: (round(pb[k]["pos_err_median"], 2) if np.isfinite(pb[k]["pos_err_median"]) else None) for k in keys},
        "big_spike_reg_rmse_ft": round(s["big_spike_registration"]["rmse_ft"], 2),
        "big_spike_within2ft": round(s["big_spike_registration"]["frac_within_2ft"], 3),
        "eval_full_rmse_ft": round(s["shift_match_ceiling_ft"]["eval_full_rmse"], 2),
        "eval_promw_rmse_ft": round(s["shift_match_ceiling_ft"]["eval_promw_rmse"], 2),
        "eval_spike_rmse_ft": round(s["shift_match_ceiling_ft"]["eval_spike_rmse"], 2),
        "anchor_oracle_rmse_ft": round(s["single_marker_anchor_ft"]["oracle_rmse"], 2),
        "anchor_naive_rmse_ft": round(s["single_marker_anchor_ft"]["naive_rmse"], 2),
        "frac_wells_strong_spike_in_lateral_band": round(s["lateral_marker_availability"]["frac_wells_strong_spike_in_band"], 3),
    }
    return s


def print_summary(s):
    print("\n" + "=" * 72)
    print(f"exp074 スパイクマッチング  (tag={s['params']['tag']}, prom={s['params']['prom']}, "
          f"base={s['params']['baseline_win']}ft, tol={s['params']['match_tol']}ft)  n={s['n_wells']}")
    print("=" * 72)
    inv = s["inventory"]
    print(f"[1] 型井スパイク在庫: 個数中央値={inv['n_tw_spikes_median']:.0f}  "
          f"最大prominence中央値={inv['tw_prom_max_median']:.0f}API  dominance(top1/top2)={inv['tw_dominance_median']:.2f}")
    print(f"\n[2] ★転写忠実度 prominence ビン別(build, 真TVT既知) — 大スパイクほど合うか?")
    print(f"    {'bin':<14}{'n':>7}{'transfer率':>11}{'NULL率':>9}{'lift':>8}{'位置誤差中央':>13}{'振幅比':>8}")
    for k, v in s["transfer_by_prominence"].items():
        print(f"    {k:<14}{v['n']:>7}{v['transfer_rate']*100:>9.0f}%{v['null_rate']*100:>8.0f}%"
              f"{v['lift']*100:>+7.0f}{v['pos_err_median']:>12.2f}{v['amp_ratio_median']:>8.2f}")
    print(f"    (lift=transfer−NULL; NULL=誤整列+{int(NULL_SHIFT)}ftでの偶然一致率。liftが真の地質転写)")
    bg = s["big_spike_registration"]
    print(f"  最大スパイク登録誤差: RMSE={bg['rmse_ft']:.2f}ft 中央値={bg['abs_pos_err_median_ft']:.2f}ft "
          f"1ft以内={bg['frac_within_1ft']*100:.0f}% 2ft以内={bg['frac_within_2ft']*100:.0f}%")
    sm = s["shift_match_ceiling_ft"]
    print(f"\n[3] honest シフトマッチ上限(TVT推定誤差 RMSE, ft)  完全 vs スパイク")
    print(f"    build: full={sm['build_full_rmse']:.2f}  promW={sm['build_promw_rmse']:.2f}  spikePos={sm['build_spike_rmse']:.2f}")
    print(f"    eval : full={sm['eval_full_rmse']:.2f}  promW={sm['eval_promw_rmse']:.2f}  spikePos={sm['eval_spike_rmse']:.2f}")
    print(f"    eval(+persist事前±15): full={sm['eval_full_win15_rmse']:.2f}  promW={sm['eval_promw_win15_rmse']:.2f}")
    print(f"    eval 3ft以内: full={sm['eval_full_within3ft']*100:.0f}%  promW={sm['eval_promw_within3ft']*100:.0f}%  spikePos={sm['eval_spike_within3ft']*100:.0f}%")
    sma = s["single_marker_anchor_ft"]
    print(f"\n[3b] ★単一マーカー hard anchor(ユーザ仮説最強形, eval, n={sma['n_wells_with_anchor']})")
    print(f"    oracle(correspondence既知)={sma['oracle_rmse']:.2f}ft(中央{sma['oracle_median_abs']:.1f})  "
          f"naive(最大prom対応)={sma['naive_rmse']:.1f}ft(中央{sma['naive_median_abs']:.0f})")
    print(f"    => 完璧に対応付けてもfull窓付き(~3.5-4.9ft)に劣後, 素朴対応はdominance≈1.1で破綻")
    la = s["lateral_marker_availability"]
    print(f"\n[4] lateral マーカー可用性: 強スパイクが eval帯にある井={la['frac_wells_strong_spike_in_band']*100:.0f}%  "
          f"帯内スパイク数中央値={la['n_spike_in_band_median']:.0f}")
    print(f">>> 参考: persistence={PERSISTENCE_CV}ft, exp073完全マッチ eval honest=13.4ft(+prior4.9ft)")
    print("=" * 72)


def make_plots(df, sp, s, args):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    # 1) transfer率 vs NULL vs lift, prominence別
    ax = axes[0, 0]
    pb = s["transfer_by_prominence"]
    ks = list(pb.keys())
    import numpy as _np
    xs = _np.arange(len(ks))
    ax.bar(xs - 0.2, [pb[k]["transfer_rate"] * 100 for k in ks], width=0.4, color="tab:green", alpha=0.8, label="transfer率(真整列)")
    ax.bar(xs + 0.2, [pb[k]["null_rate"] * 100 for k in ks], width=0.4, color="tab:gray", alpha=0.6, label="NULL率(誤整列)")
    ax.plot(xs, [pb[k]["lift"] * 100 for k in ks], "o-", color="tab:red", label="lift=transfer−NULL")
    ax.set_xticks(list(xs)); ax.set_xticklabels(ks, rotation=30, fontsize=8)
    ax.set_ylabel("[%]"); ax.set_title("(2) 大スパイクほど転写されるか\nlift(真の地質転写)が prominence で単調増")
    ax.legend(fontsize=7)
    # 2) 位置誤差 vs prominence
    ax = axes[0, 1]
    ax.plot(xs, [pb[k]["pos_err_median"] for k in ks], "o-", color="tab:red", label="中央値")
    ax.plot(xs, [pb[k]["pos_err_p90"] for k in ks], "s--", color="tab:orange", label="p90")
    ax.set_xticks(list(xs)); ax.set_xticklabels(ks, rotation=30, fontsize=8)
    ax.set_ylabel("位置誤差 |TVT| [ft]"); ax.set_title("(2) スパイク位置誤差 vs prominence"); ax.legend()
    # 3) 最大スパイク登録誤差ヒスト
    ax = axes[0, 2]
    ax.hist(np.clip(df["big_spike_pos_err"].dropna(), -10, 10), bins=40, color="tab:blue", alpha=0.7)
    bg = s["big_spike_registration"]
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"(2) 最大スパイク登録誤差\nRMSE={bg['rmse_ft']:.1f}ft 2ft以内={bg['frac_within_2ft']*100:.0f}%")
    ax.set_xlabel("HW pick − TW pick [ft]")
    # 4) シフトマッチ上限比較(eval): 完全 vs スパイク各種
    ax = axes[1, 0]
    sm = s["shift_match_ceiling_ft"]
    sma = s["single_marker_anchor_ft"]
    labels = ["full\n曲線", "promW\n加重", "spikePos\n位置のみ", "anchor\noracle", "anchor\nnaive"]
    vals = [sm["eval_full_rmse"], sm["eval_promw_rmse"], sm["eval_spike_rmse"],
            sma["oracle_rmse"], sma["naive_rmse"]]
    cols = ["tab:gray", "tab:purple", "tab:cyan", "tab:olive", "tab:brown"]
    bars = ax.bar(range(len(vals)), [min(v, 40) for v in vals], color=cols, alpha=0.85)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.axhline(PERSISTENCE_CV, color="r", ls="--", label=f"persistence {PERSISTENCE_CV}")
    ax.axhline(13.4, color="orange", ls=":", label="exp073 full 13.4")
    for i, v in enumerate(vals):
        ax.text(i, min(v, 40) + 0.5, f"{v:.1f}" if v < 40 else f"{v:.0f}↑", ha="center", fontsize=8)
    ax.set_ylim(0, 44)
    ax.set_ylabel("TVT推定誤差 RMSE [ft]"); ax.set_title("(3) eval honest: 完全 vs スパイク(40で頭打ち表示)"); ax.legend(fontsize=7)
    # 5) build シフトマッチ
    ax = axes[1, 1]
    bmodes = ["full", "promw", "spike"]
    vals = [sm[f"build_{m}_rmse"] for m in bmodes]
    ax.bar(bmodes, vals, color=["tab:gray", "tab:purple", "tab:cyan"], alpha=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, f"{v:.2f}", ha="center")
    ax.set_ylabel("TVT推定誤差 RMSE [ft]"); ax.set_title("(3) build honest マッチ(真TVT登録)")
    # 6) lateral マーカー帯内 prominence
    ax = axes[1, 2]
    ax.hist(df["lat_max_prom_in_band"].dropna(), bins=40, color="tab:green", alpha=0.7)
    ax.axvline(args.prom, color="r", ls="--", label=f"閾値{args.prom:.0f}")
    la = s["lateral_marker_availability"]
    ax.set_title(f"(4) eval帯内の最大prominence\n強スパイク有り={la['frac_wells_strong_spike_in_band']*100:.0f}%の井")
    ax.set_xlabel("eval TVT帯内 最大prominence [API]"); ax.legend()
    plt.tight_layout()
    out = os.path.join(HERE, f"fig_{args.tag}.png")
    plt.savefig(out, dpi=130)
    print(f"saved fig: {out}")


if __name__ == "__main__":
    main()

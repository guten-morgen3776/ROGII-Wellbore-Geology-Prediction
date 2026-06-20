"""
exp094 — lb7295 公開NB の後処理を **Δ空間**(delta = TVT - last_known)で再実装し、
exp075 blend の honest OOF 出力に適用する自己完結モジュール。

入力はすべて per-point の Δ(評価点のみ・well 連続・well 内 MD 昇順)で与える前提:
  blend  : exp075 blend の予測Δ            (= 0.85*d41 + 0.15*sub75)
  target : 真のΔ (= TVT_true - last_known)
  well   : well id 配列 (連続ブロック)
  md_since : MD - PS_MD (>0, well 内で単調増加 ≒ 0..(end-ps))
  z      : 評価点 Z
  dz     : z_eval - z_PS  (well 内で anchor 復元に使用)
  last_known_tvt : PS点の TVT_input (well 内一定)

依存: numpy / scipy / pandas のみ。leak なし(target は評価にのみ使用、後処理判断には不使用)。
"""
import numpy as np
from scipy.signal import savgol_filter


# ---------------------------------------------------------------- well 境界
def well_bounds(well):
    """連続 well ブロックの (start, stop) リストを返す。"""
    wa = np.asarray(well)
    bounds = []
    start = 0
    for i in range(1, len(wa) + 1):
        if i == len(wa) or wa[i] != wa[start]:
            bounds.append((start, i))
            start = i
    return bounds


# ---------------------------------------------------------------- ① SavGol
def savgol_blend(blend, well, win=17, poly=3):
    """well 別に Savitzky-Golay 平滑(cell13 sg_smooth / cell32 と同一防御)。
    savgol は次数<=poly の多項式を保存するので、Δ空間で直接かけてよい
    (= savgol(last+delta) - last と厳密一致)。"""
    out = np.asarray(blend, float).copy()
    for s, e in well_bounds(well):
        v = out[s:e]
        n = len(v)
        wl = min(win, n)
        if wl % 2 == 0:
            wl -= 1
        if wl >= poly + 2:
            out[s:e] = savgol_filter(v, wl, poly)
    return out


# ---------------------------------------------------------------- ② projection
def _robfit(s, y, deg=4, iters=4):
    """cell20 _robfit: IRLS(Cauchy 重み)で robust 多項式。s は正規化済 [0,1] を想定。"""
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(iters):
        r = y - np.polyval(c, s)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
        c = np.polyfit(s, y, deg, w=w)
    return np.polyval(c, s)


def projection(blend, well, md_since, dz, deg=4, raw_w=0.25, iters=4):
    """cell20 の robust 低次射影を Δ空間で。
    dU = (tvt+Z) - anchor = blend + dz を s=md_since/max に対し robust polyfit(deg)。
    delta_fit = fit - dz、final = raw_w*blend + (1-raw_w)*delta_fit。
    非有限/点不足の well は raw 維持。"""
    out = np.asarray(blend, float).copy()
    md_since = np.asarray(md_since, float)
    dz = np.asarray(dz, float)
    for s0, e0 in well_bounds(well):
        n = e0 - s0
        if n < deg + 2:
            continue
        ms = md_since[s0:e0]
        denom = ms.max()
        if not np.isfinite(denom) or denom <= 0:
            continue
        s = ms / denom
        dU = out[s0:e0] + dz[s0:e0]
        fit = _robfit(s, dU, deg=deg, iters=iters)
        delta_fit = fit - dz[s0:e0]
        cand = raw_w * out[s0:e0] + (1.0 - raw_w) * delta_fit
        if np.all(np.isfinite(cand)):
            out[s0:e0] = cand
    return out


# ---------------------------------------------------------------- ③ apply_pp 再適用
def applypp_redamp(blend, md_since, alpha=1.0, tau=None):
    """blend(=既に apply_pp 済)に対する追加の global re-damp/re-scale。
    tau=None なら warmup なし(単純 alpha スケール)。"""
    d = np.asarray(blend, float).copy()
    if tau is not None and tau > 1e-6:
        d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha


# ---------------------------------------------------------------- ④ Gold prefix-cal (honest)
# 元 cell38 の "可視prefixバックテストで井別採否" の枠組みを leak-free に再実装。
# - 候補は poly(可視prefixの u=tvt+z をロバスト外挿)のみ(contact/surface=リーク/近傍楽観は除外)。
# - default tracker は persistence(cut点値を横引き)= honest な普遍ベースライン
#   (元NBの selector-PF は blend を prefix で再実行できないため persistence を採用; README 参照)。
GOLD_PROFILES = {
    "conservative": dict(min_gain=1.00, max_best=9.0, min_consistency=0.67, base=0.06,
                         gain_scale=0.12, margin_scale=0.04, quality_bonus=0.02, cap=0.22,
                         clip_base=8.0, clip_gain=3.0, clip_max=18.0, delta_soft=22.0, p95_hard=55.0),
    "balanced": dict(min_gain=0.55, max_best=12.0, min_consistency=0.50, base=0.08,
                     gain_scale=0.20, margin_scale=0.06, quality_bonus=0.04, cap=0.36,
                     clip_base=10.0, clip_gain=4.5, clip_max=28.0, delta_soft=30.0, p95_hard=75.0),
    "aggressive": dict(min_gain=0.25, max_best=15.0, min_consistency=0.34, base=0.12,
                       gain_scale=0.32, margin_scale=0.10, quality_bonus=0.06, cap=0.56,
                       clip_base=14.0, clip_gain=7.0, clip_max=45.0, delta_soft=42.0, p95_hard=110.0),
}
CUT_FRACS = (0.55, 0.70, 0.84)
POLY_TAILS = (80, 160, 320, 640, 10 ** 9)
POLY_DEGS = (1, 2, 3)


def _robust_poly_predict(x_known, y_known, x_all, deg):
    """cell38 _gold_robust_poly_predict: 内部で x を正規化し IRLS 5 反復(2.5*sc)で外挿。"""
    x_known = np.asarray(x_known, float)
    y_known = np.asarray(y_known, float)
    x_all = np.asarray(x_all, float)
    m = np.isfinite(x_known) & np.isfinite(y_known)
    x_known = x_known[m]
    y_known = y_known[m]
    if len(x_known) < 3:
        fill = float(np.nanmedian(y_known)) if len(y_known) else 0.0
        return np.full_like(x_all, fill, dtype=float)
    deg = int(min(max(1, deg), len(x_known) - 1))
    x0 = float(x_known[0])
    xs = float(np.nanmax(x_known) - np.nanmin(x_known))
    if (not np.isfinite(xs)) or xs < 1e-6:
        xs = 1.0
    xk = (x_known - x0) / xs
    xa = (x_all - x0) / xs
    try:
        coef = np.polyfit(xk, y_known, deg)
        for _ in range(5):
            fit = np.polyval(coef, xk)
            res = y_known - fit
            sc = 1.4826 * float(np.nanmedian(np.abs(res - np.nanmedian(res)))) + 1e-6
            w = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
            coef = np.polyfit(xk, y_known, deg, w=w)
        return np.polyval(coef, xa).astype(float)
    except Exception:
        return np.full_like(x_all, float(np.nanmedian(y_known)), dtype=float)


def _rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() == 0:
        return float("inf")
    d = a[m] - b[m]
    return float(np.sqrt(np.mean(d * d)))


def _poly_candidates(cm, cz, ct, target_md):
    """既知 prefix (cm=MD, cz=Z, ct=TVT) から u=tvt+z をロバスト外挿 → target_md での TVT 候補。"""
    out = {}
    u = ct + cz
    n = len(cm)
    for tail in POLY_TAILS:
        lo = max(0, n - int(tail))
        if (n - lo) < 30:
            continue
        tag = "all" if tail >= 10 ** 9 else f"tail{tail}"
        for deg in POLY_DEGS:
            if (n - lo) < deg + 12:
                continue
            uhat = _robust_poly_predict(cm[lo:], u[lo:], target_md, deg)
            out[f"poly_deg{deg}_{tag}"] = uhat  # u 空間 (= tvt+z); 呼出側で -z
    return out


def gold_honest_well(known_md, known_z, known_tvt, eval_md, eval_z,
                     blend_delta, last_known_tvt, profile="conservative"):
    """1 well の Gold honest 後処理。blend_delta(評価点Δ)→ final Δ と info を返す。"""
    P = GOLD_PROFILES[profile]
    info = dict(status="kept", alpha=0.0, gain=np.nan, consistency=np.nan, best=np.nan, best_name="")
    n_known = len(known_md)
    if n_known < 140:
        info["status"] = "skip_short_prefix"
        return blend_delta.copy(), info

    # ---- 各 cut で holdout backtest ----
    scores = {}
    cut_rows = []
    for frac in CUT_FRACS:
        cut_pos = int(round(n_known * frac))
        cut_pos = max(50, min(cut_pos, n_known - 35))
        if cut_pos <= 0 or cut_pos >= n_known:
            continue
        h_md = known_md[cut_pos:]
        h_tvt = known_tvt[cut_pos:]
        h_z = known_z[cut_pos:]
        if len(h_md) < 35:
            continue
        cands = _poly_candidates(known_md[:cut_pos], known_z[:cut_pos], known_tvt[:cut_pos], h_md)
        pers = float(known_tvt[cut_pos - 1])          # default = persistence(cut点値)
        default_rmse = _rmse(np.full_like(h_tvt, pers), h_tvt)
        local = []
        for nm, uhat in cands.items():
            pred = uhat - h_z
            e = _rmse(pred, h_tvt)
            if np.isfinite(e):
                scores.setdefault(nm, []).append(e)
                local.append((e, nm))
        local.sort()
        row = dict(frac=frac, default_rmse=default_rmse)
        if local:
            row["best_rmse"] = local[0][0]
        cut_rows.append(row)

    if not scores:
        info["status"] = "skip_no_scores"
        return blend_delta.copy(), info

    agg = {nm: float(np.median(v) + 0.10 * np.std(v)) for nm, v in scores.items()}
    ordered = sorted((v, k) for k, v in agg.items() if np.isfinite(v))
    if not ordered:
        info["status"] = "skip_nonfinite"
        return blend_delta.copy(), info
    best_score, best_name = ordered[0]
    second_score = ordered[1][0] if len(ordered) > 1 else best_score
    default_score = float(np.median([r["default_rmse"] for r in cut_rows
                                     if np.isfinite(r.get("default_rmse", np.nan))]))
    gain = default_score - best_score
    margin = second_score - best_score
    comparable = [r for r in cut_rows if "best_rmse" in r and np.isfinite(r["default_rmse"])]
    if comparable:
        consistency = float(np.mean([1.0 if r["best_rmse"] <= r["default_rmse"] - 0.25 else 0.0
                                     for r in comparable]))
    else:
        consistency = 0.0
    info.update(gain=gain, consistency=consistency, best=best_score, best_name=best_name)

    # ---- alpha ゲート(_gold_alpha) ----
    if (not np.isfinite(best_score)) or best_score > P["max_best"] or gain < P["min_gain"] \
            or consistency < P["min_consistency"]:
        info["status"] = "gated"
        return blend_delta.copy(), info
    alpha = P["base"]
    alpha += P["gain_scale"] * min(max(gain, 0.0), 5.0) / 5.0
    alpha += P["margin_scale"] * min(max(margin, 0.0), 3.0) / 3.0
    if best_score <= 5.0:
        alpha += P["quality_bonus"]
    if best_name.startswith("poly_") and consistency >= 0.67:
        alpha += 0.03 if profile != "aggressive" else 0.06

    # ---- final 候補(全 prefix で best を再生成 → eval へ外挿) ----
    deg = int(best_name.split("_")[1].replace("deg", ""))
    tag = best_name.split("_", 2)[2]
    if tag == "all":
        lo = 0
    else:
        lo = max(0, n_known - int(tag.replace("tail", "")))
    u_full = known_tvt + known_z
    uhat_eval = _robust_poly_predict(known_md[lo:], u_full[lo:], eval_md, deg)
    cand_tvt = uhat_eval - eval_z
    cand_delta = cand_tvt - last_known_tvt
    diff = cand_delta - blend_delta
    if not np.all(np.isfinite(diff)):
        info["status"] = "skip_nonfinite_cand"
        return blend_delta.copy(), info
    delta_rmse = float(np.sqrt(np.mean(diff * diff)))
    delta_p95 = float(np.quantile(np.abs(diff), 0.95))
    if np.isfinite(delta_rmse) and delta_rmse > P["delta_soft"]:
        alpha *= max(0.20, P["delta_soft"] / max(delta_rmse, 1e-6))
    if np.isfinite(delta_p95) and delta_p95 > P["p95_hard"]:
        info["status"] = "p95_reject"
        return blend_delta.copy(), info
    alpha = float(min(P["cap"], max(0.0, alpha)))

    # ---- per-point ramp + clip 適用 ----
    n = len(eval_md)
    ramp = 1.0 - np.exp(-np.arange(n, dtype=float) / max(80.0, 0.12 * max(1, n)))
    gain_c = max(0.0, gain)
    max_move = min(P["clip_max"], P["clip_base"] + P["clip_gain"] * np.sqrt(gain_c + 1e-9))
    move = np.clip(alpha * ramp * diff, -max_move, max_move)
    info.update(status="applied", alpha=alpha, delta_rmse=delta_rmse, max_move=max_move,
                mean_abs_move=float(np.mean(np.abs(move))))
    return blend_delta + move, info

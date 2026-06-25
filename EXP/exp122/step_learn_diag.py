"""
exp122 追加4 — 「1step ごとの ΔGR 0-谷」は学習に足る一意性を持つか?(CNN-SDF 化の可否診断)

ユーザ提案: 最初の ΔGR ヒートマップを CNN-SDF と同様に(1step 単位で)学習させたい。
根拠の観察「正解の経路は 1step 単位で見ると 0 の谷(Δ≈0=一致)にかなり乗っている」。

機序([[exp101-gr-pos-is-tvt-relabeled]]): 真の深さでは z(Δh_GR)≈z(Δt_GR) なので D=|z(Δh)−z(Δt)|≈0。
→ 観察は正しい(必要条件)。だが**谷が一意か**が学習可否を決める([[exp074]]dominance/[[exp097]])。

本診断は各 step(評価ゾーンの各 MD)で、候補深さ帯 [t0±B] の ΔGR 一致プロファイル D[i] を作り:
  pct_true     : 真の深さの D が帯内で何分位か(0=最良の谷, 0.5=ランダム)
  is_global_min: 真の深さが大域最小(±0.5ft)に乗るか
  naive_err    : argmin D の深さ − 真 TVT の絶対誤差(ft) = 谷だけで測位した誤差
  n_alt_valleys: 真から>5ft 離れて D≤D_true+ε の深さ数 = 同等の別の谷(非一意性)
を集計。平滑化 σ を振り、谷の鋭さ/一意性が σ で改善するか(exp092「broadband が信号」)も見る。

オラクル較正の上限値も出す: 「直前の真 TVT 周り ±step_band に限定して argmin」= 完璧な 1step 記憶を
持つ谷追従の最良誤差。これが persistence の 1step ドリフトより小さくないと逐次学習は勝てない。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp122/step_learn_diag.py --n-wells 150 --sigmas 2,4,8,16
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass
from scipy.ndimage import gaussian_filter1d

IS_KAGGLE = os.path.exists("/kaggle")
DATA_DIR = ("/kaggle/input/competitions/rogii-wellbore-geology-prediction"
            if IS_KAGGLE else
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "input")))
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "step_learn")


def smooth_deriv(v, spacing, sigma_ft):
    v = np.asarray(v, float); m = np.isfinite(v)
    out = np.full_like(v, np.nan)
    if m.sum() < 3:
        return out
    idx = np.arange(len(v)); vv = v.copy()
    vv[~m] = np.interp(idx[~m], idx[m], v[m])
    out = gaussian_filter1d(vv, max(sigma_ft / spacing, 0.5), order=1) / spacing
    out[~m] = np.nan
    return out


def zloc(v):
    v = np.asarray(v, float); m = np.isfinite(v)
    if m.sum() < 2:
        return np.zeros_like(v)
    z = (v - np.nanmean(v[m])) / (np.nanstd(v[m]) + 1e-9)
    z[~m] = 0.0
    return z


def measure_well(hp, tp, sigmas, band_ft=40.0, win_ft=40, stride_ft=50,
                 eps=0.1, alt_min_ft=5.0, step_band_ft=6.0):
    """1 坑井の評価ゾーン各 step で ΔGR 谷の一意性指標を集計。返り値: per-sigma の指標リスト。"""
    try:
        h = pd.read_csv(hp); t = pd.read_csv(tp).sort_values("TVT")
    except Exception:
        return None
    if "TVT" not in h.columns or h["TVT_input"].isna().sum() == 0 or h["TVT"].isna().all():
        return None
    md = h["MD"].to_numpy(float); tvt = h["TVT"].to_numpy(float)
    gr = h["GR"].to_numpy(float); tin = h["TVT_input"].to_numpy(float)
    tw_tvt = t["TVT"].to_numpy(float); tw_gr = t["GR"].to_numpy(float)
    ps = int(np.flatnonzero(np.isnan(tin))[0])
    grid = np.arange(-band_ft, band_ft + 1e-9, 0.5)   # 帯(相対 TVT), 0=真の深さ
    true_idx = int(np.abs(grid).argmin())
    # 評価ゾーンを stride で間引いてサンプル
    rows = list(range(ps, len(md) - 2, max(int(stride_ft), 1)))
    recs = {s: [] for s in sigmas}
    for r in rows:
        m0, t0 = md[r], tvt[r]
        if not (np.isfinite(t0)):
            continue
        a = np.searchsorted(md, m0 - win_ft); b = np.searchsorted(md, m0 + win_ft)
        if b - a < 8:
            continue
        gh = gr[a:b]
        if np.isfinite(gh).mean() < 0.5:
            continue
        cidx = r - a                                   # window 内の現 step 列
        tw_on = np.interp(t0 + grid, tw_tvt, tw_gr, left=np.nan, right=np.nan)
        valid = np.isfinite(tw_on)
        if valid.sum() < len(grid) * 0.6 or not valid[true_idx]:
            continue
        for s in sigmas:
            dh = smooth_deriv(gh, 1.0, s)
            dt = smooth_deriv(tw_on, 0.5, s)
            zh = zloc(dh); zt = zloc(dt)
            if not np.isfinite(zh[cidx]):
                continue
            D = np.abs(zh[cidx] - zt)
            D[~valid] = np.inf
            d_true = D[true_idx]
            fin = np.isfinite(D)
            pct = float((D[fin] < d_true).mean())
            amin = int(np.argmin(D))
            naive_err = abs(grid[amin] - 0.0)          # grid は相対なので真は 0
            is_gmin = bool(d_true <= D[fin].min() + 0.05)
            far = np.abs(grid) > alt_min_ft
            n_alt = int(np.sum((D <= d_true + eps) & far & fin))
            # オラクル 1step: 直前真位置 ±step_band に限定して argmin(完璧な記憶の上限)
            near = np.abs(grid) <= step_band_ft
            Dn = np.where(near & fin, D, np.inf)
            oracle_err = abs(grid[int(np.argmin(Dn))] - 0.0)
            recs[s].append((pct, naive_err, is_gmin, n_alt, oracle_err))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=150)
    ap.add_argument("--sigmas", type=str, default="2,4,8,16")
    ap.add_argument("--stride-ft", type=float, default=50.0)
    ap.add_argument("--out", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sigmas = [int(x) if "." not in x else float(x) for x in args.sigmas.split(",") if x.strip()]

    files = sorted(glob.glob(os.path.join(DATA_DIR, "train", "*__horizontal_well.csv")))[:args.n_wells]
    agg = {s: [] for s in sigmas}
    nwell = 0
    for f in files:
        tp = f.replace("__horizontal_well.csv", "__typewell.csv")
        r = measure_well(f, tp, sigmas, stride_ft=args.stride_ft)
        if r is None:
            continue
        nwell += 1
        for s in sigmas:
            agg[s].extend(r[s])

    summary = {"n_wells": nwell, "sigmas": sigmas, "by_sigma": {}}
    for s in sigmas:
        A = np.array(agg[s], dtype=float)
        if len(A) == 0:
            continue
        pct, ne, gmin, nalt, oerr = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
        summary["by_sigma"][str(s)] = dict(
            n_steps=len(A),
            pct_true_median=round(float(np.median(pct)), 3),       # 0=谷, 0.5=ランダム
            frac_truth_global_min=round(float(gmin.mean()), 3),
            naive_err_median=round(float(np.median(ne)), 2),       # 谷だけ測位の誤差 ft
            naive_err_p75=round(float(np.percentile(ne, 75)), 2),
            n_alt_valleys_median=round(float(np.median(nalt)), 1), # 同等の別の谷の数
            oracle_1step_err_median=round(float(np.median(oerr)), 2),  # 完璧記憶+谷の上限
            oracle_1step_err_p75=round(float(np.percentile(oerr, 75)), 2),
        )
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("[step_learn]", json.dumps(summary, ensure_ascii=False))

    # ---- 図 ----
    sref = sigmas[len(sigmas) // 2]
    A = np.array(agg[sref], dtype=float)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    # (1) 真の分位(谷に乗るか)
    ax[0, 0].hist(A[:, 0], bins=40, color="seagreen", edgecolor="k")
    ax[0, 0].axvline(0.5, color="r", ls="--", label="ランダム(0.5)")
    ax[0, 0].set_title(f"真の深さの ΔGR 分位 (σ={sref}ft)  0=谷の底/0.5=ランダム\n"
                       f"中央={np.median(A[:,0]):.3f}")
    ax[0, 0].set_xlabel("pct_true"); ax[0, 0].set_ylabel("step 数"); ax[0, 0].legend()
    # (2) naive 谷追従の誤差
    ax[0, 1].hist(np.clip(A[:, 1], 0, 40), bins=40, color="indianred", edgecolor="k")
    ax[0, 1].set_title(f"谷だけで測位した誤差 |argmin D − 真| (σ={sref})\n"
                       f"中央={np.median(A[:,1]):.1f}ft (帯±40ft)")
    ax[0, 1].set_xlabel("naive_err (ft)"); ax[0, 1].set_ylabel("step 数")
    # (3) 同等の別の谷の数(非一意性)
    ax[1, 0].hist(np.clip(A[:, 3], 0, 60), bins=40, color="slateblue", edgecolor="k")
    ax[1, 0].set_title(f"真と同等(D≤D_true+ε)で>5ft離れた別の谷の数 (σ={sref})\n"
                       f"中央={np.median(A[:,3]):.0f} = 非一意性")
    ax[1, 0].set_xlabel("n_alt_valleys"); ax[1, 0].set_ylabel("step 数")
    # (4) σ 別の要約曲線
    ss = [s for s in sigmas if str(s) in summary["by_sigma"]]
    naive = [summary["by_sigma"][str(s)]["naive_err_median"] for s in ss]
    oracle = [summary["by_sigma"][str(s)]["oracle_1step_err_median"] for s in ss]
    nalt = [summary["by_sigma"][str(s)]["n_alt_valleys_median"] for s in ss]
    ax[1, 1].plot(ss, naive, "o-", label="naive 谷追従 中央誤差(ft)")
    ax[1, 1].plot(ss, oracle, "s-", label="オラクル1step 中央誤差(ft)")
    ax[1, 1].plot(ss, nalt, "^--", label="別の谷の数(中央)")
    ax[1, 1].set_xlabel("平滑化 σ (ft)"); ax[1, 1].set_title("σ 依存(平滑化で谷は鋭く一意になるか)")
    ax[1, 1].legend(); ax[1, 1].grid(alpha=0.3)
    fig.suptitle(f"1step ΔGR 0-谷の一意性診断  {nwell}井 {len(A)}step  "
                 f"(CNN-SDF/逐次学習の可否)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(args.out, "valley_uniqueness.png"), dpi=120)
    plt.close(fig)
    print(f"[step_learn] done. {nwell} wells -> {args.out}")


if __name__ == "__main__":
    main()

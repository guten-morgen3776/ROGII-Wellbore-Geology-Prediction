"""
exp240 W4 — ★なぜ HGB では出ないか。
point-wise HGB(all 15ch, honest 773 OOF = 14.74)に "シーケンス情報" を段階投入し、
WARP(all_notw honest OOF = 11.5705)への −3.17ft gap がどこで埋まるかを特定する。

梯子(すべて同一 HGB_KW / 同一 recovered_fold で honest OOF、target=delta):
  L0 : base 15ch (point-wise) …… 土台 (再現 14.74, flat 15.9099 検算)
  L1 : + 長窓GR文脈 (hgr の rolling mean/std/slope, 半幅 ±50/±100) = 「文脈長」仮説
  L2 : + 明示 幾何×GR 交互作用列 (dzdmd×gr, z_rel×gr, frac/dxy/dydmd×gr_d1) = 「交互作用」仮説 ★最有力
  L3 : + 近傍系列ラグ (gr_d1, dzdmd の ±5/±20/±50 点) = 「系列コヒーレンス」仮説
  L4 : L1+L2+L3 全部

追加診断(target 軸):
  CUMSUM : base15ch で per-step dTVT を予測→per-well cumsum→TVT。
           = WARP の「増分予測→積分」再パラメータ化を木で真似られるか(features は L0 と同一)。

leak: 窓/交互作用/ラグ列はすべて各井の入力特徴のみの決定論的変換(target/大域統計/val 情報 不使用)。
honest_oof が tr fold で fit → va fold で predict。→ leak-free。

  ../exp008/.venv/bin/python probe_W4.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d, correlate1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp239"))
sys.path.insert(0, str(HERE.parent / "exp214"))
import probe_lib as PL                      # noqa: E402
from hgb_ablation import HGB_KW, honest_oof  # noqa: E402  (同一設定を厳密流用)
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.inspection import permutation_importance       # noqa: E402

CH = {n: i for i, n in enumerate(PL.CH_NAMES)}   # hgr0 gr_d1_1 gr_d2_2 gr_env_3 gr_sm5_4 gr_sm15_5 gr_lstd_6
#                                                  z_rel7 dzdmd8 dxdmd9 dydmd10 md_since11 frac12 dxy13 azimuth14
WARP_TARGET = 11.5705    # exp214 all_notw honest OOF
HGB_L0_REF = 14.7443     # exp214 all honest OOF


# ---------- 系列特徴ヘルパ(全て per-well, 決定論的) ----------
def roll_stats(x, h):
    """半幅 h の centered rolling mean/std/slope(edge padded)。slope=最小二乗傾き(/step)。"""
    size = 2 * h + 1
    m = uniform_filter1d(x, size=size, mode="nearest")
    m2 = uniform_filter1d(x * x, size=size, mode="nearest")
    std = np.sqrt(np.maximum(m2 - m * m, 0.0))
    w = (np.arange(size) - h).astype(np.float64)
    slope = correlate1d(x, w, mode="nearest") / (w * w).sum()
    return m, std, slope


def lag(x, k):
    """k>0: 先(i+k)の値, k<0: 後(i-k)の値。境界は端値。"""
    out = np.empty_like(x)
    n = len(x)
    if k >= 0:
        out[:n - k] = x[k:]; out[n - k:] = x[-1]
    else:
        kk = -k; out[kk:] = x[:n - kk]; out[:kk] = x[0]
    return out


# 交互作用列の定義(名前, geomch, grch)
L2_PAIRS = [
    ("dzdmd*gr_d1", "dzdmd", "gr_d1"), ("dzdmd*gr_env", "dzdmd", "gr_env"),
    ("dzdmd*gr_lstd", "dzdmd", "gr_lstd"), ("z_rel*gr_d1", "z_rel", "gr_d1"),
    ("z_rel*gr_env", "z_rel", "gr_env"), ("frac*gr_d1", "frac", "gr_d1"),
    ("dxy*gr_d1", "dxy", "gr_d1"), ("dydmd*gr_d1", "dydmd", "gr_d1"),
]
L1_COLS = ["hgr_mean50", "hgr_std50", "hgr_slope50", "hgr_mean100", "hgr_std100", "hgr_slope100"]
L3_LAGS = [("gr_d1", "gr_d1"), ("dzdmd", "dzdmd")]
L3_K = [5, 20, 50]
L3_COLS = [f"{nm}_lag{'+' if s>0 else ''}{s*k}" for _, nm in L3_LAGS for k in L3_K for s in (1, -1)]
L2_COLS = [p[0] for p in L2_PAIRS]


def build_all(wells):
    """base15 + L1(6) + L2(8) + L3(12) を1行展開。target delta & dtvt 両方。meta 復元用。"""
    base, l1, l2, l3, yd, ydt = [], [], [], [], [], []
    fold_row, meta = [], []
    row = 0
    for w in wells:
        f = w["features"].astype(np.float64); n = f.shape[0]
        hgr = f[:, CH["hgr"]]
        # L1
        m50, s50, sl50 = roll_stats(hgr, 50)
        m100, s100, sl100 = roll_stats(hgr, 100)
        b1 = np.stack([m50, s50, sl50, m100, s100, sl100], 1)
        # L2
        b2 = np.stack([f[:, CH[g]] * f[:, CH[r]] for _, g, r in L2_PAIRS], 1)
        # L3
        cols3 = []
        for _, nm in L3_LAGS:
            xc = f[:, CH[nm]]
            for k in L3_K:
                for s in (1, -1):
                    cols3.append(lag(xc, s * k))
        b3 = np.stack(cols3, 1)
        base.append(f); l1.append(b1); l2.append(b2); l3.append(b3)
        yd.append(w["target_delta"].astype(np.float64))
        ydt.append(w["target_dtvt"].astype(np.float64))
        fold_row.append(np.full(n, w["fold"], np.int8))
        meta.append(dict(wid=w["wid"], start=row, n=n, last=float(w["last_tvt"]),
                         fold=int(w["fold"]), true=w["target_tvt"].astype(np.float64)))
        row += n
    X = np.concatenate([np.concatenate(base), np.concatenate(l1),
                        np.concatenate(l2), np.concatenate(l3)], 1).astype(np.float32)
    return (X, np.concatenate(yd).astype(np.float32), np.concatenate(ydt).astype(np.float32),
            np.concatenate(fold_row), meta)


def pooled_tvt_rmse(pred_tvt, true):
    return float(np.sqrt(np.mean((pred_tvt - true) ** 2)))


def main():
    t_all = time.time()
    # sanity: slope helper on a ramp
    r = np.arange(300.0) * 0.7 + 3.0
    _, _, sl = roll_stats(r, 50)
    assert abs(sl[150] - 0.7) < 1e-6, f"slope helper broken {sl[150]}"

    wells = PL.load_wells()
    print(f"[W4] wells={len(wells)} building matrix...", flush=True)
    X, y_delta, y_dtvt, fold_row, meta = build_all(wells)
    N = len(y_delta)
    ncol_base = 15
    true = np.concatenate([m["true"] for m in meta])
    last = np.concatenate([np.full(m["n"], m["last"]) for m in meta])
    flat = pooled_tvt_rmse(last, true)
    print(f"[W4] N={N:,} cols={X.shape[1]} flat={flat:.4f} (want 15.9099)", flush=True)

    # column index maps
    idx_base = list(range(0, 15))
    idx_l1 = list(range(15, 21))
    idx_l2 = list(range(21, 29))
    idx_l3 = list(range(29, 41))
    RUNGS = {
        "L0_base15":       idx_base,
        "L1_longwin":      idx_base + idx_l1,
        "L2_interaction":  idx_base + idx_l2,
        "L3_neighborlag":  idx_base + idx_l3,
        "L4_all":          idx_base + idx_l1 + idx_l2 + idx_l3,
    }

    results = {}
    def gap_pct(cv):
        return 100.0 * (HGB_L0_REF - cv) / (HGB_L0_REF - WARP_TARGET)

    for name, cols in RUNGS.items():
        t0 = time.time()
        oof_delta = honest_oof(X, y_delta, fold_row, cols)
        cv = pooled_tvt_rmse(oof_delta + last, true)
        dt = time.time() - t0
        results[name] = dict(cv=cv, n_feat=len(cols), gap_closed_pct=gap_pct(cv), time_s=dt)
        print(f"[W4 {name:16s}] {len(cols):2d}ch  honest OOF = {cv:.4f}  "
              f"gap-closed={gap_pct(cv):5.1f}%  ({dt:.0f}s)", flush=True)

    # 追加診断: dtvt を予測→cumsum(target 軸, features は base15 のみ)
    t0 = time.time()
    oof_dtvt = honest_oof(X, y_dtvt, fold_row, idx_base)
    pred_tvt_cum = np.empty(N)
    for m in meta:
        sl_ = slice(m["start"], m["start"] + m["n"])
        pred_tvt_cum[sl_] = np.cumsum(oof_dtvt[sl_]) + m["last"]
    cv_cum = pooled_tvt_rmse(pred_tvt_cum, true)
    # 参考: dtvt を直接 point-wise で評価(cumsum せず delta として)—不可なので割愛。
    results["CUMSUM_dtvt_base15"] = dict(cv=cv_cum, n_feat=15, gap_closed_pct=gap_pct(cv_cum),
                                         time_s=time.time() - t0, note="predict dTVT then per-well cumsum")
    print(f"[W4 CUMSUM_dtvt_base15 ] 15ch  honest OOF = {cv_cum:.4f}  "
          f"gap-closed={gap_pct(cv_cum):5.1f}%  ({time.time()-t0:.0f}s)", flush=True)

    # ---- L2 交互作用列の permutation importance (fold0 holdout) ----
    print("\n[W4] permutation importance on L2 (base15 + 8 interactions, fold0 holdout)...", flush=True)
    cols_l2 = idx_base + idx_l2
    names_l2 = list(PL.CH_NAMES) + L2_COLS
    tr = fold_row != 0; va = fold_row == 0
    mdl = HistGradientBoostingRegressor(**HGB_KW).fit(X[tr][:, cols_l2], y_delta[tr])
    rng = np.random.RandomState(0)
    sub = rng.choice(np.where(va)[0], size=min(200_000, int(va.sum())), replace=False)
    pi = permutation_importance(mdl, X[sub][:, cols_l2], y_delta[sub],
                                n_repeats=5, random_state=0, n_jobs=4)
    imp = sorted(zip(names_l2, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])
    imp_list = []
    for nm, mu, sd in imp:
        kind = "INTERACT" if nm in L2_COLS else ("GR" if nm in PL.CH_NAMES[:7] else "GEOM")
        imp_list.append(dict(feat=nm, kind=kind, imp=float(mu), std=float(sd)))
    print("  top-12:", flush=True)
    for d in imp_list[:12]:
        print(f"    {d['feat']:14s} [{d['kind']:8s}] imp={d['imp']:.4f} ± {d['std']:.4f}", flush=True)

    out = dict(flat=flat, warp_target=WARP_TARGET, hgb_l0_ref=HGB_L0_REF,
               rungs=results, l2_importance=imp_list,
               col_defs=dict(L1=L1_COLS, L2=L2_COLS, L3=L3_COLS), hgb_kw=HGB_KW,
               total_time_s=time.time() - t_all)
    json.dump(out, open(HERE / "res_W4.json", "w"), indent=2, default=str)
    print(f"\n[W4] saved res_W4.json  (total {(time.time()-t_all)/60:.1f} min)", flush=True)
    make_figs(out)


def make_figs(out):
    plt = PL.setup_jp_font()
    import matplotlib.pyplot as plt2  # noqa
    r = out["rungs"]
    order = ["L0_base15", "L1_longwin", "L2_interaction", "L3_neighborlag", "L4_all", "CUMSUM_dtvt_base15"]
    labels = ["L0\nbase15", "L1\n長窓GR", "L2\n交互作用", "L3\n近傍ラグ", "L4\n全部", "CUMSUM\ndtvt積分"]
    cvs = [r[k]["cv"] for k in order]
    gaps = [r[k]["gap_closed_pct"] for k in order]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    # (a) ladder bars
    ax = axes[0]
    colors = ["#888", "#4c9", "#e74", "#49c", "#c4c", "#fa3"]
    bars = ax.bar(range(len(order)), cvs, color=colors)
    ax.axhline(out["hgb_l0_ref"], ls="--", c="gray", lw=1, label=f"HGB L0={out['hgb_l0_ref']:.2f}")
    ax.axhline(out["warp_target"], ls="--", c="red", lw=1.4, label=f"WARP all_notw={out['warp_target']:.2f}")
    ax.axhline(out["flat"], ls=":", c="black", lw=1, label=f"flat={out['flat']:.2f}")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("honest 773 OOF RMSE (ft)")
    ax.set_ylim(11.0, 16.2)
    for b, cv, g in zip(bars, cvs, gaps):
        ax.text(b.get_x() + b.get_width() / 2, cv + 0.05, f"{cv:.2f}\n{g:.0f}%",
                ha="center", va="bottom", fontsize=8)
    ax.set_title("(a) HGB 梯子: どの系列情報が gap を埋めるか")
    ax.legend(fontsize=8, loc="upper right")

    # (b) L2 interaction importance
    ax = axes[1]
    imp = out["l2_importance"]
    inter = [d for d in imp if d["kind"] == "INTERACT"]
    inter = sorted(inter, key=lambda d: d["imp"])
    ax.barh([d["feat"] for d in inter], [d["imp"] for d in inter],
            xerr=[d["std"] for d in inter], color="#e74")
    # reference: top GR raw importance
    ax.set_xlabel("permutation importance")
    ax.set_title("(b) L2 交互作用列の重要度(fold0)")

    # (c) reach to WARP
    ax = axes[2]
    reach = [out["hgb_l0_ref"] - cv for cv in cvs]
    total = out["hgb_l0_ref"] - out["warp_target"]
    ax.bar(range(len(order)), [x / total * 100 for x in reach], color=colors)
    ax.axhline(100, ls="--", c="red", lw=1.4, label="WARP 到達=100%")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("gap 埋め率 (%)  = (L0−CV)/(L0−WARP)")
    ax.set_title("(c) WARP 11.57 への到達度")
    ax.legend(fontsize=8)

    fig.suptitle("exp240 W4 — なぜ同じ特徴でも HGB(point-wise) だと出ないか", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(HERE / "figs" / "W4_hgb_ladder.png", bbox_inches="tight", dpi=120)
    print("[W4] saved figs/W4_hgb_ladder.png", flush=True)


if __name__ == "__main__":
    main()

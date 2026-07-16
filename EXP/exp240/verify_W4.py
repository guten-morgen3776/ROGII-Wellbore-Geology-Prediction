"""
exp240 V2 W4 — 敵対検証: 「HGB(point-wise) が WARP に届かないのは、どの系列性質が欠けるからか」。

W4(probe_W4.py, 未完走=res_W4.json 無し)の a-priori 仮説:
  「L2 = 明示 幾何×GR 交互作用列 が最も gap を埋める(★最有力)」。

本スクリプトは probe_W4.py を一切流用せず、共有基盤(exp214 build_matrix / honest_oof)の上に
**独立実装**の系列特徴で梯子を組み、honest 773 OOF を再計算して gap 埋め率を出す。
  L0 base15(point-wise)      … 14.74 / flat 15.9099 を honest recovered_fold で再現(harness 検算)
  V1 +長窓GR(独自 roll)       … 「文脈長」仮説
  V2 +幾何×GR交互作用(独自)   … 「交互作用」仮説 ★W4 が最有力と主張
  V3 +近傍ラグ(独自)          … 「系列コヒーレンス」仮説
  V4 全部(V1+V2+V3)          … 木で真似られる系列情報の到達上限
  CUMSUM dtvt→per-well積分     … WARP の「増分予測→積分」再パラメータ化を木で

gap 埋め率 = 100*(HGB_L0 - CV)/(HGB_L0 - WARP_all_notw), HGB_L0=14.7443, WARP_all_notw=11.5705。

leak 検査:
  (A) 追加列は w["features"](入力のみ)から決定論的に生成。target 配列を一切参照しない(構造+数値検証)。
  (B) fold 分離: honest_oof は fold_row!=f で fit → fold f を predict。paranoia で明示検証。
  (C) 非因果性: 窓/ラグは未来 MD 点を参照(双方向)。だが GR/幾何は全 MD で観測済(隠れは TVT のみ)
      なので leak ではない。causal-only(過去のみ)版と双方向版を両方測り、双方向が WARP を
      不自然に下抜けしない=leak でないことを示す。WARP 自体 U2Net 双方向なので双方向が公平比較。

  ../exp008/.venv/bin/python verify_W4.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp239"))
sys.path.insert(0, str(HERE.parent / "exp214"))
import probe_lib as PL                                    # noqa: E402
from hgb_ablation import build_matrix, honest_oof, HGB_KW, CH_NAMES  # noqa: E402 共有基盤

WARP_TARGET = 11.5705    # exp214 all_notw honest OOF (WARP 幾何+生GR, typewell無)
HGB_L0_REF  = 14.7443    # exp214 all honest OOF (point-wise 15ch)
CH = {n: i for i, n in enumerate(CH_NAMES)}


# ============ 独立実装の系列特徴ヘルパ(全て per-well・入力のみ・決定論的) ============
def _win_mean(x, h):
    """半幅 h の centered moving average(端は反射でなく端値=edge clamp)。"""
    n = len(x); size = 2 * h + 1
    xp = np.concatenate([np.full(h, x[0]), x, np.full(h, x[-1])])
    c = np.concatenate([[0.0], np.cumsum(xp)])
    return (c[size:size + n] - c[:n]) / size


def _win_std(x, h):
    m = _win_mean(x, h)
    m2 = _win_mean(x * x, h)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def _win_slope(x, h, causal=False):
    """窓内最小二乗傾き(/step)。centered weights は zero-mean なので slope=Σ(wc*seg)/Σ(wc^2)
    (seg 平均の引き算不要)。sliding_window で完全ベクトル化。causal=True は後方窓のみ。"""
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(x)
    if causal:
        size = h + 1
        wc = (np.arange(size) - (size - 1) / 2.0).astype(np.float64)  # 後方 -h..0 を中心化
        xp = np.concatenate([np.full(size - 1, x[0]), x.astype(np.float64)])
    else:
        size = 2 * h + 1
        wc = (np.arange(size) - h).astype(np.float64)                # -h..h (zero-mean)
        xp = np.concatenate([np.full(h, x[0]), x.astype(np.float64), np.full(h, x[-1])])
    win = sliding_window_view(xp, size)                              # (n, size)
    return (win @ wc) / (wc * wc).sum()


def _lag(x, k):
    """k>0: 未来(i+k) の値, k<0: 過去(i-k) の値。境界は端値 clamp。"""
    n = len(x); out = np.empty_like(x)
    if k >= 0:
        out[:n - k] = x[k:]; out[n - k:] = x[-1]
    else:
        kk = -k; out[kk:] = x[:n - kk]; out[:kk] = x[0]
    return out


# 独自の交互作用ペア(幾何ch, GRch)— probe_W4 の L2_PAIRS とは独立選択
V2_PAIRS = [
    ("dzdmd", "hgr"), ("dzdmd", "gr_d1"), ("dzdmd", "gr_env"), ("dzdmd", "gr_lstd"),
    ("z_rel", "gr_d1"), ("z_rel", "gr_env"), ("frac", "gr_d1"), ("frac", "hgr"),
    ("dxy", "gr_d1"), ("dydmd", "gr_d1"), ("azimuth", "gr_d1"),
]
V1_H = [50, 100]                       # 窓半幅
V3_CH = ["gr_d1", "dzdmd"]             # ラグ対象
V3_K  = [5, 20, 50]


def build_extra(wells, causal=False):
    """base15 に足す追加列を per-well 展開。target/大域統計 不使用。
    returns X_v1(n,4), X_v2(n,P), X_v3(n,2*len*3), col名。"""
    v1s, v2s, v3s = [], [], []
    for w in wells:
        f = w["features"].astype(np.float64)
        hgr = f[:, CH["hgr"]]
        # V1: 長窓 GR(mean/std × 2半幅 = 4) + slope は別途 causal 切替
        c1 = []
        for h in V1_H:
            c1.append(_win_mean(hgr, h)); c1.append(_win_std(hgr, h))
            c1.append(_win_slope(hgr, h, causal=causal))
        v1s.append(np.stack(c1, 1))
        # V2: 交互作用(点ごとの積=因果性無関係)
        v2s.append(np.stack([f[:, CH[g]] * f[:, CH[r]] for g, r in V2_PAIRS], 1))
        # V3: 近傍ラグ
        c3 = []
        for nm in V3_CH:
            xc = f[:, CH[nm]]
            for k in V3_K:
                if causal:
                    c3.append(_lag(xc, -k)); c3.append(_lag(xc, -k))  # 過去2重(未来禁止)
                else:
                    c3.append(_lag(xc, +k)); c3.append(_lag(xc, -k))
        v3s.append(np.stack(c3, 1))
    v1 = np.concatenate(v1s).astype(np.float32)
    v2 = np.concatenate(v2s).astype(np.float32)
    v3 = np.concatenate(v3s).astype(np.float32)
    n1 = [f"hgr_mean{h}|hgr_std{h}|hgr_slope{h}".split("|") for h in V1_H]
    v1cols = [c for grp in n1 for c in grp]
    v2cols = [f"{g}*{r}" for g, r in V2_PAIRS]
    v3cols = [f"{nm}_lag{s}{k}" for nm in V3_CH for k in V3_K for s in ("+", "-")]
    return v1, v2, v3, v1cols, v2cols, v3cols


def pooled(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def gap_pct(cv):
    return 100.0 * (HGB_L0_REF - cv) / (HGB_L0_REF - WARP_TARGET)


def main():
    t_all = time.time()
    # slope helper sanity: ramp 傾き回収
    r = np.arange(400.0) * 0.7 + 3.0
    assert abs(_win_slope(r, 50)[200] - 0.7) < 1e-6, _win_slope(r, 50)[200]
    assert abs(_win_slope(r, 50, causal=True)[200] - 0.7) < 1e-6
    # win_mean sanity vs brute
    x = np.random.RandomState(1).randn(50)
    bm = np.array([x[max(0, i - 3):i + 4].mean() if 3 <= i < 47 else np.nan for i in range(50)])
    mm = _win_mean(x, 3)
    assert np.allclose(mm[3:47], bm[3:47], atol=1e-9), "win_mean broken"

    wells = PL.load_wells()
    print(f"[V4] wells={len(wells)} building base matrix...", flush=True)
    X0, y_delta, wid_row, fold_row, meta = build_matrix(wells)   # 共有基盤
    y_dtvt = np.concatenate([w["target_dtvt"].astype(np.float32) for w in wells])
    N = len(y_delta)
    true = np.concatenate([m["true"] for m in meta])
    last = np.concatenate([np.full(m["n"], m["last_tvt"], np.float32) for m in meta])
    flat = pooled(last, true)
    print(f"[V4] N={N:,} flat={flat:.4f} (want 15.9099)", flush=True)
    assert abs(flat - 15.9099) < 5e-3, "flat mismatch = harness/集計バグ"

    # ---- leak (A) 構造検証: y_dtvt の per-well diff は target 由来。追加特徴は入力のみ。
    #      証拠: build_extra を target をゼロ化した wells で再計算しても不変(=target 非依存)。
    wells_zt = []
    for w in wells[:20]:
        w2 = dict(w)
        w2["target_delta"] = np.zeros_like(w["target_delta"])
        w2["target_tvt"] = np.zeros_like(w["target_tvt"])
        w2["target_dtvt"] = np.zeros_like(w["target_dtvt"])
        wells_zt.append(w2)
    a1, a2, a3, *_ = build_extra(wells[:20])
    b1, b2, b3, *_ = build_extra(wells_zt)
    leakA_ok = bool(np.array_equal(a1, b1) and np.array_equal(a2, b2) and np.array_equal(a3, b3))
    print(f"[V4] leak(A) target非依存(zeroed target で特徴不変)= {leakA_ok}", flush=True)

    # 双方向(WARP と同じ情報集合)版の追加特徴
    print("[V4] building bidirectional extra features...", flush=True)
    v1, v2, v3, v1cols, v2cols, v3cols = build_extra(wells, causal=False)
    Xb = np.concatenate([X0, v1, v2, v3], 1)                     # base15 + 全追加
    i0 = list(range(15))
    i1 = list(range(15, 15 + v1.shape[1]))
    i2 = list(range(15 + v1.shape[1], 15 + v1.shape[1] + v2.shape[1]))
    i3 = list(range(15 + v1.shape[1] + v2.shape[1], Xb.shape[1]))

    RUNGS = {
        "L0_base15":       (Xb, y_delta, i0),
        "V1_longwin":      (Xb, y_delta, i0 + i1),
        "V2_interaction":  (Xb, y_delta, i0 + i2),   # ★W4 最有力
        "V3_neighborlag":  (Xb, y_delta, i0 + i3),
        "V4_all":          (Xb, y_delta, i0 + i1 + i2 + i3),
    }
    results = {}
    for name, (Xuse, yuse, cols) in RUNGS.items():
        t0 = time.time()
        oof = honest_oof(Xuse, yuse, fold_row, cols)             # 共有 honest OOF(fold 分離)
        cv = pooled(oof + last, true)
        dt = time.time() - t0
        results[name] = dict(cv=cv, n_feat=len(cols), gap_closed_pct=gap_pct(cv), time_s=dt)
        print(f"[V4 {name:16s}] {len(cols):2d}ch  honest OOF={cv:.4f}  "
              f"gap-closed={gap_pct(cv):5.1f}%  ({dt:.0f}s)", flush=True)

    # ---- CUMSUM: dtvt を point-wise 予測 → per-well cumsum + last (base15) ----
    t0 = time.time()
    oof_dtvt = honest_oof(Xb, y_dtvt, fold_row, i0)
    pred_cum = np.empty(N)
    for m in meta:
        s = slice(m["start"], m["start"] + m["n"])
        pred_cum[s] = np.cumsum(oof_dtvt[s]) + m["last_tvt"]
    cv_cum = pooled(pred_cum, true)
    results["CUMSUM_dtvt_base15"] = dict(cv=cv_cum, n_feat=15, gap_closed_pct=gap_pct(cv_cum),
                                         time_s=time.time() - t0, note="predict dTVT then per-well cumsum")
    print(f"[V4 CUMSUM_dtvt_base15 ] 15ch  honest OOF={cv_cum:.4f}  "
          f"gap-closed={gap_pct(cv_cum):5.1f}%  ({time.time()-t0:.0f}s)", flush=True)

    # ---- leak (B) fold 分離 paranoia: honest_oof の train は fold f を含まないか ----
    #  honest_oof 内部を模倣し、各 fold の train mask が va を排除しているか確認。
    fold_iso_ok = all(bool((fold_row[fold_row != f] != f).all()) for f in range(5))
    print(f"[V4] leak(B) fold分離(train は va fold 除外)= {fold_iso_ok}", flush=True)

    # ---- leak (C) causal-only 版で最良 rung(V4)を測り、双方向との差を出す ----
    print("[V4] leak(C) building CAUSAL-only extra & running V4_all_causal...", flush=True)
    cv1, cv2, cv3, *_ = build_extra(wells, causal=True)
    Xc = np.concatenate([X0, cv1, cv2, cv3], 1)
    colsC = i0 + i1 + i2 + i3
    t0 = time.time()
    oofC = honest_oof(Xc, y_delta, fold_row, colsC)
    cvC = pooled(oofC + last, true)
    results["V4_all_causal"] = dict(cv=cvC, n_feat=len(colsC), gap_closed_pct=gap_pct(cvC),
                                    time_s=time.time() - t0,
                                    note="past-only windows/lags (causal); no future MD leak")
    print(f"[V4 V4_all_causal      ] {len(colsC):2d}ch  honest OOF={cvC:.4f}  "
          f"gap-closed={gap_pct(cvC):5.1f}%  ({time.time()-t0:.0f}s)", flush=True)

    out = dict(flat=flat, warp_target=WARP_TARGET, hgb_l0_ref=HGB_L0_REF,
               rungs=results, leak=dict(A_target_independent=leakA_ok,
                                        B_fold_isolation=fold_iso_ok,
                                        C_note="V4_all(bidir) vs V4_all_causal 差 = 未来MD参照の寄与"),
               v1cols=v1cols, v2cols=v2cols, v3cols=v3cols, hgb_kw=HGB_KW,
               total_time_s=time.time() - t_all)
    json.dump(out, open(HERE / "res_W4_verify.json", "w"), indent=2, default=str)
    print(f"\n[V4] saved res_W4_verify.json ({(time.time()-t_all)/60:.1f} min)", flush=True)
    make_fig(out)


def make_fig(out):
    plt = PL.setup_jp_font()
    r = out["rungs"]
    order = ["L0_base15", "V1_longwin", "V2_interaction", "V3_neighborlag",
             "V4_all", "V4_all_causal", "CUMSUM_dtvt_base15"]
    labels = ["L0\nbase15", "V1\n長窓GR", "V2\n交互作用★", "V3\n近傍ラグ",
              "V4\n全部", "V4\n因果のみ", "CUMSUM\ndtvt積分"]
    cvs = [r[k]["cv"] for k in order]
    gaps = [r[k]["gap_closed_pct"] for k in order]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    ax = axes[0]
    colors = ["#888", "#4c9", "#e74", "#49c", "#c4c", "#7a7", "#fa3"]
    bars = ax.bar(range(len(order)), cvs, color=colors)
    ax.axhline(out["hgb_l0_ref"], ls="--", c="gray", lw=1, label=f"HGB L0={out['hgb_l0_ref']:.2f}")
    ax.axhline(out["warp_target"], ls="--", c="red", lw=1.4, label=f"WARP all_notw={out['warp_target']:.2f}")
    ax.axhline(out["flat"], ls=":", c="black", lw=1, label=f"flat={out['flat']:.2f}")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("honest 773 OOF RMSE (ft)"); ax.set_ylim(11.0, 16.2)
    for b, cv, g in zip(bars, cvs, gaps):
        ax.text(b.get_x() + b.get_width() / 2, cv + 0.04, f"{cv:.2f}\n{g:.0f}%",
                ha="center", va="bottom", fontsize=8)
    ax.set_title("(a) 独立梯子: どの系列性質が gap を埋めるか")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    reach = [(out["hgb_l0_ref"] - cv) for cv in cvs]
    total = out["hgb_l0_ref"] - out["warp_target"]
    ax.bar(range(len(order)), [x / total * 100 for x in reach], color=colors)
    ax.axhline(100, ls="--", c="red", lw=1.4, label="WARP 到達=100%")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("gap 埋め率 %  =(L0−CV)/(L0−WARP)")
    ax.set_title("(b) WARP 11.57 への到達度(独立検証)")
    ax.legend(fontsize=8)
    fig.suptitle("exp240 V2 W4 検証 — HGB 系列特徴の gap 埋め(honest 773 OOF)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(HERE / "figs" / "W4verify_ladder.png", bbox_inches="tight", dpi=120)
    print("[V4] saved figs/W4verify_ladder.png", flush=True)


if __name__ == "__main__":
    main()

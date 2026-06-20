"""
exp088 Phase 0 — 決定論 kill-gate(CNN 学習なし・honest 773 フル)
==================================================================

問い: 「emission を固定(生 GR 差分場)にして、**モメンタム(等速)フィルタ + 分布デコード**を
回すと、honest 773 フルで persistence(15.9099)を割れるか? 正解の level/slope は GR から
識別できるか?」を、学習を挟まず決定論で安価に測る(半日 GO/NO-GO)。

exp078–086 は 1 次連続性・物理バンド・DTW(slope 制限)まで掃いたが、**2 次=等速(モメンタム)
モデル**と**(level, slope) 同時自由探索**は未実施。本 gate はその空白を埋める。

3 つの instrument(全て同一の生 GR コスト場 raw を共有):
  (A) persistence              … 集計健全性チェック(15.9099 一致が必須)
  (B) モメンタム・グリッドPF    … crf.momentum_filter(速度拡張・分数速度・分布/MAP デコード)を (β,κ) 掃引
  (C) 線形軌道 自由探索(d,v)    … 等速の MAP 極限。GR コスト最小の直線を選ぶ。+ oracle(真 level+slope / 真 level のみ)
診断: corr(decoded level/slope, true) … 「GR が level/slope を当てられるか」= 壁の正体の直接検証。

loader は exp077/078 の load_ctx を複製(persistence 一致が複製の検算)。
実行: EXP/exp042/.venv/bin/python EXP/exp088/phase0_gate.py            # 773 フル
      EXP/exp042/.venv/bin/python EXP/exp088/phase0_gate.py --n 40     # スモーク
"""
from __future__ import annotations
import sys, json, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crf import make_velocity_grid, velocity_transition, momentum_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
GROUPS_CSV = ROOT / "EDA" / "typewell_groups.csv"
OUT = Path(__file__).resolve().parent

# ---- パネル幾何(exp077/078 と完全一致) ----
T_GRID_STEP = 0.5
T_H, T_F = 128, 128
T = T_H + T_F
H_S = 12
H_H, H_F = 64, 704
H = H_H + H_F
SAVGOL_WIN = 51
BIG = 1e9


# ======================= load_ctx(exp078 複製) =======================
def _crop_1d(arr, center, hist, fut, fill=0.0):
    n = len(arr)
    i0, i1 = center - hist, center + fut
    lo, hi = max(i0, 0), min(i1, n)
    pad_l, pad_r = max(0, -i0), max(0, i1 - n)
    seg = np.pad(arr[lo:hi].astype(float), (pad_l, pad_r), constant_values=fill)
    mask = np.pad(np.ones(hi - lo), (pad_l, pad_r))
    return seg, mask


def _block_mean(x, n_cols, block):
    need = n_cols * block
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)), mode="edge") if len(x) else np.zeros(need)
    return x[:need].reshape(n_cols, block).mean(axis=1)


def load_ctx(case, split_dir):
    t = pd.read_csv(split_dir / f"{case}__typewell.csv")
    h = pd.read_csv(split_dir / f"{case}__horizontal_well.csv")
    t = t.dropna(subset=["TVT", "GR"]).sort_values("TVT")
    if len(t) < 4:
        return None
    t_tvt_raw, t_gr_raw = t["TVT"].to_numpy(), t["GR"].to_numpy()
    grid = np.arange(t_tvt_raw.min(), t_tvt_raw.max(), T_GRID_STEP)
    if len(grid) < 4:
        return None
    t_gr_grid = np.interp(grid, t_tvt_raw, t_gr_raw)

    tvt_in = h["TVT_input"].to_numpy()
    tvt_true = h["TVT"].to_numpy()
    known = ~np.isnan(tvt_in)
    if known.sum() < 2 or known.all():
        return None
    ps = int(np.flatnonzero(known)[-1])
    last_known = float(tvt_in[ps])

    gr = pd.Series(h["GR"].to_numpy()).interpolate().bfill().ffill().to_numpy()
    if len(gr) > SAVGOL_WIN:
        gr = savgol_filter(gr, SAVGOL_WIN, 2)

    center = int(np.abs(grid - last_known).argmin())
    t_gr_c, t_mask = _crop_1d(t_gr_grid, center + 1, T_H, T_F)
    t_tvt_c, _ = _crop_1d(grid, center + 1, T_H, T_F, fill=last_known)

    k_gr = gr[:ps + 1]
    k_gr_cols = _block_mean(k_gr[::-1], H_H, H_S)[::-1]
    f_gr = gr[ps + 1:]
    n_future = len(f_gr)
    f_gr_cols = _block_mean(f_gr, H_F, H_S)
    h_gr = np.concatenate([k_gr_cols, f_gr_cols])
    n_f_valid = int(min(H_F, np.ceil(n_future / H_S)))
    h_mask = np.zeros(H); h_mask[:H_H] = 1.0; h_mask[H_H:H_H + n_f_valid] = 1.0

    eval_rows = np.flatnonzero(np.isnan(tvt_in))
    eval_true = tvt_true[eval_rows]
    eval_col = (eval_rows - (ps + 1)) // H_S

    return dict(case=case, t_gr=t_gr_c, t_tvt=t_tvt_c, t_mask=t_mask,
                h_gr=h_gr, h_mask=h_mask,
                center_row=int(np.abs(t_tvt_c - last_known).argmin()),
                last_known=last_known, eval_true=eval_true.astype(np.float64),
                eval_col=eval_col.astype(np.int64))


def build_cost(ctx):
    """生 GR 差分コスト場 raw(低い=一致)。中央値正規化。無効型井行は BIG。"""
    t_gr = ctx["t_gr"].astype(float)
    h_gr = ctx["h_gr"].astype(float)
    tvalid = ctx["t_mask"].astype(bool)
    raw = np.abs(h_gr[None, :] - t_gr[:, None])
    s = np.median(raw[tvalid, :]) + 1e-9
    raw = raw / s
    raw[~tvalid, :] = BIG
    return raw


# ======================= instrument 群 =======================
VGRID = make_velocity_grid(vmax=0.7, nv=29)
# (β=emission鋭さ, κ=モメンタム強度[大=剛体等速])
MOM_CONFIGS = [(1.0, 2.0), (1.0, 20.0), (1.0, 200.0),
               (2.0, 2.0), (2.0, 20.0), (2.0, 200.0)]
ANCHOR_SIGMA = 0.2          # 初期速度の不確かさ(rows/col)
DGRID = np.arange(-80, 81, 2)    # 線形探索 level シフト(行, ±40ft)


def eval_from_fut(pred_fut, ctx):
    cols = ctx["eval_col"]
    nf = len(pred_fut)
    pred = np.full(len(cols), ctx["last_known"], np.float64)
    inside = (cols >= 0) & (cols < nf)
    pred[inside] = pred_fut[cols[inside]]
    return pred


def linear_search(Cf, ctx):
    """等速 MAP 極限: GR コスト最小の直線 row(c)=center+d+v·c を全探索。"""
    T_, nf = Cf.shape
    center = ctx["center_row"]
    col = np.arange(nf)
    best = (np.inf, 0.0, 0.0)
    for v in VGRID:
        base = center + v * col                              # (nf,)
        rows = np.round(base[None, :] + DGRID[:, None]).astype(int)   # (|D|, nf)
        rows = np.clip(rows, 0, T_ - 1)
        sc = np.take_along_axis(Cf, rows, axis=0).sum(1)     # (|D|,)
        k = int(sc.argmin())
        if sc[k] < best[0]:
            best = (sc[k], float(DGRID[k]), float(v))
    _, d_best, v_best = best
    rows = np.clip(np.round(center + d_best + v_best * col).astype(int), 0, T_ - 1)
    return ctx["t_tvt"][rows]


def oracle_linfit(ctx, slope=True):
    """真 TVT の線形回帰(slope=True: level+slope, False: level のみ=平均)を eval 点で評価。"""
    x = ctx["eval_col"].astype(float)
    y = ctx["eval_true"]
    ok = ~np.isnan(y)
    if ok.sum() < 3:
        return np.full(len(y), ctx["last_known"])
    if slope and np.ptp(x[ok]) > 0:
        a = np.polyfit(x[ok], y[ok], 1)
        return np.polyval(a, x)
    return np.full(len(y), float(np.mean(y[ok])))


def work(case):
    ctx = load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 2:
        return None
    Cf = build_cost(ctx)[:, H_H:H_H + nf]                    # (T, nf) future コスト
    t_tvt = ctx["t_tvt"]
    out = {"case": case, "last": ctx["last_known"],
           "true": ctx["eval_true"], "x": ctx["eval_col"].astype(float), "preds": {}}

    out["preds"]["pers"] = np.full(len(ctx["eval_true"]), ctx["last_known"], np.float64)

    # (B) モメンタム・グリッドPF
    for beta, kappa in MOM_CONFIGS:
        L = np.exp(-beta * np.clip(Cf, 0, 60))              # 無効行(BIG)→0
        Mv = velocity_transition(VGRID, kappa)
        et, mt, _gv, _ll = momentum_filter(L, ctx["center_row"], t_tvt, VGRID, Mv,
                                           anchor_vel_mu=0.0, anchor_vel_sigma=ANCHOR_SIGMA)
        out["preds"][f"mom_exp|b{beta}|k{kappa}"] = eval_from_fut(et, ctx)
        out["preds"][f"mom_map|b{beta}|k{kappa}"] = eval_from_fut(mt, ctx)

    # (C) 線形軌道 自由探索 + oracle
    out["preds"]["lin_free"] = eval_from_fut(linear_search(Cf, ctx), ctx)
    out["preds"]["oracle_levelslope"] = oracle_linfit(ctx, slope=True)
    out["preds"]["oracle_level"] = oracle_linfit(ctx, slope=False)
    return out


# ======================= 集計・診断 =======================
def pooled(preds, trues):
    p = np.concatenate(preds); t = np.concatenate(trues)
    ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def identifiability(results, method):
    """各井の decoded level/slope vs true level/slope の相関(= GR が当てられるか)。"""
    dl, tl, ds, ts = [], [], [], []
    for r in results:
        last = r["last"]; x = r["x"]; true = r["true"]; pred = r["preds"][method]
        ok = ~np.isnan(true)
        if ok.sum() < 5:
            continue
        dl.append(np.mean(pred[ok]) - last)
        tl.append(np.mean(true[ok]) - last)
        if np.ptp(x[ok]) > 0:
            ds.append(np.polyfit(x[ok], pred[ok], 1)[0])
            ts.append(np.polyfit(x[ok], true[ok], 1)[0])
    return dict(level_corr=corr(dl, tl), slope_corr=corr(ds, ts), n=len(dl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="スモーク: 先頭 n 井のみ(0=773 フル)")
    ap.add_argument("--proc", type=int, default=9)
    args = ap.parse_args()

    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    if args.n:
        cases = cases[:args.n]
    print(f"wells={len(cases)}  vgrid={len(VGRID)}  mom_configs={len(MOM_CONFIGS)}")
    t0 = time.time()
    if args.proc > 1 and len(cases) > 20:
        with Pool(args.proc) as pool:
            results = [r for r in pool.map(work, cases) if r]
    else:
        results = [r for r in (work(c) for c in cases) if r]
    print(f"computed {len(results)} wells in {time.time()-t0:.1f}s")

    methods = list(results[0]["preds"].keys())
    agg = {m: pooled([r["preds"][m] for r in results], [r["true"] for r in results]) for m in methods}

    pers = agg["pers"]
    print(f"\n[SANITY] persistence pooled = {pers:.4f} ft  (公式 15.9099 / exp001)")
    print(f"[REF] oracle level+slope(線形天井, cf exp087 6.70) = {agg['oracle_levelslope']:.4f}")
    print(f"[REF] oracle level only(within床, cf 9.04)        = {agg['oracle_level']:.4f}")

    print(f"\n{'method':28} {'pooled':>9} {'Δ vs pers':>10}")
    print("-" * 50)
    ORACLES = ("pers", "oracle_levelslope", "oracle_level")
    order = sorted([m for m in methods if m not in ("pers",)], key=lambda m: agg[m])
    for m in ["pers"] + order:
        print(f"{m:28} {agg[m]:9.4f} {agg[m]-pers:+10.4f}")
    nonoracle = sorted([m for m in methods if m not in ORACLES], key=lambda m: agg[m])

    # 識別性診断(壁の正体)
    print("\n--- 識別性: corr(decoded, true) [>0.2 で GR が当てている] ---")
    diag = {}
    for m in ["lin_free"] + [k for k in methods if k.startswith("mom_exp")]:
        d = identifiability(results, m)
        diag[m] = d
        print(f"  {m:28} level_corr={d['level_corr']:+.3f}  slope_corr={d['slope_corr']:+.3f}")

    best = nonoracle[0]
    best_lc = (diag.get(best, {}) or {}).get("level_corr")
    print(f"\n>>> BEST(非oracle) = {best}  pooled={agg[best]:.4f}  Δ vs persistence={agg[best]-pers:+.4f}")
    verdict = "GO" if (agg[best] <= pers - 1.0 and (best_lc or 0) > 0.2) else "NO-GO"
    print(f">>> 判定: {verdict}  (基準: Δ≤-1.0ft かつ best の level_corr>0.2)")

    summary = dict(n_wells=len(results), persistence=pers,
                   oracle_levelslope=agg["oracle_levelslope"], oracle_level=agg["oracle_level"],
                   pooled={m: agg[m] for m in methods},
                   best_nonoracle=best, best_rmse=agg[best], best_delta=agg[best] - pers,
                   identifiability=diag, verdict=verdict)
    (OUT / "phase0_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n-> {OUT/'phase0_summary.json'}")

    _figs(results, agg, diag, pers)


def _figs(results, agg, diag, pers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass

    # 図1: 手法別 pooled RMSE バー
    fig, ax = plt.subplots(figsize=(11, 6))
    ms = ["pers"] + sorted([m for m in agg if m not in ("pers", "oracle_levelslope", "oracle_level")],
                           key=lambda m: agg[m]) + ["oracle_level", "oracle_levelslope"]
    vals = [agg[m] for m in ms]
    colors = ["gray"] + ["steelblue"] * (len(ms) - 3) + ["seagreen", "darkgreen"]
    ax.bar(range(len(ms)), vals, color=colors)
    ax.axhline(pers, ls="--", c="k", lw=1, label=f"persistence {pers:.2f}")
    ax.axhline(agg["oracle_levelslope"], ls=":", c="green", lw=1,
               label=f"oracle level+slope {agg['oracle_levelslope']:.2f}")
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("honest 773 フル pooled RMSE (ft)")
    ax.set_title("exp088 Phase0: モメンタムPF / 線形自由探索 vs persistence(生GR emission)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_phase0_bars.png", dpi=120)
    print(f"-> {OUT/'fig_phase0_bars.png'}")

    # 図2: 識別性散布(lin_free の decoded vs true level / slope)
    m = "lin_free"
    dl, tl, ds, ts = [], [], [], []
    for r in results:
        last = r["last"]; x = r["x"]; true = r["true"]; pred = r["preds"][m]
        ok = ~np.isnan(true)
        if ok.sum() < 5:
            continue
        dl.append(np.mean(pred[ok]) - last); tl.append(np.mean(true[ok]) - last)
        if np.ptp(x[ok]) > 0:
            ds.append(np.polyfit(x[ok], pred[ok], 1)[0]); ts.append(np.polyfit(x[ok], true[ok], 1)[0])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (a, b, nm, c) in zip(axes, [(tl, dl, "level offset (ft)", diag[m]["level_corr"]),
                                        (ts, ds, "slope (TVT/col)", diag[m]["slope_corr"])]):
        ax.scatter(a, b, s=8, alpha=0.4)
        lim = np.percentile(np.abs(a + b), 98) if (a + b) else 1
        ax.plot([-lim, lim], [-lim, lim], "r--", lw=1, label="y=x")
        ax.set_xlabel(f"true {nm}"); ax.set_ylabel(f"GR-decoded {nm}")
        ax.set_title(f"{nm}: corr={c:+.3f}")
        ax.axhline(0, c="gray", lw=0.5); ax.axvline(0, c="gray", lw=0.5)
        ax.legend(fontsize=8)
    fig.suptitle("exp088 Phase0 識別性: GR は level/slope を当てられるか(corr≈0 なら壁=情報不在)")
    fig.tight_layout(); fig.savefig(OUT / "fig_phase0_identifiability.png", dpi=120)
    print(f"-> {OUT/'fig_phase0_identifiability.png'}")


if __name__ == "__main__":
    main()

"""
exp078 — 「GR曲線を1本の紐として typewell の TVT-GR 曲線に弾性マッチ」honest 773フル検証
=========================================================================================

ユーザ提案(人間の地質家的直感):
  TVT-GR 曲線で位置的に連続する点を紐(string)のようにつなぎ、「この特徴的構造は
  typewell のここにマッチしそう」という対応付けを大域整合性が最大になるよう解く。

本質 = 生の GR差分場(heatmap[i,j]=|GR_hw[j]-GR_tw[i]|)の上で、build区間(既知TVT)に
アンカーした経路を「連続性ペナルティ付きの最適 Viterbi(動的計画法)」で通す。
これは exp077 の anchored 貪欲decode を (a)CNN場でなく生GR場に、(b)貪欲でなく大域最適DPに、
(c)6本でなく773フル honest pooled RMSE に、拡張したもの。CNN学習は不要=決定論で数分。

★CV鉄則(CLAUDE.md): persistence を同一ハーネスで併測し 15.9099 を再現できれば集計健全。
  λ(連続性強度)は全域スイープし「最良λでも persistence(15.91)を割れるか」を上限として見る。

loader は exp077/quick_rmse.py の load_ctx を torch 非依存に複製(persistence一致が複製の検算)。
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
GROUPS_CSV = ROOT / "EDA" / "typewell_groups.csv"
OUT = Path(__file__).resolve().parent

# ---- パネル幾何(exp077 と完全一致) ----
T_GRID_STEP = 0.5
T_H, T_F = 128, 128
T = T_H + T_F
H_S = 12
H_H, H_F = 64, 704
H = H_H + H_F
SAVGOL_WIN = 51


# ======================= exp077 load_ctx の torch非依存 複製 =======================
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
    x = x[:need]
    return x.reshape(n_cols, block).mean(axis=1)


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
    z = h["Z"].to_numpy()
    md = h["MD"].to_numpy()

    center = int(np.abs(grid - last_known).argmin())
    t_gr_c, t_mask = _crop_1d(t_gr_grid, center + 1, T_H, T_F)
    t_tvt_c, _ = _crop_1d(grid, center + 1, T_H, T_F, fill=last_known)

    k_gr, k_z, k_tvt = gr[:ps + 1], z[:ps + 1], tvt_in[:ps + 1]
    k_gr_cols = _block_mean(k_gr[::-1], H_H, H_S)[::-1]
    k_tvt_cols = _block_mean(k_tvt[::-1], H_H, H_S)[::-1]

    f_gr = gr[ps + 1:]
    f_tvt_true = tvt_true[ps + 1:]
    n_future = len(f_gr)
    f_gr_cols = _block_mean(f_gr, H_F, H_S)
    f_tvt_cols = _block_mean(np.nan_to_num(f_tvt_true, nan=last_known), H_F, H_S)

    h_gr = np.concatenate([k_gr_cols, f_gr_cols])
    n_f_valid = int(min(H_F, np.ceil(n_future / H_S)))
    h_mask = np.zeros(H); h_mask[:H_H] = 1.0; h_mask[H_H:H_H + n_f_valid] = 1.0

    eval_rows = np.flatnonzero(np.isnan(tvt_in))
    eval_true = tvt_true[eval_rows]
    eval_pos = eval_rows - (ps + 1)
    eval_col = eval_pos // H_S

    return dict(case=case, t_gr=t_gr_c, t_tvt=t_tvt_c, t_mask=t_mask,
                h_gr=h_gr, h_mask=h_mask, center_row=int(np.abs(t_tvt_c - last_known).argmin()),
                last_known=last_known, eval_true=eval_true.astype(np.float64),
                eval_col=eval_col.astype(np.int64))


# =============================== コスト場(視覚的ズレの定量化) ===============================
BIG = 1e9


def build_fields(ctx):
    """生GR差分場系の (T,H) コスト場(低い=よく一致)。無効型井行は BIG。"""
    t_gr = ctx["t_gr"].astype(float)
    h_gr = ctx["h_gr"].astype(float)
    tvalid = ctx["t_mask"].astype(bool)

    raw = np.abs(h_gr[None, :] - t_gr[:, None])                       # 生GR差
    off = np.median(h_gr) - np.median(t_gr[tvalid])                   # well単位の校正(level)差を除去
    calib = np.abs((h_gr - off)[None, :] - t_gr[:, None])
    dt, dh = np.gradient(t_gr), np.gradient(h_gr)                     # 微分domain(level offset消去)
    deriv = np.abs(dh[None, :] - dt[:, None])
    combo = None  # raw+deriv の正規化和は下で

    fields = {"raw": raw, "calib": calib, "deriv": deriv}
    # スケール正規化(有効値の中央値で割る)→ λ を変種間で比較可能に
    norm = {}
    for k, f in fields.items():
        v = f[tvalid, :]
        s = np.median(v[np.isfinite(v)]) + 1e-9
        fn = f / s
        fn[~tvalid, :] = BIG
        norm[k] = fn
    # combo = raw(正規化) + deriv(正規化)
    cb = norm["raw"].copy()
    cb[tvalid, :] = norm["raw"][tvalid, :] + norm["deriv"][tvalid, :]
    norm["combo"] = cb
    return norm


# =============================== 大域整合性デコード(TVTの動かし方) ===============================
def viterbi(field, ctx, lam):
    """最適 Viterbi: build区間の last_known にアンカーし、連続性 lam*|ΔTVT| で経路を通す。"""
    tvt = ctx["t_tvt"].astype(float)
    last = ctx["last_known"]
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None, 0
    fcost = field[:, H_H:H_H + nf]                      # (T, nf)
    base = np.abs(tvt[:, None] - tvt[None, :])          # (T,T) TVT差(ft)
    D = fcost[:, 0] + lam * np.abs(tvt - last)          # PS(last_known)からの遷移
    back = np.empty((nf, T), np.int32)
    back[0] = np.arange(T)
    for c in range(1, nf):
        M = D[None, :] + lam * base                     # M[i,prev]
        bp = M.argmin(1)
        D = fcost[:, c] + M[np.arange(T), bp]
        back[c] = bp
    end = int(np.argmin(D))
    path = np.empty(nf, np.int32)
    path[-1] = end
    for c in range(nf - 1, 0, -1):
        path[c - 1] = back[c, path[c]]
    return tvt[path], nf


def greedy(field, ctx, lam):
    """exp077 相当の貪欲 anchored decode(比較用)。"""
    tvt = ctx["t_tvt"].astype(float)
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None, 0
    fcost = field[:, H_H:H_H + nf]
    rows = np.arange(T)
    prev = ctx["center_row"]
    out = np.empty(nf, np.int32)
    for c in range(nf):
        tot = fcost[:, c] + lam * np.abs(rows - prev)
        prev = int(tot.argmin())
        out[c] = prev
    return tvt[out], nf


def eval_pred(pred_fut, nf, ctx):
    cols = ctx["eval_col"]
    pred = np.full(len(cols), ctx["last_known"], np.float64)
    inside = (cols >= 0) & (cols < nf)
    pred[inside] = pred_fut[cols[inside]]
    return pred, ctx["eval_true"]


# =============================== ワーカ ===============================
VARIANTS = ["raw", "calib", "deriv", "combo"]
LAMS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]


def work(case):
    split_dir = INPUT / "train"
    ctx = load_ctx(case, split_dir)
    if ctx is None:
        return None
    fields = build_fields(ctx)
    out = {}
    # persistence
    cols = ctx["eval_col"]
    pers = np.full(len(cols), ctx["last_known"], np.float64)
    out["__pers__"] = (pers, ctx["eval_true"])
    for v in VARIANTS:
        for lam in LAMS:
            pf, nf = viterbi(fields[v], ctx, lam)
            if pf is None:
                continue
            out[f"vit|{v}|{lam}"] = eval_pred(pf, nf, ctx)
        # greedy のみ raw で1本(比較)
    pf, nf = greedy(fields["raw"], ctx, 0.1)
    if pf is not None:
        out["greedy|raw|0.1"] = eval_pred(pf, nf, ctx)
    return out


def pooled(pairs):
    p = np.concatenate([a for a, _ in pairs])
    t = np.concatenate([b for _, b in pairs])
    ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def main():
    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    print(f"wells={len(cases)}  variants={VARIANTS}  lams={LAMS}")
    t0 = time.time()
    nproc = 9
    with Pool(nproc) as pool:
        results = [r for r in pool.map(work, cases) if r]
    print(f"computed {len(results)} wells in {time.time()-t0:.1f}s ({nproc} procs)")

    # 集計
    agg = {}
    for r in results:
        for k, pair in r.items():
            agg.setdefault(k, []).append(pair)

    pers_rmse = pooled(agg["__pers__"])
    print(f"\n[SANITY] persistence pooled = {pers_rmse:.4f} ft  (公式 15.9099 / exp001)")

    rows = []
    for v in VARIANTS:
        for lam in LAMS:
            k = f"vit|{v}|{lam}"
            if k in agg:
                r = pooled(agg[k])
                rows.append((v, lam, r))
    rows.sort(key=lambda x: x[2])
    print(f"\n{'variant':8} {'lam':>6} {'pooled_RMSE':>12} {'Δ vs pers':>10}")
    print("-" * 40)
    for v, lam, r in rows:
        print(f"{v:8} {lam:6.2f} {r:12.4f} {r-pers_rmse:+10.4f}")
    gk = "greedy|raw|0.1"
    if gk in agg:
        gr = pooled(agg[gk])
        print(f"\ngreedy raw lam0.1: {gr:.4f}  (Δ {gr-pers_rmse:+.4f})")

    best = rows[0]
    print(f"\n>>> BEST: {best[0]} lam={best[1]}  pooled={best[2]:.4f}  Δ vs persistence={best[2]-pers_rmse:+.4f}")
    print(">>> persistence=15.91, single HGB(honest)=10.41, blend=8.258. 目標 standalone ~11ft。")

    summary = dict(persistence=pers_rmse, best_variant=best[0], best_lam=best[1],
                   best_rmse=best[2], n_wells=len(results),
                   table=[dict(variant=v, lam=lam, rmse=r) for v, lam, r in rows])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n-> {OUT/'summary.json'}")

    # 図: λ曲線(変種別) + persistence/HGB 基準線
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    fig, ax = plt.subplots(figsize=(9, 6))
    for v in VARIANTS:
        xs = [lam for lam in LAMS if f"vit|{v}|{lam}" in agg]
        ys = [pooled(agg[f"vit|{v}|{lam}"]) for lam in xs]
        ax.plot(xs, ys, marker="o", label=f"Viterbi {v}")
    ax.axhline(pers_rmse, ls="--", c="k", label=f"persistence {pers_rmse:.2f}")
    ax.axhline(10.41, ls=":", c="green", label="single HGB honest 10.41")
    ax.axhline(11.0, ls=":", c="red", label="目標 standalone 11.0")
    ax.set_xlabel("連続性ペナルティ λ (cost/ft) — 大=persistenceに収束, 小=点argmin")
    ax.set_ylabel("honest 773フル pooled RMSE (ft)")
    ax.set_title("exp078 GR紐マッチ(生GR差分場+大域整合Viterbi) honest 773フル\n"
                 "あなたの「紐の大域整合」案を直接測定")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_lambda_sweep.png", dpi=120)
    print(f"-> {OUT/'fig_lambda_sweep.png'}")


if __name__ == "__main__":
    main()

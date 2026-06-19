"""
exp080 — 「形状(配置)マッチ + 物理制約 + 大域整合」で GRエイリアスを克服できるか (honest 773フル)
=====================================================================================

ユーザ提案(exp078の改良): exp078は局所コストが「1点のGR値の差」=山一つしか見ない=エイリアスに弱い。
本実験はユーザの4要素を実装:
  ① 局所"形状"コスト = 窓つき正規化相互相関(NCC)。複数の山谷の配置で照合(=他の山谷との関係で候補を絞る)。
     振幅スケール不変=ノイズ頑健(人間の目)。マルチスケール(窓幅)で粗→細。
  ② 物理制約バンド = 列ごとのTVT変化を |ΔTVT + Δz| ≤ R(dip由来) に制限。
     既知の坑跡 Z(Δz)とフィールドdipで TVT 可動域を物理的に縛る。center=0(純smooth)/center=-Δz(物理)切替。
  ③ 大域整合 = そのコスト場上の最適 Viterbi(DP, 後戻り)。
  (反復/粗→細はマルチスケールNCCとして内包)

評価: honest 773フル pooled RMSE。persistence(15.9099)併測=ハーネス健全性。exp078 raw最良15.81と比較。
loader は exp077/exp078 と同一パネル幾何 + h_z(物理バンド用)を返す torch非依存複製。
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
OUT = Path(__file__).resolve().parent

T_GRID_STEP = 0.5
T_H, T_F = 128, 128
T = T_H + T_F
H_S = 12
H_H, H_F = 64, 704
H = H_H + H_F
SAVGOL_WIN = 51
BIG = 1e9


def _crop_1d(arr, center, hist, fut, fill=0.0):
    n = len(arr); i0, i1 = center - hist, center + fut
    lo, hi = max(i0, 0), min(i1, n)
    seg = np.pad(arr[lo:hi].astype(float), (max(0, -i0), max(0, i1 - n)), constant_values=fill)
    mask = np.pad(np.ones(hi - lo), (max(0, -i0), max(0, i1 - n)))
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

    tvt_in = h["TVT_input"].to_numpy(); tvt_true = h["TVT"].to_numpy()
    known = ~np.isnan(tvt_in)
    if known.sum() < 2 or known.all():
        return None
    ps = int(np.flatnonzero(known)[-1]); last_known = float(tvt_in[ps])

    gr = pd.Series(h["GR"].to_numpy()).interpolate().bfill().ffill().to_numpy()
    if len(gr) > SAVGOL_WIN:
        gr = savgol_filter(gr, SAVGOL_WIN, 2)
    z = h["Z"].to_numpy()

    center = int(np.abs(grid - last_known).argmin())
    t_gr_c, t_mask = _crop_1d(t_gr_grid, center + 1, T_H, T_F)
    t_tvt_c, _ = _crop_1d(grid, center + 1, T_H, T_F, fill=last_known)

    k_gr_cols = _block_mean(gr[:ps + 1][::-1], H_H, H_S)[::-1]
    k_z_cols = _block_mean(z[:ps + 1][::-1], H_H, H_S)[::-1]
    f_gr = gr[ps + 1:]; n_future = len(f_gr)
    f_gr_cols = _block_mean(f_gr, H_F, H_S)
    f_z_cols = _block_mean(z[ps + 1:], H_F, H_S)
    h_gr = np.concatenate([k_gr_cols, f_gr_cols])
    h_z = np.concatenate([k_z_cols, f_z_cols])
    n_f_valid = int(min(H_F, np.ceil(n_future / H_S)))
    h_mask = np.zeros(H); h_mask[:H_H] = 1.0; h_mask[H_H:H_H + n_f_valid] = 1.0

    eval_rows = np.flatnonzero(np.isnan(tvt_in))
    eval_true = tvt_true[eval_rows]
    eval_col = (eval_rows - (ps + 1)) // H_S
    return dict(case=case, t_gr=t_gr_c, t_tvt=t_tvt_c, t_mask=t_mask, h_gr=h_gr, h_z=h_z,
                h_mask=h_mask, center_row=int(np.abs(t_tvt_c - last_known).argmin()),
                last_known=last_known, eval_true=eval_true.astype(np.float64),
                eval_col=eval_col.astype(np.int64))


# ========================= ① 形状(配置)コスト: 窓つきNCC =========================
def _resample_mat(Wn, L):
    """長さ Wn の窓 -> 長さ L へ線形リサンプルする (L,Wn) 行列。"""
    xo = np.linspace(0, 1, Wn); xn = np.linspace(0, 1, L)
    M = np.zeros((L, Wn))
    for a, x in enumerate(xn):
        j = min(max(np.searchsorted(xo, x) - 1, 0), Wn - 2)
        tt = (x - xo[j]) / (xo[j + 1] - xo[j])
        M[a, j] = 1 - tt; M[a, j + 1] = tt
    return M


def _norm_windows(sig, half, L, Mres):
    """各中心で ±half サンプルの窓を L にリサンプル+平均除去+単位ノルム。(N,L)。"""
    N = len(sig); Wn = 2 * half + 1
    pad = np.pad(sig, half, mode="edge")
    idx = np.arange(N)[:, None] + np.arange(Wn)[None, :]
    win = pad[idx] @ Mres.T                      # (N,L)
    win = win - win.mean(1, keepdims=True)
    nrm = np.linalg.norm(win, axis=1, keepdims=True); nrm[nrm < 1e-6] = 1.0
    return win / nrm


def shape_cost(ctx, scales, L=21):
    """マルチスケール窓NCC コスト場 (T,H)。低い=形状一致。無効型井行=BIG。
    scales: [(A_md, B_tvt), ...] A_md=水平窓半幅[ft], B_tvt=型井窓半幅[ft]。"""
    t_gr = ctx["t_gr"].astype(float); h_gr = ctx["h_gr"].astype(float)
    tvalid = ctx["t_mask"].astype(bool)
    field = np.zeros((T, H))
    for A_md, B_tvt in scales:
        hh = max(1, int(round(A_md / H_S)))       # 水平窓: 列数(1列=12ft)
        th = max(1, int(round(B_tvt / T_GRID_STEP)))  # 型井窓: 行数(1行=0.5ft)
        Mh = _resample_mat(2 * hh + 1, L)
        Mt = _resample_mat(2 * th + 1, L)
        hw = _norm_windows(h_gr, hh, L, Mh)       # (H,L)
        tw = _norm_windows(t_gr, th, L, Mt)       # (T,L)
        ncc = tw @ hw.T                           # (T,H) in [-1,1]
        field += (1.0 - ncc)
    field /= len(scales)
    field[~tvalid, :] = BIG
    return field


# ========================= ②③ 物理バンド付き 大域整合 Viterbi =========================
def viterbi_phys(field, ctx, lam, R, use_dz):
    """最適Viterbi。連続性 lam*|ΔTVT (+Δz)| + 物理ハードバンド |ΔTVT (+Δz)| <= R。
    use_dz=True: 既知Δz中心の物理バンド / False: 0中心(純dip平滑)。"""
    tvt = ctx["t_tvt"].astype(float); last = ctx["last_known"]
    hz = ctx["h_z"]
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None, 0
    fcost = field[:, H_H:H_H + nf]
    dz_fut = np.diff(hz[H_H - 1:H_H + nf])        # 列c の Δz (col c - col c-1), len nf
    base = tvt[:, None] - tvt[None, :]            # (T,T) ΔTVT = tvt[i]-tvt[prev]
    # 初期(PS=last_knownから列0へ): center on -dz0
    dz0 = hz[H_H] - hz[H_H - 1] if use_dz else 0.0
    d0 = (tvt - last) + (dz0 if use_dz else 0.0)
    D = fcost[:, 0] + lam * np.abs(d0) + np.where(np.abs(d0) > R, BIG, 0.0)
    back = np.empty((nf, T), np.int32); back[0] = np.arange(T)
    for c in range(1, nf):
        dzc = dz_fut[c - 1] if use_dz else 0.0
        dev = base + dzc                          # ΔTVT + Δz (物理期待からの逸脱)
        trans = lam * np.abs(dev) + np.where(np.abs(dev) > R, BIG, 0.0)
        M = D[None, :] + trans
        bp = M.argmin(1)
        D = fcost[:, c] + M[np.arange(T), bp]
        back[c] = bp
    end = int(np.argmin(D))
    path = np.empty(nf, np.int32); path[-1] = end
    for c in range(nf - 1, 0, -1):
        path[c - 1] = back[c, path[c]]
    return tvt[path], nf


def eval_pred(pred_fut, nf, ctx):
    cols = ctx["eval_col"]
    pred = np.full(len(cols), ctx["last_known"], np.float64)
    inside = (cols >= 0) & (cols < nf)
    pred[inside] = pred_fut[cols[inside]]
    return pred, ctx["eval_true"]


# ========================= configs =========================
# scales(A_md水平ft, B_tvt型井ft): 粗(大窓=配置)→細(小窓)
SCALES = [(120.0, 30.0), (60.0, 15.0), (30.0, 8.0)]
CONFIGS = [
    dict(name="shape lam0.4 R8 dip",   lam=0.4, R=8.0,  use_dz=False),
    dict(name="shape lam0.8 R6 dip",   lam=0.8, R=6.0,  use_dz=False),
    dict(name="shape lam0.4 R8 PHYS",  lam=0.4, R=8.0,  use_dz=True),
    dict(name="shape lam0.8 R6 PHYS",  lam=0.8, R=6.0,  use_dz=True),
    dict(name="shape lam1.6 R4 PHYS",  lam=1.6, R=4.0,  use_dz=True),
    dict(name="shape lam0.2 R12 PHYS", lam=0.2, R=12.0, use_dz=True),
]


def work(case):
    ctx = load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    field = shape_cost(ctx, SCALES)
    cols = ctx["eval_col"]
    out = {"__pers__": (np.full(len(cols), ctx["last_known"]), ctx["eval_true"])}
    for cfg in CONFIGS:
        pf, nf = viterbi_phys(field, ctx, cfg["lam"], cfg["R"], cfg["use_dz"])
        if pf is not None:
            out[cfg["name"]] = eval_pred(pf, nf, ctx)
    return out


def pooled(pairs):
    p = np.concatenate([a for a, _ in pairs]); t = np.concatenate([b for _, b in pairs])
    ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def main():
    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    print(f"wells={len(cases)} scales={SCALES}")
    t0 = time.time()
    with Pool(9) as pool:
        results = [r for r in pool.map(work, cases) if r]
    print(f"computed {len(results)} wells in {time.time()-t0:.1f}s")
    agg = {}
    for r in results:
        for k, pair in r.items():
            agg.setdefault(k, []).append(pair)
    pers = pooled(agg["__pers__"])
    print(f"\n[SANITY] persistence pooled = {pers:.4f} (公式15.9099)")
    rows = sorted(((c["name"], pooled(agg[c["name"]])) for c in CONFIGS if c["name"] in agg),
                  key=lambda x: x[1])
    print(f"\n{'config':22} {'pooled':>10} {'Δ vs pers':>10}")
    print("-" * 46)
    for name, r in rows:
        print(f"{name:22} {r:10.4f} {r-pers:+10.4f}")
    best = rows[0]
    print(f"\n>>> BEST {best[0]} = {best[1]:.4f}  Δ={best[1]-pers:+.4f}")
    print(">>> 比較: persistence 15.91 / exp078 raw最良 15.81 / 目標 standalone ~11")
    (OUT / "summary.json").write_text(json.dumps(
        dict(persistence=pers, best=best[0], best_rmse=best[1],
             table=[dict(config=n, rmse=r) for n, r in rows]), indent=2))
    print(f"-> {OUT/'summary.json'}")


if __name__ == "__main__":
    main()

"""
exp122 — CNN-SDF ヒートマップを「マクロ(坑井全体)」でなく PS と同じ発想の
         "現時点 → 次のステップ" のローカル窓で作り、SDF 場の正解曲線を重ねる。

背景
----
exp042/exp092 の CNN-SDF パネルは PS 先の評価ゾーン全体(~700列 × 16ft ≈ 11,000ft)を
一枚に詰めた "マクロ" ビューだった。評価ゾーンの TVT は地層に沿ってほぼ一定(全域でも
ドリフト ~10ft 規模)なので、マクロでは正解曲線がほぼ水平に潰れ、局所の GR マッチ構造が
見えにくい。

本スクリプトは「現時点(current point)」を PS から評価ゾーン内へ前進させながら、
そこから "次のステップ" ぶん前方 [current_md, current_md + W] の **ローカル窓**で
ヒートマップを作る。各窓につき以下を 1 枚の PNG にまとめる:

  (1) SDF 場 (符号付き縦距離 ft = h_TVT[col] - typewell_TVT[row]) + 正解曲線(SDF=0 等高線)
  (2) GR 共分散ヒートマップ(プレーン)           … 「現時点→次ステップのヒートマップ」
  (3) GR 共分散ヒートマップ + 正解曲線を重ねたもの … 「SDF 場の正解曲線を重ねたヒートマップ」
  (4) GR 差(|h_GR - t_GR|)ヒートマップ + 正解曲線 … マッチ距離ビュー(CNN-SDF の実入力相当)

軸
--
  縦(行) = 型井 TVT [current_TVT ± B] を 0.5ft グリッドに補間した GR(深いほど下)
  横(列) = 水平坑井 MD [current_md, current_md + W] の 1ft ネイティブ GR

正解曲線(SDF 場の正解)= 各列 j の真の TVT h_tvt[j] を縦軸 TVT にそのままプロットした線。
これは SDF[i,j]=(h_tvt[j]-tvt_grid[i]) の零等高線そのもの。train 井は評価ゾーンでも
真の TVT を持つので描ける。

定義は exp042/cnn_sdf_core.py に忠実:
  sdf[i,j]  = (h_tvt[j] - t_tvt[i]) / 40, clip(-3,3)   (本スクリプトは ft 表示)
  diff[i,j] = (h_gr[j]  - t_gr[i])  / 40

使い方:
  EXP/exp008/.venv/bin/python EXP/exp122/make_local_sdf_heatmaps.py \
      --n-wells 10 --windows-per-well 5 --window-ft 300 --band-ft 40
"""
import os, glob, argparse, json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401  日本語の文字化け防止
except Exception:
    pass

# ---------------------------------------------------------------- パス解決
IS_KAGGLE = os.path.exists("/kaggle")
if IS_KAGGLE:
    DATA_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
else:
    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "input")
DATA_DIR = os.path.abspath(DATA_DIR)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "out")

SDF_SCALE = 40.0  # exp042 と同じ正規化


# ---------------------------------------------------------------- データ
def load_well(well):
    """horizontal/typewell を読み、PS と評価ゾーンを返す。失敗時 None。"""
    hp = os.path.join(DATA_DIR, "train", f"{well}__horizontal_well.csv")
    tp = os.path.join(DATA_DIR, "train", f"{well}__typewell.csv")
    if not (os.path.exists(hp) and os.path.exists(tp)):
        return None
    h = pd.read_csv(hp)
    t = pd.read_csv(tp).sort_values("TVT").reset_index(drop=True)
    if "TVT" not in h.columns or h["TVT_input"].isna().sum() == 0:
        return None  # 評価ゾーン無し(= test 形式や不正)
    if h["TVT"].isna().all():
        return None
    ps_idx = int(np.flatnonzero(h["TVT_input"].isna().values)[0])  # 評価ゾーン開始行
    return {
        "well": well,
        "md": h["MD"].to_numpy(float),
        "h_tvt": h["TVT"].to_numpy(float),        # 真の TVT(train は評価ゾーンも既知)
        "h_gr": h["GR"].to_numpy(float),          # 欠損あり(~40%)
        "ps_idx": ps_idx,
        "t_tvt": t["TVT"].to_numpy(float),
        "t_gr": t["GR"].to_numpy(float),
    }


def interp_fill(x):
    """1D の NaN を線形補間 + 端は最近傍で埋める。全 NaN ならそのまま。"""
    x = np.asarray(x, float).copy()
    m = np.isfinite(x)
    if m.sum() == 0:
        return x
    idx = np.arange(len(x))
    x[~m] = np.interp(idx[~m], idx[m], x[m])
    return x


def zscore_local(v):
    """窓内の有限値で z 標準化。NaN は 0 に。"""
    v = np.asarray(v, float).copy()
    m = np.isfinite(v)
    if m.sum() < 2:
        return np.zeros_like(v)
    mu, sd = np.nanmean(v[m]), np.nanstd(v[m])
    z = (v - mu) / (sd + 1e-9)
    z[~m] = 0.0
    return z


# ---------------------------------------------------------------- ローカル窓
def build_local_window(w, current_md, window_ft, band_ft, t_grid_step=0.5):
    """
    現時点 current_md から前方 window_ft ぶんのローカル窓を構築。

    返り値 dict:
      md_cols  : (H,) 窓内の MD
      h_tvt    : (H,) 各列の真 TVT(正解曲線)
      h_gr_raw : (H,) 各列の GR(欠損は NaN のまま; カバレッジ算出用)
      h_gr     : (H,) 補間後 GR
      tvt_grid : (T,) 型井 TVT グリッド [c-B, c+B]
      t_gr     : (T,) tvt_grid 上に補間した型井 GR(範囲外は NaN)
      sdf, covar, diff_abs : (T,H) 各場
      current_tvt : 現時点の真 TVT(窓の中心)
    """
    md = w["md"]
    sel = (md >= current_md) & (md < current_md + window_ft)
    if sel.sum() < 10:
        return None
    md_cols = md[sel]
    h_tvt = w["h_tvt"][sel]
    h_gr_raw = w["h_gr"][sel]
    if not np.isfinite(h_tvt).any():
        return None

    current_tvt = float(h_tvt[np.isfinite(h_tvt)][0])  # 窓先頭の真 TVT を中心に
    h_gr = interp_fill(h_gr_raw)

    # 型井 TVT グリッド(中心 ±band_ft, 深いほど大)
    tvt_grid = np.arange(current_tvt - band_ft, current_tvt + band_ft + 1e-9, t_grid_step)
    tt, tg = w["t_tvt"], w["t_gr"]
    order = np.argsort(tt)
    tt, tg = tt[order], tg[order]
    t_gr = np.interp(tvt_grid, tt, tg, left=np.nan, right=np.nan)  # 範囲外は NaN

    # --- 場 (T,H) ---
    # SDF: 符号付き縦距離(ft)。色は ±band_ft でクリップ、零等高線 = 正解曲線
    sdf = h_tvt[None, :] - tvt_grid[:, None]
    # GR 共分散: 窓内 z スコアの外積(正の尾根 = 同方向に振れる = マッチ候補)
    zt = zscore_local(t_gr)
    zh = zscore_local(h_gr)
    covar = zt[:, None] * zh[None, :]
    covar[~np.isfinite(t_gr)[:, None].repeat(len(h_gr), 1)] = np.nan  # 型井範囲外は無効
    # GR 差(|.|): 小さい = マッチ。CNN-SDF の実入力 (h_gr-t_gr)/40 の絶対値
    diff_abs = np.abs(h_gr[None, :] - t_gr[:, None])

    cov = float(np.isfinite(h_gr_raw).mean())  # 窓内 GR カバレッジ
    return dict(md_cols=md_cols, h_tvt=h_tvt, h_gr_raw=h_gr_raw, h_gr=h_gr,
                tvt_grid=tvt_grid, t_gr=t_gr, sdf=sdf, covar=covar,
                diff_abs=diff_abs, current_tvt=current_tvt, gr_cov=cov,
                drift=float(np.nanmax(h_tvt) - np.nanmin(h_tvt)))


# ---------------------------------------------------------------- 描画
def _imshow(ax, field, win, cmap, vmin, vmax, title, cbar_label):
    md = win["md_cols"]
    g = win["tvt_grid"]
    # extent はピクセルの「外縁」: セル中心 (md, g) を半ステップ外側に広げて
    # ラスタを正解曲線/等高線(=真座標)とサブピクセル精度で一致させる。
    mdstep = (md[-1] - md[0]) / (len(md) - 1) if len(md) > 1 else 1.0
    gstep = g[1] - g[0] if len(g) > 1 else 0.5
    im = ax.imshow(field, aspect="auto", origin="upper", cmap=cmap,
                   vmin=vmin, vmax=vmax,
                   extent=[md[0] - mdstep / 2, md[-1] + mdstep / 2,
                           g[-1] + gstep / 2, g[0] - gstep / 2])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("MD (ft)")
    ax.set_ylabel("型井 TVT (ft)")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(cbar_label, fontsize=8)
    return im


def _overlay_truth(ax, win, label=True):
    """正解曲線(真 TVT)と persistence(現時点 TVT 一定)を重ねる。"""
    ax.plot(win["md_cols"], win["h_tvt"], color="lime", lw=2.0,
            label="正解曲線 (SDF=0)")
    ax.axhline(win["current_tvt"], color="white", lw=1.0, ls="--", alpha=0.8,
               label="persistence (現時点TVT)")
    if label:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.6)


def render_window(win, well, current_md, window_ft, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    # (1) SDF 場 + 正解曲線
    band = (win["tvt_grid"][-1] - win["tvt_grid"][0]) / 2
    _imshow(axes[0, 0], win["sdf"], win, "RdBu_r", -band, band,
            "(1) SDF 場  (符号付き縦距離 ft)  + 正解曲線", "h_TVT - t_TVT (ft)")
    _overlay_truth(axes[0, 0], win)
    # SDF=0 等高線(黒点線)を緑曲線の「上」に重ねる = 正解曲線と一致することの自己検証
    md, g = win["md_cols"], win["tvt_grid"]
    axes[0, 0].contour(md, g, win["sdf"], levels=[0.0], colors="k",
                       linewidths=1.3, linestyles=":")

    # (2) GR 共分散ヒートマップ(プレーン) = 現時点→次ステップのヒートマップ
    cv = win["covar"]
    cmax = np.nanpercentile(np.abs(cv), 99) if np.isfinite(cv).any() else 1.0
    _imshow(axes[0, 1], cv, win, "seismic", -cmax, cmax,
            "(2) GR 共分散ヒートマップ (プレーン)", "z(t_GR)·z(h_GR)")

    # (3) GR 共分散 + 正解曲線(重ねたヒートマップ)
    _imshow(axes[1, 0], cv, win, "seismic", -cmax, cmax,
            "(3) GR 共分散 + SDF 正解曲線を重ねたもの", "z(t_GR)·z(h_GR)")
    _overlay_truth(axes[1, 0], win)

    # (4) GR 差 |h_GR - t_GR| + 正解曲線(マッチ距離; 小さいほどマッチ)
    da = win["diff_abs"]
    dmax = np.nanpercentile(da, 90) if np.isfinite(da).any() else 1.0
    _imshow(axes[1, 1], da, win, "viridis_r", 0, dmax,
            "(4) GR 差 |h_GR - t_GR| + 正解曲線", "|GR 差| (API)")
    _overlay_truth(axes[1, 1], win, label=False)

    drift = win["drift"]
    fig.suptitle(
        f"{well}  ローカル窓  現時点 MD={current_md:.0f}ft → +{window_ft:.0f}ft   "
        f"現時点 TVT={win['current_tvt']:.1f}ft  窓内ドリフト={drift:.1f}ft  "
        f"GR カバレッジ={win['gr_cov']*100:.0f}%",
        fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def render_overview(w, windows_md, window_ft, out_path):
    """坑井の評価ゾーン TVT 軌跡上に、ローカル窓の位置を箱で示す文脈図。"""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    md, tvt = w["md"], w["h_tvt"]
    ps_md = md[w["ps_idx"]]
    ax.plot(md, tvt, color="lime", lw=1.5, label="真 TVT")
    ax.axvline(ps_md, color="red", ls="--", lw=1.5, label="PS")
    ax.invert_yaxis()
    for k, cmd in enumerate(windows_md):
        ax.axvspan(cmd, cmd + window_ft, color="orange", alpha=0.18)
        ax.text(cmd + window_ft / 2, ax.get_ylim()[0], f"w{k}", ha="center",
                va="bottom", fontsize=8, color="darkorange")
    ax.set_xlabel("MD (ft)")
    ax.set_ylabel("TVT (ft)")
    ax.set_title(f"{w['well']}  評価ゾーンの TVT 軌跡とローカル窓位置", fontsize=11)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 井選択
def select_wells(n_wells, window_ft, min_cov=0.6, scan_limit=200):
    """評価ゾーンが十分長く GR カバレッジの高い train 井を、ドリフトに幅を持たせて選ぶ。"""
    files = sorted(glob.glob(os.path.join(DATA_DIR, "train", "*__horizontal_well.csv")))
    cands = []
    for f in files[:scan_limit]:
        well = os.path.basename(f).split("__")[0]
        w = load_well(well)
        if w is None:
            continue
        ev = np.flatnonzero(np.isnan(load_raw_input(f)))  # 評価ゾーン行
        if len(ev) == 0:
            continue
        ev_md = w["md"][ev]
        ev_len = ev_md[-1] - ev_md[0]
        if ev_len < window_ft * 2.5:
            continue
        cov = float(np.isfinite(w["h_gr"][ev]).mean())
        if cov < min_cov:
            continue
        drift = float(np.nanmax(w["h_tvt"][ev]) - np.nanmin(w["h_tvt"][ev]))
        cands.append((well, ev_len, cov, drift))
        if len(cands) >= n_wells * 3:
            break
    # ドリフトの大小を混ぜて多様性を出す(大ドリフト=曲線が動く井を必ず含める)
    cands.sort(key=lambda r: -r[3])  # ドリフト降順
    picked = []
    big = [c for c in cands if c[3] >= 20]
    small = [c for c in cands if c[3] < 20]
    # 半分を大ドリフト、半分を小ドリフトから
    nb = min(len(big), n_wells // 2)
    picked += big[:nb]
    picked += small[: n_wells - len(picked)]
    picked += big[nb: nb + (n_wells - len(picked))]
    return [p[0] for p in picked[:n_wells]]


def load_raw_input(hpath):
    """TVT_input 列のみ高速読み(評価ゾーン判定用)。"""
    s = pd.read_csv(hpath, usecols=["TVT_input"])["TVT_input"].to_numpy(float)
    return s


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=10)
    ap.add_argument("--windows-per-well", type=int, default=5)
    ap.add_argument("--window-ft", type=float, default=300.0, help="前方窓長(MD ft)")
    ap.add_argument("--band-ft", type=float, default=40.0, help="型井 TVT 半帯域(ft)")
    ap.add_argument("--wells", type=str, default="", help="カンマ区切りで井 ID を直接指定")
    ap.add_argument("--out", type=str, default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.wells:
        wells = [x.strip() for x in args.wells.split(",") if x.strip()]
    else:
        wells = select_wells(args.n_wells, args.window_ft)
    print(f"[exp122] DATA_DIR={DATA_DIR}")
    print(f"[exp122] selected {len(wells)} wells: {wells}")

    manifest = []
    n_img = 0
    for well in wells:
        w = load_well(well)
        if w is None:
            print(f"  skip {well} (load fail)")
            continue
        ps_idx = w["ps_idx"]
        ev_md = w["md"][ps_idx:]
        ev_start, ev_end = ev_md[0], ev_md[-1]
        # 現時点を PS から評価ゾーン内に等間隔に配置(最後の窓も収まるように)
        last_start = ev_end - args.window_ft
        if last_start <= ev_start:
            starts = [ev_start]
        else:
            starts = np.linspace(ev_start, last_start, args.windows_per_well)
        starts = [float(s) for s in starts]

        render_overview(w, starts, args.window_ft,
                        os.path.join(args.out, f"{well}_overview.png"))

        for k, cmd in enumerate(starts):
            win = build_local_window(w, cmd, args.window_ft, args.band_ft)
            if win is None:
                print(f"  skip {well} w{k} (window build fail @MD{cmd:.0f})")
                continue
            fn = f"{well}_w{k}_md{int(cmd)}.png"
            render_window(win, well, cmd, args.window_ft, os.path.join(args.out, fn))
            n_img += 1
            manifest.append(dict(well=well, window=k, current_md=cmd,
                                 current_tvt=win["current_tvt"],
                                 window_ft=args.window_ft, band_ft=args.band_ft,
                                 drift_ft=win["drift"], gr_cov=win["gr_cov"],
                                 file=fn))
            print(f"  [{n_img:02d}] {fn}  TVT={win['current_tvt']:.1f} "
                  f"drift={win['drift']:.1f} cov={win['gr_cov']*100:.0f}%")

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(dict(n_images=n_img, window_ft=args.window_ft,
                       band_ft=args.band_ft, wells=wells, items=manifest),
                  f, ensure_ascii=False, indent=2)
    print(f"[exp122] done. {n_img} window images + {len(wells)} overviews -> {args.out}")


if __name__ == "__main__":
    main()

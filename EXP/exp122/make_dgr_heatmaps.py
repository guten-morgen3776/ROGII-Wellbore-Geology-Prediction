"""
exp122 追加 — 平滑化した GR の ΔGR(深さ方向の勾配)ヒートマップを、平滑化強度を変えて数パターン。

背景
----
exp101([[exp101-gr-pos-is-tvt-relabeled]])のとおり、本プロジェクトで ΔGR は「深さ方向の
GR 変化(勾配 d(GR)/d(depth))」を指す。GR の絶対レベルは坑井ごとにオフセットして漂うが、
**勾配(変化のパターン)はレベルシフトに不変**でマッチングに使いやすい。ただし微分はノイズを
増幅するので、**まず適度に平滑化**してから ΔGR を取るのが定石。

本スクリプトは、ローカル窓(make_local_sdf_heatmaps と同じ「現時点→次ステップ」窓)について、
型井 GR・水平 GR をガウシアンで平滑化 → その勾配 ΔGR を計算し、型井 ΔGR(行=TVT)× 水平 ΔGR
(列=MD)を突き合わせたヒートマップを **平滑化強度 σ を変えて 1 列ずつ並べる**。

ヒートマップ(2 行 × σ パターン列):
  上段: ΔGR 共分散  cov[i,j] = z(Δt_GR)[i]·z(Δh_GR)[j]  … 正(赤)=勾配が同符号=形が一致
  下段: ΔGR 差(標準化) |z(Δh_GR)[j] − z(Δt_GR)[i]|     … 小(黄)=勾配の大きさ・符号が一致

各パネルに SDF 正解曲線(真 TVT 軌跡)を重ねる。勾配は型井=per-TVT-ft, 水平=per-MD-ft で
スケールが違う(評価ゾーンは水平の TVT 変化が小さい)ため、突合せは z 標準化で行う。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp122/make_dgr_heatmaps.py \
      --n-wells 10 --windows-per-well 5 --window-ft 300 --band-ft 40 \
      --sigmas 1,2,4,8,16
"""
import os, argparse, json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass
from scipy.ndimage import gaussian_filter1d

# 既存実装のヘルパーを再利用(窓構築・井選択・描画・パス解決)
from make_local_sdf_heatmaps import (
    load_well, build_local_window, select_wells, zscore_local,
    _imshow, _overlay_truth, OUT_DIR, DATA_DIR,
)


def smooth_deriv(v, spacing, sigma_ft):
    """GR をガウシアン σ_ft で平滑化した上での 1 次微分(per ft)。NaN は補間→復元。"""
    v = np.asarray(v, float)
    m = np.isfinite(v)
    out = np.full_like(v, np.nan)
    if m.sum() < 3:
        return out
    idx = np.arange(len(v))
    vv = v.copy()
    vv[~m] = np.interp(idx[~m], idx[m], v[m])
    sig = max(sigma_ft / spacing, 0.5)  # サンプル単位の σ
    d = gaussian_filter1d(vv, sig, order=1) / spacing  # 平滑化 GR の勾配(per ft)
    d[~m] = np.nan
    return d


def dgr_fields(win, sigma_ft):
    """ある σ での ΔGR 共分散・標準化差ヒートマップ。"""
    t_gr, h_gr = win["t_gr"], win["h_gr"]
    md = win["md_cols"]
    mdsp = float(np.median(np.diff(md))) if len(md) > 1 else 1.0
    dt = smooth_deriv(t_gr, 0.5, sigma_ft)     # 型井: 0.5ft グリッド
    dh = smooth_deriv(h_gr, mdsp, sigma_ft)    # 水平: MD ~1ft
    zt, zh = zscore_local(dt), zscore_local(dh)
    nan_row = ~np.isfinite(dt)
    cov = zt[:, None] * zh[None, :]
    cov[nan_row, :] = np.nan
    zdiff = np.abs(zh[None, :] - zt[:, None])
    zdiff[nan_row, :] = np.nan
    return cov, zdiff


def render_dgr(win, well, current_md, window_ft, sigmas, out_path):
    n = len(sigmas)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 8.6), squeeze=False)
    for c, sig in enumerate(sigmas):
        cov, zdiff = dgr_fields(win, sig)
        cmax = np.nanpercentile(np.abs(cov), 99) if np.isfinite(cov).any() else 1.0
        dmax = np.nanpercentile(zdiff, 90) if np.isfinite(zdiff).any() else 1.0
        _imshow(axes[0, c], cov, win, "seismic", -cmax, cmax,
                f"ΔGR 共分散  σ={sig}ft", "z(Δt)·z(Δh)")
        _overlay_truth(axes[0, c], win, label=(c == 0))
        _imshow(axes[1, c], zdiff, win, "viridis_r", 0, dmax,
                f"|ΔGR 差(標準化)|  σ={sig}ft", "|z(Δh)−z(Δt)|")
        _overlay_truth(axes[1, c], win, label=False)
    fig.suptitle(
        f"{well}  ΔGR(平滑化GRの勾配)ヒートマップ  σ sweep={sigmas}ft   "
        f"現時点 MD={current_md:.0f}→+{window_ft:.0f}ft  TVT={win['current_tvt']:.1f}ft  "
        f"窓内ドリフト={win['drift']:.1f}ft  GR カバレッジ={win['gr_cov']*100:.0f}%",
        fontsize=12, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=105)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=10)
    ap.add_argument("--windows-per-well", type=int, default=5)
    ap.add_argument("--window-ft", type=float, default=300.0)
    ap.add_argument("--band-ft", type=float, default=40.0)
    ap.add_argument("--sigmas", type=str, default="1,2,4,8,16",
                    help="平滑化強度(ft, カンマ区切り)")
    ap.add_argument("--wells", type=str, default="")
    ap.add_argument("--out", type=str, default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sigmas = [float(x) if "." in x else int(x)
              for x in args.sigmas.split(",") if x.strip()]

    if args.wells:
        wells = [x.strip() for x in args.wells.split(",") if x.strip()]
    else:
        wells = select_wells(args.n_wells, args.window_ft)
    print(f"[exp122/dgr] DATA_DIR={DATA_DIR}")
    print(f"[exp122/dgr] sigmas={sigmas}ft  wells={wells}")

    n_img = 0
    manifest = []
    for well in wells:
        w = load_well(well)
        if w is None:
            continue
        ev_md = w["md"][w["ps_idx"]:]
        ev_start, ev_end = ev_md[0], ev_md[-1]
        last_start = ev_end - args.window_ft
        starts = ([ev_start] if last_start <= ev_start
                  else [float(s) for s in np.linspace(ev_start, last_start,
                                                      args.windows_per_well)])
        for k, cmd in enumerate(starts):
            win = build_local_window(w, cmd, args.window_ft, args.band_ft)
            if win is None:
                continue
            fn = f"{well}_w{k}_md{int(cmd)}_dGR.png"
            render_dgr(win, well, cmd, args.window_ft, sigmas,
                       os.path.join(args.out, fn))
            n_img += 1
            manifest.append(dict(well=well, window=k, current_md=cmd, file=fn,
                                 sigmas=sigmas, gr_cov=win["gr_cov"],
                                 drift_ft=win["drift"]))
            print(f"  [{n_img:02d}] {fn}  drift={win['drift']:.1f} cov={win['gr_cov']*100:.0f}%")

    with open(os.path.join(args.out, "manifest_dgr.json"), "w") as f:
        json.dump(dict(n_images=n_img, sigmas=sigmas, window_ft=args.window_ft,
                       band_ft=args.band_ft, wells=wells, items=manifest),
                  f, ensure_ascii=False, indent=2)
    print(f"[exp122/dgr] done. {n_img} ΔGR figures -> {args.out}")


if __name__ == "__main__":
    main()

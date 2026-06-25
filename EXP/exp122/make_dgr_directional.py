"""
exp122 追加2 — ΔGR 一致場に「横方向(MD)に伸びる一致だけ残し、縦方向(TVT)ストリークを消す」
                異方性フィルタを掛ける。出力は別フォルダ out_dgr_dir/(既存 out/ は触らない)。

動機(ユーザ要望)
------------------
ΔGR 差ヒートマップの「Δ≈0(黄=一致)」領域のうち、
  - **横(MD方向)に連なる** = 坑井がある層を MD に沿って追えている = 本物のマッチ → 残したい
  - **縦(TVT方向)に伸びるストリーク** = ある1点の MD で多数の typewell 深さが等しく合う
    = 対応の非一意性([[exp074-spike-only-matching]] dominance≈1) → 消したい

手法: 横方向 構造要素による grayscale opening(横線抽出の標準手法)
-----------------------------------------------------------------
  M[i,j] = exp(−Δ[i,j]² / 2τ²)          一致度(高=一致), Δ=|z(Δh_GR)[j]−z(Δt_GR)[i]|
  M_open = grey_opening(M, size=(1, L)) 長さ L の横長SEで erosion→dilation

  erosion(横min): 縦ストリーク/孤立点は左右の低い隣に削られ消える。
  dilation(横max): 横に L 以上連なる明部だけ復元 → 横バンドが残る。
  (表/グリッド検出で横線だけ抜く操作と同一。relu(H−λV) 差分系より縦除去が確実)

  表示は元の差ヒートマップと同じ viridis_r「小=Δ≈0=一致=黄」: Ddir = 1 − M_open/max。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp122/make_dgr_directional.py \
      --n-wells 10 --windows-per-well 5 --window-ft 300 --band-ft 40 \
      --sigmas 1,2,4,8,16 --sx 24 --tau 0.6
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
from scipy.ndimage import gaussian_filter1d, grey_opening

from make_local_sdf_heatmaps import (
    load_well, build_local_window, select_wells, zscore_local, _imshow,
)
from make_dgr_heatmaps import smooth_deriv

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "out_dgr_dir")


def dgr_distance(win, sigma_ft):
    """ΔGR(平滑化GRの勾配)の標準化差 距離 D (小=一致=黄)。"""
    md = win["md_cols"]
    mdsp = float(np.median(np.diff(md))) if len(md) > 1 else 1.0
    dt = smooth_deriv(win["t_gr"], 0.5, sigma_ft)
    dh = smooth_deriv(win["h_gr"], mdsp, sigma_ft)
    zt, zh = zscore_local(dt), zscore_local(dh)
    nan_row = ~np.isfinite(dt)
    D = np.abs(zh[None, :] - zt[:, None])
    D[nan_row, :] = np.nan
    return D, mdsp, nan_row


def enhance_distance(D, mdsp, sx_ft, tau):
    """横方向に連なる一致だけ残す = 横長SEのグレースケール opening(縦/点は除去)。

    一致度 M=exp(−D²/2τ²)(高=一致)を、長さ L の **横方向 構造要素**で
    grayscale opening(erosion→dilation)する。横に L 以上連なる明部だけが残り、
    縦ストリークや孤立点は消える(表/グリッド検出の横線抽出と同じ標準手法)。
    **表示は元の差ヒートマップと同じ「小=一致=黄」**: 0=横一致, 1=非一致。
    """
    nan = ~np.isfinite(D)
    M = np.exp(-(np.where(nan, np.inf, D) ** 2) / (2.0 * tau ** 2))  # nan→0, [0,1]
    L = max(int(round(sx_ft / mdsp)), 3)
    M_open = grey_opening(M, size=(1, L))      # 横長SE: 横の連なりを残し縦/点を除去
    M_open = gaussian_filter1d(M_open, max(L / 4, 0.5), axis=1, mode="nearest")  # 横に滑らかに連結
    mx = np.nanmax(M_open) if np.isfinite(M_open).any() else 1.0
    Ddir = 1.0 - M_open / (mx + 1e-9)          # 0 = 横一致 = 黄
    Ddir[nan] = np.nan
    return Ddir


def _overlay(ax, win, color="red"):
    ax.plot(win["md_cols"], win["h_tvt"], color=color, lw=1.8, label="正解曲線")
    ax.axhline(win["current_tvt"], color="cyan", lw=1.0, ls="--", alpha=0.8,
               label="persistence")


def render(win, well, current_md, window_ft, sigmas, sx, tau, out_path):
    n = len(sigmas)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 8.6), squeeze=False)
    for c, sig in enumerate(sigmas):
        D, mdsp, _ = dgr_distance(win, sig)
        Ddir = enhance_distance(D, mdsp, sx, tau)
        # 上段: 生の ΔGR 差(小=Δ≈0=一致=黄), 元の差ヒートマップと同じ配色
        dmax = np.nanpercentile(D, 90) if np.isfinite(D).any() else 1.0
        _imshow(axes[0, c], D, win, "viridis_r", 0.0, max(dmax, 1e-6),
                f"生 ΔGR 差  σ={sig}ft", "|z(Δh)−z(Δt)|  (小=一致=黄)")
        _overlay(axes[0, c], win)
        if c == 0:
            axes[0, c].legend(loc="upper right", fontsize=7, framealpha=0.6)
        # 下段: 横長SE opening で横の連なりだけ残す, 同じく 小=横一致=黄
        _imshow(axes[1, c], Ddir, win, "viridis_r", 0.0, 1.0,
                f"横opening(縦除去)  σ={sig}ft", "横一致距離  (小=一致=黄)")
        _overlay(axes[1, c], win)
    fig.suptitle(
        f"{well}  ΔGR 横方向 opening(横長SE で縦/点を除去)  σ sweep={sigmas}ft  "
        f"sx(SE)={sx}ft τ={tau}   現時点 MD={current_md:.0f}→+{window_ft:.0f}ft  "
        f"TVT={win['current_tvt']:.1f}ft  ドリフト={win['drift']:.1f}ft  "
        f"GRカバ={win['gr_cov']*100:.0f}%",
        fontsize=11.5, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=105)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=10)
    ap.add_argument("--windows-per-well", type=int, default=5)
    ap.add_argument("--window-ft", type=float, default=300.0)
    ap.add_argument("--band-ft", type=float, default=40.0)
    ap.add_argument("--sigmas", type=str, default="1,2,4,8,16")
    ap.add_argument("--sx", type=float, default=24.0,
                    help="横方向 構造要素(SE)の長さ ft = これ以上横に連なる一致だけ残す")
    ap.add_argument("--tau", type=float, default=0.6, help="一致度の許容(z単位)")
    ap.add_argument("--wells", type=str, default="")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sigmas = [float(x) if "." in x else int(x)
              for x in args.sigmas.split(",") if x.strip()]

    wells = ([x.strip() for x in args.wells.split(",") if x.strip()]
             if args.wells else select_wells(args.n_wells, args.window_ft))
    print(f"[exp122/dir] out={args.out}")
    print(f"[exp122/dir] sigmas={sigmas}ft sx(SE)={args.sx} tau={args.tau}  wells={wells}")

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
            fn = f"{well}_w{k}_md{int(cmd)}_dGRdir.png"
            render(win, well, cmd, args.window_ft, sigmas,
                   args.sx, args.tau, os.path.join(args.out, fn))
            n_img += 1
            manifest.append(dict(well=well, window=k, current_md=cmd, file=fn))
            print(f"  [{n_img:02d}] {fn}  drift={win['drift']:.1f} cov={win['gr_cov']*100:.0f}%")

    with open(os.path.join(args.out, "manifest_dgrdir.json"), "w") as f:
        json.dump(dict(n_images=n_img, sigmas=sigmas, sx=args.sx,
                       tau=args.tau, wells=wells, items=manifest),
                  f, ensure_ascii=False, indent=2)
    print(f"[exp122/dir] done. {n_img} figures -> {args.out}")


if __name__ == "__main__":
    main()

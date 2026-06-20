"""exp092 — CNN-SDF の型井×水平 GR ヒートマップを「周波数帯ごとに分解」して可視化する。

モデルは作らない。CNN に学習させられそうな画像表現を複数の方法で生成・出力するだけ。

生成図(well ごと):
  A reference        : broadband の GR差 / 共変動パネル(正解トラジェクトリ重畳)= 現状CNNが見る面
  B diff_bands       : 帯域別 GR差パネル(grid)
  C covar_bands      : 帯域別 共変動(z外積)パネル(grid)= マッチ尾根が見える表現
  D rgb_composite    : 3帯域→RGB の単一画像(diff版 / covar版)= CNN直入力できる多帯域画像
  E highres_bands    : 高解像度(水平2ft)で帯域別 covar(=ダウンサンプルが捨てる細帯域を露出)
  F 2dfft            : パネル自体の2D-FFT(log power + 半径バンド再構成 + RGB)
  G spectrograms     : 型井GR(深度×波長) / 水平GR(距離×波長)STFT スペクトログラム
横断:
  summary_band_contrast.png : 帯域別「トラジェクトリ・コントラスト」(尾根の見えやすさ)棒グラフ

使い方:  ../exp042/.venv/bin/python gen_panels.py
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  (日本語文字化け防止)
from scipy import signal

import _panel as P

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

WELLS = ["b37fd114", "fcfcc902", "a5e6f7dc"]   # VALID から構造の異なる3井
DIVCMAP = plt.cm.RdBu_r.copy()
DIVCMAP.set_bad("0.85")


# ---------------------------------------------------------------- helpers
def _overlay_traj(ax, pan, color="lime", lw=1.2):
    """正解トラジェクトリ(各水平列の最近接型井行)と PS 線を重畳。"""
    m = pan["matched_mask"] > 0
    j = np.flatnonzero(m)
    ax.plot(j, pan["matched"][j], color=color, lw=lw, alpha=0.9, label="正解トラジェクトリ")
    ax.axvline(pan["ps_col"], color="k", ls="--", lw=0.8, alpha=0.6)


def _show_heat(ax, img, mask=None, sym=True, title="", cmap=DIVCMAP):
    """発散パネルを対称スケールで表示。mask 外(NaN)はグレー。"""
    disp = img.astype(float).copy()
    if mask is not None:
        disp[mask == 0] = np.nan
    finite = disp[np.isfinite(disp)]
    if sym and finite.size:
        v = np.nanpercentile(np.abs(finite), 99)
        im = ax.imshow(disp, aspect="auto", origin="upper", cmap=cmap, vmin=-v, vmax=v)
    else:
        im = ax.imshow(disp, aspect="auto", origin="upper", cmap=cmap)
    ax.set_title(title, fontsize=9)
    return im


def _panel_mask(pan):
    return (pan["t_mask"][:, None] * pan["h_mask"][None, :])


# ---------------------------------------------------------------- Fig A
def fig_reference(pan):
    mask = _panel_mask(pan)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    _show_heat(axes[0], P.diff_panel(pan["t_gr"], pan["h_gr"]), mask,
               title="GR差パネル (h-t)/40  ← 現状 CNN-SDF が見る面")
    _overlay_traj(axes[0], pan)
    _show_heat(axes[1], P.covar_panel(pan["t_gr"], pan["h_gr"]), mask,
               title="共変動パネル  z_t[i]·z_h[j]  (正の尾根=対応候補)")
    _overlay_traj(axes[1], pan)
    for ax in axes:
        ax.set_xlabel("水平 列 j (距離 / %.0fft刻み)" % pan["h_step_ft"])
        ax.set_ylabel("型井 行 i (深度 / 0.5ft刻み)")
        ax.legend(loc="upper right", fontsize=7)
    fig.suptitle(f"[{pan['id']}] A. 参照パネル(broadband)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{pan['id']}_A_reference.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- Fig B / C
def fig_bands(pan, bd, kind):
    """kind='diff' or 'covar' の帯域別 grid。"""
    mask = _panel_mask(pan)
    names = list(bd.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, name in zip(axes.ravel(), names):
        _show_heat(ax, bd[name][kind], mask, title=name)
        _overlay_traj(ax, pan, lw=0.9)
        ax.set_xticks([]); ax.set_yticks([])
    label = {"diff": "GR差", "covar": "共変動 z外積"}[kind]
    fig.suptitle(f"[{pan['id']}] {'B' if kind=='diff' else 'C'}. 帯域別 {label}パネル"
                 f"(水平{pan['h_step_ft']:.0f}ft刻み: 波長<{2*pan['h_step_ft']:.0f}ftは水平軸でエイリアス)",
                 fontsize=12)
    fig.tight_layout()
    tag = "B_diff_bands" if kind == "diff" else "C_covar_bands"
    fig.savefig(os.path.join(OUT, f"{pan['id']}_{tag}.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- Fig D
def _rgb_from_bands(bd, kind, names3, mask):
    """3帯域を R/G/B にマップした単一画像 (T,H,3) を 0..1 で返す。"""
    chans = []
    for nm in names3:
        a = bd[nm][kind].astype(float).copy()
        a[mask == 0] = 0.0
        v = np.nanpercentile(np.abs(a[np.isfinite(a)]), 99) + 1e-9
        chans.append(np.clip(0.5 + 0.5 * a / v, 0, 1))   # 0中心→0.5
    rgb = np.stack(chans, axis=-1)
    rgb[mask == 0] = 1.0   # 無効=白
    return rgb


def fig_rgb(pan, bd):
    mask = _panel_mask(pan)
    names3 = ["LP>32", "BP8-16", "HP<8"]   # 長/中/短 → R/G/B
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, kind, ttl in zip(axes, ["diff", "covar"], ["GR差", "共変動"]):
        rgb = _rgb_from_bands(bd, kind, names3, mask)
        ax.imshow(rgb, aspect="auto", origin="upper")
        _overlay_traj(ax, pan, color="k", lw=1.0)
        ax.set_title(f"{ttl}: R=LP>32  G=BP8-16  B=HP<8", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"[{pan['id']}] D. 3帯域→RGB 合成(CNN直入力できる多帯域画像)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{pan['id']}_D_rgb_composite.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- Fig E
def fig_highres(well):
    """水平2ft刻み(Nyquist波長4ft)でパネルを作り、細帯域まで生かした covar grid。
    高解像度パネルと帯域分解を返す(コントラスト計算で再利用)。"""
    pan = P.build_panel(well, h_step=8, n_h_cols=400)   # H_S=2ft, future 800ft窓
    bd = P.band_decompose(pan)
    mask = _panel_mask(pan)
    names = list(bd.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, name in zip(axes.ravel(), names):
        _show_heat(ax, bd[name]["covar"], mask, title=name)
        _overlay_traj(ax, pan, lw=0.9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"[{well}] E. 高解像度(水平2ft刻み)帯域別 共変動"
                 f"— ダウンサンプル(16ft)が捨てる細帯域を露出", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{well}_E_highres_bands.png"), dpi=110)
    plt.close(fig)
    return pan, bd


# ---------------------------------------------------------------- Fig F
def _radial_bands_2d(img, mask, n_bands=3):
    """画像の2D-FFTを半径周波数で n_bands 個に分割し各帯域を逆変換して返す。
    軸の物理単位が異なる(行0.5ft/列16ft)ため半径は画素周波数(画像処理的)で定義。"""
    a = img.astype(float).copy()
    a[mask == 0] = 0.0
    a = a - a[mask > 0].mean()
    a[mask == 0] = 0.0
    F = np.fft.fftshift(np.fft.fft2(a))
    T, H = a.shape
    ky = np.fft.fftshift(np.fft.fftfreq(T))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(H))[None, :]
    r = np.sqrt((ky / np.abs(ky).max()) ** 2 + (kx / np.abs(kx).max()) ** 2)
    edges = np.linspace(0, r.max() + 1e-9, n_bands + 1)
    recons = []
    for b in range(n_bands):
        ring = (r >= edges[b]) & (r < edges[b + 1])
        rec = np.fft.ifft2(np.fft.ifftshift(F * ring)).real
        recons.append(rec)
    power = np.log10(np.abs(F) ** 2 + 1e-6)
    return power, recons


def fig_2dfft(pan):
    mask = _panel_mask(pan)
    img = P.diff_panel(pan["t_gr"], pan["h_gr"])
    power, recons = _radial_bands_2d(img, mask, n_bands=3)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    ax = axes[0, 0]
    ax.imshow(power, aspect="auto", origin="upper", cmap="viridis")
    ax.set_title("2D-FFT log power(中央=低周波)", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    for ax, rec, lab in zip(axes[0, 1:].tolist() + [axes[1, 0]], recons,
                            ["低半径(大局)", "中半径", "高半径(細)"]):
        _show_heat(ax, rec, mask, title=f"半径バンド再構成: {lab}")
        _overlay_traj(ax, pan, lw=0.9)
        ax.set_xticks([]); ax.set_yticks([])
    # RGB 合成
    chans = []
    for rec in recons:
        v = np.nanpercentile(np.abs(rec[mask > 0]), 99) + 1e-9
        c = np.clip(0.5 + 0.5 * rec / v, 0, 1); c[mask == 0] = 1.0
        chans.append(c)
    rgb = np.stack(chans, -1); rgb[mask == 0] = 1.0
    axes[1, 1].imshow(rgb, aspect="auto", origin="upper")
    _overlay_traj(axes[1, 1], pan, color="k", lw=1.0)
    axes[1, 1].set_title("半径バンド→RGB", fontsize=9)
    axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])
    axes[1, 2].axis("off")
    fig.suptitle(f"[{pan['id']}] F. パネル自体の2D-FFT 半径バンド分解", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{pan['id']}_F_2dfft.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- Fig G
def fig_spectrograms(well):
    pan_t = P.build_panel(well)                       # 型井0.5ft
    pan_h = P.build_panel(well, h_step=8, n_h_cols=400)  # 水平2ft
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    def _spec(ax, gr, step_ft, title):
        v = gr.copy()
        m = np.isfinite(v)
        if m.sum() < 16:
            ax.axis("off"); return
        v[~m] = np.interp(np.flatnonzero(~m), np.flatnonzero(m), v[m])
        v = signal.detrend(v)
        fs = 1.0 / step_ft
        nper = min(64, len(v) // 4 * 2 or 8)
        f, x, Sxx = signal.spectrogram(v, fs=fs, nperseg=nper, noverlap=nper // 2)
        im = ax.pcolormesh(x, f, np.log10(Sxx + 1e-9), shading="auto", cmap="magma")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("位置 (ft)"); ax.set_ylabel("周波数 (cyc/ft)")
        # 代表波長を破線+ラベルで明示(波長=1/周波数)
        for wl_ft in (8, 16, 32):
            fr = 1.0 / wl_ft
            if fr < f.max():
                ax.axhline(fr, color="cyan", ls=":", lw=0.7, alpha=0.7)
                ax.text(x[-1], fr, f" λ={wl_ft}ft", color="cyan", fontsize=7,
                        va="center", ha="left")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    _spec(axes[0], pan_t["t_gr"], 0.5, "型井 GR スペクトログラム(深度×周波数)")
    _spec(axes[1], pan_h["h_gr"], 2.0, "水平 GR スペクトログラム(距離×周波数, 2ft)")
    fig.suptitle(f"[{well}] G. GR スペクトログラム(局所周波数テクスチャ)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{well}_G_spectrograms.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 横断: コントラスト
def band_contrast(pan, bd):
    """各帯域の covar パネルで「正解トラジェクトリ尾根の見えやすさ」を測る。
    contrast = (尾根上 covar平均 − 背景平均) / 背景std。高いほど尾根が際立つ。"""
    mask = _panel_mask(pan)
    res = {}
    m = pan["matched_mask"] > 0
    j = np.flatnonzero(m)
    irow = pan["matched"][j]
    for name in bd:
        C = bd[name]["covar"].copy()
        C[mask == 0] = np.nan
        on = C[irow, j]
        on = on[np.isfinite(on)]
        bg = C[np.isfinite(C)]
        if on.size < 5 or bg.size < 50:
            res[name] = np.nan; continue
        res[name] = float((np.mean(on) - np.mean(bg)) / (np.std(bg) + 1e-9))
    return res


def fig_summary(contrast_16, contrast_2):
    band_names = [b[0] for b in P.BANDS]
    wells = list(contrast_16.keys())
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
    for ax, data, grid in zip(axes, [contrast_16, contrast_2],
                              ["CNN-SDF 16ft グリッド", "高解像度 2ft グリッド"]):
        x = np.arange(len(band_names))
        w = 0.8 / len(wells)
        for k, well in enumerate(wells):
            vals = [data[well].get(b, np.nan) for b in band_names]
            ax.bar(x + k * w, vals, w, label=well)
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(band_names, rotation=20)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(grid, fontsize=11)
        ax.set_xlabel("帯域(波長 ft)")
    axes[0].set_ylabel("トラジェクトリ・コントラスト (σ単位)")
    axes[0].legend(title="well", fontsize=8)
    fig.suptitle("帯域別: 共変動パネルで正解トラジェクトリ尾根がどれだけ際立つか"
                 "(高いほど尾根が背景から分離=学習しやすい)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "summary_band_contrast.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    contrast_16, contrast_2 = {}, {}
    for well in WELLS:
        print(f"=== {well} ===")
        pan = P.build_panel(well)
        bd = P.band_decompose(pan)
        fig_reference(pan)
        fig_bands(pan, bd, "diff")
        fig_bands(pan, bd, "covar")
        fig_rgb(pan, bd)
        pan_hr, bd_hr = fig_highres(well)
        fig_2dfft(pan)
        fig_spectrograms(well)
        contrast_16[well] = band_contrast(pan, bd)
        contrast_2[well] = band_contrast(pan_hr, bd_hr)
        # CNN 入力用に帯域スタック(diff/covar)を npz 保存
        diff_stack = np.stack([bd[n]["diff"] for n in bd], 0).astype(np.float32)
        covar_stack = np.stack([bd[n]["covar"] for n in bd], 0).astype(np.float32)
        np.savez_compressed(os.path.join(OUT, f"{well}_band_stack.npz"),
                            bands=np.array(list(bd.keys())),
                            diff=diff_stack, covar=covar_stack,
                            matched=pan["matched"], matched_mask=pan["matched_mask"],
                            mask=_panel_mask(pan).astype(np.float32), ps_col=pan["ps_col"])
        print("  figs+npz saved; contrast(16ft)=",
              {k: round(v, 2) for k, v in contrast_16[well].items()})
    fig_summary(contrast_16, contrast_2)
    with open(os.path.join(OUT, "band_contrast.json"), "w") as f:
        json.dump({"grid_16ft": contrast_16, "grid_2ft": contrast_2}, f, indent=2)
    print("done ->", OUT)


if __name__ == "__main__":
    main()

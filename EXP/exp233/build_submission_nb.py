"""exp233: M2 / M3 の提出用 .ipynb を生成する(単一ソース)。

  python EXP/exp233/build_submission_nb.py            # 2本の .ipynb を生成
  python EXP/exp233/build_submission_nb.py --dryrun   # ローカル input/ で同じコードを実行して検証

★CLAUDE.md 準拠:
  - 先頭 markdown セルに「アタッチが必要な外部データセット」を明示
  - パスは冒頭の「🗂️ パス設定」コードセル1つに集約(自動探索なし)
  - 出力は /kaggle/working/submission.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUTDIR = Path(__file__).resolve().parent

# =============================================================================
#  cell sources (M2/M3 共通。MODEL 定数だけ差し替える)
# =============================================================================
MD_HEAD = """\
# exp233 — 公開NB(dz-dtvt-eda.ipynb) v2 の {model} を提出

**{title}**（純幾何 path-integral、GR不使用）

`TVT(row) = TVT_input(PS) + cumsum( κ · ( −dZ + ĉ_seg ) )`

- `ĉ_seg = D̂(x,y) · cos(az − θ₀)`、θ₀=118.4°（地域アップディップ方位）
- `D̂` = **局所線形 ridge**（最近傍50ドナー・ガウス重み h=500ft・設計[1,dx,dy]・傾きのみ α=1）を
  773訓練井の「脱投影ドリフト場」（K=16 区分定数スプライン係数 / |cos(az−θ₀)|>0.3）上で内挿
- κ = **ドナー距離5ビン** + **√(ラテラル位置) 減衰列**（buffered-LOO R∈{{0,1500}}ft を同時フィット）
- gate: `|cos(az−θ₀)| < 0.35` のセグメントは増分0（flat 持続）
- committee: gate 発火 **かつ** `|θ_loc − θ₀| < 60°` のセグメントは、地層トップ面 ANCC から推定した
  **局所ディップ方位 θ_loc** で再投影（`ĉ = D̂·cos(az − θ_loc)`）に置換
{extra}

**773 honest CV（nested-LOO κ、EXP/exp233）**: persistence 15.9099 / M1(=exp195, LB 10.793) 9.7576 /
**M2 9.3354** / M3 9.3580

---

## 🗂️ アタッチが必要な外部データセット

| # | データセット | Kaggle 上のパス | 必須/任意 |
|---|---|---|---|
| 1 | コンペデータ（本コンペ） | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須** |

- **外部データセット・モデル重み・コードのアタッチは不要**（numpy/pandas のみ、学習データから毎回その場で構築）
- **Accelerator: CPU**（GPU 不要）
- **出力**: `/kaggle/working/submission.csv`
- **実行時間**: 約1〜2分（773井の場構築 + κ フィット + テスト予測）
"""

CELL_PATH = """\
# ============================================================================
#  🗂️ パス設定 — ★変更が必要なのはこのセルだけ★
# ============================================================================
import os

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"   # コンペデータ
OUT_PATH = "/kaggle/working/submission.csv"                                  # 提出ファイル

# ローカル実行時のフォールバック(Kaggle 上では使われない)
if not os.path.isdir(COMP_DIR) and os.path.isdir("input"):
    COMP_DIR, OUT_PATH = "input", "submission.csv"

for _lbl, _p in [("COMP_DIR", COMP_DIR),
                 ("  train/", os.path.join(COMP_DIR, "train")),
                 ("  test/ ", os.path.join(COMP_DIR, "test")),
                 ("  sample_submission.csv", os.path.join(COMP_DIR, "sample_submission.csv"))]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'}  {_lbl}: {_p}")
print("OUT_PATH:", OUT_PATH)
"""

CELL_MODEL = '''\
# ============================================================================
#  モデル定義 (exp233 = 公開NB dz-dtvt-eda.ipynb 章9-12 の {model})
# ============================================================================
import glob
import time

import numpy as np
import pandas as pd

MODEL = "{model}"          # "M2" = 局所線形+√pos+committee / "M3" = M2 + dual field

THETA0 = 118.4             # regional up-dip heading (deg)
K = 16                     # spline segments per lateral
H_KERN = 500.0             # gaussian bandwidth (= ドリフト場の相関長)
KNN_K = 15                 # kernel-mean donors (committee の D_hat 用)
LL_K = 50                  # local-linear donors
LL_ALPHA = 1.0             # slope ridge
FUSED_LAM = 10.0           # 平滑場の fused-ridge 強度 (M3 のみ)
GATE = 0.35
FIELD_MIN_PROJ = 0.3
ROT_MAX = 60.0             # committee: |theta_loc - THETA0| < 60deg なら置換
H_SURF = 1500.0            # ANCC 局所平面フィットの帯域
KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
NBIN = len(KBINS) - 1
REGIMES = [0.0, 1500.0]    # kappa を同時フィットする buffered-LOO regime
NCOL = NBIN + 2 if MODEL == "M2" else 2 * NBIN + 2


def load_well(fp, wi, is_train):
    """train: X,Y,Z,TVT,TVT_input,ANCC(トップ面) / test: X,Y,Z,TVT_input(トップ列は無い)"""
    cols = ["X", "Y", "Z", "TVT", "TVT_input", "ANCC"] if is_train else ["X", "Y", "Z", "TVT_input"]
    w = pd.read_csv(fp, usecols=cols)
    X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
    ti = w["TVT_input"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())        # PS(最後の既知行)
    ndz = -np.diff(Z)[s:]
    n = len(ndz)

    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2)); proj = np.empty(K); azr = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        azr[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(azr[j] - np.radians(THETA0))

    d = dict(wi=wi, s=s, n=n, ndz=ndz, segid=segid, mid=mid, proj=proj, azr=azr,
             anchor=ti[s], pos=np.sqrt((segid + 0.5) / K))

    if is_train:
        tvt = w["TVT"].to_numpy()
        U = np.cumsum(ndz)
        R0 = tvt[s + 1:] - tvt[s]                      # PS からの真の TVT 変化(ターゲット)
        t = np.arange(1, n + 1.0)
        phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])
        c_raw = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]            # 生の区分定数ドリフト係数
        D1 = np.diff(np.eye(K), axis=0)                                # fused-ridge 平滑係数(M3)
        A = phi.T @ phi
        c_sm = np.linalg.solve(A + FUSED_LAM * np.mean(np.diag(A)) * (D1.T @ D1), phi.T @ (R0 - U))
        st = max(len(w) // 120, 1)                                     # ANCC 面サンプル(~120点/井)
        sp = np.column_stack([X[::st], Y[::st], w["ANCC"].to_numpy()[::st],
                              np.full(len(X[::st]), wi, dtype=float)])
        d.update(U=U, R0=R0, c_raw=c_raw, c_sm=c_sm, sp=sp[np.isfinite(sp[:, 2])])
    return d


def build_fields(wells):
    """位置(x,y,wi)は共通、D 値だけ raw / smoothed の2系統(|proj|>0.3 のセグメントのみ)"""
    rows, D_raw, D_sm = [], [], []
    for wd in wells:
        for j in range(K):
            if abs(wd["proj"][j]) > FIELD_MIN_PROJ:
                rows.append((wd["mid"][j, 0], wd["mid"][j, 1], wd["wi"]))
                D_raw.append(wd["c_raw"][j] / wd["proj"][j])
                D_sm.append(wd["c_sm"][j] / wd["proj"][j])
    P = np.array(rows)
    return P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(), np.array(D_raw), np.array(D_sm)


def estimate_segment(F, own_wi, mid_j, R):
    """kernel-mean D_hat / local-linear D_hat(raw, smoothed) / ドナー距離。
    own_wi>=0 のとき対象井を除外(訓練=leak-free)。test は own_wi=-1(除外なし)。"""
    fx, fy, fwi, D_raw, D_sm = F
    m = fwi != own_wi
    d2 = (fx[m] - mid_j[0]) ** 2 + (fy[m] - mid_j[1]) ** 2
    xs, ys, dr, ds = fx[m], fy[m], D_raw[m], D_sm[m]
    if R > 0:
        keep = d2 >= R * R
        d2, xs, ys, dr, ds = d2[keep], xs[keep], ys[keep], dr[keep], ds[keep]

    order = np.argsort(d2)[:LL_K]
    d = np.sqrt(d2[order])
    dd = float(np.median(d[:KNN_K]))                       # ドナー距離 = 15最近傍の中央値

    w15 = np.exp(np.maximum(-d[:KNN_K] ** 2 / (2 * H_KERN ** 2), -700))     # kernel-mean(committee用)
    Dh_knn = float(np.sum(w15 * dr[order][:KNN_K]) / np.sum(w15))

    w = np.exp(np.maximum(-d ** 2 / (2 * H_KERN ** 2), -700))               # local-linear ridge
    dx = (xs[order] - mid_j[0]) / 1000.0
    dy = (ys[order] - mid_j[1]) / 1000.0
    Xd = np.column_stack([np.ones(len(order)), dx, dy])
    XtW = Xd * w[:, None]
    A = XtW.T @ Xd + np.sum(w) * np.diag([0.0, LL_ALPHA, LL_ALPHA])
    sol = np.linalg.solve(A, XtW.T @ np.column_stack([dr[order], ds[order]]))
    return Dh_knn, float(sol[0, 0]), float(sol[0, 1]), dd


def theta_loc(SP, th_global, own_wi, mid):
    """ANCC 面のカーネル加重平面フィット(対象井を除外)→ 各セグメント中点の局所ディップ方位"""
    th = np.empty(K)
    other = SP[:, 3] != own_wi
    sx, sy, sz = SP[other, 0], SP[other, 1], SP[other, 2]
    rad2 = (4 * H_SURF) ** 2
    for j in range(K):
        d2 = (sx - mid[j, 0]) ** 2 + (sy - mid[j, 1]) ** 2
        m = d2 < rad2
        if m.sum() < 30:
            th[j] = th_global
            continue
        w = np.exp(-d2[m] / (2 * H_SURF * H_SURF))
        x = sx[m] - mid[j, 0]; y = sy[m] - mid[j, 1]; z = sz[m]
        A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                      [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                      [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
        b = np.linalg.solve(A, np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)]))
        th[j] = np.arctan2(b[2], b[1])
    return th


def design(wd, Dh_knn, Dh_lr, Dh_ls, dd, th):
    """κ の設計行列。M2 = 5bin + √pos + committee(7列) / M3 = raw5 + smooth5 + √pos + committee(12列)"""
    si = wd["segid"]; ndz = wd["ndz"]
    gated = (np.abs(wd["proj"]) < GATE)[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]

    rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)),
                                       np.cos(th - np.radians(THETA0)))))
    ch_com = Dh_knn * np.cos(wd["azr"] - th)
    sub = gated & (rot < ROT_MAX)[si]
    col_com = np.cumsum(np.where(sub, ndz + ch_com[si], 0.0))

    gr = np.where(gated, 0.0, ndz + (Dh_lr * wd["proj"])[si])
    if MODEL == "M2":
        cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(NBIN)]
        cols.append(np.cumsum(gr * wd["pos"]))
    else:
        gs = np.where(gated, 0.0, ndz + (Dh_ls * wd["proj"])[si])
        cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(NBIN)]
        cols += [np.cumsum(np.where(binid == b, gs, 0.0)) for b in range(NBIN)]
        cols.append(np.cumsum(0.5 * (gr + gs) * wd["pos"]))
    cols.append(col_com)
    return np.column_stack(cols)


def solve_lin(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


print(f"MODEL = {{MODEL}}  ({{NCOL}} kappa columns)")
'''

CELL_FIT = """\
# ============================================================================
#  773 訓練井から ドリフト場 / θ_loc 場 / κ をフィット
#   - ドナー場・ANCC面は対象井を必ず除外して内挿(leak-free)
#   - κ は buffered-LOO 2 regime(R=0, 1500ft)を同時フィット
#   - 参考として honest CV(nested-LOO κ)も表示 → ローカル値と一致すれば実行環境の健全性確認
# ============================================================================
t0 = time.time()
train_files = sorted(glob.glob(os.path.join(COMP_DIR, "train", "*__horizontal_well.csv")))
wells = [load_well(fp, i, is_train=True) for i, fp in enumerate(train_files)]
F = build_fields(wells)
SP = np.vstack([wd["sp"] for wd in wells])

Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
TH_GLOBAL = np.arctan2(gb[2], gb[1])                     # ANCC 面の大域勾配方位(fallback)
print(f"[load] wells={len(wells)}  field={len(F[0])} pts  ANCC={len(SP)} pts  "
      f"global grad dir={np.degrees(TH_GLOBAL) % 360:.1f}deg  ({time.time()-t0:.1f}s)")

TH = {wd["wi"]: theta_loc(SP, TH_GLOBAL, wd["wi"], wd["mid"]) for wd in wells}

A_full = np.zeros((NCOL, NCOL)); y_full = np.zeros(NCOL)
per = []
for wd in wells:
    A_w = np.zeros((NCOL, NCOL)); y_w = np.zeros(NCOL)
    G0 = None
    for R in REGIMES:
        Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
        for j in range(K):
            Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(F, wd["wi"], wd["mid"][j], R)
        G = design(wd, Dk, Dr, Ds, dd, TH[wd["wi"]])
        A_w += G.T @ G; y_w += G.T @ wd["R0"]
        if R == 0.0:
            G0 = G
    A_full += A_w; y_full += y_w
    per.append((wd, A_w, y_w, G0))

KAPPA = solve_lin(A_full, y_full)
print(f"[fit ] kappa ({MODEL}) = {np.round(KAPPA, 3)}  ({time.time()-t0:.1f}s)")

# honest CV(nested-LOO κ: 対象井の寄与を引いて解く)= ローカル EXP/exp233 と一致するはず
sq = sqp = n_pt = 0.0
for wd, A_w, y_w, G0 in per:
    kap = solve_lin(A_full - A_w, y_full - y_w)
    e = G0 @ kap - wd["R0"]
    sq += np.sum(e ** 2); sqp += np.sum(wd["R0"] ** 2); n_pt += len(e)
print(f"[cv  ] 773 honest pooled RMSE ({MODEL}) = {np.sqrt(sq / n_pt):.4f} ft"
      f"   | persistence = {np.sqrt(sqp / n_pt):.4f} (=15.9099 なら集計正当)")
print(f"        ローカル実測: M2 = 9.3354 / M3 = 9.3580 / persistence = 15.9099")
"""

CELL_PRED = """\
# ============================================================================
#  テスト井の予測 → submission.csv
#   test にはトップ列(ANCC 等)が無いので、θ_loc 場は train の ANCC から作って
#   test セグメント中点で問い合わせる(= 元NB と同じ deployable な使い方)
# ============================================================================
test_files = sorted(glob.glob(os.path.join(COMP_DIR, "test", "*__horizontal_well.csv")))
preds = {}
print(f"{'well':10s} {'lat pts':>8s} {'donor dist(ft)':>15s} {'gated':>6s} {'committee':>10s}  pred TVT (PS -> end)")
for fp in test_files:
    wid = os.path.basename(fp).split("__")[0]
    wd = load_well(fp, -1, is_train=False)
    Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
    for j in range(K):
        Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(F, -1, wd["mid"][j], 0.0)   # 除外なし=全773井
    th = theta_loc(SP, TH_GLOBAL, -1, wd["mid"])
    G = design(wd, Dk, Dr, Ds, dd, th)
    tvt = wd["anchor"] + G @ KAPPA
    preds[wid] = dict(s=wd["s"], tvt=tvt)

    n_gate = int((np.abs(wd["proj"]) < GATE).sum())
    rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)), np.cos(th - np.radians(THETA0)))))
    n_com = int(((np.abs(wd["proj"]) < GATE) & (rot < ROT_MAX)).sum())
    print(f"{wid:10s} {wd['n']:8d} {np.median(dd):15.0f} {n_gate:4d}/16 {n_com:8d}/16  "
          f"{wd['anchor']:.1f} -> {tvt[-1]:.1f}  (Δ{tvt[-1]-wd['anchor']:+.1f} ft)")

sub = pd.read_csv(os.path.join(COMP_DIR, "sample_submission.csv"))
parts = sub["id"].str.rsplit("_", n=1)
wids = parts.str[0].to_numpy(); ris = parts.str[1].astype(int).to_numpy()
out = np.empty(len(sub)); out[:] = np.nan
for wid, p in preds.items():
    m = wids == wid
    out[m] = p["tvt"][ris[m] - (p["s"] + 1)]
assert np.isfinite(out).all(), "未充填の id がある"
sub["tvt"] = out
sub.to_csv(OUT_PATH, index=False)
print(f"\\nwrote {OUT_PATH}  rows={len(sub)}  tvt: mean={out.mean():.2f} std={out.std():.2f} "
      f"min={out.min():.2f} max={out.max():.2f}")
print(sub.head())
"""

EXTRA = {
    "M2": "",
    "M3": "- **DUAL FIELD**（M3 のみ）: 生係数の場に加え **fused-ridge(ρ=10) 平滑係数の場**を作り、"
          "距離ビンごとに別々の κ 列として与える（近ドナー=生の細部 / 遠ドナー=平滑トレンド）\n"
          "  ⚠ **honest CV では M2 と wash（+0.023, P=0.46）**。元NBの利得は in-sample κ の産物と判明したが、"
          "LB 実測のために提出する",
}
TITLE = {
    "M2": "M2 = 局所線形 + √pos + gate + θ_loc committee（**exp233 honest CV 最良 = 9.3354**）",
    "M3": "M3 = M2 + DUAL FIELD（**元NB最良 = 公開LB 10.356**、我々の honest CV は 9.3580）",
}


def build(model):
    cells = [
        {"cell_type": "markdown", "metadata": {},
         "source": MD_HEAD.format(model=model, title=TITLE[model], extra=EXTRA[model])},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": CELL_PATH},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": CELL_MODEL.format(model=model)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": CELL_FIT},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": CELL_PRED},
    ]
    for c in cells:
        c["source"] = c["source"].splitlines(keepends=True)
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    p = OUTDIR / f"submission_exp233_{model.lower()}.ipynb"
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"wrote {p}")
    return p


def dryrun(model):
    """ローカル input/ で NB と同一コードを実行(検証用)。"""
    print(f"\\n{'='*30} DRY RUN {model} {'='*30}")
    g = {"__name__": "__dryrun__"}
    exec(CELL_PATH, g)
    g["COMP_DIR"] = "input"
    g["OUT_PATH"] = str(OUTDIR / f"submission_exp233_{model.lower()}_local.csv")
    exec(CELL_MODEL.format(model=model), g)
    exec(CELL_FIT, g)
    exec(CELL_PRED, g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dryrun", action="store_true")
    a = ap.parse_args()
    for m in ["M2", "M3"]:
        build(m)
        if a.dryrun:
            dryrun(m)

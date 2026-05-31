"""
exp004 CV-LB ギャップ診断
=========================
ローカルCV(773坑井プール)= 12.29 に対し public LB(200坑井の26%≈52坑井)= 14.419。
このギャップが「バグ/過学習」なのか「小標本(52坑井)の分散 + test坑井のハードさ」なのかを切り分ける。

出力:
  1. 52坑井プールRMSE のブートストラップ分布(773CVから52坑井を無作為抽出, 復元なし)。
     spatial と flat の両方。14.419 がspatial分布のどの percentile か。
  2. 52坑井サイズで spatial が flat に勝つ確率 / 期待ギャップ(エッジの転移性)。
  3. 見えている3つのtest坑井が train分布に対しハードか(評価ゾーン長, 近傍距離, ドリフト量)。
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

import exp004_offset_spatial as E

rng = np.random.RandomState(42)

TRAIN_FILES = sorted(glob.glob(str(E.INPUT / "train" / "*__horizontal_well.csv")))
TEST_FILES = sorted(glob.glob(str(E.INPUT / "test" / "*__horizontal_well.csv")))

print(f"[diag] reference 構築 ({len(TRAIN_FILES)} train 坑井) ...", flush=True)
REF, CLOUD = E.build_reference(TRAIN_FILES)


def knn_dist(mx, my, exclude=None, k=E.K):
    """REF の他坑井 median への K 近傍平均距離(self を exclude)。"""
    oth = REF.drop(index=exclude, errors="ignore") if exclude else REF
    d = np.hypot(oth.mx.values - mx, oth.my.values - my)
    d.sort()
    return float(d[:k].mean())


# --- 1) train 773 の per-well 統計を集める -----------------------------------
print("[diag] 773 坑井 per-well 統計を計算中 ...", flush=True)
rows = []
for f in TRAIN_FILES:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
        subset=["TVT", "Z", "X", "Y"]
    )
    out = E.predict_well(df, w, REF, CLOUD)
    if out is None:
        continue
    pred, anchor, kn = out
    ev = ~kn
    true = df.TVT.values[ev]
    sp = pred[ev]
    n = int(true.size)
    rows.append({
        "w": w,
        "n_eval": n,
        "known_len": int(kn.sum()),
        "sse_sp": float(np.sum((sp - true) ** 2)),
        "sse_fl": float(np.sum((anchor - true) ** 2)),
        "rmse_sp": E.rmse(sp, true),
        "rmse_fl": E.rmse(np.full(n, anchor), true),
        "nbr_dist": knn_dist(df.X.median(), df.Y.median(), exclude=w),
        "abs_drift": float(np.mean(np.abs(sp - anchor))),
    })
T = pd.DataFrame(rows)
N = len(T)
pooled_all = np.sqrt(T.sse_sp.sum() / T.n_eval.sum())
pooled_all_fl = np.sqrt(T.sse_fl.sum() / T.n_eval.sum())
print(f"[diag] 全{N}坑井 pooled spatial={pooled_all:.4f}  flat={pooled_all_fl:.4f}\n", flush=True)


# --- 2) 52坑井プールRMSE ブートストラップ ------------------------------------
def boot_pooled(col_sse, m=52, B=20000):
    idx = np.arange(N)
    sse = T[col_sse].values
    nev = T.n_eval.values
    out = np.empty(B)
    for b in range(B):
        s = rng.choice(idx, size=m, replace=False)
        out[b] = np.sqrt(sse[s].sum() / nev[s].sum())
    return out

LB = 14.419
for m in [52]:
    bs_sp = boot_pooled("sse_sp", m=m)
    bs_fl = boot_pooled("sse_fl", m=m)
    pct = float((bs_sp < LB).mean() * 100)
    print(f"=== {m}坑井プールRMSE ブートストラップ (B=20000, 復元なし) ===")
    print(f"  spatial: mean={bs_sp.mean():.3f}  std={bs_sp.std():.3f}  "
          f"5%={np.percentile(bs_sp,5):.3f}  50%={np.percentile(bs_sp,50):.3f}  "
          f"95%={np.percentile(bs_sp,95):.3f}  99%={np.percentile(bs_sp,99):.3f}  "
          f"max={bs_sp.max():.3f}")
    print(f"  flat   : mean={bs_fl.mean():.3f}  std={bs_fl.std():.3f}  "
          f"5%={np.percentile(bs_fl,5):.3f}  50%={np.percentile(bs_fl,50):.3f}  "
          f"95%={np.percentile(bs_fl,95):.3f}")
    print(f"  LB={LB} は spatial分布の下側 {pct:.1f}% 点(={100-pct:.1f}% percentile)")
    # 同一サンプルでの spatial vs flat
    win = (bs_sp < bs_fl).mean() * 100
    gap = (bs_fl - bs_sp)
    print(f"  同一{m}坑井サンプルで spatial<flat の確率 = {win:.1f}%  "
          f"期待ギャップ flat-spatial = {gap.mean():.3f} (5%={np.percentile(gap,5):.3f})")
    print(flush=True)


# --- 3) 見えている test 坑井が train 分布に対しハードか -----------------------
print("=== 見えている test 坑井 vs train 分布(percentile) ===")
def pctl_of(val, arr):
    return float((arr < val).mean() * 100)

print(f"{'well':>10} {'eval_len':>9} {'known':>7} {'nbr_dist':>10} {'abs_drift':>10}"
      f"  | eval_len%ile  nbr_dist%ile")
for f in TEST_FILES:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f)  # test: MD,X,Y,Z,GR,TVT_input
    eval_len = int(df.TVT_input.isna().sum())
    known_len = int(df.TVT_input.notna().sum())
    nd = knn_dist(df.X.median(), df.Y.median(), exclude=None)  # test は train に無い
    out = E.predict_well(df, w, REF, CLOUD)
    drift = float("nan")
    if out is not None:
        pred, anchor, kn = out
        drift = float(np.mean(np.abs(pred[~kn] - anchor)))
    print(f"{w:>10} {eval_len:>9} {known_len:>7} {nd:>10.1f} {drift:>10.2f}"
          f"  | {pctl_of(eval_len, T.n_eval.values):>9.0f}%  "
          f"{pctl_of(nd, T.nbr_dist.values):>9.0f}%")

print("\n[train 参考分布]")
print(f"  eval_len(n_eval): 50%={T.n_eval.median():.0f}  90%={np.percentile(T.n_eval,90):.0f}  "
      f"99%={np.percentile(T.n_eval,99):.0f}  max={T.n_eval.max():.0f}")
print(f"  nbr_dist        : 50%={T.nbr_dist.median():.0f}  90%={np.percentile(T.nbr_dist,90):.0f}  "
      f"99%={np.percentile(T.nbr_dist,99):.0f}  max={T.nbr_dist.max():.0f}")

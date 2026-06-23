"""exp116: この手法(近傍掘削方位b + 収縮)オンリーの提出用 notebook を生成する。"""
import json, os

OUT = os.path.dirname(os.path.abspath(__file__))

md_intro = r"""# ROGII Wellbore Geology Prediction — 提出 (exp116 手法オンリー)

**手法**: 近傍井の既知ディップを掘削方位で投影した `b` を用いた、persistence の deviation 補正。

恒等式 `TVT = EGFDL − Z + C_well`(残差≈0)より各ステップ `dTVT = dEGFDL − dz`。
評価ゾーンの TVT を次式で予測する(全量 1ft 刻み):

$$ \mathrm{TVT}_{pred}(MD) = \mathrm{TVT}(PS) - c\,\big[(Z(MD)-Z(PS)) - b\,(MD-MD_{PS})\big] $$

- `Z`(深度)は全区間既知 → `ΔZ` をそのまま使用。
- `b` = 地層ディップ率。近傍 K 井の **既知の最適 b**(train は full TVT 既知)から
  **掘削方位ベクトル D を最小二乗**で解き `b = D·u_self`(u=heel→toe 単位ベクトル)。
  掘削方位は PS 以前で既知なので **リークにならない**。双方向掘り(updip/downdip)の符号も D·u が自動処理。
- `c`(収縮)= a の有効値 `a_eff=-c`。生の `a=-1` はレバー腕(誤差×評価長)で発散するため収縮。

**honest CV(773 train, LOO pooled RMSE) = 12.15**(persistence 15.91、検算済)。blend なし・本手法単独。
"""

cell_config = r'''# ===== 設定 =====
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

K = 80      # 近傍井数(掘削方位 dip ベクトル D の最小二乗推定用; 大きいほど方位多様性↑でD安定)
C = 0.6     # 収縮係数 (a_eff = -C)。honest CV の内部最適

def find_dirs():
    """Kaggle(/kaggle/input) / ローカル(input) どちらでも train/test/sample_submission を見つける。"""
    for r in ["/kaggle/input", "input", "."]:
        if not os.path.isdir(r):
            continue
        tests = glob.glob(os.path.join(r, "**", "test", "*__horizontal_well.csv"), recursive=True)
        trains = glob.glob(os.path.join(r, "**", "train", "*__horizontal_well.csv"), recursive=True)
        if tests and trains:
            ss = glob.glob(os.path.join(r, "**", "sample_submission.csv"), recursive=True)
            return os.path.dirname(trains[0]), os.path.dirname(tests[0]), (ss[0] if ss else None)
    raise FileNotFoundError("train/test ディレクトリが見つかりません")

TRAIN_DIR, TEST_DIR, SS_PATH = find_dirs()
print("train:", TRAIN_DIR)
print("test :", TEST_DIR)
print("sample_submission:", SS_PATH)
'''

cell_ref = r'''# ===== 参照(train)構築: 各 train 井の既知ディップ b_am1, PS位置, 掘削方位 u =====
def heel_toe_u(X, Y):
    """heel→toe の水平単位ベクトル(掘削方位)。"""
    dx, dy = X[-1] - X[0], Y[-1] - Y[0]
    n = np.hypot(dx, dy)
    return np.array([1.0, 0.0]) if n < 1e-9 else np.array([dx / n, dy / n])

ref_b, ref_pos, ref_u = [], [], []
ref_eval = []   # 自己検証用 (dZ, dN, true, tps)
for f in sorted(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))):
    df = pd.read_csv(f)
    md, X, Y, Z = df["MD"].values, df["X"].values, df["Y"].values, df["Z"].values
    TVT, TI = df["TVT"].values, df["TVT_input"].values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; dt = TVT[ev] - TVT[ps]
    if np.sum(dN * dN) <= 0:
        continue
    # a=-1 での最適 b = mean(dEGFDL) = 地層ディップ率 (train は TVT 既知なので算出可)
    b_am1 = float(np.sum(dN * (dt + dZ)) / np.sum(dN * dN))
    ref_b.append(b_am1); ref_pos.append([X[ps], Y[ps]]); ref_u.append(heel_toe_u(X, Y))
    ref_eval.append((dZ, dN, TVT[ev], TVT[ps]))

ref_b = np.array(ref_b); ref_pos = np.array(ref_pos); ref_u = np.array(ref_u)
tree = cKDTree(ref_pos)
print("train 参照井:", len(ref_b))


def estimate_b(psxy, u_self, exclude_i=None):
    """近傍 K 井の (b_am1, u) から掘削方位ベクトル D を解き b = D·u_self。"""
    kq = min(K + (1 if exclude_i is not None else 0), len(ref_b))
    d, idx = tree.query(psxy, k=kq)
    idx = np.atleast_1d(idx); d = np.atleast_1d(d)
    if exclude_i is not None:
        keep = idx != exclude_i
        idx, d = idx[keep][:K], d[keep][:K]
    w = 1.0 / np.maximum(d, 1.0) ** 2; w = w / w.sum()
    Uw = ref_u[idx] * np.sqrt(w)[:, None]
    D, *_ = np.linalg.lstsq(Uw, ref_b[idx] * np.sqrt(w), rcond=None)
    return float(D @ u_self)
'''

cell_selfcheck = r'''# ===== (任意) honest LOO 自己検証: 期待 pooled RMSE ~12.15 =====
try:
    sse = n = 0
    for i in range(len(ref_b)):
        b = estimate_b(ref_pos[i], ref_u[i], exclude_i=i)
        dZ, dN, true, tps = ref_eval[i]
        pred = tps - C * (dZ - b * dN)
        e = pred - true; sse += float(np.sum(e * e)); n += len(e)
    print(f"self-check honest LOO pooled RMSE = {np.sqrt(sse / n):.4f}  (期待 ~12.15, persistence=15.91)")
except Exception as e:
    print("self-check skipped:", e)
'''

cell_predict = r'''# ===== test 予測 + submission.csv =====
preds = {}
for f in sorted(glob.glob(os.path.join(TEST_DIR, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f)
    md, X, Y, Z = df["MD"].values, df["X"].values, df["Y"].values, df["Z"].values
    TI = df["TVT_input"].values
    known = ~np.isnan(TI); ev_idx = np.where(np.isnan(TI))[0]
    if known.sum() == 0:                       # 念のためのフォールバック
        for i in ev_idx:
            preds[f"{case}_{i}"] = 0.0
        continue
    ps = np.where(known)[0][-1]
    tps, zps, mps = TI[ps], Z[ps], md[ps]
    u = heel_toe_u(X, Y)
    b = estimate_b(np.array([X[ps], Y[ps]]), u)   # test 井は参照に含まれない(exclude不要)
    for i in ev_idx:
        preds[f"{case}_{i}"] = float(tps - C * ((Z[i] - zps) - b * (md[i] - mps)))

print("予測行数:", len(preds))

# sample_submission をテンプレートに整形(id 順・列名を厳守)
if SS_PATH:
    sub = pd.read_csv(SS_PATH)
    idc, tvc = sub.columns[0], sub.columns[1]
    sub[tvc] = sub[idc].map(preds)
    miss = int(sub[tvc].isna().sum())
    if miss:
        print("WARNING: 予測欠損 id =", miss, "→ 0 で補完")
        sub[tvc] = sub[tvc].fillna(0.0)
else:
    sub = pd.DataFrame({"id": list(preds.keys()), "tvt": list(preds.values())})

sub.to_csv("submission.csv", index=False)
print("wrote submission.csv", sub.shape)
sub.head()
'''

md_notes = r"""## メモ
- 本 notebook は **exp116 の手法単独**(blend なし)。Code Competition 想定(ネット不要・出力 `submission.csv`)。
- 参照は train の full TVT のみ使用。test の eval(`TVT_input` が NaN)を予測。
  `b` は近傍 train 井のディップと **test 井の掘削方位**(PS前で既知)から推定 → リークなし。
- 期待 LB ≈ honest CV 12.15 付近(persistence 15.91)。面推定 UK(10.64)・既存 blend(8.26)には標準では及ばない。
- パラメータ: `K=80`(方位ベクトル D 用の近傍数), `C=0.6`(収縮, a_eff=-0.6)。
"""

def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}

def markdown(src):
    return {"cell_type": "markdown", "metadata": {},
            "source": src.strip("\n").splitlines(keepends=True)}

nb = {
    "cells": [
        markdown(md_intro),
        code(cell_config),
        code(cell_ref),
        code(cell_selfcheck),
        code(cell_predict),
        markdown(md_notes),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

path = os.path.join(OUT, "submission_exp116.ipynb")
with open(path, "w") as fh:
    json.dump(nb, fh, ensure_ascii=False, indent=1)
print("wrote", path)

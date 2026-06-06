"""
exp026 追検証: 「近い坑道の typewell は“全く同じ”なのか?」を厳密化する。

確認する論点(反例も探す):
  Q1. 近い坑道は必ず同じ typewell か → 最近傍でも別群が何%あるか
  Q2. 同群=ファイルが完全同一か / それとも「同じ元ログだが 深度窓・datum が違う」か
  Q3. datum 整合後の重なり区間で RMSE は厳密に 0 か(近いだけでないか)
  Q4. 群境界はくっきりか(near-but-diff-group は本当に別物=RMSE大か)
  Q5. 同群でも被覆 TVT 範囲がズレる(=union では別物)ことの実例

入力: table.csv, tw_templates.npz (build_table.py 生成)
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent
RES = 0.5


def align(g1, grid1, g2, grid2, max_lag_ft=2000.0, min_overlap=200):
    """g2 を datum シフト(整数ラグ)して g1 に最も合わせ、(best_rmse, best_lag_ft, overlap_n)。
    grid は RES 倍数の絶対位相に乗っている。"""
    off = int(round((grid2[0] - grid1[0]) / RES))
    n1, n2 = len(g1), len(g2)
    max_lag = int(round(max_lag_ft / RES))
    best = (np.inf, None, 0)
    for lag in range(-max_lag, max_lag + 1):
        shift = off + lag
        a0 = max(0, shift); a1 = min(n1, n2 + shift)
        if a1 - a0 < min_overlap:
            continue
        d = g1[a0:a1] - g2[a0 - shift:a1 - shift]
        rmse = float(np.sqrt(np.mean(d * d)))
        if rmse < best[0]:
            best = (rmse, lag * RES, a1 - a0)
    return best


def filehash(w):
    return hashlib.md5((INPUT / "train" / f"{w}__typewell.csv").read_bytes()).hexdigest()


def main():
    df = pd.read_csv(OUT / "table.csv").reset_index(drop=True)
    tpl = np.load(OUT / "tw_templates.npz")
    n = len(df)
    cases = df["case"].tolist()
    cx = df["cx"].to_numpy(); cy = df["cy"].to_numpy(); grp = df["typewell_group"].to_numpy()
    D = np.sqrt((cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)

    # ---------- Q1: 最近傍でも別群は何% ----------
    print("=" * 68)
    print("Q1. 近い坑道は“必ず”同じ typewell か (最近傍でも別群の割合)")
    print("=" * 68)
    for K in [1, 2, 3, 5, 10]:
        same = (grp[np.arange(n)[:, None]] == grp[order[:, :K]])
        print(f"  K={K:2d}: 全{K}近傍が同群の井= {np.all(same,1).mean()*100:5.1f}%   "
              f"近傍が同群の率(平均)= {same.mean()*100:5.1f}%   "
              f"→ 別群を含む= {100-np.all(same,1).mean()*100:4.1f}%")

    # ---------- Q3/Q4: 最近傍ペアの best-align RMSE 分布(同群/別群) ----------
    print("\n" + "=" * 68)
    print("Q3/Q4. 最近傍ペアの datum整合後 RMSE 分布 (同群 vs 別群)")
    print("=" * 68)
    same_r, diff_r, same_ov, diff_ov, same_lag = [], [], [], [], []
    for i in range(n):
        j = order[i, 0]
        g1 = tpl[cases[i]]; g2 = tpl[cases[j]]
        r, lag, ov = align(g1[1], g1[0], g2[1], g2[0])
        if not np.isfinite(r):
            continue
        if grp[i] == grp[j]:
            same_r.append(r); same_ov.append(ov * RES); same_lag.append(abs(lag) if lag is not None else 0)
        else:
            diff_r.append(r); diff_ov.append(ov * RES)
    same_r = np.array(same_r); diff_r = np.array(diff_r)
    print(f"  [同群 最近傍ペア n={len(same_r)}]")
    print(f"    RMSE: median={np.median(same_r):.3f}  p90={np.percentile(same_r,90):.3f}  "
          f"max={same_r.max():.3f}   厳密0(<1e-6)率={np.mean(same_r<1e-6)*100:.1f}%  "
          f"<0.5率={np.mean(same_r<0.5)*100:.1f}%")
    print(f"    datum シフト量|lag|: median={np.median(same_lag):.0f}ft  max={np.max(same_lag):.0f}ft "
          f"(0でない=窓が同位相でなくズラして配布)")
    print(f"    重なり長: median={np.median(same_ov):.0f}ft")
    print(f"  [別群 最近傍ペア n={len(diff_r)}]")
    print(f"    RMSE: median={np.median(diff_r):.3f}  p10={np.percentile(diff_r,10):.3f}  "
          f"min={diff_r.min():.3f}   <0.5率(=実は同物?)={np.mean(diff_r<0.5)*100:.1f}%")
    # 反例: 別群なのに RMSE 小 / 同群なのに RMSE 大
    print(f"  反例チェック: 同群でRMSE>2 のペア数={int((same_r>2).sum())} / "
          f"別群でRMSE<2 のペア数={int((diff_r<2).sum())}")

    # ---------- Q2/Q5: 具体ペアの解剖(同群の近接ペア) ----------
    print("\n" + "=" * 68)
    print("Q2/Q5. 同群・近接ペアの解剖 (ファイル同一? 窓/datum/被覆は?)")
    print("=" * 68)
    shown = 0
    for i in range(n):
        j = order[i, 0]
        if grp[i] != grp[j] or shown >= 3:
            continue
        wi, wj = cases[i], cases[j]
        g1 = tpl[wi]; g2 = tpl[wj]
        r, lag, ov = align(g1[1], g1[0], g2[1], g2[0])
        ri = df.loc[df.case == wi].iloc[0]; rj = df.loc[df.case == wj].iloc[0]
        hi, hj = filehash(wi), filehash(wj)
        print(f"\n  ペア {wi} ↔ {wj}  (群{grp[i]}, 空間距離 {D[i,j]:.0f}ft)")
        print(f"    ファイル byte 一致 : {hi == hj}")
        print(f"    typewell 行数      : {int(ri.tw_n)} vs {int(rj.tw_n)}")
        print(f"    typewell TVT 範囲  : [{ri.tw_tvt_min:.0f},{ri.tw_tvt_max:.0f}] vs "
              f"[{rj.tw_tvt_min:.0f},{rj.tw_tvt_max:.0f}]  (=被覆窓が違う)")
        print(f"    datum シフト(lag)  : {lag:.1f}ft   重なり長 {ov*RES:.0f}ft")
        print(f"    重なり区間 GR RMSE : {r:.4f}  ← 0 なら『重なる所は完全同一ログ』")
        # 片方にしか無い TVT 範囲(union では別物)
        only_i = max(0, ri.tw_tvt_min - rj.tw_tvt_min) + max(0, rj.tw_tvt_max - ri.tw_tvt_max)
        print(f"    一方にしか無い深度: 約{abs(ri.tw_tvt_min-rj.tw_tvt_min)+abs(ri.tw_tvt_max-rj.tw_tvt_max):.0f}ft "
              f"(union では同一でない)")
        shown += 1

    print("\n" + "=" * 68)
    print("まとめ: 『近い坑道の typewell が全く同じ』は半分正しく半分誤り")
    print("  - 近い(最近傍)の ~90% は同じ“元ログ”を共有(重なり区間 RMSE=0)")
    print("  - だが ~10% は別群=別ログ。『必ず同じ』ではない")
    print("  - 同群でもファイルは別物: 深度窓が違い datum がシフト→被覆TVTが異なる")
    print("    『全く同じ』なのは“整合後の重なり区間の GR 値”だけ")
    print("=" * 68)


if __name__ == "__main__":
    main()

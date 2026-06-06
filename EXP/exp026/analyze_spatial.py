"""
exp026 step2/3: 「地質的に近い坑道の typewell も似てる」を空間自己相関で検証。

A. typewell_group は空間クラスタするか?
   - 各 well の最近傍(空間)が同一 group である率 vs 偶然期待
   - 同一group ペア / 異group ペア の空間距離分布(memory「同型井 中央値14000ft 散在」と突合)
   - P(same group | 距離ビン)

B. 地質指紋(層厚5次元)と typewell GR 形状の variogram
   - 空間距離ビンごとに、層厚ベクトル距離 / GR best-alignment RMSE の平均
   - 上昇すれば空間自己相関あり(=近い井ほど似る)= 仮説成立

距離は cx,cy(評価ゾーン平均 X,Y, ft)。全 773 well の全ペア(~298k)を使う。
GR 形状は重いので各 well の空間近傍 K=40 + ランダム参照に限定。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
HW_TOPS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
THK_COLS = [f"hwthk_{a}_{b}" for a, b in zip(HW_TOPS[:-1], HW_TOPS[1:])]


def best_align_rmse(g1, g2, grid1, grid2, res=0.5, max_lag_ft=400.0, min_overlap=300):
    """2つの GR テンプレートを datum シフト(ラグ)整合し、重なり区間の最小 RMSE を返す。
    grid は res 倍数に揃っているので整数ラグで重ねられる。"""
    # 共通の絶対位相に乗っているので、開始 TVT のオフセットを整数インデックス差にする
    off = int(round((grid2[0] - grid1[0]) / res))
    n1, n2 = len(g1), len(g2)
    max_lag = int(round(max_lag_ft / res))
    best = np.inf
    for lag in range(-max_lag, max_lag + 1):
        # g2 を lag だけずらして g1 と比較: g1[i] vs g2[i - off - lag]
        shift = off + lag
        a0 = max(0, shift)
        a1 = min(n1, n2 + shift)
        if a1 - a0 < min_overlap:
            continue
        s1 = g1[a0:a1]
        s2 = g2[a0 - shift:a1 - shift]
        d = s1 - s2
        rmse = np.sqrt(np.mean(d * d))
        if rmse < best:
            best = rmse
    return best


def main():
    df = pd.read_csv(OUT / "table.csv")
    tpl = np.load(OUT / "tw_templates.npz")
    n = len(df)
    cx = df["cx"].to_numpy(); cy = df["cy"].to_numpy()
    grp = df["typewell_group"].to_numpy()
    thk = np.abs(df[THK_COLS].to_numpy(float))  # 厚は負値なので絶対値
    cases = df["case"].tolist()

    # ---- 全ペア 空間距離 (n x n) ----
    dx = cx[:, None] - cx[None, :]
    dy = cy[:, None] - cy[None, :]
    D = np.sqrt(dx * dx + dy * dy)          # ft
    np.fill_diagonal(D, np.inf)

    # 層厚ベクトル距離 (n x n)
    Tdist = np.sqrt(((thk[:, None, :] - thk[None, :, :]) ** 2).sum(-1))

    same_grp = grp[:, None] == grp[None, :]

    # =================================================================
    print("=" * 70)
    print("A. typewell_group は空間クラスタするか")
    print("=" * 70)
    # A1. 最近傍が同一group の率
    nn = np.argmin(D, axis=1)
    nn_same = same_grp[np.arange(n), nn].mean()
    # 偶然期待: ランダムに別の井を引いて同group の率 = sum p_g^2 (自分除く近似)
    _, cnt = np.unique(grp, return_counts=True)
    p_chance = ((cnt * (cnt - 1)).sum()) / (n * (n - 1))
    print(f"最近傍(空間)が同一 typewell_group の率 : {nn_same:.3f}")
    print(f"偶然期待(全ペアで同group の率)        : {p_chance:.3f}")
    print(f"  → リフト = {nn_same / p_chance:.2f}x")
    # kNN で同group 率
    for K in [1, 3, 5, 10]:
        idx = np.argsort(D, axis=1)[:, :K]
        knn_same = same_grp[np.arange(n)[:, None], idx].mean()
        print(f"  K={K:2d} 近傍の同group率 = {knn_same:.3f}  (lift {knn_same/p_chance:.2f}x)")

    # A2. 同group / 異group ペアの空間距離分布
    iu = np.triu_indices(n, 1)
    dd = D[iu]; sg = same_grp[iu]
    print(f"\n同group ペア 空間距離: median={np.median(dd[sg]):.0f}ft  "
          f"p25={np.percentile(dd[sg],25):.0f}  p75={np.percentile(dd[sg],75):.0f}  (n={sg.sum()})")
    print(f"異group ペア 空間距離: median={np.median(dd[~sg]):.0f}ft  "
          f"p25={np.percentile(dd[~sg],25):.0f}  p75={np.percentile(dd[~sg],75):.0f}  (n={(~sg).sum()})")

    # A3. P(same group | 距離ビン)
    print("\nP(same group | 距離ビン):")
    edges = [0, 1000, 2000, 4000, 8000, 16000, 32000, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dd >= lo) & (dd < hi)
        if m.sum() == 0:
            continue
        print(f"  [{lo:>6.0f},{hi:>7.0f}) ft : P={sg[m].mean():.3f}  (lift {sg[m].mean()/p_chance:5.2f}x, n={m.sum()})")

    # =================================================================
    print("\n" + "=" * 70)
    print("B. 地質指紋(層厚)の variogram = 近い井ほど層厚が似るか")
    print("=" * 70)
    td = Tdist[iu]
    print(f"層厚ベクトル距離 全体: median={np.median(td):.2f}ft  (5次元 |Δthickness| のユークリッド)")
    print("距離ビン別 平均層厚距離(セミバリオグラム):")
    sv_d, sv_t, sv_t_excl = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dd >= lo) & (dd < hi)
        if m.sum() < 20:
            continue
        # 同group除外版(リーク=同一typewell由来の自明一致を除く)
        m_ex = m & (~sg)
        sv_d.append((lo + min(hi, dd[m].max())) / 2)
        sv_t.append(td[m].mean()); sv_t_excl.append(td[m_ex].mean() if m_ex.sum() else np.nan)
        print(f"  [{lo:>6.0f},{hi:>7.0f}) ft : mean層厚距離={td[m].mean():6.2f}  "
              f"(同group除外={td[m_ex].mean() if m_ex.sum() else float('nan'):6.2f})  n={m.sum()}")

    # =================================================================
    print("\n" + "=" * 70)
    print("C. typewell GR 形状の variogram (best-align RMSE)")
    print("=" * 70)
    # 各 well の空間近傍 K=30 とのみ GR-RMSE を計算(全ペアは重い)+ ランダム遠方参照
    rng = np.random.RandomState(0)
    K = 30
    knn = np.argsort(D, axis=1)[:, :K]
    pairs = set()
    for i in range(n):
        for j in knn[i]:
            pairs.add((min(i, j), max(i, j)))
    # ランダム遠方ペアも追加(variogram の上端用)
    for _ in range(8000):
        i, j = rng.randint(n), rng.randint(n)
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    pairs = list(pairs)
    print(f"GR-RMSE を計算するペア数 = {len(pairs)}")
    rec_d, rec_r, rec_sg = [], [], []
    for (i, j) in pairs:
        g1 = tpl[cases[i]]; g2 = tpl[cases[j]]
        r = best_align_rmse(g1[1], g2[1], g1[0], g2[0])
        if np.isfinite(r):
            rec_d.append(D[i, j]); rec_r.append(r); rec_sg.append(bool(same_grp[i, j]))
    rec_d = np.array(rec_d); rec_r = np.array(rec_r); rec_sg = np.array(rec_sg)
    print("距離ビン別 平均 GR best-align RMSE:")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rec_d >= lo) & (rec_d < hi)
        if m.sum() < 20:
            continue
        m_ex = m & (~rec_sg)
        print(f"  [{lo:>6.0f},{hi:>7.0f}) ft : meanRMSE={rec_r[m].mean():6.2f}  "
              f"(同group除外={rec_r[m_ex].mean() if m_ex.sum() else float('nan'):6.2f})  n={m.sum()}")

    np.savez(OUT / "spatial_analysis.npz",
             D=D.astype(np.float32), Tdist=Tdist.astype(np.float32),
             grp=grp, cx=cx, cy=cy,
             gr_d=rec_d, gr_r=rec_r, gr_sg=rec_sg)
    print("\nsaved spatial_analysis.npz")


if __name__ == "__main__":
    main()

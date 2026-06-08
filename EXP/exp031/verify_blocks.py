"""
exp031 step4 — 完全性クリティックが発見した「地質ブロック軸」を再現検証する。

統合レポート(_wf_synthesis.md §4)は「極端壊滅井は空間的に散在=単一の悪ブロックではない」と
結論したが、これは検出力の無いペア距離統計に基づく誤り。近傍同種率の置換検定(孤立度で層化)で
やり直すと、壊滅井は有意に空間クラスタし、しかも n_within_5k(孤立度)を統制しても生き残る
= 孤立とは別個の「地質ブロック」軸が存在する。
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 'well_features.csv'))
rng = np.random.default_rng(0)
df['cata_abs'] = df.toxic.values
df['cata_harm'] = (df.sse_excess.rank(ascending=False) <= 40).values
xy = df[['cx', 'cy']].values
tree = cKDTree(xy)


def neighbor_frac(maskvals, R=5000):
    idx = np.where(maskvals)[0]
    fr = []
    for i in idx:
        nb = [j for j in tree.query_ball_point(xy[i], R) if j != i]
        if nb:
            fr.append(np.mean(maskvals[nb]))
    return np.mean(fr) if fr else np.nan


def perm_test(mask, R=5000, B=2000, strat=None):
    m = mask.values
    obs = neighbor_frac(m, R)
    cnt = 0
    bins = None if strat is None else pd.qcut(df[strat], 5, labels=False, duplicates='drop').values
    for _ in range(B):
        if strat is None:
            s = m[rng.permutation(len(m))]
        else:
            s = m.copy()
            for b in np.unique(bins):
                ii = np.where(bins == b)[0]
                s[ii] = m[ii][rng.permutation(len(ii))]
        if neighbor_frac(s, R) >= obs:
            cnt += 1
    return obs, m.mean(), (cnt + 1) / (B + 1)


def main():
    print('=== 壊滅井の空間クラスタリング(近傍5000ft同種率の置換検定) ===')
    for name, mask in [('cata_abs (top40 sse_pf)', df.cata_abs), ('cata_harm (top40 sse_excess)', df.cata_harm)]:
        o, b, p = perm_test(mask)
        _, _, ps = perm_test(mask, strat='n_within_5k')
        print(f'  {name:28s}: nbr_frac={o:.3f} base={b:.3f}  perm p={p:.3f}  |  孤立度層化後 p={ps:.3f}')
    print('  => p<0.05 かつ層化後も p<0.05 = 孤立とは別個の地質ブロック軸が存在')

    print('\n=== 代表ブロック(typewell署名の共有) ===')
    for blk, wl in [('Block1 ~(3.035M,1.094M) 非孤立・rough・PF勝ち', ['1b1eba53', '4c2208f5', '57f05c51', '7850c72e']),
                    ('Block2 ~(2.888M,1.011M) 孤立・PF harm', ['84c3b497', 'b3388334', 'fb03ae90'])]:
        s = df[df.wid.isin(wl)]
        print(f'  {blk}: n={len(s)}')
        print(f'    layer_thick_med={s.layer_thick_med.round(1).tolist()}  tw_tvt_span={s.tw_tvt_span.round(0).tolist()}')
        print(f'    n_within_5k={s.n_within_5k.tolist()}  gain={s.gain.round(1).tolist()}  surf_rough={s.surf_roughness.round(1).tolist()}')


if __name__ == '__main__':
    main()

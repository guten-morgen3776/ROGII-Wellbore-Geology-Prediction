"""
exp018 — persistence / PF / KNN-offset の 3手法を 773井で per-well 比較する材料を作る。

3手法(すべて eval帯 = TVT_input.isna() = diagnostics と同一集合で採点):
  - persistence : last known TVT_input を水平に引く(= exp001)
  - PF          : exp011 の lik-ensemble(sse_pf を [../exp012/diagnostics_s128_full.csv] から流用, 128seed honest)
  - KNN-offset  : exp004 の offset 井空間予測(build_reference + predict_well, leak-free; self除外/bias=既知帯)

整合確認: exp018 で計算する persistence の per-well sse が diagnostics の sse_pers と一致するか(=eval集合同一の検算)。

per-well 共変量(「いつ強い/弱い」を特徴づける):
  - true_drift_max  : |真TVT - last_tvt| 最大(井の本当の構造ドリフト量; ラベル)  ← coarseness_master(exp015)
  - gs_clean        : known帯 GR-typewell 残差std(PF/typewell マッチ; 観測可能)        ← coarseness_master
  - seed_std_max    : PF seed 間不一致 最大(PF 自己不確実; 観測可能)                    ← diagnostics
  - nbr_dist_meanK  : K=3 近傍オフセット井までの平均距離(KNN の近傍密度; 観測可能)     ← ここで計算
  - knn_known_rmse  : KNN 予測の known帯フィット rmse(KNN 自己信頼; 観測可能, leak-free)← ここで計算
  - n               : eval 点数
出力: compare3_master.csv
"""
import os, sys, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = os.path.join(ROOT, 'input', 'train')
DIAG = os.path.join(ROOT, 'EXP', 'exp012', 'diagnostics_s128_full.csv')
COARSE = os.path.join(ROOT, 'EXP', 'exp015', 'coarseness_master.csv')

sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp004'))
from exp004_offset_spatial import build_reference, predict_well, FORMS, K, BLEND_L  # noqa


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    files = sorted(glob.glob(os.path.join(TRAIN, '*__horizontal_well.csv')))
    print(f'[cfg] wells={len(files)}  building offset reference (K={K}, L={BLEND_L:g}) ...', flush=True)
    ref, cloud = build_reference(files)
    refX = ref.mx.values; refY = ref.my.values; ref_wids = ref.index.values

    diag = pd.read_csv(DIAG).set_index('wid')
    coarse = pd.read_csv(COARSE).set_index('wid')

    rows = []
    for i, f in enumerate(files, 1):
        w = os.path.basename(f).split('__')[0]
        df = pd.read_csv(f)
        ev = df['TVT_input'].isna().values & df['TVT'].notna().values
        kn = df['TVT_input'].notna().values
        if ev.sum() == 0 or kn.sum() == 0:
            continue
        true = df['TVT'].values[ev].astype(float)
        last_val = float(df['TVT_input'].values[kn][-1])

        # persistence
        sse_pers = float(np.sum((last_val - true) ** 2))

        # KNN-offset (predict on FULL df so rows align with ev mask)
        out = predict_well(df, w, ref, cloud)
        if out is None:
            continue
        knn_pred, anchor, kn2 = out
        knn_ev = knn_pred[ev]
        knn_ev = np.where(np.isfinite(knn_ev), knn_ev, last_val)  # NaN(座標欠損)は flat 補完
        sse_knn = float(np.sum((knn_ev - true) ** 2))
        # KNN known-zone fit (observable, leak-free): rmse on known TVT_input
        knn_kn = knn_pred[kn]
        knn_kn = np.where(np.isfinite(knn_kn), knn_kn, last_val)
        knn_known_rmse = rmse(knn_kn, df['TVT_input'].values[kn])

        # offset neighbor distance (K nearest other wells)
        tx, ty = df['X'].median(), df['Y'].median()
        d = np.hypot(refX - tx, refY - ty)
        d = d[ref_wids != w]
        nbrK = np.sort(d)[:K]
        nbr_dist_meanK = float(nbrK.mean()); nbr_dist_maxK = float(nbrK.max())

        # PF (from diagnostics)
        if w not in diag.index:
            continue
        dg = diag.loc[w]
        n_ev = int(ev.sum())
        rec = dict(
            wid=w, n=n_ev, last_tvt=last_val,
            sse_pers=sse_pers, sse_pf=float(dg['sse_pf']), sse_knn=sse_knn,
            Saa=float(dg['Saa']), Sae=float(dg['Sae']), See=float(dg['See']),
            seed_std_max=float(dg['seed_std_max']), seed_std_mean=float(dg['seed_std_mean']),
            knn_known_rmse=knn_known_rmse, nbr_dist_meanK=nbr_dist_meanK, nbr_dist_maxK=nbr_dist_maxK,
        )
        if w in coarse.index:
            cm = coarse.loc[w]
            rec['true_drift_max'] = float(cm['true_drift_max'])
            rec['gs_clean'] = float(cm['gs_clean'])
            rec['gr_nan_frac'] = float(cm['gr_nan_frac'])
        rows.append(rec)
        if i % 100 == 0:
            print(f'  ...{i}/{len(files)}', flush=True)

    m = pd.DataFrame(rows)
    # per-well rmse + degradation
    for k in ['pers', 'pf', 'knn']:
        m[f'rmse_{k}'] = np.sqrt(m[f'sse_{k}'] / m['n'])
    out = os.path.join(HERE, 'compare3_master.csv')
    m.to_csv(out, index=False)

    # ---- consistency check: exp018 persistence sse vs diagnostics sse_pers ----
    chk = m.merge(diag[['sse_pers']].rename(columns={'sse_pers': 'sse_pers_diag'}), left_on='wid', right_index=True)
    dmax = float(np.abs(chk['sse_pers'] - chk['sse_pers_diag']).max())
    print(f'\nmerged {m.shape} -> {out}')
    print(f'CONSISTENCY: max|sse_pers(exp018) - sse_pers(diag)| = {dmax:.3e}  '
          f'({"OK eval sets identical" if dmax < 1e-3 else "WARN eval mismatch"})')

    def pooled(c):
        return float(np.sqrt(m[f'sse_{c}'].sum() / m['n'].sum()))
    print(f'\npooled RMSE (773):  persistence={pooled("pers"):.4f}  PF={pooled("pf"):.4f}  KNN={pooled("knn"):.4f}')
    print(f'  (expect pers 15.9099, PF 11.0791, KNN ~12.29)')


if __name__ == '__main__':
    main()

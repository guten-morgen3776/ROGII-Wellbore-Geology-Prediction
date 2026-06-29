"""
exp159 blend 分析 — baseline/t5/t8 PF のブレンドが「易井を悪化させず・発散井を救う」安全な
改善になるか(ユーザ仮説: 手法ごとに良/悪井が違うならアンサンブル)を全773で検証。

入力: blend_pred_c*.npz (per-point 予測). 出力: コンソール表 + blend.png
"""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try: import japanize_matplotlib  # noqa
except Exception: pass

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ['baseline', 't5', 't8']


def load():
    files = sorted(glob.glob(f'{HERE}/blend_pred_c*.npz'))
    wids = []; trues = []; preds = {a: [] for a in ARMS}
    for f in files:
        d = np.load(f, allow_pickle=True)
        wids += list(d['wids'])
        trues += list(d['trues'])
        for a in ARMS:
            preds[a] += list(d[f'pred_{a}'])
    return wids, trues, preds


def main():
    wids, trues, preds = load()
    W = len(wids)
    n = np.array([len(t) for t in trues])
    N = n.sum()
    # per-well SSE for an arbitrary weighted blend of arms
    def well_sse(weights):  # weights dict arm->w
        sse = np.empty(W); se = np.empty(W)
        for i in range(W):
            p = sum(weights[a] * preds[a][i] for a in weights)
            e = p - trues[i]
            sse[i] = float(np.sum(e * e)); se[i] = float(np.sum(e))
        return sse, se
    def pooled(sse, mask=None):
        m = np.ones(W, bool) if mask is None else mask
        return np.sqrt(sse[m].sum() / n[m].sum())

    base_sse, base_se = well_sse({'baseline': 1.0})
    br = np.sqrt(base_sse / n)
    print(f'wells={W}  pooled: ', end='')
    armsse = {}
    for a in ARMS:
        s, _ = well_sse({a: 1.0}); armsse[a] = s
        print(f'{a}={pooled(s):.4f}  ', end='')
    print()

    # ---- optimal baseline+t8 convex weight ----
    print('\n=== baseline + t8 凸ブレンド weight sweep ===')
    best = (1.0, pooled(base_sse))
    for w in np.linspace(0, 1, 21):
        s, _ = well_sse({'baseline': w, 't8': 1 - w})
        p = pooled(s)
        tag = ''
        if p < best[1]:
            best = (w, p)
        if abs(w * 10 - round(w * 10)) < 1e-9 and round(w*20)%2==0:
            print(f'  w_base={w:.2f}: pooled={p:.4f}')
    print(f'  -> 最適 w_base={best[0]:.2f}  pooled={best[1]:.4f}  (baseline単体={pooled(base_sse):.4f}, Δ={best[1]-pooled(base_sse):+.4f})')

    # ---- 3-way coarse simplex ----
    print('\n=== 3-way (baseline,t5,t8) simplex (coarse) ===')
    best3 = None
    for a in np.linspace(0, 1, 11):
        for b in np.linspace(0, 1 - a, int((1 - a) * 10) + 1):
            c = 1 - a - b
            if c < -1e-9: continue
            s, _ = well_sse({'baseline': a, 't5': b, 't8': c})
            p = pooled(s)
            if best3 is None or p < best3[3]:
                best3 = (a, b, c, p)
    print(f'  最適 baseline={best3[0]:.2f} t5={best3[1]:.2f} t8={best3[2]:.2f} -> pooled={best3[3]:.4f}')

    # ---- 採用候補ブレンドの安全性: 易井税 & 破滅井 ----
    wb = best[0]
    blend_sse, blend_se = well_sse({'baseline': wb, 't8': 1 - wb})
    t8_sse = armsse['t8']
    print(f'\n=== 安全性: 最適blend(w_base={wb:.2f}) vs baseline vs t8単体, 層別 ===')
    print(f'{"層(baseRMSE)":16s}{"井数":>6s}{"base":>8s}{"t8単体":>8s}{"blend":>8s}{"blendΔ":>9s}')
    for lo, hi in [(0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)]:
        m = (br >= lo) & (br < hi)
        if m.sum() == 0: continue
        lab = f'{lo:.0f}-{hi:.0f}' if hi < 1e8 else f'>{lo:.0f}'
        print(f'{lab:16s}{int(m.sum()):6d}{pooled(base_sse,m):8.3f}{pooled(t8_sse,m):8.3f}'
              f'{pooled(blend_sse,m):8.3f}{pooled(blend_sse,m)-pooled(base_sse,m):+9.3f}')
    # downside: worst single-well degradation
    d_t8 = np.sqrt(t8_sse / n) - br
    d_bl = np.sqrt(blend_sse / n) - br
    print(f'\ndownside (井別RMSE悪化の最大):  t8単体 max=+{d_t8.max():.2f}ft  /  blend max=+{d_bl.max():.2f}ft')
    print(f'  悪化井数: t8={int((d_t8>1e-6).sum())}  blend={int((d_bl>1e-6).sum())}  (全{W})')
    print(f'  blend pooled={pooled(blend_sse):.4f}  vs baseline={pooled(base_sse):.4f}  Δ={pooled(blend_sse)-pooled(base_sse):+.4f}')

    # transfer: excl-divergent
    keep = br <= 30
    print(f'  excl-div(>30): base {pooled(base_sse,keep):.3f} -> blend {pooled(blend_sse,keep):.3f} ({pooled(blend_sse,keep)-pooled(base_sse,keep):+.4f})')
    medD = np.median(d_bl)
    print(f'  井別Δ中央値={medD:+.3f}  (>30除外の易~中井でblendがbaselineを薄くでも下回れば「税なし」)')

    json.dump(dict(arms={a: pooled(armsse.get(a, base_sse)) for a in ARMS},
                   best_base_t8_w=best[0], best_base_t8_pooled=best[1],
                   best3=best3, blend_pooled=pooled(blend_sse),
                   t8_max_down=float(d_t8.max()), blend_max_down=float(d_bl.max())),
              open(f'{HERE}/blend_summary.json', 'w'), indent=2, default=float)

    # ---- plot ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    ws = np.linspace(0, 1, 21); ps = [pooled(well_sse({'baseline': w, 't8': 1 - w})[0]) for w in ws]
    ax.plot(1 - ws, ps, 'o-', color='#30638e')
    ax.axhline(pooled(base_sse), color='k', ls='--', label=f'baseline {pooled(base_sse):.3f}')
    ax.axhline(pooled(t8_sse), color='#d1495b', ls=':', label=f't8単体 {pooled(t8_sse):.3f}')
    ax.set_xlabel('t8 の重み (0=baseline, 1=t8単体)'); ax.set_ylabel('pooled RMSE (ft)')
    ax.set_title('baseline+t8 凸ブレンド: 最適点は端でなく内点か?'); ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter(br, d_t8, s=8, alpha=0.4, color='#d1495b', label='t8単体')
    ax.scatter(br, d_bl, s=8, alpha=0.5, color='#30638e', label='blend')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('baseline well-RMSE (ft)'); ax.set_ylabel('井別 RMSE 変化 (ft, +が悪化)')
    ax.set_xlim(0, 50); ax.set_ylim(-15, 15)
    ax.set_title('downside: blendは易井で破壊しない(凸性)'); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle('exp159 — PFカーネルのアンサンブル(凸ブレンド)の安全性と利得', fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{HERE}/blend.png', dpi=130)
    print('saved blend.png / blend_summary.json')


if __name__ == '__main__':
    main()

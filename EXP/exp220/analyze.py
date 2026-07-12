"""
exp220 最終図 — SEGN 再現の結論「3機構は既存 span 内=新軸なし」を可視化(japanize)。
armC(WARP clone rho0.82)/ armR(persistence-hedge rho(pers)0.846)を clean OOF から再計算。

  ../exp008/.venv/bin/python analyze.py
出力: plots/fig_exp220_summary.png
"""
import os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "EXP" / "exp213"))
sys.path.insert(0, str(ROOT / "EXP" / "exp178"))
import blend213 as B  # noqa
import strategies213 as S  # noqa
BL = B.BL; CAL = B.CAL
ARM6 = ['pf', 'hgb', 'cnn', 'warp', 'segn', 'pers']


def measure(oof_rel):
    B.ARM_NAMES = ARM6; BL.ARM_NAMES = ARM6
    S.ARM = ARM6; S.IDX = {a: i for i, a in enumerate(ARM6)}; S.NA = 6
    A = B.assemble('exp211')
    z = np.load(HERE / oof_rel, allow_pickle=True)
    assert np.array_equal(np.repeat(z['wid'].astype(str), z['n']), A['well'])
    segn = (z['pred'].astype(np.float64) - z['true'].astype(np.float64)) + A['target']
    A['arms'] = {'pf': A['arms']['pf'], 'hgb': A['arms']['hgb'], 'cnn': A['arms']['cnn'],
                 'warp': A['arms']['warp'], 'segn': segn, 'pers': A['arms']['pers']}
    G, n, wid = BL.build_gram(A)
    cv, rho, C = CAL.corr_and_cv(G, n)
    w5 = S.affine_box(G, n, ['pf', 'hgb', 'cnn', 'warp', 'pers'], lo=None, hi=None)
    w6 = S.affine_box(G, n, ['pf', 'hgb', 'cnn', 'warp', 'segn', 'pers'], lo=None, hi=None)
    sse5, sse6 = S.well_sse(G, w5), S.well_sse(G, w6)
    bt = S.boot_transfer(sse6, sse5, n, group=None)
    return dict(cv=cv, rho=rho, uplift=S.pooled(G, n, w6) - S.pooled(G, n, w5),
                p_improve=bt['p_improve'], p95=bt['p95'])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    (HERE / "plots").mkdir(exist_ok=True)

    mC = measure("segn_bilinear_fix/oof_raw.npz")
    mR = measure("segn_armR_fix/oof_raw.npz")
    idx = {a: i for i, a in enumerate(ARM6)}
    cv = mC['cv']  # standalone は arm 共通(segn だけ差)

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    # (1) standalone CV
    names = ['pf', 'hgb', 'cnn', 'warp', 'armC\n(bilinear)', 'armR\n(dist)', 'pers']
    vals = [cv[idx['pf']], cv[idx['hgb']], cv[idx['cnn']], cv[idx['warp']],
            mC['cv'][idx['segn']], mR['cv'][idx['segn']], cv[idx['pers']]]
    colors = ['#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b3', '#937860', '#8c8c8c']
    bars = ax[0].bar(names, vals, color=colors)
    for b, v in zip(bars, vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha='center', fontsize=9)
    ax[0].axhline(15.9099, color='k', ls='--', lw=0.7)
    ax[0].set_ylabel("standalone honest 773 CV (ft)")
    ax[0].set_title("① standalone: armC/armR とも warp 未満")

    # (2) rho: armC/armR vs 既存アーム(collapse を示す)
    others = ['pf', 'hgb', 'cnn', 'warp', 'pers']
    rC = [mC['rho'][idx['segn'], idx[a]] for a in others]
    rR = [mR['rho'][idx['segn'], idx[a]] for a in others]
    x = np.arange(len(others)); w = 0.38
    b1 = ax[1].bar(x - w / 2, rC, w, label='armC (bilinear)', color='#8172b3')
    b2 = ax[1].bar(x + w / 2, rR, w, label='armR (dist)', color='#937860')
    for bs, rs in [(b1, rC), (b2, rR)]:
        for b, r in zip(bs, rs):
            ax[1].text(b.get_x() + b.get_width() / 2, r + 0.01, f"{r:.2f}", ha='center', fontsize=8)
    ax[1].axhline(0.80, color='r', ls=':', lw=0.8, label='冗長域')
    ax[1].set_xticks(x); ax[1].set_xticklabels(others)
    ax[1].set_ylabel("残差相関 ρ (full-773)")
    ax[1].set_ylim(0, 1.0)
    ax[1].set_title("② ρ: armC→warp(0.82) / armR→pers(0.85) に collapse")
    ax[1].legend(fontsize=8)

    # (3) blend uplift + boot P
    labels = ['armC', 'armR']
    uplift = [mC['uplift'], mR['uplift']]
    pimp = [mC['p_improve'], mR['p_improve']]
    xb = np.arange(2)
    axb = ax[2]
    bb = axb.bar(xb - 0.2, uplift, 0.4, color='#8172b3', label='affine uplift (ft)')
    for b, v in zip(bb, uplift):
        axb.text(b.get_x() + b.get_width() / 2, v, f"{v:+.3f}", ha='center', va='bottom', fontsize=9)
    axb.axhline(0, color='k', lw=0.6)
    axb.set_xticks(xb); axb.set_xticklabels(labels)
    axb.set_ylabel("6arm − 5arm uplift (ft)  [負=改善]")
    ax2 = axb.twinx()
    ax2.plot(xb, pimp, 'o-', color='crimson', label='boot P(改善)')
    ax2.axhline(0.90, color='crimson', ls=':', lw=0.8)
    for i, p in enumerate(pimp):
        ax2.text(i, p + 0.02, f"P={p:.2f}", ha='center', color='crimson', fontsize=9)
    ax2.set_ylabel("boot P(改善)  [GO=≥0.90]", color='crimson')
    ax2.set_ylim(0, 1.0)
    axb.set_title("③ blend uplift ≈0 & P<0.90 → 両 NO-GO")

    fig.suptitle("exp220: SEGN 再現 = 3機構すべて既存 span 内(cost-map→PF / bilinear→WARP / 分布readout→pers)= 新脱相関軸なし",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(HERE / "plots" / "fig_exp220_summary.png", dpi=120)
    plt.close(fig)
    print("[save] plots/fig_exp220_summary.png")
    print(f"  armC: standalone {mC['cv'][idx['segn']]:.3f} rho(warp)={mC['rho'][idx['segn'],idx['warp']]:.3f} "
          f"uplift {mC['uplift']:+.4f} P={mC['p_improve']:.3f}")
    print(f"  armR: standalone {mR['cv'][idx['segn']]:.3f} rho(pers)={mR['rho'][idx['segn'],idx['pers']]:.3f} "
          f"uplift {mR['uplift']:+.4f} P={mR['p_improve']:.3f}")


if __name__ == "__main__":
    main()

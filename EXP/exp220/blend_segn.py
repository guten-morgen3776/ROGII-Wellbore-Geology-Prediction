"""
exp220 Stage 2 采否 — segn(armC bilinear)を exp213 の5アーム Gram に6本目として注入し blend uplift を測る。

North Star: 6アーム affine_box(min-priv, honest 773 CV)が5アームを上回り、boot_transfer P(改善)≥0.9 & p95<0。
判定は standalone RMSE でなく **blend uplift + rho-between**(WARP が枠を得たのと同じ物差し)。

  ../exp008/.venv/bin/python blend_segn.py                  # segn=segn_bilinear/oof_raw
  ../exp008/.venv/bin/python blend_segn.py --ema            # EMA checkpoint(参考)
  ../exp008/.venv/bin/python blend_segn.py --oof segn_control/oof_raw.npz   # null チェック(control≈warp→uplift~0のはず)

flat persistence pooled==15.9099 を検算。segn well 順=exp034 canonical を hard-assert。
"""
import os, sys, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "EXP" / "exp213"))
sys.path.insert(0, str(ROOT / "EXP" / "exp178"))
import blend213 as B      # noqa: E402
import strategies213 as S  # noqa: E402
BL = B.BL
CAL = B.CAL

ARM6 = ['pf', 'hgb', 'cnn', 'warp', 'segn', 'pers']


def patch6():
    """ARM_NAMES を全モジュールで6アームへ差替(build_gram/affine_box/IDX が参照)。"""
    B.ARM_NAMES = ARM6
    BL.ARM_NAMES = ARM6
    S.ARM = ARM6
    S.IDX = {a: i for i, a in enumerate(ARM6)}
    S.NA = 6


def assemble6(pf_source, segn_oof):
    A = B.assemble(pf_source)                     # 5アーム(exp034 canonical 順)
    z = np.load(segn_oof, allow_pickle=True)
    wseg = np.repeat(z['wid'].astype(str), z['n'])
    assert np.array_equal(wseg, A['well']), 'segn well 順が exp034 canonical と不一致'
    segn = (z['pred'].astype(np.float64) - z['true'].astype(np.float64)) + A['target']
    A['arms'] = {'pf': A['arms']['pf'], 'hgb': A['arms']['hgb'], 'cnn': A['arms']['cnn'],
                 'warp': A['arms']['warp'], 'segn': segn, 'pers': A['arms']['pers']}
    return A


def load_group(wid):
    """typewell_group(boot_transfer の group 単位)。無ければ None。"""
    import pandas as pd
    gp = ROOT / "EXP" / "exp019" / "cache_well_stats.csv"
    if not gp.exists():
        return None
    grp = pd.read_csv(gp)[['wid', 'typewell_group']]
    gmap = dict(zip(grp.wid.astype(str), grp.typewell_group.fillna(-1).astype(int)))
    return np.array([gmap.get(w, -1) for w in wid])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pf', choices=['exp211', 'exp169c'], default='exp211')
    ap.add_argument('--oof', default='segn_bilinear/oof_raw.npz')
    ap.add_argument('--ema', action='store_true')
    args = ap.parse_args()
    segn_oof = HERE / (args.oof if not args.ema else args.oof.replace('oof_raw', 'oof_ema'))
    if not segn_oof.exists():
        print(f"[wait] {segn_oof} 未生成(train_segn.py --all-folds を先に)。"); return

    patch6()
    A = assemble6(args.pf, segn_oof)
    G, n, wid = BL.build_gram(A)
    cv, rho, C = CAL.corr_and_cv(G, n)
    tgt = A['target']

    print("=" * 78)
    print(f" exp220 Stage2 采否 — segn={segn_oof.relative_to(HERE)} | pf_source={args.pf}")
    print("=" * 78)
    print(f"  集計検算: flat persistence pooled = {np.sqrt(np.mean((A['arms']['pers']-tgt)**2)):.4f} (want 15.9099)")
    print("\n  arm   | standalone honest 773 CV")
    for i, a in enumerate(ARM6):
        print(f"  {a:5s}    {cv[i]:8.4f}" + ("   ← 新アーム" if a == 'segn' else
                                             ("   (対照 warp=exp207)" if a == 'warp' else "")))
    import pandas as pd
    print("\n=== 残差相関 ρ (full-773) ===")
    print(pd.DataFrame(rho, index=ARM6, columns=ARM6).round(3).to_string())
    print(f"\n  ★rho(segn, warp)={rho[4,3]:.3f}  rho(segn, pf)={rho[4,0]:.3f}  "
          f"rho(segn, cnn)={rho[4,2]:.3f}  rho(segn, hgb)={rho[4,1]:.3f}")

    # --- 5アーム vs 6アーム affine_box(convex core, box[0,0.9]) ---
    core5 = ['pf', 'hgb', 'cnn', 'warp']
    core6 = ['pf', 'hgb', 'cnn', 'warp', 'segn']
    w5 = S.affine_box(G, n, core5, lo=0.0, hi=0.9)
    w6 = S.affine_box(G, n, core6, lo=0.0, hi=0.9)
    # full affine(pers shrink 込み, min-priv 天井)
    w5f = S.affine_box(G, n, core5 + ['pers'], lo=None, hi=None)
    w6f = S.affine_box(G, n, core6 + ['pers'], lo=None, hi=None)
    sse5, sse6 = S.well_sse(G, w5), S.well_sse(G, w6)
    sse5f, sse6f = S.well_sse(G, w5f), S.well_sse(G, w6f)
    cv5, cv6 = S.pooled(G, n, w5), S.pooled(G, n, w6)
    cv5f, cv6f = S.pooled(G, n, w5f), S.pooled(G, n, w6f)

    def wshow(w):
        return "[" + " ".join(f"{a}={w[i]:+.3f}" for i, a in enumerate(ARM6) if abs(w[i]) > 1e-3) + "]"

    print("\n=== affine_box blend uplift (min-priv = honest 773 CV) ===")
    print(f"  5arm  box[0,.9] CV={cv5:.4f}  {wshow(w5)}")
    print(f"  6arm+ box[0,.9] CV={cv6:.4f}  {wshow(w6)}   Δ={cv6-cv5:+.4f}")
    print(f"  5arm  full(+pers) CV={cv5f:.4f}  {wshow(w5f)}")
    print(f"  6arm+ full(+pers) CV={cv6f:.4f}  {wshow(w6f)}   Δ={cv6f-cv5f:+.4f}")

    grp = load_group(wid)
    print("\n=== boot_transfer (6arm vs 5arm, B=3000) ===")
    for label, sn, sr in [("box[0,.9]", sse6, sse5), ("full(+pers)", sse6f, sse5f)]:
        bw = S.boot_transfer(sn, sr, n, group=None)
        line = (f"  {label:12s} well : P(改善)={bw['p_improve']:.3f} mean={bw['mean']:+.4f} "
                f"p95={bw['p95']:+.4f} CI[{bw['ci'][0]:+.3f},{bw['ci'][1]:+.3f}]")
        if grp is not None:
            bg = S.boot_transfer(sn, sr, n, group=grp)
            line += f"\n  {'':12s} group: P(改善)={bg['p_improve']:.3f} p95={bg['p95']:+.4f}"
        print(line)

    # --- gated rescue(exp213 実 deploy 機構; global affine が潰す per-well 救済の芽を測る)---
    # 大域冗長(rho高)でも「崩壊井だけ segn に退避」で thin-tail 救済がありうる(exp168/194)。
    print("\n=== gated-rescue (anchor=5arm full affine; segn を崩壊井 rescue arm に) ===")
    anchor = w5f                                   # segn=0 の deployed-style アンカー
    sse_anchor = S.well_sse(G, anchor); cv_anchor = S.pooled(G, n, anchor)
    folds = S.make_folds(wid, kind='group')
    oh = lambda a: np.eye(6)[S.IDX[a]]
    signals = {
        'dis_anchor_segn': S.well_dis(G, n, anchor, S.IDX['segn']),
        'dis_pf_warp': S.well_dis(G, n, S.IDX['pf'], S.IDX['warp']),
        'dis_warp_hgb': S.well_dis(G, n, S.IDX['warp'], S.IDX['hgb']),
        'dis_anchor_pers': S.well_dis(G, n, anchor, S.IDX['pers']),
    }
    rescues = {'segn': oh('segn'), 'segn+pers': (oh('segn') + oh('pers')) / 2,
               'segn+hgb': (oh('segn') + oh('hgb')) / 2}
    best = None
    for sname, sig in signals.items():
        for rname, rw in rescues.items():
            for alpha in (0.10, 0.15, 0.25):
                for tau in (1.0, 1.5, 2.0):
                    pg, sse_g, g = S.gated_rescue_oof(G, n, sig, anchor, rw, alpha, tau, folds)
                    if best is None or pg < best['cv']:
                        best = dict(cv=pg, sig=sname, rescue=rname, alpha=alpha, tau=tau,
                                    sse=sse_g, nfire=float((g > 0.01).sum()))
    print(f"  anchor(5arm full) CV={cv_anchor:.4f}")
    print(f"  best gated CV={best['cv']:.4f}  Δ={best['cv']-cv_anchor:+.4f}  "
          f"[sig={best['sig']} rescue={best['rescue']} α={best['alpha']} τ={best['tau']} n_fire={best['nfire']:.0f}]")
    bw = S.boot_transfer(best['sse'], sse_anchor, n, group=None)
    line = f"  boot well : P(改善)={bw['p_improve']:.3f} mean={bw['mean']:+.4f} p95={bw['p95']:+.4f}"
    if grp is not None:
        bg = S.boot_transfer(best['sse'], sse_anchor, n, group=grp)
        line += f"  || group: P(改善)={bg['p_improve']:.3f} p95={bg['p95']:+.4f}"
    print(line)
    print("=" * 78)
    print("  GO 条件(North Star): affine か gated で 5arm を上回り well&group とも P(改善)≥0.90 & p95<0")


if __name__ == "__main__":
    main()

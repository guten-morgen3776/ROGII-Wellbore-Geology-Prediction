"""
exp178 — 候補操作点に projection を適用し、CV/public/private を確定 + モデル頑健性チェック。

- projection(exp094 deg4)は非線形 → blend に適用後の CV delta を実測し、1:1 で LB へ乗せる(exp094/152 実績)。
- 頑健性: (a) ρ を +0.05/+0.10 膨張(public で相関が上がる=多様性利得縮む最悪ケース)、
          (b) hgb private アンカーを CV(8.43)〜LB(8.85)で振る、
          (c) anchored-corr vs exp175-recon(独立・楽観バイアス)を同一点で比較。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend178 as BL
import lb_estimate as LBE
import calib178 as CB

ARM = BL.ARM_NAMES

# 候補操作点(calib178 Pareto から代表4点)
OPS = {
    'public_max':   (0.575, 0.345, 0.230, -0.15),   # pf-heavy(favorable draw・private risk)
    'balanced':     (0.374, 0.418, 0.308, -0.10),   # Pareto knee
    'private_safe': (0.198, 0.528, 0.374, -0.10),   # hgb/cnn-heavy(2-axis private best)
    'min_CV':       (0.132, 0.682, 0.286, -0.10),   # honest CV 最小
}


def main():
    A = BL.assemble_arms()
    G, n, wid = BL.build_gram(A)
    cv_arm, rho, C = CB.corr_and_cv(G, n)
    geom = BL.load_geom(A['well'])
    R, boot = LBE.load_recon()
    mpub = np.array([CB.LB_PUB[a] for a in ARM])
    mpriv = np.array([CB.LB_PRIV[a] for a in ARM])

    print('=== operating points: CV / public / private, raw & +projection(deg4 raw_w0.45) ===')
    print(f'{"op":13s} {"w(pf/hgb/cnn/pers)":25s} {"CV":>6}{"CVpj":>6} | '
          f'{"pubLB":>6}{"pubPj":>6} | {"privLB":>7}{"privPj":>7} | {"recon":>6}')
    rows = []
    for name, w in OPS.items():
        raw = BL.eval_point(A, w, geom=geom, project=False, R=R, boot=boot)
        prj = BL.eval_point(A, w, geom=geom, project=True, deg=4, raw_w=0.45, R=R, boot=boot)
        dproj = prj['cv'] - raw['cv']                     # projection の CV 改善(負)
        pub = CB.model_rmse(w, mpub, rho); priv = CB.model_rmse(w, mpriv, rho)
        recon = raw['est']['lb_mean']                     # exp175 recon(楽観バイアス・参考)
        wl = f'({w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}/{w[3]:+.2f})'
        print(f'{name:13s} {wl:25s} {raw["cv"]:6.3f}{prj["cv"]:6.3f} | '
              f'{pub:6.3f}{pub+dproj:6.3f} | {priv:7.3f}{priv+dproj:7.3f} | {recon:6.3f}')
        rows.append(dict(op=name, w=wl, cv=raw['cv'], cv_proj=prj['cv'],
                         pub=pub, pub_proj=pub+dproj, priv=priv, priv_proj=priv+dproj,
                         proj_gain=dproj, recon_pub=recon))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'ops_final.csv'), index=False)

    # ---- robustness (a): ρ inflation on 'balanced' ----
    wb = np.array(OPS['balanced'])
    print('\n=== robustness (a): ρ inflation (public 相関上昇=多様性利得縮む最悪ケース), balanced ===')
    for infl in [0.0, 0.05, 0.10]:
        rho_i = np.clip(rho + infl * (1 - np.eye(len(ARM))), -0.99, 0.999)
        print(f'  ρ+{infl:.2f}: pubLB={CB.model_rmse(wb, mpub, rho_i):.3f} '
              f'privLB={CB.model_rmse(wb, mpriv, rho_i):.3f}')

    # ---- robustness (b): hgb private anchor sweep ----
    print('\n=== robustness (b): hgb private anchor CV(8.43)→LB(8.85), balanced ===')
    for hp in [8.43, 8.55, 8.70, 8.85]:
        mp = mpriv.copy(); mp[ARM.index('hgb')] = hp
        print(f'  hgb_priv={hp}: privLB(balanced)={CB.model_rmse(wb, mp, rho):.3f} '
              f'privLB(private_safe)={CB.model_rmse(np.array(OPS["private_safe"]), mp, rho):.3f}')

    # ---- robustness (c): anchored-corr vs exp175 recon on ops (direction agreement) ----
    print('\n=== robustness (c): anchored-corr pubLB vs exp175-recon(楽観) on ops ===')
    for name, w in OPS.items():
        raw = BL.eval_point(A, w, geom=geom, project=False, R=R, boot=boot)
        print(f'  {name:13s} anchored-corr={CB.model_rmse(w, mpub, rho):.3f}  '
              f'recon(klt/boot/mcmc)={raw["est"]["lb_klt"]:.3f}/{raw["est"]["lb_boot"]:.3f}/'
              f'{raw["est"]["lb_mcmc"]:.3f}')
    print('\n(anchored-corr は観測アンカー較正・exp152で+0.028検証済 → 主指標。recon は独立だが楽観バイアス)')


if __name__ == '__main__':
    main()

"""exp260 の脱相関測定: 既存 blend メンバーに対する誤差相関と 2-arm blend 利得。

★判断軸は「blend に実際いる同僚」との ρ_level(memory: blend-gains-come-from-decorrelation)。
  standalone RMSE が悪くても ρ が低ければ価値がある — writeup の trellis が 13.420 単体で
  誤差相関 0.488 ゆえに blend を 7.762→7.699 に改善したのと同じ構図。

exp242/correlate.py の canonical ローダを再利用する:
  行順 = EXP/exp178/arms178.npz の well/target (773井, 3,783,989行, well でグループ連続)
  空間 = drift = pred_abs - last_tvt (target = true - last_tvt)

使い方: ../exp008/.venv/bin/python correlate260.py --oof oof_v1.npz
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
sys.path.insert(0, str(HERE))

from correlate import load_arms, rmse  # noqa: E402  exp242 の canonical ローダ

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
               "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
        if os.path.exists(_p):
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="oof_v1.npz")
    ap.add_argument("--tag", default="exp260")
    args = ap.parse_args()

    well, target, arms = load_arms()
    bounds = np.flatnonzero(np.r_[True, well[1:] != well[:-1], True])

    # exp260 の OOF(絶対TVT)を drift へ。last_tvt は feats_orig.pkl から取る(true は持たない前提)
    import joblib
    wells_meta = {w["wid"]: w for w in joblib.load(HERE / "feats_orig.pkl")}
    z = np.load(HERE / args.oof)
    have = set(z.files)
    v260 = np.zeros(len(well), np.float64)
    keep = np.zeros(len(well), bool)       # ★exp260 が実際に予測した行だけ True
    have_wells = 0
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        wid = str(well[s])
        if wid in have and wid in wells_meta:
            p = z[wid].astype(np.float64)
            assert len(p) == e - s, f"{wid}: oof {len(p)} vs canonical {e-s}"
            v260[s:e] = p - wells_meta[wid]["last_tvt"]
            keep[s:e] = True
            have_wells += 1

    n_wells_total = len(bounds) - 1
    if have_wells < n_wells_total:
        # ★部分 fold 実行時は「欠損を flat で埋める」のではなく **予測がある井だけに絞る**。
        #   flat 補完すると相関が人工的に歪む(exp260 の誤差でなく persistence の誤差を測ってしまう)。
        print(f"[load] {args.tag}: {have_wells}/{n_wells_total} 井のみ予測あり "
              f"→ ★**その井だけに絞って**全アームを評価する(flat 補完はしない)")
        print(f"       ⚠この部分集合の RMSE は 773 フルの値ではない。採否判断に使わないこと")
        well = well[keep]
        target = target[keep]
        arms = {k: v[keep] for k, v in arms.items()}
        v260 = v260[keep]
        bounds = np.flatnonzero(np.r_[True, well[1:] != well[:-1], True])
    arms[args.tag] = v260

    names = list(arms.keys())
    print(f"\nN={len(target):,} wells={len(np.unique(well))}")
    print("\n=== standalone pooled RMSE (drift 空間) ===")
    for k in names:
        print(f"  {k:16s} {rmse(arms[k], target):7.4f}")

    err = {k: arms[k] - target for k in names}
    dfw = pd.DataFrame({"well": well, **{f"p_{k}": arms[k] for k in names}, "t": target})
    gm = dfw.groupby("well", sort=False).mean()
    lvl = {k: (gm[f"p_{k}"] - gm["t"]).to_numpy() for k in names}

    def cmat(vecs):
        M = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                M[i, j] = np.corrcoef(vecs[a], vecs[b])[0, 1]
        return pd.DataFrame(M, index=names, columns=names)

    pp, lv = cmat(err), cmat(lvl)
    print(f"\n=== per-point 誤差 Pearson (vs {args.tag}) ===")
    print(pp[args.tag].round(3).sort_values().to_string())
    print(f"\n=== per-well LEVEL 誤差 Pearson (vs {args.tag}) ★これが判断軸 ===")
    print(lv[args.tag].round(3).sort_values().to_string())
    pp.to_csv(HERE / f"errcorr_perpoint_{args.tag}.csv")
    lv.to_csv(HERE / f"errcorr_level_{args.tag}.csv")

    # ========================================================================
    # ★★本命の判断軸: 現行 3-arm blend との関係
    #   単一アームとの ρ ではなく「blend 残差との直交性」が実際の利得を決める。
    #   exp257 の教訓「blend に実際いる同僚で測れ」の正しい一般化。
    #   参考順位: ①blend 残差 ②full249(重み0.66, exp259 が ρ≤0.47 を基準化)
    #             ③WARP(重み0.15。exp204 系の土台共有ゆえ診断的関心はあるが判断軸ではない)
    # ========================================================================
    W3 = {"full249": 0.66, "warp": 0.15, "hmm": 0.19}   # EXP/exp249/blend_weights.json
    # ★参照値の注意: exp249 の headline 7.5173 は WARP="S=3 ens" 版。
    #   exp242 の load_arms() が読むのは EXP/exp207/oof_raw.npz = **exp207 単一**なので、
    #   このハーネスでの正しい再現値は blend_weights.json の ladder_avg_S
    #   ["exp207 単一(参考)"]["rmse_best_3arm"] = 7.4699。
    #   (2026-07-19 に実測 7.4704 で確認。7.5173 を期待すると偽陽性で止まる)
    R3_REF = 7.4699
    missing = [k for k in W3 if k not in arms]
    if missing:
        print(f"\n⚠ 3-arm blend を再現できない(欠損アーム {missing}) — スキップ")
    else:
        blend3 = sum(w * arms[k] for k, w in W3.items())
        r3 = rmse(blend3, target)
        full = have_wells == n_wells_total
        print(f"\n{'='*66}\n★ 現行 3-arm blend (exp249 {W3}, WARP=exp207単一) = {r3:.4f}")
        if full:
            assert abs(r3 - R3_REF) < 0.01, f"★blend 再現ゲート不通過: {r3:.4f} vs {R3_REF} 期待"
            print(f"  [gate] 既知値 {R3_REF} を再現 ✅ (headline 7.5173 は WARP=S=3ens 版なので別物)")
        else:
            print(f"  (部分集合 {have_wells} 井なので既知値 {R3_REF} とは一致しない — ゲートは skip)")

        # blend 残差との相関(per-well level)
        dfb = pd.DataFrame({"well": well, "b": blend3, "n": arms[args.tag], "t": target})
        gb = dfb.groupby("well", sort=False).mean()
        e_blend = (gb["b"] - gb["t"]).to_numpy()
        e_new = (gb["n"] - gb["t"]).to_numpy()
        rho_blend = float(np.corrcoef(e_blend, e_new)[0, 1])

        print(f"\n★ρ_level({args.tag}, 3-arm blend) = {rho_blend:+.3f}   ←★これが本命")
        for k in ("full249", "warp", "hmm"):
            flag = "  ← exp259 基準 ρ≤0.47" if k == "full249" else ""
            print(f"  ρ_level({args.tag}, {k:8s}) = {lv[args.tag][k]:+.3f} (重み {W3[k]:.2f}){flag}")

        # ★経験的な参照水準(2026-07-19 実測)。blend に入っている2本と入っていない3本で
        #   ρ_vs_blend が綺麗に分離する — これが最も解釈しやすい物差し。
        print("\n  --- 経験的参照水準 (ρ_level vs blend残差) ---")
        for k, note in (("warp", "blend内 w=0.15"), ("hmm", "blend内 w=0.19"),
                        ("cb", "blend外"), ("cnn", "blend外"), ("pf", "blend外")):
            if k in arms:
                e = (gb[f"p_{k}"] - gb["t"]).to_numpy() if f"p_{k}" in gb else None
                if e is None:
                    _d = pd.DataFrame({"well": well, "x": arms[k], "t": target})
                    e = (_d.groupby("well", sort=False).mean().eval("x - t")).to_numpy()
                print(f"    {k:9s} {float(np.corrcoef(e_blend, e)[0,1]):+.3f}   ({note})")
        print(f"  → 目安: **≲0.67 なら WARP/HMM 水準で有望、≳0.78 なら cb/cnn/pf 水準で冗長**")

        # 4-arm への追加利得(β を掃引)+ 井ブートストラップ
        betas = np.linspace(0, 0.6, 121)
        r4 = [rmse((1 - b) * blend3 + b * arms[args.tag], target) for b in betas]
        j = int(np.argmin(r4))
        print(f"\n★4-arm 追加利得: β={betas[j]:.3f} で {r4[j]:.4f}  "
              f"(3-arm {r3:.4f} から {r4[j]-r3:+.4f})")

        uw = np.unique(well)
        idx = {w: np.flatnonzero(well == w) for w in uw}
        best4 = (1 - betas[j]) * blend3 + betas[j] * arms[args.tag]
        rng = np.random.default_rng(0)
        wins = 0
        B = 2000
        for _ in range(B):
            samp = rng.choice(uw, len(uw), replace=True)
            sel = np.concatenate([idx[w] for w in samp])
            if rmse(best4[sel], target[sel]) < rmse(blend3[sel], target[sel]):
                wins += 1
        print(f"  well-bootstrap B={B}: P(4arm が良い) = {wins/B:.3f}")
        print(f"  ★参考: exp249 の HMM 追加は Δ−0.223 / P=0.989、"
              f"exp259 の cseg は Δ−0.0028 / P=0.603(NO-GO)")
        print("="*66)

    print(f"\n=== 2-arm convex blend gain ({args.tag} + 既存アーム) ===")
    rows = []
    ws = np.linspace(0, 1, 101)
    for other in [k for k in names if k not in (args.tag, "pers")]:
        rs = [rmse(w * arms[args.tag] + (1 - w) * arms[other], target) for w in ws]
        k = int(np.argmin(rs))
        base = min(rmse(arms[args.tag], target), rmse(arms[other], target))
        rows.append(dict(pair=f"{args.tag}+{other}", w_exp260=round(float(ws[k]), 3),
                         blend=round(rs[k], 4), best_single=round(base, 4),
                         gain=round(rs[k] - base, 4), rho_level=round(float(lv[args.tag][other]), 3)))
        print(f"  +{other:16s} w={ws[k]:.2f} blend={rs[k]:.4f} single={base:.4f} "
              f"gain={rs[k]-base:+.4f}  ρ_level={lv[args.tag][other]:+.3f}")
    pd.DataFrame(rows).to_csv(HERE / f"blend_gain_{args.tag}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, M, ttl in ((axes[0], pp, "per-point"), (axes[1], lv, "per-well LEVEL")):
        im = ax.imshow(M.values, vmin=0, vmax=1, cmap="RdYlGn_r")
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M.values[i,j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(f"exp260: アーム間 誤差相関 ({ttl})")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("exp260 GRU アームの脱相関 — 低いほど blend 価値大(LEVELが律速)")
    fig.tight_layout()
    fig.savefig(HERE / f"exp260_errcorr_{args.tag}.png", dpi=130)
    print(f"\nsaved → exp260_errcorr_{args.tag}.png")


if __name__ == "__main__":
    main()

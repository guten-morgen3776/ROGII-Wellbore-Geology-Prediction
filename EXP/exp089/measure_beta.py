#!/usr/bin/env python
"""exp089 — 校正診断: 真ΔTVT ≈ β·予測ΔTVT + b の傾き β を測る。

β≈1 → 校正OK(弱さは signal 不足)。β>1 → 予測が縮んでいる(shrinkage/attenuation)。
OOF(base+geom+gr)を future 区間で集め、pooled / 井別 β、std比、corr を出す。
おまけ: pooled β で予測をスケールし直すと評価ゾーン RMSE がどう動くか(=校正の伸びしろ)。
"""
from __future__ import annotations
import argparse, types
import numpy as np
import seq_data as SD
import run_tcn as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()
    args = types.SimpleNamespace(
        n_wells=a.n_wells, epochs=a.epochs, stride=a.stride, folds=a.folds,
        hidden=64, blocks=8, lr=3e-4, bs=8, tv_lambda=1e-3, vl2=5e-3,
        dropout=0.1, seed=0, features=["base", "geom", "gr"])

    seqs, groups = R.build_dataset(args.n_wells, args.stride)
    print(f"[data] {len(seqs)} wells, stride={args.stride}")
    res = R.run_one(seqs, groups, ["base", "geom", "gr"], args)
    oof = res["oof"]
    print(f"[run] base+geom+gr RMSE={res['rmse']:.4f} pers={res['pers']:.4f} "
          f"Δ={res['delta']:+.4f} dir_corr={res['dir_corr_median']:.3f}")

    # --- future 区間の (予測ΔTVT, 真ΔTVT) [ft] を集める ---
    P, T = [], []
    betas_w = []
    for i, s in enumerate(seqs):
        if i not in oof:
            continue
        fm = s["future_mask"] > 0
        p = oof[i][fm] * SD.TVT_SCALE          # 予測ΔTVT (ft, PS基準)
        t = s["tvt_rel_c"][fm] * SD.TVT_SCALE  # 真ΔTVT   (ft, PS基準)
        if len(p) < 8 or np.std(p) < 1e-6:
            continue
        P.append(p); T.append(t)
        betas_w.append(np.polyfit(p, t, 1)[0])  # 井別 β (true ~ β·pred + b)

    P = np.concatenate(P); T = np.concatenate(T)
    beta, b = np.polyfit(P, T, 1)               # pooled β, 切片
    corr = np.corrcoef(P, T)[0, 1]
    std_ratio = np.std(T) / (np.std(P) + 1e-9)
    betas_w = np.array(betas_w)

    print("\n==== 校正診断: 真ΔTVT ≈ β·予測ΔTVT + b ====")
    print(f"  pooled β            = {beta:.3f}   (b={b:+.3f} ft)")
    print(f"  pooled corr         = {corr:.3f}")
    print(f"  std(true)/std(pred) = {std_ratio:.3f}   (>1 = 予測が縮んでいる)")
    print(f"  β = corr·std比 確認 = {corr*std_ratio:.3f}")
    print(f"  井別 β: median={np.median(betas_w):.3f}  "
          f"IQR=[{np.percentile(betas_w,25):.2f}, {np.percentile(betas_w,75):.2f}]  "
          f"frac(β>1)={np.mean(betas_w>1):.2f}  n={len(betas_w)}")

    # --- pooled β でデシュリンクすると評価ゾーン RMSE は? ---
    def eval_rmse(scale):
        pe, te = [], []
        for i, s in enumerate(seqs):
            if i not in oof:
                continue
            tvt_pred_c = s["tvt_ps"] + scale * oof[i] * SD.TVT_SCALE
            pe.append(np.interp(s["eval_md"], s["md_c"], tvt_pred_c))
            te.append(s["eval_true"])
        pe = np.concatenate(pe); te = np.concatenate(te)
        return float(np.sqrt(np.mean((pe - te) ** 2)))

    print("\n==== pooled β デシュリンクの効果(評価ゾーン pooled RMSE) ====")
    print(f"  scale=1.0 (現状)     RMSE = {eval_rmse(1.0):.4f}")
    print(f"  scale=β={beta:.2f}        RMSE = {eval_rmse(beta):.4f}")
    print(f"  persistence          RMSE = {res['pers']:.4f}")
    # 理論上界(向き信号のみ): 完全校正でも RMSE²=var(残差)。corr で説明できるのは corr² のみ
    print(f"  (参考) future区間 corr²={corr**2:.3f} = 完全校正でも説明できる wander 分散割合")


if __name__ == "__main__":
    main()

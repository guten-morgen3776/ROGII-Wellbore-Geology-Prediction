"""
exp054 — soft blend(persistence へどれだけ寄せるか)の realizable 評価。

per-well SSE_i(w)=w²A_i+2wB_i+C_i。政策ごとに pooled RMSE を厳密評価:
  fixed PF(w=1) / fixed pers(w=0) / 最良 global-w(一定) / ORACLE per-well w* /
  ORACLE hard gate(min(pf,pers)) / REALIZABLE: ML予測 OOF gain → per-well 重み
  (典型 grouped-CV で w=clip(a+b·z(pred),0,1) の a,b を train fold で最適化し held-out 適用)。

問い: ML予測駆動の *per-well* soft blend は、*一定* global-w を超える realizable 利得を出すか?
使い方: EXP/exp008/.venv/bin/python EXP/exp054/soft_blend.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def pooled_sse(A, B, C, w):
    return float(np.sum(w * w * A + 2 * w * B + C))


def pooled_rmse(sse, n):
    return float(np.sqrt(sse / np.sum(n)))


def main():
    st = pd.read_csv(os.path.join(HERE, "pf_blend_stats.csv")); st["wid"] = st["wid"].astype(str)
    oof = pd.read_csv(os.path.join(HERE, "oof_predictions.csv")); oof["wid"] = oof["wid"].astype(str)
    df = st.merge(oof[["wid", "typewell_group", "gain", "oof_full", "oof_static", "sse_pers"]],
                  on="wid", how="inner")
    A, B, C, n = df["A"].values, df["B"].values, df["C"].values, df["n"].values
    N = np.sum(n)
    # sanity: SSE(1)=sse_pf, SSE(0)=sse_pers
    print(f"[check] SSE(w=1) pooled = {pooled_rmse(pooled_sse(A,B,C,np.ones(len(A))),n):.3f} (=fixed PF)")
    print(f"[check] SSE(w=0) pooled = {pooled_rmse(pooled_sse(A,B,C,np.zeros(len(A))),n):.3f} (=fixed pers)")

    # 最良 global-w(全井一定): d/dw Σ=0 → w_g=-ΣB/ΣA
    wg = float(np.clip(-np.sum(B) / np.sum(A), 0, 1))
    rmse_global = pooled_rmse(pooled_sse(A, B, C, np.full(len(A), wg)), n)
    # ORACLE per-well w*
    wstar = np.clip(-B / np.where(A > 1e-9, A, 1e-9), 0, 1)
    rmse_oracle_soft = pooled_rmse(pooled_sse(A, B, C, wstar), n)
    # ORACLE hard gate
    rmse_oracle_hard = pooled_rmse(float(np.sum(np.minimum(df["sse_pers"].values, A + 2 * B + C))), n)

    print(f"\n=== soft blend 政策別 pooled RMSE ===")
    print(f"  fixed PF (w=1)          : {pooled_rmse(pooled_sse(A,B,C,np.ones(len(A))),n):.3f}")
    print(f"  最良 global-w (一定={wg:.2f}) : {rmse_global:.3f}   ← 適応なしの一定シュリンク(exp012/024系, LB非転移既知)")
    print(f"  ORACLE per-well soft w* : {rmse_oracle_soft:.3f}   ← 完全適応の下限(非現実)")
    print(f"  ORACLE hard gate        : {rmse_oracle_hard:.3f}")

    # REALIZABLE: ML予測駆動の per-well soft blend(typewell-group OOF で a,b 最適化)
    def realize(predcol):
        groups = df["typewell_group"].values
        z = (df[predcol].values - np.nanmean(df[predcol].values)) / (np.nanstd(df[predcol].values) + 1e-9)
        z = np.nan_to_num(z)
        w_oof = np.full(len(df), wg)   # default global
        ug = np.unique(groups)
        # group-rank modulo 5 fold(exp034/041 protocol)
        gfold = {g: i % 5 for i, g in enumerate(ug)}
        fold = np.array([gfold[g] for g in groups])
        for k in range(5):
            tr = fold != k; te = fold == k
            # train で w=clip(a+b z,0,1) の (a,b) をグリッド最適化
            best = (np.inf, wg, 0.0)
            for a in np.linspace(0.3, 1.0, 15):
                for b in np.linspace(-0.3, 0.3, 25):
                    w = np.clip(a + b * z[tr], 0, 1)
                    s = pooled_sse(A[tr], B[tr], C[tr], w)
                    if s < best[0]:
                        best = (s, a, b)
            w_oof[te] = np.clip(best[1] + best[2] * z[te], 0, 1)
        return pooled_rmse(pooled_sse(A, B, C, w_oof), n)

    r_full = realize("oof_full"); r_static = realize("oof_static")
    print(f"\n=== REALIZABLE(honest typewell-group OOF) ===")
    print(f"  ML(FULL) 駆動 per-well soft blend   : {r_full:.3f}")
    print(f"  ML(STATIC,PF不要) 駆動 soft blend    : {r_static:.3f}")
    print(f"  vs 最良 global-w(適応なし)           : {rmse_global:.3f}")
    print(f"\n=== 判定 ===")
    print(f"  ML適応の global-w 超え(realizable上積み) = {r_full - rmse_global:+.3f}")
    print(f"  (>0 や ≈0 なら『ML予測で persistence 寄せを *井別に* 調整しても一定シュリンク以上の利得なし』)")
    print(f"  global-w 自体の fixed-PF 超え = {rmse_global - pooled_rmse(pooled_sse(A,B,C,np.ones(len(A))),n):+.3f}"
          f"  (これは exp024 で LB 非転移と判明済)")
    pd.DataFrame([dict(policy="fixed_PF", rmse=pooled_rmse(pooled_sse(A,B,C,np.ones(len(A))),n)),
                  dict(policy="global_w", rmse=rmse_global, w=wg),
                  dict(policy="oracle_soft", rmse=rmse_oracle_soft),
                  dict(policy="oracle_hard", rmse=rmse_oracle_hard),
                  dict(policy="ML_full_soft_realizable", rmse=r_full),
                  dict(policy="ML_static_soft_realizable", rmse=r_static)]).to_csv(
        os.path.join(HERE, "metrics_softblend.csv"), index=False)
    print("\nsaved metrics_softblend.csv")


if __name__ == "__main__":
    main()

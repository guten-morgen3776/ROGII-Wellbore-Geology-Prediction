#!/usr/bin/env python3
"""exp269 — v5na(exp249 アンカー + SDF 特徴)vs exp265 アンカー単体の井別スコア差(提出前診断)。

見たいこと:
  - 井別 RMSE の差が diffuse(多数井で小さく改善)か tail-concentrated(少数井で大改善・多数悪化=exp248型)か
  - 悪化する井の数・程度(public 52井に当たると LB が下振れするリスク)
  - public-52 模擬で P(v5na < exp265)

入力(全て canonical 行順・drift 空間):
  artifacts/modelb/v5na_full773/oof.npy   v5na(773 honest OOF)
  artifacts/anchors/exp265_oof.npy        exp265 4-arm アンカー(固定線形)
出力: eval_v5na_vs_exp265.csv / .json / .png
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import build_sidecars as bs


def per_well(wells, err2):
    d = pd.DataFrame({"well": wells, "se": err2})
    g = d.groupby("well", sort=False)["se"].agg(["sum", "count"])
    return g


def main():
    A = bs.load_arms()
    order = np.asarray(A["order"]).astype(str)
    n = np.asarray(A["n"]).astype(np.int64)
    wells = np.repeat(order, n)
    y = np.asarray(A["target"], np.float64)

    v5na = np.load(EXP / "artifacts/modelb/v5na_full773/oof.npy").astype(np.float64)
    exp265 = np.load(EXP / "artifacts/anchors/exp265_oof.npy").astype(np.float64)
    assert len(v5na) == len(exp265) == len(y)

    se_a = (exp265 - y) ** 2      # anchor
    se_b = (v5na - y) ** 2        # v5na
    ga = per_well(wells, se_a)
    gb = per_well(wells, se_b)
    nn = ga["count"].to_numpy()
    df = pd.DataFrame({
        "well": ga.index.to_numpy(),
        "n_eval": nn.astype(int),
        "rmse_exp265": np.sqrt(ga["sum"].to_numpy() / nn),
        "rmse_v5na": np.sqrt(gb["sum"].to_numpy() / nn),
        "sse_exp265": ga["sum"].to_numpy(),
        "sse_v5na": gb["sum"].to_numpy(),
    })
    df["d_rmse"] = df["rmse_v5na"] - df["rmse_exp265"]        # 負=v5na 良い
    df["d_sse"] = df["sse_v5na"] - df["sse_exp265"]           # 負=v5na が SSE を削った
    df = df.sort_values("d_sse").reset_index(drop=True)

    pool_a = float(np.sqrt(ga["sum"].sum() / nn.sum()))
    pool_b = float(np.sqrt(gb["sum"].sum() / nn.sum()))
    n_better = int((df["d_rmse"] < 0).sum())
    n_worse = int((df["d_rmse"] > 0).sum())

    # tail concentration: SSE 削減の何%が上位K井由来か
    improved = df[df["d_sse"] < 0].sort_values("d_sse")   # 最も削った順
    tot_reduction = -df["d_sse"].sum()                    # 正 = 全体で削れた総量
    def topk_share(k):
        return float(-improved["d_sse"].head(k).sum() / tot_reduction) if tot_reduction > 0 else float("nan")

    # 悪化井の総 SSE 増加(public に当たると効く)
    worsened = df[df["d_sse"] > 0]
    add_by_worse = float(worsened["d_sse"].sum())

    # public-52 模擬: 773井から52井を無作為抽出→その52井 pooled RMSE で v5na vs exp265
    rng = np.random.default_rng(20260723)
    NB = 20000
    wins = 0; deltas = np.empty(NB)
    sse_a_w = ga["sum"].to_numpy(); sse_b_w = gb["sum"].to_numpy()
    for i in range(NB):
        idx = rng.choice(len(nn), 52, replace=False)
        ra = np.sqrt(sse_a_w[idx].sum() / nn[idx].sum())
        rb = np.sqrt(sse_b_w[idx].sum() / nn[idx].sum())
        deltas[i] = rb - ra
        wins += (rb < ra)

    out = {
        "pooled_exp265": pool_a, "pooled_v5na": pool_b, "pooled_delta": pool_b - pool_a,
        "n_wells": len(df), "n_v5na_better": n_better, "n_v5na_worse": n_worse,
        "tail_top10_share": topk_share(10), "tail_top25_share": topk_share(25),
        "tail_top50_share": topk_share(50),
        "worsened_wells": int(len(worsened)), "worsened_sse_add": add_by_worse,
        "public52_P_v5na_better": wins / NB,
        "public52_delta_p5": float(np.percentile(deltas, 5)),
        "public52_delta_p50": float(np.percentile(deltas, 50)),
        "public52_delta_p95": float(np.percentile(deltas, 95)),
    }
    print(f"pooled: exp265={pool_a:.4f}  v5na={pool_b:.4f}  Δ={pool_b-pool_a:+.4f}")
    print(f"井別: v5na 良い {n_better} / 悪い {n_worse} / 計 {len(df)}")
    print(f"tail 集中: SSE 削減の 上位10井={topk_share(10)*100:.1f}% / 25井={topk_share(25)*100:.1f}% / 50井={topk_share(50)*100:.1f}%")
    print(f"悪化井 {len(worsened)}({100*len(worsened)/len(df):.1f}%)、その SSE 増加合計 {add_by_worse:,.0f}")
    print(f"public-52 模擬: P(v5na<exp265)={wins/NB:.3f}  Δ分位 5%={out['public52_delta_p5']:+.3f} 50%={out['public52_delta_p50']:+.3f} 95%={out['public52_delta_p95']:+.3f}")
    print("\n=== 最も改善した10井 ===")
    print(improved[["well", "n_eval", "rmse_exp265", "rmse_v5na", "d_rmse"]].head(10).to_string(index=False))
    print("\n=== 最も悪化した10井 ===")
    print(df.sort_values("d_sse", ascending=False)[["well", "n_eval", "rmse_exp265", "rmse_v5na", "d_rmse"]].head(10).to_string(index=False))

    df.to_csv(EXP / "eval_v5na_vs_exp265.csv", index=False)
    (EXP / "eval_v5na_vs_exp265.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\nwrote eval_v5na_vs_exp265.csv / .json")

    # 図
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        try:
            from common import setup_japanese_font; setup_japanese_font()
        except Exception:
            pass
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        # (1) 井別 Δrmse ヒストグラム
        ax[0].hist(df["d_rmse"], bins=60, color="#4C78A8")
        ax[0].axvline(0, c="k", lw=1)
        ax[0].axvline(df["d_rmse"].median(), c="crimson", ls="--", label=f"median {df['d_rmse'].median():+.3f}")
        ax[0].set_title(f"井別 RMSE 差 (v5na − exp265)\n負=v5na良い: {n_better}井 / 悪化 {n_worse}井")
        ax[0].set_xlabel("Δ RMSE (ft)"); ax[0].legend(); ax[0].grid(alpha=0.3)
        # (2) ソート済み ΔSSE 累積(tail 集中)
        cum = np.cumsum(df["d_sse"].to_numpy())
        ax[1].plot(np.arange(1, len(df)+1), cum, color="#E45756")
        ax[1].axhline(0, c="k", lw=0.8)
        ax[1].set_title("累積 ΔSSE(井を改善順に並べる)\n下がるほど v5na が削減、最後に上昇=悪化井")
        ax[1].set_xlabel("井(ΔSSE 昇順)"); ax[1].set_ylabel("累積 ΔSSE"); ax[1].grid(alpha=0.3)
        # (3) public-52 模擬
        ax[2].hist(deltas, bins=60, color="#54A24B")
        ax[2].axvline(0, c="k", lw=1)
        ax[2].axvline(np.median(deltas), c="crimson", ls="--",
                      label=f"median {np.median(deltas):+.3f}\nP(v5na<exp265)={wins/NB:.3f}")
        ax[2].set_title("public-52 模擬(52井無作為 × 20000)")
        ax[2].set_xlabel("pooled Δ RMSE (v5na − exp265)"); ax[2].legend(); ax[2].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(EXP / "eval_v5na_vs_exp265.png", dpi=110)
        print(f"wrote eval_v5na_vs_exp265.png")
    except Exception as e:
        print(f"[plot] skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

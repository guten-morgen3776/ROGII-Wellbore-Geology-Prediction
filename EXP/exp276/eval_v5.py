#!/usr/bin/env python3
"""exp269 — v5 の集計・A/B・level/swing 分解・P1 凸ブレンド λ 掃引。

判断軸(README §0.5/§6):
  中心量 = v5 − v5base(⑦d 純効果、予測 −0.09〜−0.17)。v5na − v4 は弱アンカー下の同効果。
  交互作用 (v5−v5base)−(v5na−v4) = 「強アンカーが上積み余地を食うか」。
  ★純リーク(peer/best-epoch)は LB 中立なので、最終判定は LB。CV はここで符号+level/swing を見る。

入力(存在するものだけ使う):
  artifacts/modelb/{v5base_full773,v5_full773,v5na_full773}/oof.npy
  ../exp262/artifacts/modelb/v4_full773/oof.npy        (v4 = anchor exp249, 368列, 既存)
  ../exp262/artifacts/modelb/v3base_full773/oof.npy    (参考)
  anchors/{exp265_oof.npy, exp249_oof.npy}             (P1 用)

出力: eval_v5.json / eval_v5.png
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ART = EXP / "artifacts"
MB = ART / "modelb"
E262 = EXP.parent / "exp262" / "artifacts" / "modelb"
ANC = ART / "anchors"


def load_wells_target():
    """canonical 行順の well ベクトル・target(drift)を build_sidecars 経由で得る。"""
    import sys
    sys.path.insert(0, str(EXP))
    import build_sidecars as bs
    A = bs.load_arms()
    order = np.asarray(A["order"]).astype(str)
    n = np.asarray(A["n"]).astype(np.int64)
    wells = np.repeat(order, n)
    return wells, np.asarray(A["target"], np.float64)


def rmse(p, y):
    d = np.asarray(p, np.float64) - np.asarray(y, np.float64)
    return float(np.sqrt(np.mean(d * d)))


def level_swing(wells, pred, y):
    w = pd.DataFrame({"well": wells, "p": pred, "t": y})
    m = w.groupby("well", sort=False)[["p", "t"]].transform("mean")
    level = float(np.sqrt(np.mean((m["p"].to_numpy() - m["t"].to_numpy()) ** 2)))
    swing = float(np.sqrt(np.mean(((w["p"].to_numpy() - m["p"].to_numpy())
                                   - (w["t"].to_numpy() - m["t"].to_numpy())) ** 2)))
    return level, swing


def per_well_sse(wells, pred, y):
    """井別 SSE と n(bootstrap 用)。"""
    w = pd.DataFrame({"well": wells, "se": (pred - y) ** 2})
    g = w.groupby("well", sort=False)["se"].agg(["sum", "count"])
    return g["sum"].to_numpy(), g["count"].to_numpy(), g.index.to_numpy()


def pooled_from_wellsse(sse, nn):
    return float(np.sqrt(sse.sum() / nn.sum()))


def boot_delta(sse_a, sse_b, nn, n_boot=10000, seed=20260723):
    """井単位ペア bootstrap で pooled RMSE 差(b−a)の分布。負=b が良い。"""
    rng = np.random.default_rng(seed)
    nw = len(nn)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, nw, nw)
        out[i] = pooled_from_wellsse(sse_b[idx], nn[idx]) - pooled_from_wellsse(sse_a[idx], nn[idx])
    base = pooled_from_wellsse(sse_b, nn) - pooled_from_wellsse(sse_a, nn)
    return {
        "delta": base, "ci_lo": float(np.percentile(out, 2.5)),
        "ci_hi": float(np.percentile(out, 97.5)),
        "p_b_better": float(np.mean(out < 0)),
    }


def load_oof(path: Path):
    return np.load(path).astype(np.float64) if path.exists() else None


def main():
    wells, y = load_wells_target()
    N = len(y)
    print(f"rows={N:,} wells={len(set(wells))}")

    cand = {
        "v5base": MB / "v5base_full773" / "oof.npy",
        "v5": MB / "v5_full773" / "oof.npy",
        "v5na": MB / "v5na_full773" / "oof.npy",
        "v4": E262 / "v4_full773" / "oof.npy",
        "v3base": E262 / "v3base_full773" / "oof.npy",
    }
    oof = {k: load_oof(p) for k, p in cand.items()}
    have = {k: v for k, v in oof.items() if v is not None and len(v) == N}
    print("loaded:", list(have.keys()))

    rows = {}
    sse = {}
    for k, v in have.items():
        lv, sw = level_swing(wells, v, y)
        s, nn, _ = per_well_sse(wells, v, y)
        sse[k] = (s, nn)
        rows[k] = {"rmse": rmse(v, y), "level": lv, "swing": sw}
        print(f"  {k:8s} rmse={rows[k]['rmse']:.4f}  level={lv:.4f}  swing={sw:.4f}")

    # ---- A/B(井が同一なので nn は共通)----
    comps = []
    def ab(a, b, name):
        if a in sse and b in sse:
            nn = sse[a][1]
            r = boot_delta(sse[a][0], sse[b][0], nn)
            r["name"] = name
            r["a"], r["b"] = a, b
            comps.append(r)
            print(f"  [{name}] {b}-{a} = {r['delta']:+.4f}  CI[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]  "
                  f"P({b}<{a})={r['p_b_better']:.3f}")
    ab("v5base", "v5", "⑦d @exp265 (中心量)")
    ab("v4", "v5na", "⑦d @exp249 (弱アンカー)")
    ab("v4", "v5base", "アンカー差替 exp249→exp265")

    # 交互作用 (v5-v5base) - (v5na-v4)
    inter = None
    if all(k in sse for k in ("v5", "v5base", "v5na", "v4")):
        nn = sse["v5"][1]
        rng = np.random.default_rng(20260723)
        nw = len(nn); n_boot = 10000
        d = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, nw, nw)
            def pd_(k): return pooled_from_wellsse(sse[k][0][idx], nn[idx])
            d[i] = (pd_("v5") - pd_("v5base")) - (pd_("v5na") - pd_("v4"))
        base = ((rows["v5"]["rmse"]) - 0)  # placeholder; compute exact below
        e = ((pooled_from_wellsse(*sse["v5"]) - pooled_from_wellsse(*sse["v5base"]))
             - (pooled_from_wellsse(*sse["v5na"]) - pooled_from_wellsse(*sse["v4"])))
        inter = {"delta": float(e), "ci_lo": float(np.percentile(d, 2.5)),
                 "ci_hi": float(np.percentile(d, 97.5))}
        print(f"  [交互作用] (v5-v5base)-(v5na-v4) = {e:+.4f}  CI[{inter['ci_lo']:+.4f},{inter['ci_hi']:+.4f}]")

    # ---- P1: 凸ブレンド λ·exp265 + (1-λ)·v4(学習ゼロの下限側代理)----
    p1 = None
    a265 = load_oof(ANC / "exp265_oof.npy")
    if a265 is not None and "v4" in have:
        lams = np.linspace(0, 1, 21)
        curve = [(float(l), rmse(l * a265 + (1 - l) * oof["v4"], y)) for l in lams]
        best = min(curve, key=lambda t: t[1])
        p1 = {"curve": curve, "lambda_star": best[0], "rmse_star": best[1],
              "exp265_alone": rmse(a265, y), "v4_alone": rmse(oof["v4"], y)}
        print(f"  [P1] λ*={best[0]:.2f} rmse*={best[1]:.4f}  (exp265={p1['exp265_alone']:.4f} / v4={p1['v4_alone']:.4f})")

    out = {"n_rows": N, "arms": rows, "comparisons": comps, "interaction": inter, "p1_blend": p1,
           "predicted_band_7d": [-0.17, -0.09], "note": "純リークはLB中立。最終判定はLB(README §0.5)"}
    (EXP / "eval_v5.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\nwrote {EXP/'eval_v5.json'}")

    # ---- 図 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        try:
            from common import setup_japanese_font
            setup_japanese_font()
        except Exception:
            pass
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        ks = [k for k in ("v4", "v3base", "v5na", "v5base", "v5") if k in rows]
        ax[0].bar(ks, [rows[k]["rmse"] for k in ks], color="#4C78A8")
        for i, k in enumerate(ks):
            ax[0].text(i, rows[k]["rmse"], f"{rows[k]['rmse']:.3f}", ha="center", va="bottom", fontsize=9)
        ax[0].axhline(6.7946, ls="--", c="crimson", lw=1, label="exp265 anchor 6.7946")
        ax[0].set_title("ModelB variants — pooled RMSE (drift)")
        ax[0].set_ylabel("RMSE (ft)"); ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)
        if p1:
            xs = [c[0] for c in p1["curve"]]; ys = [c[1] for c in p1["curve"]]
            ax[1].plot(xs, ys, "-o", ms=3)
            ax[1].axvline(p1["lambda_star"], ls="--", c="crimson",
                          label=f"λ*={p1['lambda_star']:.2f} → {p1['rmse_star']:.4f}")
            ax[1].set_xlabel("λ (exp265 の重み)"); ax[1].set_ylabel("RMSE")
            ax[1].set_title("P1: λ·exp265 + (1-λ)·v4 (学習ゼロ代理)")
            ax[1].legend(); ax[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(EXP / "eval_v5.png", dpi=110)
        print(f"wrote {EXP/'eval_v5.png'}")
    except Exception as e:
        print(f"[plot] skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

"""exp261: 全ルール(A/B/C/D)を共通 base(A1) に対して一覧比較する。

★全て seed 49・同一 base なので、ルール間も seed 揃いの比較になる。
★注意: これは「複数の設定を試して一番良いものを選ぶ」形なので、**選択バイアスが乗る**。
  4本試して最良を採ると、真の効果ゼロでも最良値は偶然良く出る。
  → 単純に最良を採用してはいけない。**ルール間の傾向(井数を絞るほど改善するか等)**を読むこと。
  → 採用するなら、選んだルールを別 seed で確認するのが本来の筋(今回は seed 追加しない方針)。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_REF = dict(raw=11.30889892578125, ema=11.456709861755371)
N_WELLS = dict(A=747, B=671, C=542, D=456)
SEED_SPREAD = 1.19


def load(tag, branch):
    p = os.path.join(HERE, f"oof_{tag}_{branch}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    return z["wid"].astype(str), z["pred"].astype(np.float64), z["true"].astype(np.float64), z["n"].astype(int)


def pooled(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def main():
    a = load("A1", "raw")
    assert a is not None, "A1 が無い"
    wa, pa, ta, na = a
    ra = pooled(pa, ta)
    print(f"{'='*78}\nexp261 全ルール比較 (base = A1, seed 49 固定)\n{'='*78}")
    print(f"base A1 raw = {ra:.4f}  (BASE_REF {BASE_REF['raw']:.4f}, Δ={ra-BASE_REF['raw']:+.4f})\n")

    idx = np.concatenate([[i] * k for i, k in enumerate(na)])
    sse_a = np.zeros(len(na)); np.add.at(sse_a, idx, (pa - ta) ** 2)
    rng = np.random.default_rng(0); W = len(na)
    boots = rng.integers(0, W, (4000, W))     # ★全ルールで同一のリサンプルを使う(比較の公平性)

    rows = []
    for rule, tag in (("A", "B1"), ("B", "B1B"), ("C", "B1C"), ("D", "B1D")):
        r = load(tag, "raw")
        e = load(tag, "ema")
        if r is None:
            print(f"  rule{rule}: 未実行")
            continue
        wb, pb, tb, nb = r
        assert np.array_equal(wa, wb) and np.array_equal(na, nb)
        rb = pooled(pb, tb)
        re_ = pooled(e[1], e[2]) if e else float("nan")
        sse_b = np.zeros(len(na)); np.add.at(sse_b, idx, (pb - tb) ** 2)
        d = np.sqrt(sse_b[boots].sum(1) / na[boots].sum(1)) - np.sqrt(sse_a[boots].sum(1) / na[boots].sum(1))
        lo, hi = np.percentile(d, [2.5, 97.5])
        # fold 符号
        try:
            resA = json.load(open(os.path.join(HERE, "res_A1.json")))
            resB = json.load(open(os.path.join(HERE, f"res_{tag}.json")))
            sg = [np.sign(resB["info"][f]["best_raw"] - resA["info"][f]["best_raw"]) for f in map(str, range(5))]
            agree = int(max((np.array(sg) < 0).sum(), (np.array(sg) > 0).sum()))
            t20b = float(np.mean(resB["raw"]["tail20"])); t20a = float(np.mean(resA["raw"]["tail20"]))
        except Exception:
            agree, t20b, t20a = -1, float("nan"), float("nan")
        rows.append(dict(rule=rule, n=N_WELLS[rule], raw=rb, d_raw=rb - ra, ema=re_,
                         d_ema=re_ - pooled(load("A1", "ema")[1], load("A1", "ema")[2]),
                         p=float((d < 0).mean()), lo=lo, hi=hi, agree=agree, d_t20=t20b - t20a))

    print(f"{'rule':5s} {'井数':>5s} {'RAW':>8s} {'Δraw':>8s} {'Δema':>8s} {'Δ終盤20':>9s} "
          f"{'P(良)':>6s} {'95%CI':>20s} {'符号':>5s}")
    print("-" * 78)
    for r in rows:
        print(f"{r['rule']:5s} {r['n']:5d} {r['raw']:8.4f} {r['d_raw']:+8.4f} {r['d_ema']:+8.4f} "
              f"{r['d_t20']:+9.4f} {r['p']:6.3f} [{r['lo']:+7.4f},{r['hi']:+7.4f}] {r['agree']:3d}/5")

    print(f"\n★文脈: WARP の seed 間ばらつきは standalone で {SEED_SPREAD:.2f}ft。")
    print("★★4設定を試して最良を選ぶのは選択バイアスが乗る。単独の最良値でなく")
    print("   「井数を絞るほど改善するか」という**傾向**で読むこと。")
    if len(rows) >= 3:
        ns = np.array([r["n"] for r in rows], float)
        ds = np.array([r["d_raw"] for r in rows])
        c = float(np.corrcoef(ns, ds)[0, 1])
        print(f"   井数 vs Δraw の相関 = {c:+.3f}  "
              f"({'井を絞るほど改善' if c > 0.5 else '井を絞るほど悪化' if c < -0.5 else '傾向なし'})")
    json.dump(rows, open(os.path.join(HERE, "rules_summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

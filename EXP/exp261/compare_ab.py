"""exp261: base(A) と +aug(B) の clean A/B 比較。事前登録した判断基準で GO/WASH を出す。

★判断軸(事前登録、変更しないこと):
  主  = RAW の pooled honest OOF(ユーザ指定の base は exp207 RAW)。
        best-over-epochs と **終盤20ep平均** の両方を出す。後者がタイブレーク。
        根拠: best-over-epochs は振動の大きいアームを不当に良く見せる選択バイアス。
        aug は正則化なので、振動を抑えると `best` では悪く見えて実際は同等以上、という
        バイアスが**aug に不利な向き**にかかる(exp251 実測: best 9.706 vs last20avg 11.343)。
  副  = EMA。raw の改善が EMA で消えるなら best-over-epochs のアーティファクト(exp252 の前例)。
  不確実性 = 井単位 paired bootstrap B=4000。
  ★文脈値 = seed 間ばらつき。WARP は seed だけで standalone が 1.19ft 動く(11.25/12.44/11.28)。
        |Δ| がこれに対してどの位置かを必ず併記する。
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_REF = dict(raw=11.30889892578125, ema=11.456709861755371)
SEED_SPREAD = 1.19   # exp229 ladder: seed49 11.2498 / seed1049 12.4405 / seed2049 11.2805


def load(tag, branch):
    z = np.load(os.path.join(HERE, f"oof_{tag}_{branch}.npz"), allow_pickle=True)
    return z["wid"].astype(str), z["pred"].astype(np.float64), z["true"].astype(np.float64), z["n"].astype(int)


def pooled(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="A1")
    ap.add_argument("--b", default="B1")
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()

    print(f"{'='*72}\nexp261 A/B: {args.a}(base) vs {args.b}(+aug)\n{'='*72}")
    verdicts = {}
    for branch in ("raw", "ema"):
        wa, pa, ta, na = load(args.a, branch)
        wb, pb, tb, nb = load(args.b, branch)
        assert np.array_equal(wa, wb) and np.array_equal(na, nb), "井の順序/長さが不一致"
        assert np.allclose(ta, tb), "true が不一致"
        ra, rb = pooled(pa, ta), pooled(pb, tb)
        d = rb - ra
        print(f"\n--- {branch.upper()} ---")
        print(f"  {args.a} = {ra:.4f}   (BASE_REF {BASE_REF[branch]:.4f}, Δ={ra-BASE_REF[branch]:+.4f})")
        print(f"  {args.b} = {rb:.4f}")
        print(f"  ★Δ(aug − base) = {d:+.4f}")

        # 井単位 paired bootstrap
        idx = np.concatenate([[i] * k for i, k in enumerate(na)])
        sse_a = np.zeros(len(na)); sse_b = np.zeros(len(na))
        np.add.at(sse_a, idx, (pa - ta) ** 2)
        np.add.at(sse_b, idx, (pb - tb) ** 2)
        rng = np.random.default_rng(0)
        W = len(na); wins = 0; deltas = np.empty(args.boot)
        for i in range(args.boot):
            s = rng.integers(0, W, W)
            deltas[i] = np.sqrt(sse_b[s].sum() / na[s].sum()) - np.sqrt(sse_a[s].sum() / na[s].sum())
            wins += deltas[i] < 0
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        print(f"  bootstrap B={args.boot}: P(aug 良)={wins/args.boot:.3f}  95%CI=[{lo:+.4f},{hi:+.4f}]")
        verdicts[branch] = dict(a=ra, b=rb, delta=d, p=wins / args.boot, ci=[lo, hi])

    # fold 別の符号一致
    res_a = json.load(open(os.path.join(HERE, f"res_{args.a}.json")))
    res_b = json.load(open(os.path.join(HERE, f"res_{args.b}.json")))
    print(f"\n--- fold 別 bestRAW ---")
    signs = []
    for f in map(str, range(5)):
        if f in res_a["info"] and f in res_b["info"]:
            x, y = res_a["info"][f]["best_raw"], res_b["info"][f]["best_raw"]
            signs.append(np.sign(y - x))
            print(f"  fold{f}: {x:.4f} → {y:.4f}  ({y-x:+.4f})")
    agree = int(max((np.array(signs) < 0).sum(), (np.array(signs) > 0).sum()))
    print(f"  符号一致: {agree}/5 fold")

    print(f"\n--- 終盤20ep平均(選択バイアス回避の主指標) ---")
    for tag, r in ((args.a, res_a), (args.b, res_b)):
        t = r["raw"]["tail20"]
        print(f"  {tag}: {[round(x,3) for x in t]}  平均={np.mean(t):.4f}")
    dt = np.mean(res_b["raw"]["tail20"]) - np.mean(res_a["raw"]["tail20"])
    print(f"  ★Δ(終盤20ep平均) = {dt:+.4f}")

    # ---------------- 事前登録した判定 ----------------
    d = verdicts["raw"]["delta"]
    ci = verdicts["raw"]["ci"]
    print(f"\n{'='*72}\n判定(事前登録の基準)")
    print(f"  Δraw={d:+.4f} / Δ終盤20ep={dt:+.4f} / 95%CI=[{ci[0]:+.4f},{ci[1]:+.4f}] / 符号一致 {agree}/5")
    print(f"  ★文脈: WARP の seed 間ばらつきは standalone で {SEED_SPREAD:.2f}ft "
          f"(11.25/12.44/11.28)。|Δ| がこれに比べて小さいことを念頭に置くこと")
    if abs(d) <= 0.10:
        v = "WASH — 打ち切り。seed 777 は不要"
    elif abs(d) >= 0.25 and agree >= 4 and np.sign(dt) == np.sign(d):
        v = "有望 — seed 777 で確認せよ(採用前の保険)"
    else:
        v = "曖昧 — seed 777 が必要"
    if ci[0] * ci[1] < 0:
        v += "  ※95%CI が 0 を跨いでいる"
    if np.sign(dt) != np.sign(d):
        v += "  ⚠終盤20ep平均と符号が逆 = best-over-epochs アーティファクトの疑い"
    print(f"  → {v}\n{'='*72}")
    json.dump(dict(verdicts=verdicts, tail20_delta=dt, sign_agree=agree, verdict=v),
              open(os.path.join(HERE, f"ab_{args.a}_vs_{args.b}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

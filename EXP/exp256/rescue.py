"""exp256: WARP(exp207 raw)を exp233 M2 で選択的救済(保守案)。

設計(ユーザ指示: 「WARP が崩壊 かつ WARP より明らかに良い時のみ寄せる」):
  base = WARP(exp207 raw, honest pooled 11.3089)。M2(幾何 kriging, honest 9.3354)は
  幾何族ゆえ public に定数罰 +1.0〜1.1([[exp233]])を持つので**露出を絞る**。

  leak-free ゲート(3 信号 AND, per-well):
    (1) 崩壊しやすい : warp_pred_std >= q(WARP は under-warp なので自予測分散が大きい井=崩壊regime)
    (2) M2 信頼できる: donor_med   <= q(近ドナー=kriging 場が信頼できる)
    (3) 明確に不一致 : disagree(=per-well RMS(WARP-M2)) >= q
  → 発火井のみ soft capped blend: p = WARP + clip(a*(M2-WARP), -cap, +cap)。
    非発火井は純 WARP(= public favorable draw を壊さない)。

判断軸 = honest 773 pooled CV + well-bootstrap CI(vs WARP standalone)。
public は「崩壊井=WARP の hard 井 ≒ public52 に不在」ゆえ不変期待。最終は private=honest CV。
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ---- load OOF (同一評価点・同順・絶対 TVT) ----
W = np.load(ROOT / "EXP/exp207/oof_raw.npz", allow_pickle=True)
M = np.load(HERE / "m2_oof.npz", allow_pickle=True)
wid = list(W["wid"]); n = W["n"].astype(int)
assert list(M["wid"]) == wid and (M["n"].astype(int) == n).all()
warp = W["pred"].astype(np.float64)
true = W["true"].astype(np.float64)
m2 = M["pred_M2"].astype(np.float64)
donor = M["donor_med"].astype(np.float64)
NW = len(wid)
off = np.concatenate([[0], np.cumsum(n)])
sl = [slice(off[i], off[i + 1]) for i in range(NW)]

# ---- per-well leak-free signals ----
warp_std = np.array([warp[s].std() for s in sl])
disagree = np.array([np.sqrt(np.mean((warp[s] - m2[s]) ** 2)) for s in sl])


def pooled(pred):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def pooled_wells(pred, idx):
    e = np.concatenate([(pred[sl[i]] - true[sl[i]]) ** 2 for i in idx])
    return float(np.sqrt(e.mean()))


BASE_W = pooled(warp)
BASE_M2 = pooled(m2)


def build(gate_mask, a, cap):
    """発火井のみ soft capped move toward M2。"""
    p = warp.copy()
    for i in np.where(gate_mask)[0]:
        s = sl[i]
        move = np.clip(a * (m2[s] - warp[s]), -cap, cap)
        p[s] = warp[s] + move
    return p


def boot_delta(pred, B=3000, seed=0):
    """well-bootstrap: pooled(WARP) - pooled(blend)(正=改善)の CI。"""
    rng = np.random.default_rng(seed)
    se_w = np.array([np.sum((warp[s] - true[s]) ** 2) for s in sl])
    se_b = np.array([np.sum((pred[s] - true[s]) ** 2) for s in sl])
    nn = n.astype(float)
    d = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, NW, NW)
        N = nn[idx].sum()
        d[b] = np.sqrt(se_w[idx].sum() / N) - np.sqrt(se_b[idx].sum() / N)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def main():
    print(f"WARP standalone = {BASE_W:.4f}   M2 = {BASE_M2:.4f}   (eval pts {n.sum()})")
    print(f"disagree median={np.median(disagree):.2f}  warp_std median={np.median(warp_std):.2f}")

    # ---- gate sweep(保守: 3 信号 AND, 露出 ~5-12%)----
    print("\n=== conservative 3-signal AND gate sweep (a=1.0 hard-ish, cap large) ===")
    print(" q_std q_donor q_dis | gated  net    Δ      boot95%CI        P    M2win")
    best = None
    for q_std in [0.75, 0.80, 0.85]:
        for q_donor in [0.40, 0.50, 0.60]:
            for q_dis in [0.50, 0.60, 0.70]:
                g = (warp_std >= np.quantile(warp_std, q_std)) & \
                    (donor <= np.quantile(donor, q_donor)) & \
                    (disagree >= np.quantile(disagree, q_dis))
                ng = int(g.sum())
                if ng < 15:
                    continue
                p = build(g, a=1.0, cap=1e9)
                net = pooled(p)
                gi = np.where(g)[0]
                m2win = float(np.mean([pooled_wells(m2, [i]) < pooled_wells(warp, [i]) for i in gi]))
                rec = (q_std, q_donor, q_dis, ng, net, BASE_W - net, m2win, g)
                mark = ""
                if best is None or net < best[4]:
                    best = rec
                print(f"  {q_std:.2f}  {q_donor:.2f}  {q_dis:.2f}  | {ng:4d}  {net:.3f} {BASE_W-net:+.3f}  "
                      f"[hard]            {m2win:.0%}")

    q_std, q_donor, q_dis, ng, net, dlt, m2win, gbest = best
    print(f"\n[picked gate] q_std={q_std} q_donor={q_donor} q_dis={q_dis} "
          f"-> {ng} wells ({ng/NW:.1%}), M2win={m2win:.0%}")

    # ---- soft cap sweep on picked gate ----
    print("\n=== soft capped blend on picked gate (a, cap) ===")
    print("  a    cap  | net     Δ        boot95%CI          P")
    results = []
    for a in [0.5, 0.7, 1.0]:
        for cap in [8.0, 15.0, 30.0, 1e9]:
            p = build(gbest, a=a, cap=cap)
            net = pooled(p)
            lo, hi, P = boot_delta(p)
            results.append((a, cap, net, BASE_W - net, lo, hi, P))
            caps = "inf" if cap > 1e8 else f"{cap:.0f}"
            print(f"  {a:.1f}  {caps:>4} | {net:.3f}  {BASE_W-net:+.3f}  [{lo:+.3f},{hi:+.3f}]  {P:.3f}")

    np.savez(HERE / "rescue_state.npz",
             gate=gbest, warp_std=warp_std, disagree=disagree, donor=donor,
             q_std=q_std, q_donor=q_donor, q_dis=q_dis)
    print(f"\nsaved gate state. BASE_W={BASE_W:.4f}")
    return dict(base_w=BASE_W, base_m2=BASE_M2, gbest=gbest, results=results,
                picked=(q_std, q_donor, q_dis, ng, m2win))


if __name__ == "__main__":
    main()

"""
exp159 — t8 / 3-way blend の転移を「公平に」定量化(ユーザ指摘: CV>LB自体がthin-tail由来。
thin-tailを自動NO-GO扱いするな)。

枠組み(cv_lb_scores の事実に基づく):
  public LB 52井 = favorable draw(テール過少標本, exp011 PF CV11.08→LB9.15 は ~21%ile)
  private  148井 = full分布へ回帰(テール重い, CV~11寄り)
  full-773 CV delta = 期待per-well改善の不偏推定(=private期待値の最良推定)
→ thin-tail = 小標本で高分散, であって期待値ゼロではない。bootstrapで分布を示す。

各変種は deploy seed数で評価:
  t8   : per_well_cheap.csv (128 seed, baseline_128 と対)
  blend: blend_pred npz (64 seed, baseline_64 と対, 3-way 0.1/0.3/0.6)
"""
import os, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(12345)


def load_blend_sse():
    files = sorted(glob.glob(f'{HERE}/blend_pred_c*.npz'))
    n = []; sse_b = []; sse_bl = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        for i in range(len(d['wids'])):
            tr = d['trues'][i]; pb = d['pred_baseline'][i]
            bl = 0.10 * d['pred_baseline'][i] + 0.30 * d['pred_t5'][i] + 0.60 * d['pred_t8'][i]
            n.append(len(tr)); sse_b.append(float(np.sum((pb - tr) ** 2))); sse_bl.append(float(np.sum((bl - tr) ** 2)))
    return np.array(n), np.array(sse_b), np.array(sse_bl)


def boot(n, sse_a, sse_b, sizes=(52, 148, 386, 773), B=8000):
    W = len(n)
    print(f'{"sample":>8s} {"meanΔ":>8s} {"P(改善)":>8s} {"p5":>8s} {"p50":>8s} {"p95":>8s} {"P(>+0.2悪化)":>11s}')
    for sz in sizes:
        if sz > W: sz = W
        deltas = np.empty(B)
        for b in range(B):
            idx = RNG.choice(W, size=sz, replace=False)
            nn = n[idx].sum()
            deltas[b] = np.sqrt(sse_b[idx].sum() / nn) - np.sqrt(sse_a[idx].sum() / nn)
        p = np.percentile(deltas, [5, 50, 95])
        print(f'{sz:8d} {deltas.mean():+8.3f} {float((deltas<0).mean()):8.2f} {p[0]:+8.3f} {p[1]:+8.3f} {p[2]:+8.3f} {float((deltas>0.2).mean()):11.2f}')
    full = np.sqrt(sse_b.sum() / n.sum()) - np.sqrt(sse_a.sum() / n.sum())
    print(f'  full-773 点推定 Δ = {full:+.4f}  (=private期待値の最良推定)')


def main():
    # ---- t8 (128 seed) ----
    df = pd.read_csv(f'{HERE}/pf_likelihood_per_well.csv')
    n = df.n.values; sb = df.sse_baseline.values; st = df.sse_t8.values
    print('=== t8 (Student-t ν=8, 128 seed) vs baseline, per-well bootstrap ===')
    print(f'    baseline full pooled = {np.sqrt(sb.sum()/n.sum()):.4f}  t8 = {np.sqrt(st.sum()/n.sum()):.4f}')
    boot(n, sb, st)

    # ---- 3-way blend (64 seed) ----
    nb, sbb, sbl = load_blend_sse()
    print('\n=== 3-way blend (0.1g/0.3t5/0.6t8, 64 seed) vs baseline_64, per-well bootstrap ===')
    print(f'    baseline_64 full pooled = {np.sqrt(sbb.sum()/nb.sum()):.4f}  blend = {np.sqrt(sbl.sum()/nb.sum()):.4f}')
    boot(nb, sbb, sbl)

    print('\n読み: meanΔ(全標本サイズで同符号・負)=期待改善は実在。P(改善)=その標本サイズで改善が出る確率。')
    print('     52井(public-like)は分散大=出方が運。148井(private-like)で分散縮小し full点推定へ収束。')
    print('     P(>+0.2悪化)=明確悪化の確率(downsideリスク)。blendはこれが小さいほど安全。')


if __name__ == '__main__':
    main()

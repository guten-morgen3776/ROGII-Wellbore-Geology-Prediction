"""exp078 診断: 大域整合Viterbi(raw)が persistence に対し井ごとに勝つ/負ける分布。
なぜ「当たる井もあるのに pooled で勝てないか」を示す。"""
import sys, time, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_string_match as R


def work2(case):
    ctx = R.load_ctx(case, R.INPUT / "train")
    if ctx is None:
        return None
    f = R.build_fields(ctx)["raw"]

    def sse(pair):
        p, t = pair; ok = ~np.isnan(t)
        return float(np.sum((p[ok] - t[ok]) ** 2)), int(ok.sum())
    cols = ctx["eval_col"]; pers = np.full(len(cols), ctx["last_known"])
    e = ctx["eval_true"]
    out = {"pers": sse((pers, e))}
    for lam in (0.8, 3.2):
        pf, nf = R.viterbi(f, ctx, lam)
        out[f"l{lam}"] = sse(R.eval_pred(pf, nf, ctx))
    return out


def main():
    cases = sorted(p.name.split("__")[0] for p in (R.INPUT / "train").glob("*__horizontal_well.csv"))
    t0 = time.time()
    with Pool(9) as pool:
        res = [r for r in pool.map(work2, cases) if r]
    print(f"{len(res)} wells {time.time()-t0:.0f}s")

    def wrmse(k):
        s = sum(r[k][0] for r in res); n = sum(r[k][1] for r in res)
        return (s / n) ** 0.5

    def per(r, k):
        return (r[k][0] / max(r[k][1], 1)) ** 0.5

    for lam in ("l0.8", "l3.2"):
        d = np.array([per(r, lam) - per(r, "pers") for r in res])  # <0 = improved
        win = d < -0.5; lose = d > 0.5
        print(f"\n[raw {lam}] pooled={wrmse(lam):.3f} vs pers={wrmse('pers'):.3f}")
        print(f"  改善(>0.5ft) {win.sum()}井  悪化(>0.5ft) {lose.sum()}井  ほぼ同 {(~win&~lose).sum()}井")
        if win.any():
            print(f"  改善井の平均改善 {-d[win].mean():.2f}ft / 悪化井の平均悪化 {d[lose].mean():.2f}ft")
        print(f"  最大改善 {-d.min():.1f}ft  最大悪化 {d.max():.1f}ft")


if __name__ == "__main__":
    main()

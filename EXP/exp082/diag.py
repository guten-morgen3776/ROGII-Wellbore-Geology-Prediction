"""exp082 診断: 形状DDTW(best近傍)が persistence に対し井別にどう動くか + どれだけTVTを動かしたか。"""
import sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_shape_dtw as R


def work2(case):
    ctx = R.B.load_ctx(case, R.INPUT / "train")
    if ctx is None:
        return None
    cols = ctx["eval_col"]; e = ctx["eval_true"]; last = ctx["last_known"]

    def sse(p):
        ok = ~np.isnan(e); return float(np.sum((p[ok] - e[ok]) ** 2)), int(ok.sum())
    out = {"pers": sse(np.full(len(cols), last))}
    # tight (best) と loose
    for tag, (bnd, slp) in (("tight", (10, 0.5)), ("loose", (25, 1.5))):
        pf, nf = R.dtw_best(ctx, 40, bnd, slp, "ddtw")
        if pf is None:
            continue
        pred, _ = R.eval_pred(pf, nf, ctx)
        out[tag] = sse(pred)
        out[tag + "_move"] = float(np.mean(np.abs(pred - last)))  # 平均移動量(ft)
    return out


def main():
    cases = sorted(p.name.split("__")[0] for p in (R.INPUT / "train").glob("*__horizontal_well.csv"))
    with Pool(9) as pool:
        res = [r for r in pool.map(work2, cases) if r]
    print(f"{len(res)} wells")

    def wrmse(k):
        s = sum(r[k][0] for r in res if k in r); n = sum(r[k][1] for r in res if k in r)
        return (s / n) ** 0.5

    def per(r, k):
        return (r[k][0] / max(r[k][1], 1)) ** 0.5
    for tag in ("tight", "loose"):
        rr = [r for r in res if tag in r]
        d = np.array([per(r, tag) - per(r, "pers") for r in rr])
        mv = np.array([r[tag + "_move"] for r in rr])
        win = d < -0.5; lose = d > 0.5
        print(f"\n[ddtw {tag}] pooled={wrmse(tag):.3f} vs pers={wrmse('pers'):.3f}  平均TVT移動={mv.mean():.2f}ft")
        print(f"  改善(>0.5ft) {win.sum()}井 / 悪化(>0.5ft) {lose.sum()}井 / ほぼ同 {(~win&~lose).sum()}井")
        if win.any():
            print(f"  改善井 平均{-d[win].mean():.2f}ft / 悪化井 平均{d[lose].mean():.2f}ft")
        print(f"  最大改善{-d.min():.1f} / 最大悪化{d.max():.1f}")


if __name__ == "__main__":
    main()

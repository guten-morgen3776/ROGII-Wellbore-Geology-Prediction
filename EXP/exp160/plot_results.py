"""exp160 ベンチ結果を可視化(speedup 棒グラフ + 正当性/CV delta 表)。results.jsonl を読む。"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))


def label_of(r):
    m = r["method"]
    if m == "numba" and r.get("threads") == "1":
        m = "numba(1thread)"
    elif m == "numba":
        m = "numba(all-core)"
    elif m == "numba_grid":
        m = "numba_grid(all-core)"
    elif m == "torch":
        m = f"torch({r.get('device') or 'auto'})"
    return m


def main():
    src = os.path.join(HERE, "results_clean.jsonl")
    if not os.path.exists(src):
        src = os.path.join(HERE, "results.jsonl")
    recs = [json.loads(l) for l in open(src)]
    # 同一 (method,threads,device) は最後の計測を採用
    latest = {}
    for r in recs:
        latest[(r["method"], r.get("threads", ""), r.get("device", ""))] = r
    rows = list(latest.values())
    rows.sort(key=lambda r: r.get("speedup", 1.0))

    labels = [label_of(r) for r in rows]
    speed = [r.get("speedup", 1.0) for r in rows]
    diffs = [r.get("max_abs_diff", 0.0) for r in rows]
    drmse = [abs(r.get("rmse_delta", 0.0)) for r in rows]

    def color_of(d, dr):
        if d < 1e-6:
            return "#2ca02c"          # 数値一致(bit/round-off)
        if dr < 0.05:
            return "#ff7f0e"          # CV同等(pooled RMSE 差 < 0.05ft)
        return "#d62728"              # CV乖離

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    colors = [color_of(d, dr) for d, dr in zip(diffs, drmse)]
    bars = ax1.barh(labels, speed, color=colors)
    ax1.axvline(1.0, color="k", ls="--", lw=1)
    ax1.set_xlabel("速度倍率 (vs 正準 exp011 numpy, 1スレッド)")
    ax1.set_title("exp160 PF 高速化バリアントの速度倍率\n"
                  "緑=数値一致 / 橙=CV同等(pooled RMSE差<0.05ft) / 赤=CV乖離")
    for b, s in zip(bars, speed):
        ax1.text(b.get_width() + 0.1, b.get_y() + b.get_height() / 2, f"{s:.2f}x", va="center")

    # 正当性 vs CV delta
    ax2.axis("off")
    cell = [["method", "速度", "max|diff|", "RMSE Δ", "RMSE"]]
    for r in sorted(rows, key=lambda r: -r.get("speedup", 1.0)):
        cell.append([label_of(r),
                     f"{r.get('speedup',1.0):.2f}x",
                     f"{r.get('max_abs_diff',0.0):.1e}",
                     f"{r.get('rmse_delta',0.0):+.4f}",
                     f"{r['rmse']:.4f}"])
    t = ax2.table(cellText=cell, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1, 1.8)
    for j in range(5):
        t[0, j].set_facecolor("#cccccc")
    ax2.set_title(f"正当性・CV(wells={rows[0]['wells']}, seeds={rows[0]['seeds']})")

    fig.tight_layout()
    out = os.path.join(HERE, "speedup_compare.png")
    fig.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()

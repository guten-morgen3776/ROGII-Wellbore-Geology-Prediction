"""
exp231 — 検証で見つけた **CUDASIM shared.array エイリアシング**を図示する。

numba の CUDASIM は `cuda.shared.array` の割当を「呼び出し元の**行番号**」でキーイングするため、
exp219/gpu の書き方(`pos = shared(...); rate = shared(...)` を `;` で同一行に並べる)だと
pos↔rate / w↔buf / pos2↔rate2 が **同じバッファを共有**し、PF が完全に壊れる
(粒子が clip 境界に張り付き、log_lik が正になる = 数学的に不可能)。
実 GPU では別々に確保されるので exp219 自体は正しい(LB 8.143 の実績)。
= 「exp219/exp230 の GPU カーネルは CUDASIM でローカル検証できない」という意味。

exp231 は宣言を 1 行ずつに割ることで(実 GPU では no-op)、CUDASIM 検証を可能にした。

  NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 EXP/exp008/.venv/bin/python EXP/exp231/make_fig_cudasim.py
"""
import os, sys
import numpy as np

assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", "NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 で実行"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, os.path.join(ROOT, "EXP", "exp219", "gpu"),
          os.path.join(ROOT, "EXP", "exp180"), os.path.join(ROOT, "EXP", "exp160")):
    sys.path.insert(0, p)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

import pf_gpu_engine231 as G231     # 修正版(1 行 1 宣言)
import pf_gpu_engine as G219        # vendor 元(同一行 `;` 宣言)
import pf_cuda as P180              # exp180(元から 1 行 1 宣言 = 正常)
from pf_common import prep_well, list_train_wells

NP, NS, PREC = 60, 4, "f32"
wid = next(w for w in list_train_wells()
           if (S := prep_well(w)) is not None and len(S["md_v"]) > NP)
S = prep_well(wid)
for k in ("md_v", "z_v", "gr_v"):
    S[k] = np.ascontiguousarray(S[k][:NP])
gg, vmin, step = G231._build_grid(S["tw_tvt"], S["tw_gr"])
S180 = dict(S); S180["gg"], S180["vmin"], S180["step"] = gg, vmin, step

run = lambda M: M["run_batched"]({wid: S}, [wid], n_seeds=NS, scales=(5.0,))[wid][5.0]
p180 = P180.run_ens_cuda(S180, n_seeds=NS, scale=5.0, prec=PREC, rng_seed=12345)
p231 = run(G231.build_momentum_engine("base", 1.0, PREC, 12345))
p219 = run(G219.build_momentum_engine("base", 1.0, PREC, 12345))

md = S["md_v"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

ax = axes[0]
ax.plot(md, p180, lw=2.4, color="#264653", label="exp180 pf_cuda(1行1宣言)= 正常")
ax.plot(md, p231, lw=1.4, ls="--", color="#e9c46a", label="exp231 vendor(1行1宣言に修正)= ビット一致")
ax.plot(md, p219, lw=2.0, color="#e76f51", label="exp219/gpu 原本(`;` 同一行)= CUDASIM で破綻")
ax.axhline(S["lo"], color="gray", ls=":", lw=1); ax.axhline(S["hi"], color="gray", ls=":", lw=1)
ax.text(md[0], S["lo"] + 8, "clip 下限 lo", fontsize=8, color="gray")
ax.text(md[0], S["hi"] - 22, "clip 上限 hi", fontsize=8, color="gray")
ax.set_xlabel("MD [ft]"); ax.set_ylabel("PF 予測 TVT [ft]")
ax.set_title(f"CUDASIM 上の PF 出力({wid}, 先頭{NP}点, {NS} seed)")
ax.legend(fontsize=8, loc="center right"); ax.grid(alpha=0.3)

ax = axes[1]
labels = ["exp231 修正版\nvs exp180", "exp219 原本\nvs exp180"]
vals = [float(np.max(np.abs(p231 - p180))), float(np.max(np.abs(p219 - p180)))]
bars = ax.bar(labels, vals, color=["#2a9d8f", "#e76f51"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.4g} ft",
            ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("max |Δ| vs exp180 [ft]")
ax.set_title("原因 = CUDASIM が shared.array を『行番号』でキーイング\n"
             "→ 同一行の pos/rate が同一バッファに(実 GPU では別々 = exp219 は正しい)")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
out = os.path.join(HERE, "fig_exp231_cudasim_aliasing.png")
fig.savefig(out, dpi=130)
print(f"saved {out}")
print(f"  exp231(修正) vs exp180 : max|Δ| = {vals[0]:.3e} ft  (ビット一致)")
print(f"  exp219(原本) vs exp180 : max|Δ| = {vals[1]:.3f} ft   (CUDASIM 破綻)")

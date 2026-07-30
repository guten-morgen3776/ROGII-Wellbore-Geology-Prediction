"""
exp273 — 公開 NB(LB 6.49)の #3「lik_pf の GR 尤度スケール gs ×1.3(GR を信じすぎない)」を GPU PF に移植し、
+ #2「大域 TVT bias β」を honest 773 CV 上で測る Kaggle ノート(exp273_gpu_pf_gs_beta_cv.ipynb)を生成する。

背景([EXP/exp272] で #1=二峰ヘッジは 773 CV −0.03 頭打ちと判明): 公開 6.49 の残りノブのうち honest で効きそうな本命が
  #3 = PF の GR 尤度を柔らかくする(gs を大きく)。[[exp098]]「良 prior 下で GR は害」の裏があり、PF 自体の品質変更。
  #2 = 予測全体を一様 β だけずらす。固定 52 井の public では最大レバーだが honest では過学習の筆頭。撤去が実利か?を測る。

本 NB(1 本完結・自己完結・exp272 と同型):
  [1] GPU preflight
  [2] 773 井を prep(1 回)→ base_gs を退避 → persistence=15.9099 検算
  [3] ★#3: GS_MULTS を掃引(各 mult で preps["gs"]*=mult して GPU PF を再走)→ base/combined の pooled RMSE 曲線
  [4] ★#2: 大域 β は pooled MSE が β の二次式なので **解析的**に最適化。
        MSE(β)=MSE(0)+2βμ+β², β*=−μ, R(β*)=√(R²−μ²)。μ=平均残差を各 gs で inline 算出 → β 掃引不要
  [5] おまけ: 各 gs に exp272 で確定した best hedge(combined: str1.0/cap5/mm.15)を重ねて #1+#3 の積み上げを見る
  [6] 図(gs 曲線 / β parabola / 積み上げ棒)+ CSV + 判定

  EXP/exp008/.venv/bin/python EXP/exp273/build_cv_nb.py     # 生成(numba 不要・ソース結合のみ)
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "exp273_gpu_pf_gs_beta_cv.ipynb")

ENGINE_SRC = open(os.path.join(HERE, "pf_gpu_engine273.py")).read()

# ---- pf_common(exp160): 自動探索を潰し COMP_DIR に集約(CLAUDE.md NB 運用ルール)----
_PFC = open(os.path.join(ROOT, "EXP", "exp160", "pf_common.py")).read()
_A = _PFC.index("def find_input_dir():")
_B = _PFC.index("def train_dir():")
PFCOMMON_SRC = _PFC[:_A] + (
    'def find_input_dir():\n'
    '    """★exp273: 自動探索を廃し、冒頭パス設定セルの COMP_DIR を返すだけにした(NB 運用ルール)。"""\n'
    '    return COMP_DIR\n\n\n'
) + _PFC[_B:]
PFCOMMON_SRC = "\n".join(l for l in PFCOMMON_SRC.splitlines()
                        if "__file__" not in l and not l.startswith(("_HERE =", "_ROOT ="))) + "\n"

assert "/kaggle/input/" not in PFCOMMON_SRC, "pf_common の探索候補が残っている"
assert "__file__" not in PFCOMMON_SRC and "_ROOT" not in PFCOMMON_SRC, "__file__/_ROOT が残っている"
assert "__file__" not in ENGINE_SRC, "engine に __file__ が残っている"
assert "cache=True" not in ENGINE_SRC, "NB 内の @njit(cache=True) は Kaggle で失敗する"


MD0 = r"""# exp273 — 公開 NB(LB 6.49)の #3「GR尤度 ×1.3」と #2「大域 TVT bias」を GPU PF で 773 井 honest CV 測定

[EXP/exp272](../exp272/README.md) で #1(PF seed-branch 二峰ヘッジ)は 773 CV **−0.03 頭打ち**(本物・頑健だが小)と判明。
公開 6.49 を作った残りノブのうち honest で効きそうな本命 2 つを、同じ GPU PF ハーネスで測る:

- **#3 `lik_pf` の GR 尤度スケール `gs` ×1.3(GR を信じすぎない)** ← ★本命。PF **自体**の品質変更。
  [[exp098]]「良 prior 下で GR は害」/ GR の非一意性([[exp090]] 赤雑音・[[exp122]] 谷非一意)の裏がある。
  gs を大きく=尤度を柔らかく=粒子重みが平坦化=GR より運動 prior を信頼。**gs は PF 内部で使われるので各倍率で PF を再走**。
- **#2 大域 TVT bias β**: 予測全体を一様 β だけずらす。固定 52 井の public では最大レバーだが honest では過学習筆頭。
  pooled MSE は β の二次式なので **解析的に最適化**(β*=−μ, μ=平均残差)。**撤去(dual −0.50 → top 0)が実利か過学習かを即断**。

## 🔌 アタッチが必要な外部データセット

| データセット | Kaggle 上の絶対パス | 要否 |
|---|---|---|
| **コンペデータ** | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須**(GPU PF の唯一の入力) |

- **外部モデル/行列は不要**。**Accelerator = GPU**。**提出ではなく CV 計測**(`submission.csv` は出さない)。
- gs=1.0 の点は exp272 の base=10.7778 / combined=10.6276 を**再現するはず**(同一エンジン・同一 seed)= 交差検算。

## 📤 出力(→ `/kaggle/working`)

| ファイル | 中身 |
|---|---|
| `exp273_gs_beta.csv` | gs 各点の base/combined pooled RMSE・平均残差 μ・β* ・bias 補正後・hedge 積み上げ後 |
| `fig_exp273_gs_beta.png` | gs 曲線 / β parabola / #1+#2+#3 積み上げ棒 |
"""


CELL_PATHS = r'''# ========================== 🗂️ パス設定(ここだけ直せば全て済む) ==========================
import os

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
OUT_DIR  = "/kaggle/working"

# ---- GPU PF 設定(exp272 と同一) ----
N_SEEDS  = 128
PREC     = "f32"
RNG_SEED = 12345
SCALES   = (3.0, 5.0, 8.0, 12.0)

# ---- ★#3: GR 尤度スケール gs の倍率(各倍率で PF を再走)。両方向に振って GR 信頼の最適点を見る ----
GS_MULTS = (0.70, 0.85, 1.00, 1.15, 1.30, 1.50, 2.00)     # 1.0=現行 / >1=GR柔らかく(公開NBは 1.3)

# ---- #2: 大域 TVT bias は解析的(β*=−μ)。参考に parabola 描画レンジだけ持つ ----
BETA_PLOT_RANGE = 2.0     # ±2ft の parabola を描く(掃引は解析式なので不要)

# ---- おまけ: exp272 で確定した combined 最良 hedge を各 gs に重ねて #1+#3 積み上げを見る ----
HEDGE_TEMP, HEDGE_STRENGTH, HEDGE_CAP = 5.0, 1.0, 5.0
HEDGE_SEP_LO, HEDGE_SEP_HI, HEDGE_MIN_MASS = 4.0, 40.0, 0.15

PERSISTENCE_REF = 15.9099   # exp001 公式 773 CV。集計健全性の検算(CLAUDE.md 鉄則)

print(("OK   " if os.path.exists(COMP_DIR) else "⚠ MISSING ") + COMP_DIR)
os.makedirs(OUT_DIR, exist_ok=True)
'''


CELL_PREFLIGHT = r'''# ===================== [1] GPU preflight(無ければ即停止) =====================
from numba import cuda
assert cuda.is_available(), "❌ CUDA が見えない。Accelerator=GPU にしてください(CPU では PF が別物 = exp186)"
_name = cuda.get_current_device().name
if isinstance(_name, bytes):
    _name = _name.decode()
print("CUDA OK:", _name)

import numba, numpy as np, pandas as pd
print("numba", numba.__version__, "| numpy", np.__version__)
'''


CELL_ENGINE = "# ===================== [2a] GPU PF エンジン(EXP/exp273/pf_gpu_engine273.py を埋め込み) =====================\n" \
              + ENGINE_SRC


CELL_PFCOMMON = (
    "# ============ [2b] prep_well 等(EXP/exp160/pf_common.py を埋め込み。探索は COMP_DIR に置換済) ============\n"
    + PFCOMMON_SRC
)


CELL_PREP = r'''# ===================== [2c] 773 井を prep(1 回)→ base_gs 退避 → persistence 検算 =====================
import time, glob
import numpy as np

TRAIN_DIR = os.path.join(COMP_DIR, "train")

wells_all = sorted(os.path.basename(p).split("__")[0]
                   for p in glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv")))
print(f"{len(wells_all)} 井を train ディレクトリで発見")

t0 = time.time()
preps = {}
for wid in wells_all:
    S = prep_well(wid, TRAIN_DIR)
    if S is None:
        continue
    hw, _tw = load_well(wid, TRAIN_DIR)
    ev = hw["TVT_input"].isna().values
    S.update(build_setup(hw, int(ev.sum()), hw["X"].values[ev], hw["Y"].values[ev]))
    preps[wid] = S
wells = [w for w in wells_all if w in preps]
BASE_GS = {w: float(preps[w]["gs"]) for w in wells}     # ★退避: 各 gs 掃引でこれ×mult に上書きする
TRUE = {w: np.asarray(preps[w]["true"], float) for w in wells}
PERS = {w: float(preps[w]["last_tvt"]) for w in wells}
print(f"prep done: {len(preps)} 井  base_gs 中央値={np.median(list(BASE_GS.values())):.1f}  ({time.time()-t0:.0f}s)")

def pooled_rmse_mu(pred_dict):
    """全井 eval 行の pooled RMSE と 平均残差 μ=mean(pred−true)。#2 の β*=−μ に使う。"""
    se = 0.0; sr = 0.0; n = 0
    for w in wells:
        t = TRUE[w]; p = np.asarray(pred_dict[w], float)
        m = np.isfinite(t) & np.isfinite(p)
        d = p[m] - t[m]
        se += float(np.sum(d * d)); sr += float(np.sum(d)); n += int(m.sum())
    return float(np.sqrt(se / n)), float(sr / n)

# ★CLAUDE.md 鉄則: flat persistence の pooled が exp001 の 15.9099 と一致するか
r_pers, _ = pooled_rmse_mu({w: np.full_like(TRUE[w], PERS[w]) for w in wells})
print(f"persistence pooled RMSE = {r_pers:.4f}  期待 {PERSISTENCE_REF}")
assert abs(r_pers - PERSISTENCE_REF) < 0.02, f"❌ 集計が公式 773 CV と不一致({r_pers:.4f}) = ハーネスバグ"
print("  → OK: 集計は公式 773 pooled RMSE と同一")
'''


CELL_HEDGE = r'''# ===================== [2d] hedge 関数(exp272 と同一。#1 を各 gs に重ねる用) =====================
import numpy as np

def branch_split(level, liks, temp):
    level = np.asarray(level, float); liks = np.asarray(liks, float)
    ln = liks - np.nanmax(liks); w = np.exp(ln / float(temp))
    valid = np.isfinite(level) & np.isfinite(w) & (w > 0)
    level = level[valid]; w = w[valid]; s = float(w.sum())
    if s <= 0 or len(level) < 4:
        return None
    w = w / s; order = np.argsort(level); x = level[order]; w = w[order]
    cw = np.cumsum(w); cx = np.cumsum(w * x); cx2 = np.cumsum(w * x * x)
    tot_w, tot_x, tot_x2 = float(cw[-1]), float(cx[-1]), float(cx2[-1]); best = None
    for cut in range(1, len(x)):
        wl = float(cw[cut - 1]); wr = tot_w - wl
        if wl < 0.05 or wr < 0.05:
            continue
        xl = float(cx[cut - 1]); xr = tot_x - xl
        ssel = float(cx2[cut - 1] - xl * xl / wl); sser = float(tot_x2 - cx2[cut - 1] - xr * xr / wr)
        score = max(0.0, ssel) + max(0.0, sser)
        if best is None or score < best[0]:
            best = (score, wl, wr, xl / wl, xr / wr)
    if best is None:
        return None
    _, mass_low, mass_high, center_low, center_high = best
    return dict(center_low=center_low, center_high=center_high,
                mass_low=mass_low, mass_high=mass_high, weighted_center=float(np.sum(w * x)))

def hedge_shift(bs, strength, cap, sep_lo, sep_hi, min_mass):
    if bs is None:
        return 0.0
    sep = abs(bs["center_high"] - bs["center_low"]); minor = min(bs["mass_low"], bs["mass_high"])
    if minor < min_mass or not (sep_lo <= sep <= sep_hi):
        return 0.0
    target = 0.5 * (bs["center_low"] + bs["center_high"])
    return float(np.clip(strength * (target - bs["weighted_center"]), -cap, cap))

def apply_best_hedge(pred_dict, src):
    """exp272 確定の combined 最良 op-point を pred_dict に適用。"""
    out = {}
    for w in wells:
        bs = branch_split(src[w]["seed_level"], src[w]["liks"], HEDGE_TEMP)
        out[w] = np.asarray(pred_dict[w], float) + hedge_shift(
            bs, HEDGE_STRENGTH, HEDGE_CAP, HEDGE_SEP_LO, HEDGE_SEP_HI, HEDGE_MIN_MASS)
    return out
'''


CELL_GS_SWEEP = r'''# ===================== [3] ★#3: gs 掃引(各 mult で PF 再走)=====================
import time
import numpy as np, pandas as pd

# エンジンは 1 回だけ build(=kernel compile)。gs 変更は preps を上書きして run_batched を再走するだけ。
E_base = build_momentum_engine("base", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
E_comb = build_momentum_engine("combined", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)

rows = []
for mult in GS_MULTS:
    t0 = time.time()
    for w in wells:
        preps[w]["gs"] = BASE_GS[w] * mult          # ★gs を上書き(PF の GR 尤度幅が変わる)
    B = E_base["run_batched"](preps, list(wells), n_seeds=N_SEEDS, scales=SCALES, with_branch=True)
    C = E_comb["run_batched"](preps, list(wells), n_seeds=N_SEEDS, scales=(5.0,), with_branch=True)
    base_pred = {w: B[w][8.0] for w in wells}
    comb_pred = {w: C[w][5.0] for w in wells}
    rb, mub = pooled_rmse_mu(base_pred)
    rc, muc = pooled_rmse_mu(comb_pred)
    # おまけ: combined に best hedge を重ねる(#1+#3)
    comb_hedged = apply_best_hedge(comb_pred, C)
    rch, much = pooled_rmse_mu(comb_hedged)
    rows.append(dict(gs_mult=mult, r_base=rb, mu_base=mub, r_comb=rc, mu_comb=muc,
                     r_comb_hedged=rch, mu_comb_hedged=much))
    print(f"gs×{mult:<4} | base {rb:.4f} (μ{mub:+.3f}) | comb {rc:.4f} (μ{muc:+.3f}) | comb+hedge {rch:.4f}  ({time.time()-t0:.0f}s)")

GS = pd.DataFrame(rows)
# gs=1.0 の交差検算(exp272: base 10.7778 / comb 10.6276)。1.0 は必須(全 report がこれを基準にする)。
assert np.isclose(GS.gs_mult, 1.0).any(), "GS_MULTS に 1.0 を必ず含めること(exp272 との交差検算 & 全 Δ の基準)"
_g1 = GS[np.isclose(GS.gs_mult, 1.0)].iloc[0]
print(f"\n[交差検算] gs×1.0: base={_g1.r_base:.4f} (exp272 10.7778) / comb={_g1.r_comb:.4f} (exp272 10.6276)")
'''


CELL_BETA = r'''# ===================== [4] ★#2: 大域 β は解析的(β*=−μ, R(β*)=√(R²−μ²))=====================
import numpy as np

# pooled MSE(β)=MSE(0)+2βμ+β² は β の二次式 → 予測を保持せずスカラー(R,μ)だけで最適化・parabola 描画できる。
GS["beta_star_base"] = -GS.mu_base
GS["beta_star_comb"] = -GS.mu_comb
GS["r_base_bias"]         = np.sqrt(np.clip(GS.r_base**2         - GS.mu_base**2,        0, None))
GS["r_comb_bias"]         = np.sqrt(np.clip(GS.r_comb**2         - GS.mu_comb**2,        0, None))
GS["r_comb_bias_hedged"]  = np.sqrt(np.clip(GS.r_comb_hedged**2  - GS.mu_comb_hedged**2, 0, None))

GS.to_csv(os.path.join(OUT_DIR, "exp273_gs_beta.csv"), index=False)
print("=== gs × (RMSE, μ=平均残差, β*=最適大域bias, +bias補正後) ===")
print(GS[["gs_mult","r_base","mu_base","beta_star_base","r_base_bias",
          "r_comb","mu_comb","beta_star_comb","r_comb_bias","r_comb_hedged","r_comb_bias_hedged"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nsaved exp273_gs_beta.csv")
'''


CELL_REPORT = r'''# ===================== [5] 図 + 判定 =====================
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib
except Exception:
    pass

g1 = GS[np.isclose(GS.gs_mult, 1.0)].iloc[0]
# 各軸の最良
best_gs_comb = GS.loc[GS.r_comb.idxmin()]
best_all_comb = GS.loc[GS.r_comb_bias_hedged.idxmin()]   # #1+#2+#3 全部乗せ

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

# panel 1: #3 gs 曲線
ax = axes[0]
ax.plot(GS.gs_mult, GS.r_base, "o-", label="PF base s8", color="#888")
ax.plot(GS.gs_mult, GS.r_comb, "s-", label="PF combined s5", color="#d1495b")
ax.axvline(1.0, color="k", ls=":", lw=1, label="gs×1.0 (現行)")
ax.axvline(1.3, color="green", ls="--", lw=1, label="公開NB gs×1.3")
ax.plot(best_gs_comb.gs_mult, best_gs_comb.r_comb, "*", ms=16, color="gold",
        markeredgecolor="k", label=f"comb 最良 gs×{best_gs_comb.gs_mult:g}")
ax.set_xlabel("gs 倍率 (大=GRを信じない)"); ax.set_ylabel("773 pooled RMSE [ft]")
ax.set_title("#3: GR尤度幅 gs の掃引"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# panel 2: #2 β parabola(combined, gs=1.0 と best gs)
ax = axes[1]
bb = np.linspace(-BETA_PLOT_RANGE, BETA_PLOT_RANGE, 121)
for gs_row, col, lab in [(g1, "#d1495b", "gs×1.0"), (best_gs_comb, "#2a9d8f", f"gs×{best_gs_comb.gs_mult:g}")]:
    R0, mu = gs_row.r_comb, gs_row.mu_comb
    curve = np.sqrt(np.clip(R0**2 + 2*bb*mu + bb**2, 0, None))
    ax.plot(bb, curve, "-", color=col, label=f"{lab}: β*={-mu:+.3f}, 利得={R0-np.sqrt(R0**2-mu**2):.4f}")
    ax.plot(-mu, np.sqrt(max(R0**2-mu**2,0)), "o", color=col)
ax.axvline(0, color="k", lw=1); ax.axvline(-0.5, color="orange", ls=":", lw=1.2, label="dual-track β=−0.5")
ax.set_xlabel("大域 bias β [ft]"); ax.set_ylabel("773 pooled RMSE [ft]")
ax.set_title("#2: 大域 TVT bias(combined, 解析)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# panel 3: 積み上げ(combined, 全部 gs=最良)
ax = axes[2]
labels = ["PF\n(gs×1.0)", f"+#3 gs\n(×{best_gs_comb.gs_mult:g})", "+#2 bias", "+#1 hedge"]
vals = [g1.r_comb, best_gs_comb.r_comb, best_gs_comb.r_comb_bias, best_gs_comb.r_comb_bias_hedged]
colors = ["#888", "#d1495b", "#e9c46a", "#2a9d8f"]
ax.bar(range(4), vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    if i > 0:
        ax.text(i, v, f"{v-vals[0]:+.4f}", ha="center", va="top", fontsize=8, color="white")
ax.set_ylim(min(vals)-0.05, max(vals)+0.03)
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("773 pooled RMSE [ft]"); ax.set_title("combined: #1+#2+#3 積み上げ")

fig.suptitle("exp273: 公開NB LB6.49 の #3(GR尤度×1.3)/#2(大域bias) を GPU PF で 773 honest CV", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_exp273_gs_beta.png"), dpi=130)
print("saved fig_exp273_gs_beta.png")

# ---- 判定 ----
d3 = best_gs_comb.r_comb - g1.r_comb                    # #3 単独の利得
d2 = best_gs_comb.r_comb - best_gs_comb.r_comb_bias     # #2(best gs 上での大域bias)利得
d_all = best_all_comb.r_comb_bias_hedged - g1.r_comb    # 全部乗せ
print(f"\n★#3 (gs): combined 最良 gs×{best_gs_comb.gs_mult:g} = {best_gs_comb.r_comb:.4f}  (Δ vs gs1.0 = {d3:+.4f} ft)")
_m13 = GS[np.isclose(GS.gs_mult, 1.3)]
print(f"   公開NB の gs×1.3 → {_m13.iloc[0].r_comb:.4f}" if len(_m13) else "   (gs×1.3 は GS_MULTS に無し)")
print(f"★#2 (bias): best gs 上の β*={best_gs_comb.beta_star_comb:+.3f}ft, 大域bias利得 = {d2:+.4f} ft "
      f"(|β*| が小 → dual の −0.5 は honest では過大)")
print(f"★全部乗せ(#1+#2+#3): {best_all_comb.r_comb_bias_hedged:.4f}  (Δ vs PF gs1.0 = {d_all:+.4f} ft)")
print(f"\n判定: #3 が {d3:+.4f}(#1 の −0.03 と比較)。負に大きいほど GR を緩めるのが honest 実レバー(exp098 の裏取り)")
'''


def nb(cells):
    out = []
    for kind, src in cells:
        if kind == "md":
            out.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True)))
        else:
            out.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                            source=src.splitlines(keepends=True)))
    return dict(cells=out, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.11"),
        accelerator="GPU"), nbformat=4, nbformat_minor=5)


def main():
    cells = [
        ("md", MD0),
        ("code", CELL_PATHS),
        ("code", CELL_PREFLIGHT),
        ("code", CELL_ENGINE),
        ("code", CELL_PFCOMMON),
        ("code", CELL_PREP),
        ("code", CELL_HEDGE),
        ("code", CELL_GS_SWEEP),
        ("code", CELL_BETA),
        ("code", CELL_REPORT),
    ]
    with open(OUT, "w") as f:
        json.dump(nb(cells), f, indent=1)

    code_cells = [src for kind, src in cells if kind == "code"]
    all_code = "\n".join(code_cells)
    assert "/kaggle/input/**" not in all_code and 'glob.glob("/kaggle' not in all_code, "パス自動探索は使わない"
    assert "find_input_dir()" not in CELL_GS_SWEEP, "gs 掃引はパスを COMP_DIR に集約"
    assert all_code.count('COMP_DIR = "/kaggle/input/competitions') == 1, "COMP_DIR は 1 セルに集約"
    assert "cache=True" not in all_code, "NB 内 njit の cache=True は Kaggle で失敗"
    for must in ('preps[w]["gs"] = BASE_GS[w] * mult', "with_branch=True", "pooled_rmse_mu",
                 "beta_star_comb", "apply_best_hedge", "PERSISTENCE_REF"):
        assert must in all_code, f"missing: {must}"
    print(f"[done] {OUT}  ({len(cells)} cells, {os.path.getsize(OUT)/1e3:.0f} KB)")
    print("  attach: コンペデータのみ / Accelerator=GPU / gs 掃引は PF を各点で再走(GPU {}回)".format(2))


if __name__ == "__main__":
    main()

"""
exp272 — 公開 NB(top-pf-config, LB 6.49)の #1「PF seed-branch 二峰ヘッジ」を
**GPU PF に移植**し、773 井 honest CV を測る Kaggle ノート(exp272_gpu_pf_hedge_cv.ipynb)を生成する。

機構(公開 NB top-pf-config-branch-conservative-visuals.ipynb CELL 61 + run_pf_lik_ensemble_scales の branch_stats):
  128 seed の PF について、各 seed の「評価ゾーン中央値 level」(=その seed が言う datum)を
  seed 尤度 softmax(温度 T) で重み付け、**重み付き 1 次元 2-クラスタ最小 SSE 分割**する。
  2 中心が sep∈[sep_lo,sep_hi]、少数側質量 ≥ min_mass のとき(=真の二峰=datum 分岐)、
  その井の評価行を **2 中心の中点方向へ shift=clip(strength·(mid−weighted), ±cap)** だけ一律に寄せる。
  → 多数派 branch が誤っている worst-tail 井の RMSE を、cap 付きで安く保険する。

本 NB(1 本完結・自己完結):
  [1] GPU preflight(CUDA 無しなら即停止。exp230 の教訓: 静かに劣化させない)
  [2] 773 井を prep → GPU PF base(scale 3/5/8/12) と combined(REF=1, scale 5) を with_branch で計算
      → per-seed の seed_level(評価ゾーン中央値)と liks を各井キャッシュ(GPU は 1 回だけ)
  [3] baseline pooled RMSE(+ persistence=15.9099 でハーネス健全性を検算 ★CLAUDE.md 鉄則)
  [4] ヘッジを pure-numpy で適用(GPU 再実行なしで掃引):
        - 公開 NB 既定値(T5 / strength .60 / cap 2 / sep[4,40] / min_mass .25)の headline
        - strength × cap の掃引ヒートマップ + min_mass/温度の感度
        - ★applied 井だけに絞った on-target 効果(773 プールで薄まる前の生の効き)
      → 表・図・CSV

  EXP/exp008/.venv/bin/python EXP/exp272/build_cv_nb.py     # 生成(numba 不要・ソース結合のみ)
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "exp272_gpu_pf_hedge_cv.ipynb")

ENGINE_SRC = open(os.path.join(HERE, "pf_gpu_engine272.py")).read()

# ---- pf_common(exp160): 自動探索を潰し COMP_DIR に集約(CLAUDE.md NB 運用ルール)----
_PFC = open(os.path.join(ROOT, "EXP", "exp160", "pf_common.py")).read()
_A = _PFC.index("def find_input_dir():")
_B = _PFC.index("def train_dir():")
PFCOMMON_SRC = _PFC[:_A] + (
    'def find_input_dir():\n'
    '    """★exp272: 自動探索を廃し、冒頭パス設定セルの COMP_DIR を返すだけにした(NB 運用ルール)。"""\n'
    '    return COMP_DIR\n\n\n'
) + _PFC[_B:]
# `__file__` を使う行(_HERE/_ROOT)は NB セルに無いので NameError → 除去(上の置換で dead code)
PFCOMMON_SRC = "\n".join(l for l in PFCOMMON_SRC.splitlines()
                        if "__file__" not in l and not l.startswith(("_HERE =", "_ROOT ="))) + "\n"

assert "/kaggle/input/" not in PFCOMMON_SRC, "pf_common の探索候補が残っている"
assert "__file__" not in PFCOMMON_SRC and "_ROOT" not in PFCOMMON_SRC, "__file__/_ROOT が残っている"
assert "__file__" not in ENGINE_SRC, "engine に __file__ が残っている"
assert "cache=True" not in ENGINE_SRC, "NB 内の @njit(cache=True) は Kaggle で失敗する"


MD0 = r"""# exp272 — 公開 NB(LB 6.49)の「PF seed-branch 二峰ヘッジ」を **GPU PF** に移植して 773 井 honest CV を測る

公開 NB `top-pf-config-branch-conservative-visuals.ipynb`(LB **6.49**)が、直前世代の同一エンジン NB(LB ~7.0)から
上げた要因の 1 つ =「**PF seed-branch 二峰ヘッジ**」を、こちらの **GPU PF**(exp180/219 カーネル継承 = exp231 vendor)に
移植し、**773 井 honest pooled RMSE** で効くかを測る。

**機構**(公開 NB CELL 61 + `run_pf_lik_ensemble_scales` の `branch_stats`):
128 seed の各 seed の「評価ゾーン中央値 level」(その seed が言う datum)を seed 尤度 softmax(温度 T)で重み付けし、
**重み付き 1 次元 2-クラスタ最小 SSE 分割**。2 中心が `sep∈[sep_lo,sep_hi]` かつ少数側質量 `≥ min_mass` のとき、
その井の評価行を **中点方向へ `shift=clip(strength·(mid−weighted), ±cap)`** だけ一律に寄せる。
多数派 branch が誤る worst-tail 井(seed 発散=datum 分岐)の RMSE を、cap 付きで**安く保険**する狙い。

**判定軸**: PF standalone の pooled RMSE が **有意に下がれば効いている**(worst-tail 狙いなので 773 全体では薄まる →
`applied` 井に絞った on-target 効果も併記)。悪化/wash なら、公開 NB の 6.49 は二峰ヘッジではなく他ノブ(大域 bias 撤去 /
w_s / 次数 / ×1.3 倍率)由来と判断できる。二峰"平均"の全振りは [[exp121]] で NO-GO 済 → 本 NB は cap 付き部分ヘッジで再検証。

## 🔌 アタッチが必要な外部データセット

| データセット | Kaggle 上の絶対パス | 要否 |
|---|---|---|
| **コンペデータ** | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須**(GPU PF の唯一の入力 = hz/typewell CSV) |

- **外部モデル/行列は一切不要**(prep_well が train CSV から直接 773 井を復元、`true` で RMSE を自前算出)。
- **Accelerator = GPU**(T4/P100)。**GPU 無しなら [1] で即停止**(CPU では PF が別物 = [[exp186]])。
- 出力名は `submission.csv` **ではない**(これは CV 計測 NB。提出はしない)。

## 📤 出力(→ `/kaggle/working`)

| ファイル | 中身 |
|---|---|
| `exp272_hedge_results.csv` | baseline / headline / 掃引の pooled RMSE 一覧 |
| `exp272_perwell_hedge.csv` | 井別の branch 統計(sep, minor mass, shift, reason, ΔSSE) |
| `fig_exp272_hedge_cv.png` | strength×cap ヒートマップ + 感度 + on-target 効果 |
"""


CELL_PATHS = r'''# ========================== 🗂️ パス設定(ここだけ直せば全て済む) ==========================
import os

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
OUT_DIR  = "/kaggle/working"

# ---- GPU PF 設定: exp231/exp170 と同一意味論(CPU numba PF の GPU 対応物) ----
N_SEEDS  = 128            # SeedSequence(12345) 128 seed の GPU 対応物
PREC     = "f32"          # exp180/219/230 の deploy 設定(T4 で f64 は ~30x 遅い)
RNG_SEED = 12345
SCALES   = (3.0, 5.0, 8.0, 12.0)     # likpf 多スケール(5.0=base)。公開 NB の tvt_pf は scale 8

# ---- ヘッジ既定値(公開 NB top-pf-config CELL 61 と同値)----
BRANCH_TEMP    = 5.0      # seed 尤度 softmax の温度(公開 NB: liks_n/5.0)
HEDGE_STRENGTH = 0.60     # 中点への寄せ強度(_BH_STRENGTH)
HEDGE_CAP      = 2.00     # shift のハード cap [ft](_BH_CAP)
HEDGE_SEP_LO   = 4.00     # 2 中心分離の下限 [ft](_BH_SEP_LOW)
HEDGE_SEP_HI   = 40.00    # 2 中心分離の上限 [ft](_BH_SEP_HIGH)
HEDGE_MIN_MASS = 0.25     # 少数側クラスタ質量の下限(_BH_MIN_MASS)

# 掃引グリッド(pure-numpy。GPU 再実行不要)
SWEEP_STRENGTH = (0.30, 0.60, 1.00)
SWEEP_CAP      = (1.0, 2.0, 3.0, 5.0)
SWEEP_MIN_MASS = (0.15, 0.25, 0.35)
SWEEP_TEMP     = (5.0, 8.0)

PERSISTENCE_REF = 15.9099   # exp001 公式 773 CV。集計が一致するかの検算(CLAUDE.md 鉄則)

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


CELL_ENGINE = "# ===================== [2a] GPU PF エンジン(EXP/exp272/pf_gpu_engine272.py を埋め込み) =====================\n" \
              + ENGINE_SRC


CELL_PFCOMMON = (
    "# ============ [2b] prep_well 等(EXP/exp160/pf_common.py を埋め込み。探索は COMP_DIR に置換済) ============\n"
    + PFCOMMON_SRC
)


CELL_PF = r'''# ===================== [2c] 773 井を prep → GPU PF(base + combined, with_branch) =====================
import time, glob
import numpy as np

TRAIN_DIR = os.path.join(COMP_DIR, "train")

# ---- 井の発見(train CSV から。行列アタッチ不要) ----
wells_all = sorted(os.path.basename(p).split("__")[0]
                   for p in glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv")))
print(f"{len(wells_all)} 井を train ディレクトリで発見")

# ---- prep(+ combined 用の自ビルド参照 build_setup) ----
t0 = time.time()
preps = {}
for wid in wells_all:
    S = prep_well(wid, TRAIN_DIR)
    if S is None:                      # eval 空 / known<5 は対象外(公式 773 集合にも入らない)
        continue
    hw, _tw = load_well(wid, TRAIN_DIR)
    ev = hw["TVT_input"].isna().values
    S.update(build_setup(hw, int(ev.sum()), hw["X"].values[ev], hw["Y"].values[ev]))
    preps[wid] = S
wells = [w for w in wells_all if w in preps]
n_build = sum(preps[w].get("has_build", False) for w in wells)
print(f"prep done: {len(preps)} 井 (has_build={n_build})  ({time.time()-t0:.0f}s)")

# ---- GPU PF: base(4 scale) と combined(REF=1, scale 5)。with_branch で per-seed 統計を得る ----
t0 = time.time()
E_base = build_momentum_engine("base", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
B = E_base["run_batched"](preps, list(wells), n_seeds=N_SEEDS, scales=SCALES, with_branch=True)
print(f"GPU PF base done ({time.time()-t0:.0f}s)")

t0 = time.time()
E_comb = build_momentum_engine("combined", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
C = E_comb["run_batched"](preps, list(wells), n_seeds=N_SEEDS, scales=(5.0,), with_branch=True)
print(f"GPU PF combined done ({time.time()-t0:.0f}s)")

# ---- 井別の真値 / persistence / base 予測を確定(RMSE はすべてこの eval 行で算出) ----
TRUE = {w: np.asarray(preps[w]["true"], float) for w in wells}          # eval ゾーンの真 TVT
PERS = {w: float(preps[w]["last_tvt"]) for w in wells}                   # persistence(= last known TVT)
BASE_PRED = {w: np.asarray(B[w][8.0], float) for w in wells}            # 公開 NB の tvt_pf = pf_scale_8
COMB_PRED = {w: np.asarray(C[w][5.0], float) for w in wells}            # 配備される強 PF = pf_combined
N_EVAL = {w: int(np.isfinite(TRUE[w]).sum()) for w in wells}
print(f"評価点合計 = {sum(N_EVAL.values()):,} pts / {len(wells)} 井")
'''


CELL_BASELINE = r'''# ===================== [3] baseline pooled RMSE + ハーネス健全性検算 =====================
import numpy as np

def pooled_rmse(pred_dict):
    """全井の eval 行をプールした RMSE(=公式指標と同一集計)。"""
    num = 0.0; n = 0
    for w in wells:
        t = TRUE[w]; p = np.asarray(pred_dict[w], float)
        m = np.isfinite(t) & np.isfinite(p)
        num += float(np.sum((p[m] - t[m]) ** 2)); n += int(m.sum())
    return float(np.sqrt(num / n)), n

# ★CLAUDE.md 鉄則: flat persistence の pooled が exp001 の 15.9099 と一致 → 集計が公式 773 CV と同一の確証
pers_pred = {w: np.full_like(TRUE[w], PERS[w]) for w in wells}
r_pers, npts = pooled_rmse(pers_pred)
print(f"persistence pooled RMSE = {r_pers:.4f}  ({npts:,} pts)   期待 {PERSISTENCE_REF}")
assert abs(r_pers - PERSISTENCE_REF) < 0.02, \
    f"❌ 集計が公式 773 CV と不一致({r_pers:.4f} != {PERSISTENCE_REF}) = ハーネスバグ"
print("  → OK: 集計は公式 773 pooled RMSE と同一")

R_BASE, _ = pooled_rmse(BASE_PRED)
R_COMB, _ = pooled_rmse(COMB_PRED)
print(f"\nPF base   scale 8  pooled RMSE = {R_BASE:.4f}")
print(f"PF combined  s5    pooled RMSE = {R_COMB:.4f}   ← 配備される強 PF(pf_combined_d)")
'''


CELL_HEDGE = r'''# ===================== [4a] seed-branch 二峰ヘッジ(pure numpy, 公開 NB 忠実移植) =====================
import numpy as np

def branch_split(level, liks, temp):
    """公開 NB run_pf_lik_ensemble_scales の branch_stats を移植。
    level:(Sd,) 各 seed の評価ゾーン中央値 datum / liks:(Sd,) log-lik / temp: softmax 温度。
    返り: dict(center_low, center_high, mass_low, mass_high, weighted_center) か None。"""
    level = np.asarray(level, float); liks = np.asarray(liks, float)
    ln = liks - np.nanmax(liks)
    w = np.exp(ln / float(temp))
    valid = np.isfinite(level) & np.isfinite(w) & (w > 0)
    level = level[valid]; w = w[valid]
    s = float(w.sum())
    if s <= 0 or len(level) < 4:
        return None
    w = w / s
    order = np.argsort(level)
    x = level[order]; w = w[order]
    cw = np.cumsum(w); cx = np.cumsum(w * x); cx2 = np.cumsum(w * x * x)
    tot_w, tot_x, tot_x2 = float(cw[-1]), float(cx[-1]), float(cx2[-1])
    best = None
    for cut in range(1, len(x)):                       # 重み付き 1 次元 2-means(全カット走査=大域最適)
        wl = float(cw[cut - 1]); wr = tot_w - wl
        if wl < 0.05 or wr < 0.05:
            continue
        xl = float(cx[cut - 1]); xr = tot_x - xl
        ssel = float(cx2[cut - 1] - xl * xl / wl)
        sser = float(tot_x2 - cx2[cut - 1] - xr * xr / wr)
        score = max(0.0, ssel) + max(0.0, sser)
        if best is None or score < best[0]:
            best = (score, wl, wr, xl / wl, xr / wr)
    if best is None:
        return None
    _, mass_low, mass_high, center_low, center_high = best
    return dict(center_low=center_low, center_high=center_high,
                mass_low=mass_low, mass_high=mass_high,
                weighted_center=float(np.sum(w * x)))

def hedge_shift(bs, strength, cap, sep_lo, sep_hi, min_mass):
    """branch 統計 → 中点方向 shift(公開 NB CELL 61)。返り (shift, reason)。"""
    if bs is None:
        return 0.0, "no_split"
    sep = abs(bs["center_high"] - bs["center_low"])
    minor = min(bs["mass_low"], bs["mass_high"])
    if minor < min_mass:
        return 0.0, "skip_minor_mass"
    if not (sep_lo <= sep <= sep_hi):
        return 0.0, "skip_separation"
    target = 0.5 * (bs["center_low"] + bs["center_high"])
    return float(np.clip(strength * (target - bs["weighted_center"]), -cap, cap)), "applied"

def compute_shifts(src, temp, strength, cap, sep_lo, sep_hi, min_mass):
    """src(=B or C, seed_level/liks 保持)から井別 shift と reason を作る。"""
    shifts = {}; reasons = {}
    for w in wells:
        bs = branch_split(src[w]["seed_level"], src[w]["liks"], temp)
        sh, rs = hedge_shift(bs, strength, cap, sep_lo, sep_hi, min_mass)
        shifts[w] = sh; reasons[w] = rs
    return shifts, reasons

def apply_shifts(pred_dict, shifts):
    return {w: np.asarray(pred_dict[w], float) + shifts[w] for w in wells}

# ---- headline: 公開 NB 既定値をそのまま適用 ----
def run_headline(tag, pred_dict, src, r_base):
    sh, rs = compute_shifts(src, BRANCH_TEMP, HEDGE_STRENGTH, HEDGE_CAP,
                            HEDGE_SEP_LO, HEDGE_SEP_HI, HEDGE_MIN_MASS)
    hedged = apply_shifts(pred_dict, sh)
    r_h, _ = pooled_rmse(hedged)
    applied = [w for w in wells if rs[w] == "applied"]
    # on-target: applied 井だけに絞った pooled RMSE(773 で薄まる前の生の効き)
    def pooled_sub(pdict, wl):
        num = 0.0; n = 0
        for w in wl:
            t = TRUE[w]; p = np.asarray(pdict[w], float); m = np.isfinite(t) & np.isfinite(p)
            num += float(np.sum((p[m]-t[m])**2)); n += int(m.sum())
        return float(np.sqrt(num/max(n,1))), n
    ot_b, ot_n = pooled_sub(pred_dict, applied)
    ot_h, _    = pooled_sub(hedged, applied)
    mean_sh = float(np.mean([abs(sh[w]) for w in applied])) if applied else 0.0
    print(f"\n=== {tag} (T{BRANCH_TEMP}/str{HEDGE_STRENGTH}/cap{HEDGE_CAP}/sep[{HEDGE_SEP_LO},{HEDGE_SEP_HI}]/mass{HEDGE_MIN_MASS}) ===")
    print(f"  pooled RMSE: {r_base:.4f} → {r_h:.4f}  (Δ={r_h-r_base:+.4f} ft)")
    print(f"  applied 井 = {len(applied)}/{len(wells)}  平均|shift|={mean_sh:.3f} ft  (対象 {ot_n:,} pts)")
    print(f"  on-target(applied 井のみ): {ot_b:.4f} → {ot_h:.4f}  (Δ={ot_h-ot_b:+.4f} ft) ← 生の効き")
    return dict(tag=tag, r_base=r_base, r_hedged=r_h, delta=r_h-r_base,
                n_applied=len(applied), mean_shift=mean_sh,
                ontarget_base=ot_b, ontarget_hedged=ot_h, ontarget_delta=ot_h-ot_b,
                shifts=sh, reasons=rs)

HL_BASE = run_headline("PF base scale8",  BASE_PRED, B, R_BASE)
HL_COMB = run_headline("PF combined s5",  COMB_PRED, C, R_COMB)

# ---- 井別レポート CSV(combined を主として) ----
rows = []
for w in wells:
    bs = branch_split(C[w]["seed_level"], C[w]["liks"], BRANCH_TEMP)
    sep = abs(bs["center_high"]-bs["center_low"]) if bs else np.nan
    minor = min(bs["mass_low"], bs["mass_high"]) if bs else np.nan
    sh = HL_COMB["shifts"][w]; rs = HL_COMB["reasons"][w]
    t = TRUE[w]; p0 = COMB_PRED[w]; p1 = p0 + sh; m = np.isfinite(t)
    sse0 = float(np.sum((p0[m]-t[m])**2)); sse1 = float(np.sum((p1[m]-t[m])**2))
    rows.append(dict(well=w, n_eval=N_EVAL[w], sep=sep, minor_mass=minor,
                     weighted_center=(bs["weighted_center"] if bs else np.nan),
                     shift=sh, reason=rs, sse_base=sse0, sse_hedged=sse1, dsse=sse1-sse0))
PERWELL = pd.DataFrame(rows).sort_values("dsse")
PERWELL.to_csv(os.path.join(OUT_DIR, "exp272_perwell_hedge.csv"), index=False)
_ap = PERWELL[PERWELL.reason == "applied"]
print(f"\n井別レポート: applied={len(_ap)} 井  ΔSSE合計={_ap.dsse.sum():+.1f}  "
      f"(改善={int((_ap.dsse<0).sum())} / 悪化={int((_ap.dsse>0).sum())})")
print("saved exp272_perwell_hedge.csv")
'''


CELL_SWEEP = r'''# ===================== [4b] 掃引 + 図 =====================
import numpy as np, itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # Kaggle(py3.11)では利用可。無ければ英語ラベルで継続
except Exception:
    pass

def sweep_rmse(pred_dict, src, temp, strength, cap, sep_lo, sep_hi, min_mass):
    sh, rs = compute_shifts(src, temp, strength, cap, sep_lo, sep_hi, min_mass)
    r_h, _ = pooled_rmse(apply_shifts(pred_dict, sh))
    n_ap = sum(1 for w in wells if rs[w] == "applied")
    return r_h, n_ap

# ---- strength × cap ヒートマップ(sep[4,40], mass .25, T5 固定) ----
def grid(pred_dict, src, r_base):
    Z = np.zeros((len(SWEEP_STRENGTH), len(SWEEP_CAP)))
    for i, st in enumerate(SWEEP_STRENGTH):
        for j, cp in enumerate(SWEEP_CAP):
            r_h, _ = sweep_rmse(pred_dict, src, BRANCH_TEMP, st, cp,
                                HEDGE_SEP_LO, HEDGE_SEP_HI, HEDGE_MIN_MASS)
            Z[i, j] = r_h - r_base
    return Z

GB = grid(BASE_PRED, B, R_BASE)
GC = grid(COMB_PRED, C, R_COMB)

SWEEP_ROWS = []
for name, pred_dict, src, r_base in [("base_s8", BASE_PRED, B, R_BASE), ("combined_s5", COMB_PRED, C, R_COMB)]:
    for st in SWEEP_STRENGTH:
        for cp in SWEEP_CAP:
            r_h, n_ap = sweep_rmse(pred_dict, src, BRANCH_TEMP, st, cp,
                                   HEDGE_SEP_LO, HEDGE_SEP_HI, HEDGE_MIN_MASS)
            SWEEP_ROWS.append(dict(arm=name, kind="strength_cap", temp=BRANCH_TEMP,
                                   strength=st, cap=cp, min_mass=HEDGE_MIN_MASS,
                                   r_base=r_base, r_hedged=r_h, delta=r_h - r_base, n_applied=n_ap))
    # min_mass 感度(str.6/cap2/T5)
    for mm in SWEEP_MIN_MASS:
        r_h, n_ap = sweep_rmse(pred_dict, src, BRANCH_TEMP, HEDGE_STRENGTH, HEDGE_CAP,
                               HEDGE_SEP_LO, HEDGE_SEP_HI, mm)
        SWEEP_ROWS.append(dict(arm=name, kind="min_mass", temp=BRANCH_TEMP,
                               strength=HEDGE_STRENGTH, cap=HEDGE_CAP, min_mass=mm,
                               r_base=r_base, r_hedged=r_h, delta=r_h - r_base, n_applied=n_ap))
    # 温度感度(str.6/cap2/mass.25)
    for tp in SWEEP_TEMP:
        r_h, n_ap = sweep_rmse(pred_dict, src, tp, HEDGE_STRENGTH, HEDGE_CAP,
                               HEDGE_SEP_LO, HEDGE_SEP_HI, HEDGE_MIN_MASS)
        SWEEP_ROWS.append(dict(arm=name, kind="temp", temp=tp,
                               strength=HEDGE_STRENGTH, cap=HEDGE_CAP, min_mass=HEDGE_MIN_MASS,
                               r_base=r_base, r_hedged=r_h, delta=r_h - r_base, n_applied=n_ap))
SWEEP = pd.DataFrame(SWEEP_ROWS)

# 全結果 CSV
summary = pd.DataFrame([
    dict(arm="base_s8", r_base=R_BASE, r_headline=HL_BASE["r_hedged"], delta=HL_BASE["delta"],
         n_applied=HL_BASE["n_applied"], ontarget_delta=HL_BASE["ontarget_delta"]),
    dict(arm="combined_s5", r_base=R_COMB, r_headline=HL_COMB["r_hedged"], delta=HL_COMB["delta"],
         n_applied=HL_COMB["n_applied"], ontarget_delta=HL_COMB["ontarget_delta"]),
])
summary.to_csv(os.path.join(OUT_DIR, "exp272_hedge_results.csv"), index=False)
SWEEP.to_csv(os.path.join(OUT_DIR, "exp272_sweep.csv"), index=False)
print("=== headline ===")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---- 図: ヒートマップ×2 + 感度 + on-target ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, Z, title, r_base in [(axes[0, 0], GB, "PF base s8", R_BASE),
                             (axes[0, 1], GC, "PF combined s5", R_COMB)]:
    im = ax.imshow(Z, cmap="RdYlGn_r", aspect="auto",
                   vmin=-abs(Z).max()-1e-9, vmax=abs(Z).max()+1e-9)
    ax.set_xticks(range(len(SWEEP_CAP))); ax.set_xticklabels([f"{c:g}" for c in SWEEP_CAP])
    ax.set_yticks(range(len(SWEEP_STRENGTH))); ax.set_yticklabels([f"{s:g}" for s in SWEEP_STRENGTH])
    ax.set_xlabel("cap [ft]"); ax.set_ylabel("strength")
    ax.set_title(f"{title}: Δ pooled RMSE (base={r_base:.4f})  緑=改善")
    for i in range(len(SWEEP_STRENGTH)):
        for j in range(len(SWEEP_CAP)):
            ax.text(j, i, f"{Z[i,j]:+.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)

# 感度(min_mass / temp)
ax = axes[1, 0]
for arm, mk in [("base_s8", "o"), ("combined_s5", "s")]:
    d = SWEEP[(SWEEP.arm == arm) & (SWEEP.kind == "min_mass")].sort_values("min_mass")
    ax.plot(d.min_mass, d.delta, mk + "-", label=arm)
ax.axhline(0, color="k", lw=1); ax.set_xlabel("min_mass"); ax.set_ylabel("Δ pooled RMSE [ft]")
ax.set_title("min_mass 感度 (str.6/cap2/T5)"); ax.legend(); ax.grid(alpha=0.3)

# on-target(applied 井のみ)vs 全体
ax = axes[1, 1]
labels = ["base_s8", "combined_s5"]
alld = [HL_BASE["delta"], HL_COMB["delta"]]
otd  = [HL_BASE["ontarget_delta"], HL_COMB["ontarget_delta"]]
xx = np.arange(2); wb = 0.35
ax.bar(xx - wb/2, alld, wb, label="773 全体 Δ", color="#888")
ax.bar(xx + wb/2, otd, wb, label="applied 井のみ Δ", color="#d1495b")
for k, v in enumerate(alld): ax.text(xx[k]-wb/2, v, f"{v:+.3f}", ha="center", va="bottom" if v>=0 else "top", fontsize=8)
for k, v in enumerate(otd): ax.text(xx[k]+wb/2, v, f"{v:+.3f}", ha="center", va="bottom" if v>=0 else "top", fontsize=8)
ax.axhline(0, color="k", lw=1); ax.set_xticks(xx); ax.set_xticklabels(labels)
ax.set_ylabel("Δ pooled RMSE [ft]  (負=改善)"); ax.set_title("headline: 全体 vs on-target"); ax.legend()

fig.suptitle("exp272: PF seed-branch 二峰ヘッジ(公開NB LB6.49 #1)を GPU PF に移植 / 773 井 honest CV", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_exp272_hedge_cv.png"), dpi=130)
print("\nsaved fig_exp272_hedge_cv.png / exp272_hedge_results.csv / exp272_sweep.csv")

# ---- 判定 ----
best = summary.loc[summary.delta.idxmin()]
print(f"\n★判定: 最良アーム={best.arm}  Δ={best.delta:+.4f} ft  (on-target Δ={best.ontarget_delta:+.4f})")
print("   Δ が有意に負 → 二峰ヘッジは GPU PF でも効く(公開 NB 6.49 の一因)")
print("   wash/悪化    → 6.49 は他ノブ由来。ただし on-target Δ<0 なら機構は機能=適用条件の調整余地")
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
        ("code", CELL_PF),
        ("code", CELL_BASELINE),
        ("code", CELL_HEDGE),
        ("code", CELL_SWEEP),
    ]
    with open(OUT, "w") as f:
        json.dump(nb(cells), f, indent=1)

    # --- 生成物の自己検査(raw セル文字列で検査。JSON エスケープを避ける) ---
    code_cells = [src for kind, src in cells if kind == "code"]
    all_code = "\n".join(code_cells)
    txt = json.dumps(nb(cells))
    # パス自動探索の禁止(CLAUDE.md): /kaggle/input を横断 glob するアンチパターンが無いこと。
    # COMP_DIR/train 配下の *__horizontal_well.csv を列挙する glob は正当(探索ではなく列挙)。
    assert "/kaggle/input/**" not in all_code and 'glob.glob("/kaggle' not in all_code, "パス自動探索は使わない"
    assert "find_input_dir()" not in CELL_PF, "CELL_PF はパスを COMP_DIR に集約(find_input_dir を呼ばない)"
    assert all_code.count('COMP_DIR = "/kaggle/input/competitions') == 1, "COMP_DIR は 1 セルに集約"
    # cuda.jit は cache 無関係だが、埋め込み pf_common/engine に njit(cache=True) が無いこと
    assert "cache=True" not in all_code, "NB 内 njit の cache=True は Kaggle で失敗"
    for must in ("COMP_DIR", "with_branch=True", "branch_split", "hedge_shift",
                 "PERSISTENCE_REF", "pooled_rmse", "build_momentum_engine"):
        assert must in txt, f"missing: {must}"
    print(f"[done] {OUT}  ({len(cells)} cells, {os.path.getsize(OUT)/1e3:.0f} KB)")
    print("  attach: コンペデータのみ / Accelerator=GPU / 出力は CV 計測(submission ではない)")


if __name__ == "__main__":
    main()

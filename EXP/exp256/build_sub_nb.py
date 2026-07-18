"""exp256: 救済 WARP standalone 提出 NB を生成する。

構成 = exp207 WARP(hidden 井)× exp233 M2 の選択的救済:
  可視井  : 物理 tvt_from_contacts(exp207 と同一)
  隠し井  : WARP 5-fold アンサンブル → train 由来の絶対閾値 3信号ANDゲート発火時のみ
            soft capped で M2 に寄せる  p = WARP + clip(0.7·(M2−WARP), ±15)

M2 の定義/場フィット(cell2/cell3)は exp233 の submission_exp233_m2.ipynb から
**そのまま流用**して bit 一致を保証(κ・ドナー距離が exp256 の gen_m2_oof と同一)。
ゲート閾値は 773 train OOF から算出した絶対値をハードコード(leak-free)。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# --- exp233 M2 提出 NB から cell2(モデル定義)/ cell3(場・κフィット)を流用 ---
m2nb = json.load(open(ROOT / "EXP/exp233/submission_exp233_m2.ipynb"))
CELL_M2_DEFS = "".join(m2nb["cells"][2]["source"])
CELL_M2_FIT = "".join(m2nb["cells"][3]["source"])

# train 773 OOF から算出した絶対ゲート閾値([[exp256]] finalize と一致)
T_STD, T_DONOR, T_DIS = 7.699820, 854.585800, 7.717884
A_BLEND, CAP = 0.7, 15.0

CELL0_MD = """# exp256 — 救済 WARP standalone 提出

純GR WARP(exp207 raw)を **exp233 M2(幾何 kriging)で選択的救済**した standalone 提出。
- 可視井 = 物理(tvt_from_contacts) / 隠し井 = **WARP 5-fold アンサンブル**
- 隠し井のうち **3信号 AND ゲート**(train 由来の絶対閾値)が発火した井だけ、
  `p = WARP + clip(0.7·(M2−WARP), ±15)` で M2 に寄せる(発火 ≒ WARP 崩壊 かつ M2 が信頼できる井)。
- 非発火の隠し井は純 WARP(= public の favorable draw を壊さない)。
- honest 773 CV: WARP 11.3089 → 救済 10.9031(Δ−0.406, P=1.000)。露出は train で 41/773 井(5.3%)。

## アタッチが必要な外部データセット
| 種別 | Kaggle 上の絶対パス | 必須 | 中身 |
|---|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction/` | **必須** | train/ test/ sample_submission.csv |
| WARP 重み | `/kaggle/input/exp207-warp/` | **必須** | `deploy_warp.py` + `warp_raw_bundle.pt` |

- Accelerator: **GPU 推奨**(WARP forward, 無くても CPU 可)。M2 は追加データ不要(train から場を都度フィット)。
- 出力: `/kaggle/working/submission.csv`
"""

CELL1_PATHS = f'''# ============================================================================
#  🗂️ パス設定 — ★変更が必要なのはこのセルだけ★
# ============================================================================
import os

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"   # コンペデータ
WARP_DIR = "/kaggle/input/exp207-warp"                                       # deploy_warp.py + warp_raw_bundle.pt
OUT_PATH = "/kaggle/working/submission.csv"                                  # 提出ファイル

# --- 救済ゲート(773 train OOF 由来の絶対閾値, leak-free。exp256 finalize と一致)---
T_STD, T_DONOR, T_DIS = {T_STD!r}, {T_DONOR!r}, {T_DIS!r}   # warp_pred_std / donor_med / disagree
A_BLEND, CAP = {A_BLEND!r}, {CAP!r}                          # soft capped: WARP + clip(A*(M2-WARP), ±CAP)

# ローカル実行時のフォールバック(Kaggle 上では使われない)
if not os.path.isdir(COMP_DIR) and os.path.isdir("input"):
    COMP_DIR, OUT_PATH = "input", "submission.csv"
if not os.path.isdir(WARP_DIR) and os.path.isdir("EXP/exp207"):
    WARP_DIR = "EXP/exp207"

for _lbl, _p in [("COMP_DIR", COMP_DIR),
                 ("  train/", os.path.join(COMP_DIR, "train")),
                 ("  test/ ", os.path.join(COMP_DIR, "test")),
                 ("  sample_submission.csv", os.path.join(COMP_DIR, "sample_submission.csv")),
                 ("WARP_DIR", WARP_DIR),
                 ("  deploy_warp.py", os.path.join(WARP_DIR, "deploy_warp.py")),
                 ("  warp_raw_bundle.pt", os.path.join(WARP_DIR, "warp_raw_bundle.pt"))]:
    print(f"{{'OK ' if os.path.exists(_p) else '⚠ MISSING'}}  {{_lbl}}: {{_p}}")
print("OUT_PATH:", OUT_PATH)
print(f"gate: std>={{T_STD:.3f}} donor<={{T_DONOR:.1f}} disagree>={{T_DIS:.3f}}  blend a={{A_BLEND}} cap={{CAP}}")
'''

CELL4_WARP = '''# ============================================================================
#  WARP 5-fold アンサンブル重みをロード(exp207 deploy_warp)
# ============================================================================
import sys, torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, WARP_DIR)
import deploy_warp as Dw
warp_models = Dw.load_bundle(os.path.join(WARP_DIR, "warp_raw_bundle.pt"), DEVICE)
print("device =", DEVICE, "| WARP folds =", len(warp_models))
'''

CELL5_TEST = '''# ============================================================================
#  テスト井: 可視=物理 / 隠し=WARP → ゲート発火時のみ M2 で救済 → submission.csv
# ============================================================================
test_files = sorted(glob.glob(os.path.join(COMP_DIR, "test", "*__horizontal_well.csv")))
train_wids = set(os.path.basename(f).split("__")[0]
                 for f in glob.glob(os.path.join(COMP_DIR, "train", "*__horizontal_well.csv")))

sub = pd.read_csv(os.path.join(COMP_DIR, "sample_submission.csv"))
parts = sub["id"].str.rsplit("_", n=1)
sub_wid = parts.str[0].to_numpy(); sub_ri = parts.str[1].astype(int).to_numpy()
out = np.full(len(sub), np.nan)

n_phys = n_gate = n_warp_only = n_fallback = 0
t0 = time.time()
for wi, fp in enumerate(test_files):
    wid = os.path.basename(fp).split("__")[0]
    hw_te = pd.read_csv(fp)
    tw_te = pd.read_csv(fp.replace("__horizontal_well.csv", "__typewell.csv"))
    m = sub_wid == wid
    ridx = sub_ri[m]

    # ---- 可視井: 物理 ----
    if wid in train_wids:
        try:
            hw_tr = pd.read_csv(os.path.join(COMP_DIR, "train", f"{wid}__horizontal_well.csv"))
            tw_tr = pd.read_csv(os.path.join(COMP_DIR, "train", f"{wid}__typewell.csv"))
            tvt_phys = Dw.tvt_from_contacts(hw_tr, tw_tr)
            out[m] = tvt_phys.to_numpy()[ridx]
            n_phys += 1
            continue
        except Exception:
            pass  # 物理失敗時は隠し井扱いにフォール

    # ---- 隠し井: WARP(+ ゲート発火時のみ M2 救済)----
    pred_full = hw_te["TVT_input"].to_numpy(float).copy()
    S = Dw.build_gr_features_one(hw_te, tw_te)
    if S is None:                                   # WARP 不能 → persistence
        lk = hw_te["TVT_input"].dropna(); fill = float(lk.iloc[-1]) if len(lk) else 0.0
        pred_full = hw_te["TVT_input"].fillna(fill).to_numpy(float)
        out[m] = pred_full[ridx]; n_fallback += 1; continue

    warp_e = np.asarray(Dw.predict_ensemble(warp_models, S, DEVICE), float)  # len n_eval
    ev_index = S["ev_index"]

    # M2 予測(同一評価行)+ ドナー距離
    wd = load_well(fp, -1, is_train=False)          # exp233 loader(test)
    Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
    for j in range(K):
        Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(F, -1, wd["mid"][j], 0.0)
    th = theta_loc(SP, TH_GLOBAL, -1, wd["mid"])
    m2_tvt = wd["anchor"] + design(wd, Dk, Dr, Ds, dd, th) @ KAPPA          # len end-(s+1)
    m2_full = np.full(len(hw_te), np.nan)
    m2_full[wd["s"] + 1: wd["s"] + 1 + len(m2_tvt)] = m2_tvt
    m2_e = m2_full[ev_index]
    bad = ~np.isfinite(m2_e); m2_e[bad] = warp_e[bad]                        # 整合外の点は move 無し
    donor_med = float(np.median(dd))

    # ---- 3信号 AND ゲート ----
    warp_std = float(np.std(warp_e))
    disagree = float(np.sqrt(np.mean((warp_e - m2_e) ** 2)))
    gated = (warp_std >= T_STD) and (donor_med <= T_DONOR) and (disagree >= T_DIS)
    if gated:
        pred_e = warp_e + np.clip(A_BLEND * (m2_e - warp_e), -CAP, CAP)
        n_gate += 1
    else:
        pred_e = warp_e; n_warp_only += 1

    pred_full[ev_index] = pred_e
    out[m] = pred_full[ridx]
    if (wi + 1) % 20 == 0:
        print(f"  {wi+1}/{len(test_files)}  {time.time()-t0:.0f}s  "
              f"(phys={n_phys} gate={n_gate} warp={n_warp_only} fb={n_fallback})")

assert np.isfinite(out).all(), "未充填の id がある"
sub["tvt"] = out
sub.to_csv(OUT_PATH, index=False)
print(f"\\nDONE: {len(sub)} rows  {time.time()-t0:.0f}s")
print(f"  可視(物理)={n_phys}  救済発火={n_gate}  純WARP={n_warp_only}  fallback={n_fallback}")
print(f"  tvt: mean={out.mean():.2f} std={out.std():.2f} min={out.min():.2f} max={out.max():.2f}")
print(sub.head())
'''


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


nb = {
    "cells": [md(CELL0_MD), code(CELL1_PATHS), code(CELL_M2_DEFS), code(CELL_M2_FIT),
              code(CELL4_WARP), code(CELL5_TEST)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
outp = HERE / "submission_exp256_warp_rescued.ipynb"
json.dump(nb, open(outp, "w"), ensure_ascii=False, indent=1)
print("wrote", outp, "cells:", len(nb["cells"]))

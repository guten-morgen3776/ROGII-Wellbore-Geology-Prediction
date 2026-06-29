"""
exp152 — 提出ブレンドNB ビルダー。
  Arm A (stack) = exp119 NB(Part A/B/C + exp094 projection)の projected stack 出力 → stack_df
  Arm B (U2Net) = exp144 NB(SCA-U2Net full64 lr5e3, 5-fold ens)の raw 出力 → u2net_df
  最終 = 0.65·stack + 0.35·project(u2net)   (U2Net arm のみ projection=exp152 geometric-postproc の新規勝ち筋,
         stack は二重射影しない。honest CV ~7.96 / nested-NNLS 7.927, diffuse)。

両 NB のセルを verbatim 連結(名前空間衝突は最終ブレンドセルが stack_df/u2net_df=DataFrame のみ参照で無害)。
"""
import json, os

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
EXP119 = f"{ROOT}/EXP/exp119/submission_blend_proj_augUK_refit_nb.ipynb"
# ★訂正(2026-06-28): exp144 full64 は LB11.673 失敗(cross-well特徴 uk_dist_d/tvt116_dip_d の汎化失敗)。
#   転移する U2Net arm = exp137 refined31(LB9.158, base31特徴のみ=破滅特徴なし)を使う。
EXP_U2NET = f"{ROOT}/EXP/exp137/submission_refined31_nb.ipynb"
OUT = f"{ROOT}/EXP/exp152/submission_exp152_blend_nb.ipynb"

def md(text): return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
def code(text): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                        "source": text.splitlines(keepends=True)}

nb119 = json.load(open(EXP119))
nb_u2 = json.load(open(EXP_U2NET))

cells = []

# ---- cell0: attach table ----
cells.append(md(r"""# 🛢️ exp152 — モデルクラス多様性ブレンド提出: `0.75·stack + 0.25·project(U2Net refined31)`

**honest 773 CV ≈ 8.02（leaked-gate OOF 8.019 / leak-corrected clean ~8.07）**。deployed stack（exp119
proj_aug, clean ~8.229 / **LB 8.399**）に **転移する CNN系U2Net arm（exp137 refined31, LB 9.158）** を
多様性ブレンド + その arm を exp094 robust projection で平滑化（exp152 の新規勝ち筋）。

> ★**訂正(2026-06-28)**: 当初 exp144 full64 U2Net(CV8.579)で blend 7.96 と見積もったが、**full64 は LB11.673
> 失敗**（cross-well特徴 `uk_dist_d`/`tvt116_dip_d` の汎化失敗=テスト周辺井で破滅, 773OOFでは希釈され不可検知）。
> よって U2Net arm は **base特徴のみで転移実証済の refined31(LB9.158)** に差替。**凸ブレンドは per-point誤差が
> max(arm誤差)で上界**（OOF 3.78M点で検証済）＝両 arm が転移する限り新たな破滅井は生まれない=安全。

## アタッチ必須データセット
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ | `/kaggle/input/ai-driven-wellbore-...`（`test/`, `sample_submission.csv`） | **必須** |
| exp137 U2Net refined31 重み | `/kaggle/input/sca-u2net-refined31/`（`retrain/keep_pos/{fold0..4.pt,norm.pkl}` 相当, exp137 `sca-u2net-refined31.zip`） | **必須**（U2Net arm） |
| exp119/exp059 学習済 sub_1 等 | exp119 NB と同一の添付（ridge-sp45 artifacts 等, 各ファインダの glob で自動探索） | exp119 NB の必須に準ずる |

- **Accelerator**: GPU 推奨（U2Net 推論）/ CPU 可。**出力**: `submission.csv`。
- 構成: **Part 1**=exp119 stack pipeline → `stack_df`、**Part 2**=exp137 refined31 U2Net pipeline → `u2net_df`、
  **Part 3**=U2Net arm を projection → `0.75·stack + 0.25·u2net_proj` → `submission.csv`。
- 全 leak-free（stack は CONSIST-only gate, U2Net refined31 は OOF と同一 deploy 設計, LB 9.158 で転移実証済）。
"""))

# ============================ Part 1: exp119 stack pipeline ============================
cells.append(md("---\n# Part 1 · exp119 stack pipeline → `stack_df`（projected stack: 0.85·exp041 + 0.15·sub1 → exp094 projection）"))
# exp119 cells 1..18 verbatim (cell0 は exp119 の見出し markdown なのでスキップ; 1.. を採用)
for c in nb119["cells"][1:19]:
    cells.append(c)
# capture stack_df after exp119's final (projected) submission
cells.append(code(
    '# === exp152: capture exp119 projected-stack submission as stack_df (do not rely on submission.csv) ===\n'
    'stack_df = submission[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_stack"})\n'
    'print("stack_df:", stack_df.shape, "| tvt mean", float(stack_df["tvt_stack"].mean()))\n'
    '# remember dataset path for the blend cell (U2Net part may redefine CFG)\n'
    'EXP152_DATASET_PATH = CFG.dataset_path\n'
    'stack_df.head()\n'))

# ============================ Part 2: exp137 refined31 U2Net pipeline ============================
cells.append(md("---\n# Part 2 · exp137 refined31 U2Net pipeline → `u2net_df`（SCA-U2Net refined31, 5-fold ensemble, raw=no projection, LB 9.158 で転移実証済 / base特徴のみ=破滅特徴なし）"))
# exp137 refined31 cells 1,2 verbatim (cell0 markdown skip)
for c in nb_u2["cells"][1:3]:
    cells.append(c)
# capture u2net_df
cells.append(code(
    '# === exp152: capture exp137 refined31 U2Net submission as u2net_df ===\n'
    'u2net_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_u2net"})\n'
    'print("u2net_df:", u2net_df.shape, "| tvt mean", float(u2net_df["tvt_u2net"].mean()))\n'
    'u2net_df.head()\n'))

# ============================ Part 3: project U2Net arm + blend ============================
cells.append(md(
    "---\n# Part 3 · U2Net arm を exp094 projection → `0.75·stack + 0.25·u2net_proj` → `submission.csv`\n\n"
    "exp152 geometric-postproc の新規勝ち筋: exp094 は **stack のみ**射影していた。**CNN系U2Net arm（refined31）** を同じ robust\n"
    "dU=(tvt+Z) 射影で平滑化すると per-point jitter が取れる（9.304→9.096, fully diffuse）。projected-U2Net を\n"
    "deployed projected-stack と凸ブレンド（**stack は二重射影しない**）→ honest CV **8.019**（leaked-gate; clean ~8.07）。\n"
    "**凸ブレンド⇒per-point誤差≤max(arm誤差)** ＝ 両 arm（stack LB8.399 / refined31 LB9.158）が転移する限り破滅井は新生せず安全。"))
cells.append(code(r'''import numpy as np, pandas as pd

# ---- deploy params (exp152 corrected_blend.py: refined31 arm) ----
W_STACK   = 0.75          # 凸ブレンド: W_STACK*stack + (1-W_STACK)*u2net_proj (refined31 sweep最適0.75)
PROJ_DEG  = 4
PROJ_RAW_W= 0.35          # U2Net arm の生残し割合(exp152 sweep最適; 0.25-0.45 平坦)
PROJ_ITERS= 4
DATA_PATH = EXP152_DATASET_PATH

def _proj_robfit(s, y, deg=PROJ_DEG, iters=PROJ_ITERS):
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(iters):
        r = y - np.polyval(c, s)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
        c = np.polyfit(s, y, deg, w=w)
    return np.polyval(c, s)

# ---- project the U2Net arm in dU=(tvt+Z) space anchored at PS (= exp119 cell18 geometry, applied to U2Net) ----
u2 = u2net_df.copy()
u2["well"] = u2["id"].str[:8]
u2["row_idx"] = u2["id"].str[9:].astype(int)
u2_out = dict(zip(u2["id"].values, u2["tvt_u2net"].astype(float).values))
n_ok = 0
for wid, g in u2.groupby("well", sort=False):
    try:
        hw = pd.read_csv(DATA_PATH / "test" / (wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]
        if len(kn) < 5:
            continue
        last = kn.iloc[-1]
        anchor = float(last["TVT_input"]) + float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        gi = g.sort_values("row_idx"); ri = gi["row_idx"].values
        Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        tvt = gi["tvt_u2net"].values.astype(float)
        fit = _proj_robfit(s, (tvt + Z) - anchor, PROJ_DEG)
        tvt_fit = (anchor + fit) - Z
        final = PROJ_RAW_W * tvt + (1.0 - PROJ_RAW_W) * tvt_fit
        if not np.all(np.isfinite(final)):
            continue
        for rid, val in zip(gi["id"].values, final):
            u2_out[rid] = float(val)
        n_ok += 1
    except Exception as e:
        print("u2net proj fallback", wid, e)
print("U2Net arm projected on", n_ok, "wells")
u2net_proj_df = pd.DataFrame({"id": list(u2_out.keys()), "tvt_u2net_proj": list(u2_out.values())})

# ---- convex blend: W_STACK*stack + (1-W_STACK)*u2net_proj ----
m = stack_df.merge(u2net_proj_df, on="id", how="left")
n_missing_u2 = int(m["tvt_u2net_proj"].isna().sum())
m["tvt_u2net_proj"] = m["tvt_u2net_proj"].fillna(m["tvt_stack"])   # 欠けたら stack で埋める(=w_stack=1)
m["tvt"] = W_STACK * m["tvt_stack"].astype(float) + (1.0 - W_STACK) * m["tvt_u2net_proj"].astype(float)

# ---- write, guaranteeing sample_submission id-order & completeness ----
sample = pd.read_csv(DATA_PATH / "sample_submission.csv")[["id"]]
submission = sample.merge(m[["id", "tvt"]], on="id", how="left")
n_fill = int(submission["tvt"].isna().sum())
if n_fill:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(m["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"wrote submission.csv {submission.shape} | u2net_missing={n_missing_u2} sample_filled={n_fill} "
      f"| mean|blend-stack|={float((m['tvt']-m['tvt_stack']).abs().mean()):.3f} "
      f"| tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f}")
assert len(submission) == len(sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
'''))

nb_out = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
json.dump(nb_out, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells))

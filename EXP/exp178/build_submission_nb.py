"""
exp178 — 提出NB生成: 3アーム(exp169C PF ⊕ exp170 HGB ⊕ exp176 CNN)+ projection ブレンド。

[[exp152]] のパターン: 3つの検証済み提出NBのセルを verbatim 連結し、各アームの予測 df を捕捉、
最終セルで delta 空間ブレンド + exp094 projection(deg4)→ submission.csv。名前空間衝突は各 part が
完了後に次が上書きするだけなので無害(最終セルは pf_df/hgb_df/cnn_df=DataFrame のみ参照)。

順序 = HGB(exp170, ENV で class CFG を定義)→ PF(exp169C)→ CNN(exp176, exp137 core が build_well_features を
再定義するが exp170 は完了済)→ blend。

3変種(calib178/finalize178 の操作点)を出力:
  public_max   w=(0.575,0.345,0.230) raw_w0.30  (pers-0.15) — public LB 最小(favorable draw 寄せ, private risk)
  balanced     w=(0.374,0.418,0.308) raw_w0.30  (pers-0.10) — public/private バランス(推奨)
  private_safe w=(0.198,0.528,0.374) raw_w0.30  (pers-0.10) — private/CV 最良(hgb/cnn 寄せ)

Run: EXP/exp008/.venv/bin/python EXP/exp178/build_submission_nb.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PF_NB = os.path.join(ROOT, 'EXP', 'exp169', 'submission_blendC_nb.ipynb')
HGB_NB = os.path.join(ROOT, 'EXP', 'exp170', 'submission_aug50_nb.ipynb')
CNN_NB = os.path.join(ROOT, 'EXP', 'exp176', 'submission_exp176_r31_pf160_nb.ipynb')

VARIANTS = {
    'public_max':   dict(w=(0.575, 0.345, 0.230), raw_w=0.30, pers=-0.15,
                         cv=8.26, pub=7.76, priv=8.40),
    'balanced':     dict(w=(0.374, 0.418, 0.308), raw_w=0.30, pers=-0.10,
                         cv=8.08, pub=7.82, priv=8.23),
    'private_safe': dict(w=(0.198, 0.528, 0.374), raw_w=0.30, pers=-0.10,
                         cv=7.99, pub=7.97, priv=8.18),
}


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.splitlines(keepends=True)}


nb_pf = json.load(open(PF_NB))
nb_hgb = json.load(open(HGB_NB))
nb_cnn = json.load(open(CNN_NB))


def cell0(name, v):
    W = v['w']
    return md(f"""# 🛢️ exp178 — 3アーム多様性ブレンド提出 `{name}`: PF(exp169C) ⊕ HGB(exp170) ⊕ CNN(exp176) + projection

**重み(delta空間)**: `{W[0]:.3f}·exp169C + {W[1]:.3f}·exp170 + {W[2]:.3f}·exp176`(和={sum(W):.2f} = 1−pers, pers={v['pers']:+.2f} の affine de-shrink)
→ exp094 robust projection(deg4/raw_w={v['raw_w']}, 1回のみ)。

**推定(anchored-correlation モデル, exp152 の 8.160 を +0.028 で再現し検証済)**:
773 honest CV ≈ **{v['cv']}** / 推定 public LB ≈ **{v['pub']}** / 推定 private LB(2軸) ≈ **{v['priv']}**。
→ exp152(public **8.160**)を推定 public LB で更新見込み。

> **2軸(exp175)**: exp169C(PF)は public favorable draw(private では CV≈9.78 へ回帰)、exp170(HGB)は UK
> spatial 楽観が private でも継続(private≈8.85)、exp176(CNN)は中立。`public_max` は pf 寄せで public 最小だが
> private risk、`private_safe` は hgb/cnn 寄せで private/CV 最良。凸性で誤差≤max(arm)=破滅井を新生しない([[exp152]])。

## アタッチ必須データセット
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`(train/ test/ sample_submission.csv) | **必須**(自動マウント) |
| exp170_train_aug50.parquet | `/kaggle/input/**/exp170_train_aug50.parquet`(~490MB) | **必須**(HGB arm の train 特徴 fast-path) |
| exp176 U2Net 重み | `/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160/`(`fold0..4.pt`+`norm.pkl`) | **必須**(CNN arm) |

- **Accelerator**: **GPU 推奨**(U2Net 推論。PF/HGB は numba CPU で並行)・**Internet**: Off 可 ・**出力**: `submission.csv`
- 構成: **Part 1**=exp170 HGB → `hgb_df`、**Part 2**=exp169C PF → `pf_df`、**Part 3**=exp176 CNN → `cnn_df`、
  **Part 4**=delta ブレンド + projection → `submission.csv`。各 arm は検証済み NB を verbatim(leak-free)。
- **コスト**: PF/likpf を各 arm で計算(3重)ため重い(~2-3h 想定, ≤9h)。9h 逼迫時は各 arm の `N_SEEDS` を 64 へ。
""")


def blend_cell(v):
    W = v['w']
    return code(f'''# ===== exp178 Part 4: 3アーム delta ブレンド + exp094 projection → submission.csv =====
import os, glob
import numpy as np, pandas as pd
from pathlib import Path

# --- blend weights (variant: this NB) ---
W_PF, W_HGB, W_CNN = {W[0]:.6f}, {W[1]:.6f}, {W[2]:.6f}    # 和={sum(W):.4f} = 1 - pers({v['pers']:+.2f}); delta 空間
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, {v['raw_w']}, 4

# --- locate competition test dir independently of arm-pipeline path vars ---
def _find_comp():
    for base in ["/kaggle/input", "input", "."]:
        if not os.path.isdir(base):
            continue
        for d in [base] + sorted(glob.glob(base + "/*")):
            if (os.path.isdir(os.path.join(d, "test"))
                    and os.path.exists(os.path.join(d, "sample_submission.csv"))):
                return Path(d)
    raise FileNotFoundError("competition data not found")
DATA = _find_comp()
print("[blend] DATA =", DATA)

def _robfit(s, y, deg=PROJ_DEG, iters=PROJ_ITERS):
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(iters):
        r = y - np.polyval(c, s); sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2); c = np.polyfit(s, y, deg, w=w)
    return np.polyval(c, s)

# --- collect the 3 arm dfs (each: id, tvt_<arm>) ---
m = pf_df.merge(hgb_df, on="id", how="outer").merge(cnn_df, on="id", how="outer")
arms = ["tvt_pf", "tvt_hgb", "tvt_cnn"]
n_missing = {{a: int(m[a].isna().sum()) for a in arms}}
# fill a missing arm with row-mean of present arms (normally none missing)
row_mean = m[arms].mean(axis=1)
for a in arms:
    m[a] = m[a].fillna(row_mean)
m["well"] = m["id"].str[:8]
m["row_idx"] = m["id"].str[9:].astype(int)

out = {{}}
n_proj = 0; n_raw = 0
for wid, g in m.groupby("well", sort=False):
    gi = g.sort_values("row_idx")
    ids = gi["id"].values
    d_pf = gi["tvt_pf"].values.astype(float)
    d_hgb = gi["tvt_hgb"].values.astype(float)
    d_cnn = gi["tvt_cnn"].values.astype(float)
    try:
        hw = pd.read_csv(DATA / "test" / (wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]
        last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values
        Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = W_PF * (d_pf - last_tvt) + W_HGB * (d_hgb - last_tvt) + W_CNN * (d_cnn - last_tvt)  # blended delta
        if len(kn) < 5 or len(s) < PROJ_DEG + 2:
            final = last_tvt + bd; n_raw += 1
        else:
            dU = bd + (Z - z_ps)
            fit = _robfit(s, dU)
            delta_fit = fit - (Z - z_ps)
            final = last_tvt + (PROJ_RAW_W * bd + (1.0 - PROJ_RAW_W) * delta_fit)
            if not np.all(np.isfinite(final)):
                final = last_tvt + bd; n_raw += 1
            else:
                n_proj += 1
    except Exception as e:
        # fallback: raw blend without geometry (anchor = row-mean is not available; use simple mean of arms)
        print("[blend] geom fallback", wid, repr(e))
        final = (W_PF * d_pf + W_HGB * d_hgb + W_CNN * d_cnn); n_raw += 1
    for rid, val in zip(ids, final):
        out[rid] = float(val)

blend_df = pd.DataFrame({{"id": list(out.keys()), "tvt": list(out.values())}})

# --- write, guaranteeing sample_submission id-order & completeness ---
sample = pd.read_csv(DATA / "sample_submission.csv")[["id"]]
submission = sample.merge(blend_df, on="id", how="left")
n_fill = int(submission["tvt"].isna().sum())
if n_fill:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(blend_df["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"[blend] wrote submission.csv {{submission.shape}} | arm_missing={{n_missing}} "
      f"wells_proj={{n_proj}} wells_raw={{n_raw}} sample_filled={{n_fill}} "
      f"| tvt mean={{submission['tvt'].mean():.2f}} std={{submission['tvt'].std():.2f}} "
      f"min={{submission['tvt'].min():.1f}} max={{submission['tvt'].max():.1f}}")
assert len(submission) == len(sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
''')


CAP_HGB = code('# === exp178: capture exp170 HGB submission as hgb_df ===\n'
               'hgb_df = pred_df[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_hgb"})\n'
               'print("hgb_df:", hgb_df.shape, "| tvt mean", float(hgb_df["tvt_hgb"].mean()))\n')
CAP_PF = code('# === exp178: capture exp169C PF submission as pf_df ===\n'
              '# ⚠ exp169C DEPLOY cell names its output DataFrame `sub` (NOT `submission`, which still holds\n'
              '#   exp170 Part-1 output). Read `sub` here; captured BEFORE Part-3 (exp176) overwrites `sub`.\n'
              'pf_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_pf"})\n'
              'assert abs(float(pf_df["tvt_pf"].mean()) - float(hgb_df["tvt_hgb"].mean())) > 1e-6, \\\n'
              '    "pf_df == hgb_df: captured wrong variable (stale `submission`)!"\n'
              'print("pf_df:", pf_df.shape, "| tvt mean", float(pf_df["tvt_pf"].mean()))\n')
CAP_CNN = code('# === exp178: capture exp176 CNN submission as cnn_df ===\n'
               'cnn_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_cnn"})\n'
               'print("cnn_df:", cnn_df.shape, "| tvt mean", float(cnn_df["tvt_cnn"].mean()))\n')


def build(name, v):
    cells = [cell0(name, v)]
    cells.append(md("---\n# Part 1 · exp170 aug_top50 単一HGB → `hgb_df`(exp075 pool + exp117 UK + exp160 PF, CV 8.4275)"))
    cells += nb_hgb["cells"][1:]
    cells.append(CAP_HGB)
    cells.append(md("---\n# Part 2 · exp169 Blend C(selector-PF ⊕ 崩壊井 UK 救済)→ `pf_df`(CV 9.77 / LB 8.593)"))
    cells += nb_pf["cells"][1:]
    cells.append(CAP_PF)
    cells.append(md("---\n# Part 3 · exp176 refined31 U2Net(5段 + exp160 likpf)→ `cnn_df`(CV 9.2589 / LB 9.158)"))
    cells += nb_cnn["cells"][1:]
    cells.append(CAP_CNN)
    cells.append(md(f"---\n# Part 4 · 3アーム delta ブレンド + projection → `submission.csv`(variant `{name}`)"))
    cells.append(blend_cell(v))
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_exp178_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} | cells={len(cells)} | w={v['w']} raw_w={v['raw_w']}")


if __name__ == '__main__':
    for name, v in VARIANTS.items():
        build(name, v)

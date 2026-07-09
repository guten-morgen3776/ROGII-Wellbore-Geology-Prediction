"""exp209 — 提出NB生成: exp178 balanced の HGB アームを exp170(UK) → exp202(exp195) に差し替え。

= exp178 の 3アーム提出NB(PF exp169C ⊕ HGB ⊕ CNN exp176 + projection)の **HGB を exp202 に置換**。
weights = exp178 **balanced**(0.374/0.418/0.308, pers −0.10, projection deg4/raw_w0.30)を drop-in。

★HGB arm の LB が 8.853(exp170 UK, unfavorable)→ 8.139(exp202 exp195, favorable)に改善。
推定(anchored-corr, blend209.py): 773 CV+proj **8.009** / 推定 public LB+proj **7.49** / 推定 private LB(cons)+proj **8.00**。
=exp178 balanced(実LB 8.014)を更新見込み。

Run: EXP/exp008/.venv/bin/python EXP/exp209/build_submission_nb.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PF_NB = os.path.join(ROOT, 'EXP', 'exp169', 'submission_blendC_nb.ipynb')
HGB_NB = os.path.join(ROOT, 'EXP', 'exp202', 'submission_exp202_nb.ipynb')   # ★exp170 → exp202
CNN_NB = os.path.join(ROOT, 'EXP', 'exp176', 'submission_exp176_r31_pf160_nb.ipynb')

VARIANTS = {
    'balanced': dict(w=(0.374, 0.418, 0.308), raw_w=0.30, pers=-0.10,
                     cv=8.01, pub=7.49, priv=8.00),   # exp202 hgb 差替後の推定(blend209.py)
}


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.splitlines(keepends=True)}


nb_pf = json.load(open(PF_NB))
nb_hgb = json.load(open(HGB_NB))
nb_cnn = json.load(open(CNN_NB))


def cell0(name, v):
    W = v['w']
    return md(f"""# 🛢️ exp209 — 3アーム多様性ブレンド提出 `{name}`: PF(exp169C) ⊕ ★HGB(exp202) ⊕ CNN(exp176) + projection

= exp178 balanced の **HGB アームを exp170(UK) → exp202(exp195)** に差し替えた版。
**重み(delta空間)**: `{W[0]:.3f}·exp169C + {W[1]:.3f}·exp202 + {W[2]:.3f}·exp176`(和={sum(W):.2f} = 1−pers, pers={v['pers']:+.2f} affine de-shrink)
→ exp094 robust projection(deg4/raw_w={v['raw_w']}, 1回のみ)。

**推定(anchored-correlation, blend209.py。HGB arm LB=8.139 反映)**:
773 honest CV+proj ≈ **{v['cv']}** / 推定 public LB+proj ≈ **{v['pub']}** / 推定 private LB(2軸,保守)+proj ≈ **{v['priv']}**。
→ exp178 balanced(実 public LB **8.014**)/ exp152(**8.160**)を更新見込み。★HGB arm が favorable(exp202 LB8.139)化で public/private とも改善。

> **2軸(exp175)**: exp169C(PF)=public favorable draw(private で CV≈9.78 回帰)、★exp202(HGB, exp195特徴)=**favorable 転移**(単体 CV8.35→LB8.139)、exp176(CNN)=中立。exp170 UK版と違い HGB が private を押し上げない。凸性で誤差≤max(arm)=破滅井を新生しない([[exp152]])。

## アタッチ必須データセット
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ | `/kaggle/input/**`(train/ test/ sample_submission.csv 自動検出) | **必須** |
| **exp202_train_aug50.parquet** | `/kaggle/input/**/exp202_train_aug50.parquet`(~594MB) | **必須**(HGB arm の train 特徴 fast-path。★exp170 版ではない) |
| exp176 U2Net 重み | `/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160/`(`fold0..4.pt`+`norm.pkl`) | **必須**(CNN arm) |

- **Accelerator**: **GPU 推奨**(U2Net。PF/HGB は numba CPU)・**Internet**: Off 可 ・**出力**: `submission.csv`
- 構成: **Part 1**=exp202 HGB → `hgb_df`、**Part 2**=exp169C PF → `pf_df`、**Part 3**=exp176 CNN → `cnn_df`、**Part 4**=delta ブレンド + projection。各 arm は検証済み NB を verbatim(leak-free)。
- **コスト**: PF/likpf を各 arm で計算(3重)+U2Net ため重い(~2-3h, ≤9h)。逼迫時は各 arm `N_SEEDS`→64。
""")


def blend_cell(v):
    W = v['w']
    return code(f'''# ===== exp209 Part 4: 3アーム delta ブレンド + exp094 projection → submission.csv =====
import os, glob
import numpy as np, pandas as pd
from pathlib import Path

W_PF, W_HGB, W_CNN = {W[0]:.6f}, {W[1]:.6f}, {W[2]:.6f}    # 和={sum(W):.4f} = 1 - pers({v['pers']:+.2f}); delta 空間
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, {v['raw_w']}, 4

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

m = pf_df.merge(hgb_df, on="id", how="outer").merge(cnn_df, on="id", how="outer")
arms = ["tvt_pf", "tvt_hgb", "tvt_cnn"]
n_missing = {{a: int(m[a].isna().sum()) for a in arms}}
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
        bd = W_PF * (d_pf - last_tvt) + W_HGB * (d_hgb - last_tvt) + W_CNN * (d_cnn - last_tvt)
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
        print("[blend] geom fallback", wid, repr(e))
        final = (W_PF * d_pf + W_HGB * d_hgb + W_CNN * d_cnn); n_raw += 1
    for rid, val in zip(ids, final):
        out[rid] = float(val)

blend_df = pd.DataFrame({{"id": list(out.keys()), "tvt": list(out.values())}})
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


CAP_HGB = code('# === exp209: capture exp202 HGB submission as hgb_df ===\n'
               'hgb_df = pred_df[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_hgb"})\n'
               'print("hgb_df:", hgb_df.shape, "| tvt mean", float(hgb_df["tvt_hgb"].mean()))\n')
CAP_PF = code('# === exp209: capture exp169C PF submission as pf_df ===\n'
              '# ⚠ exp169C DEPLOY cell names its output DataFrame `sub` (NOT `submission`, which still holds\n'
              '#   exp202 Part-1 output). Read `sub`; captured BEFORE Part-3 (exp176) overwrites `sub`.\n'
              'pf_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_pf"})\n'
              'assert abs(float(pf_df["tvt_pf"].mean()) - float(hgb_df["tvt_hgb"].mean())) > 1e-6, \\\n'
              '    "pf_df == hgb_df: captured wrong variable (stale `submission`)!"\n'
              'print("pf_df:", pf_df.shape, "| tvt mean", float(pf_df["tvt_pf"].mean()))\n')
CAP_CNN = code('# === exp209: capture exp176 CNN submission as cnn_df ===\n'
               'cnn_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_cnn"})\n'
               'print("cnn_df:", cnn_df.shape, "| tvt mean", float(cnn_df["tvt_cnn"].mean()))\n')


def build(name, v):
    cells = [cell0(name, v)]
    cells.append(md("---\n# Part 1 · ★exp202 aug_top50 単一HGB → `hgb_df`(exp075 pool + exp195(K16-kNN)+ exp160 PF, CV 8.3540 / LB 8.139)"))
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
    out = os.path.join(HERE, f"submission_exp209_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} | cells={len(cells)} | w={v['w']} raw_w={v['raw_w']}")


if __name__ == '__main__':
    for name, v in VARIANTS.items():
        build(name, v)

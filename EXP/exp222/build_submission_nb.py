"""exp222 — 提出NB生成: exp213(team 最良 LB 7.348)の 4アーム提出NBの 2アームを改善版に差替えた版。

= exp213 の 4アーム提出NB を:
  - Part1 HGB(exp202)     → **exp218 CatBoost combo(GPU)**(`submission_exp218_cb_nb.ipynb`, LB 8.011)
  - Part2 PF(exp211)      → **exp219 cseg-anchor PF**(`submission_exp219_cseg_anchor_nb.ipynb`, LB 8.098)
  - Part3 CNN(exp176)/ Part4 WARP(exp207) は据置。
  - Part5 = 4アーム delta ブレンド + exp094 projection(exp213 verbatim, weights は exp222 探索の推奨点)。

★探索結論(search222/refine222/verify222): 最適ブレンド比率は exp213 とほぼ不変(re-tune は nested-OOS で
  利得ゼロ)。差替の利得は「同一 recipe で良いアーム」= safe honest CV+proj 7.640→7.586(−0.054),
  private 7.572→7.540(−0.032)。ゆえに **exp213 の検証済み重みをそのまま採用**(良アームの drop-in 利得を得る)。

Run: EXP/exp008/.venv/bin/python EXP/exp222/build_submission_nb.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CB_NB = os.path.join(ROOT, 'EXP', 'exp218', 'submission_exp218_cb_nb.ipynb')       # ★HGB→CB
PF_NB = os.path.join(ROOT, 'EXP', 'exp219', 'submission_exp219_cseg_anchor_nb.ipynb')  # ★exp211→exp219 cseg
CNN_NB = os.path.join(ROOT, 'EXP', 'exp176', 'submission_exp176_r31_pf160_nb.ipynb')
WARP_NB = os.path.join(ROOT, 'EXP', 'exp207', 'submission_exp207_warp_raw.ipynb')

# exp222 推奨操作点。safe/private は exp213 の検証済み重み据置(ratio は探索で不変と確認)。
# balanced は public 特化枠(推定 public LB 最良だが warp 依存最大=private 平均回帰リスク)。
VARIANTS = {
    'safe':     dict(w=(0.22, 0.495, 0.22, 0.165), pers=-0.10, raw_w=0.30,
                     cv=7.586, pub=7.31, priv=7.586,
                     note='本命(private-safe 枠, warp0.165)。honest CV+proj 7.586(exp213 safe 7.640 から −0.054, '
                          '差替の drop-in 利得)。well-bootstrap P(改善)0.91・易井 harm 最小・warp 純利得 +0.248(最も低依存)。ratio は exp213 から不変。'),
    'private':  dict(w=(0.1725, 0.5175, 0.23, 0.23), pers=-0.15, raw_w=0.30,
                     cv=7.540, pub=7.29, priv=7.540,
                     note='積極枠(warp0.23)。honest CV+proj 7.540(exp213 private 7.5717 から −0.032, best honest CV)。'
                          '利得は tail 集中(PF-family favorable-draw, exp219/exp201 と同系譜)。warp 純利得 +0.313。'),
    'balanced': dict(w=(0.330, 0.450, 0.120, 0.300), pers=-0.20, raw_w=0.30,
                     cv=7.576, pub=7.05, priv=7.576,
                     note='★public 特化枠(warp0.30/pf0.33 厚, pers−0.20)。anchored-corr の推定 public LB が全操作点で最良'
                          '(6.730, 実測は +0.28 前後で ~7.0-7.1 見込み=warp/pf の public-favorable draw, exp175 軸2)。'
                          'honest CV+proj 7.576(safe と同等・private 7.540 には劣る)。★但し warp 純利得 +0.393 = 最も warp 依存'
                          '(reshape-only で 7.968 まで悪化)ゆえ private 平均回帰リスク最大。public 最適化/hedge 用、private 本命は safe/private。'),
}


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.splitlines(keepends=True)}


# ============ ★パス一括管理セル(冒頭)============
CONFIG_CELL = code(
    "# ================= 🗂️ exp222 データセットパス一括管理 =================\n"
    "# ★ここの4パスだけを実際のアタッチ先に書き換えれば全アーム(CB/PF/CNN/WARP)に反映される。\n"
    "#   自動探索は無し。存在チェックだけ表示するので ⚠ が出たら該当パスを直すこと。\n"
    "#   ※他アームセル内に残る '/kaggle/input...' 文字列は未使用の旧探索関数の名残(dead code, 編集不要)。\n"
    "COMP_DIR        = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'  # コンペ本体: train/ test/ sample_submission.csv\n"
    "TRAIN_PARQUET   = '/kaggle/input/exp202-train-aug50/exp202_train_aug50.parquet'   # exp218 CB train特徴(=exp202 と同一, ~594MB)\n"
    "CNN_WEIGHTS_DIR = '/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160'           # exp176 U2Net: fold0..4.pt + norm.pkl\n"
    "WARP_DEPLOY_DIR = '/kaggle/input/exp207-warp'                                     # exp207 WARP: deploy_warp.py + warp_raw_bundle.pt\n"
    "import os as _os\n"
    "print('=== exp222 paths ===')\n"
    "for _n, _p in [('COMP_DIR', COMP_DIR), ('TRAIN_PARQUET', TRAIN_PARQUET),\n"
    "               ('CNN_WEIGHTS_DIR', CNN_WEIGHTS_DIR), ('WARP_DEPLOY_DIR', WARP_DEPLOY_DIR)]:\n"
    "    print(('  OK        ' if _os.path.exists(_p) else '  ⚠ MISSING ') + _n + ' = ' + _p)\n"
)


def _repl_line(src, match, new):
    out, done = [], False
    for ln in src.splitlines(keepends=True):
        if (not done) and match in ln:
            indent = ln[:len(ln) - len(ln.lstrip())]
            out.append(indent + new + "\n"); done = True
        else:
            out.append(ln)
    assert done, f"pattern not found: {match!r}"
    return "".join(out)


def _repl_block(src, start, end, new):
    lines = src.splitlines(keepends=True)
    out, i, done = [], 0, False
    while i < len(lines):
        if (not done) and start in lines[i]:
            indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            out.append(indent + new + "\n")
            j = i
            while j < len(lines) and end not in lines[j]:
                j += 1
            i = j + 1; done = True; continue
        out.append(lines[i]); i += 1
    assert done, f"block not found: {start!r}..{end!r}"
    return "".join(out)


def _patch_cell(cell, fn):
    c = dict(cell); c["source"] = fn("".join(cell["source"])).splitlines(keepends=True)
    return c


def patch_cb(cells):
    """exp218 CB: COMP_DIR / TRAIN_PARQUET は exp222 CONFIG セルで定義済ゆえ verbatim。念のため確認だけ。"""
    joined = "".join("".join(c["source"]) for c in cells)
    assert "Path(COMP_DIR)" in joined, "exp218 cell should use Path(COMP_DIR)"
    assert "TRAIN_PARQUET" in joined, "exp218 should reference TRAIN_PARQUET"
    return [dict(c) for c in cells]


def patch_pf(cells):
    """exp219 cseg: INPUT_DIR = find_input_dir() → COMP_DIR。"""
    cells = [dict(c) for c in cells]
    done = False
    for k, c in enumerate(cells):
        if c["cell_type"] == "code" and "INPUT_DIR = find_input_dir()" in "".join(c["source"]):
            cells[k] = _patch_cell(c, lambda s: _repl_line(s, "INPUT_DIR = find_input_dir()", "INPUT_DIR = COMP_DIR"))
            done = True; break
    assert done, "exp219 INPUT_DIR = find_input_dir() not found"
    return cells


def patch_cnn(cells):
    cells = [dict(c) for c in cells]
    for k, c in enumerate(cells):
        s = "".join(c["source"])
        if c["cell_type"] == "code" and "COMP = _find([" in s:
            def fn(x):
                x = _repl_block(x, "COMP = _find([", '], "/kaggle/input/*rogii*")', "COMP = Path(COMP_DIR)")
                x = _repl_block(x, "MODELS_DIR = _find([", '], "/kaggle/input/**/r31_pf160")', "MODELS_DIR = Path(CNN_WEIGHTS_DIR)")
                return x
            cells[k] = _patch_cell(c, fn); break
    return cells


def patch_warp(cells):
    cells = [dict(c) for c in cells]
    def fn(s):
        s = _repl_line(s, "INPUT_DIR  = '/kaggle/input", "INPUT_DIR = COMP_DIR")
        s = _repl_line(s, "DEPLOY_DIR = '/kaggle/input", "DEPLOY_DIR = WARP_DEPLOY_DIR")
        return s
    cells[0] = _patch_cell(cells[0], fn)
    return cells


nb_cb = json.load(open(CB_NB))
nb_pf = json.load(open(PF_NB))
nb_cnn = json.load(open(CNN_NB))
nb_warp = json.load(open(WARP_NB))


def cell0(name, v):
    W = v['w']
    return md(f"""# 🛢️ exp222 — 4アーム多様性ブレンド `{name}`: ★PF(exp219 cseg) ⊕ ★CB(exp218) ⊕ CNN(exp176) ⊕ WARP(exp207) + projection

= exp213(★team 最良 LB 7.348)の 2アームを改善版へ差替:
**PF exp211→exp219**(cseg anchor, LB 8.271→**8.098**)/ **HGB exp202→exp218 CatBoost**(LB 8.139→**8.011**)。CNN/WARP 据置。
**重み(delta空間)**: `{W[0]:.4f}·exp219 + {W[1]:.4f}·exp218CB + {W[2]:.4f}·exp176 + {W[3]:.4f}·exp207`(和={sum(W):.3f}=1−pers, pers={v['pers']:+.2f})
→ exp094 robust projection(deg4/raw_w={v['raw_w']}, 1回)。

**{v['note']}**

> ★最適ブレンド比率は exp213 から**不変**(nested-OOS 再最適で利得ゼロ)。差替の利得は「同一 recipe で良いアーム」の drop-in。
> 判断軸 = honest 773 CV(=private 期待)。両差替アームは LB−CV favorable(exp219 −1.25 / CB −0.21)。**推定 public LB ≈ {v['pub']:.2f}**(exp213 safe 7.348 参照)。

## アタッチ必須データセット
| データ | Kaggle パス(冒頭 CONFIG セルで指定)| 要否 |
|---|---|---|
| コンペデータ | `COMP_DIR`(train/ test/ sample_submission.csv)| **必須** |
| **exp202_train_aug50.parquet** | `TRAIN_PARQUET`(~594MB, exp202 と同一 = CB が消費)| **必須**(CB arm)|
| exp176 U2Net 重み | `CNN_WEIGHTS_DIR`(fold0..4.pt+norm.pkl)| **必須**(CNN arm)|
| **exp207 WARP bundle** | `WARP_DEPLOY_DIR`(deploy_warp.py+warp_raw_bundle.pt)| **必須**(WARP arm)|

> 🗂️ **パスは次の「パス設定」セル1つに集約**(自動探索なし)。**4パスを実アタッチ先に書き換えるだけ**で全アームに反映。exp219 PF は自己完結(COMP_DIR のみ)。

- **Accelerator**: **GPU 必須**(CB combo は GPU で学習, U2Net も GPU)・**Internet**: Off 可・**出力**: `submission.csv`
- 構成: **Part1**=exp218 CB→`hgb_df` / **Part2**=exp219 PF→`pf_df` / **Part3**=exp176 CNN→`cnn_df` / **Part4**=exp207 WARP→`warp_df` / **Part5**=delta ブレンド+projection。
- **コスト**: PF(exp219, 4 arm: base+stiff+combined+cseg, CPU numba ~3-4h)+CB(GPU 数分)+U2Net(GPU)+WARP(数分)。**推定 ~4-6h**(上限9h内, PF 律速)。逼迫時は exp219 GPU 版 PF(`EXP/exp219/gpu/`, 20分)へ差替可。
""")


def blend_cell(v):
    W = v['w']
    return code(f'''# ===== exp222 Part 5: 4アーム delta ブレンド + exp094 projection → submission.csv =====
import os, glob
import numpy as np, pandas as pd
from pathlib import Path

W_PF, W_HGB, W_CNN, W_WARP = {W[0]:.6f}, {W[1]:.6f}, {W[2]:.6f}, {W[3]:.6f}   # 和={sum(W):.4f}=1-pers({v['pers']:+.2f}); delta 空間
# ★W_PF=exp219(cseg) / W_HGB=exp218(CatBoost) / W_CNN=exp176 / W_WARP=exp207
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, {v['raw_w']}, 4

DATA = Path(COMP_DIR)   # ← 冒頭 CONFIG セルの COMP_DIR を参照(自動探索なし)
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

m = (pf_df.merge(hgb_df, on="id", how="outer")
          .merge(cnn_df, on="id", how="outer").merge(warp_df, on="id", how="outer"))
arms = ["tvt_pf", "tvt_hgb", "tvt_cnn", "tvt_warp"]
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
    d_pf = gi["tvt_pf"].values.astype(float); d_hgb = gi["tvt_hgb"].values.astype(float)
    d_cnn = gi["tvt_cnn"].values.astype(float); d_warp = gi["tvt_warp"].values.astype(float)
    try:
        hw = pd.read_csv(DATA / "test" / (wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]
        last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values
        Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = (W_PF * (d_pf - last_tvt) + W_HGB * (d_hgb - last_tvt)
              + W_CNN * (d_cnn - last_tvt) + W_WARP * (d_warp - last_tvt))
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
        final = (W_PF * d_pf + W_HGB * d_hgb + W_CNN * d_cnn + W_WARP * d_warp); n_raw += 1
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
      f"| tvt mean={{submission['tvt'].mean():.2f}} std={{submission['tvt'].std():.2f}}")
assert len(submission) == len(sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
''')


CAP_CB = code('# === exp222: capture exp218 CatBoost submission as hgb_df (exp218 DEPLOY names output `pred_df`) ===\n'
              'hgb_df = pred_df[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_hgb"})\n'
              'print("hgb_df(CB):", hgb_df.shape, "| tvt mean", float(hgb_df["tvt_hgb"].mean()))\n')
CAP_PF = code('# === exp222: capture exp219 cseg-PF submission as pf_df (exp219 DEPLOY names output `sub`) ===\n'
              'pf_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_pf"})\n'
              'assert abs(float(pf_df["tvt_pf"].mean()) - float(hgb_df["tvt_hgb"].mean())) > 1e-6, \\\n'
              '    "pf_df == hgb_df: captured stale variable!"\n'
              'print("pf_df(exp219):", pf_df.shape, "| tvt mean", float(pf_df["tvt_pf"].mean()))\n')
CAP_CNN = code('# === exp222: capture exp176 CNN submission as cnn_df ===\n'
               'cnn_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_cnn"})\n'
               'assert abs(float(cnn_df["tvt_cnn"].mean()) - float(pf_df["tvt_pf"].mean())) > 1e-9, \\\n'
               '    "cnn_df == pf_df: captured stale variable!"\n'
               'print("cnn_df:", cnn_df.shape, "| tvt mean", float(cnn_df["tvt_cnn"].mean()))\n')
CAP_WARP = code('# === exp222: capture exp207 WARP submission as warp_df (exp207 DEPLOY names output `sub`) ===\n'
                'warp_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_warp"})\n'
                'assert abs(float(warp_df["tvt_warp"].mean()) - float(cnn_df["tvt_cnn"].mean())) > 1e-9, \\\n'
                '    "warp_df == cnn_df: captured stale variable!"\n'
                'print("warp_df:", warp_df.shape, "| tvt mean", float(warp_df["tvt_warp"].mean()))\n')


def build(name, v):
    cells = [cell0(name, v)]
    cells.append(md("---\n## 🗂️ パス設定(★このセルの4パスだけ書き換える) — 全アームがここを参照(自動探索なし)"))
    cells.append(CONFIG_CELL)
    cells.append(md("---\n# Part 1 · ★exp218 tuned CatBoost(GPU, aug_top50)→ `hgb_df`(CV 8.225 / LB 8.011)"))
    cells += patch_cb(nb_cb["cells"][2:])       # skip exp218 title(0)+ own path cell(1)
    cells.append(CAP_CB)
    cells.append(md("---\n# Part 2 · ★exp219 cseg-anchor PF(0.65·selector_decorr+0.35·cseg ⊕ 崩壊井UK救済)→ `pf_df`(CV 9.352 / LB 8.098)"))
    cells += patch_pf(nb_pf["cells"][1:])       # skip exp219 title(0)
    cells.append(CAP_PF)
    cells.append(md("---\n# Part 3 · exp176 refined31 U2Net → `cnn_df`(CV 9.259 / LB 9.107)"))
    cells += patch_cnn(nb_cnn["cells"][1:])
    cells.append(CAP_CNN)
    cells.append(md("---\n# Part 4 · exp207_raw 純GR WARP 5-fold → `warp_df`(CV 11.31 / LB 9.422)"))
    cells += patch_warp(nb_warp["cells"][1:])
    cells.append(CAP_WARP)
    cells.append(md(f"---\n# Part 5 · 4アーム delta ブレンド + projection → `submission.csv`(variant `{name}`)"))
    cells.append(blend_cell(v))
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_exp222_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} | cells={len(cells)} | w={v['w']} pers={v['pers']} raw_w={v['raw_w']}")


if __name__ == '__main__':
    for name, v in VARIANTS.items():
        build(name, v)

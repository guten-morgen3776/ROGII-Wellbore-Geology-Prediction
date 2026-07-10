"""exp213 — 提出NB生成: exp209(3アーム)に ★WARP(exp207_raw)を追加し PF を exp211 に差替えた 4アーム版。

= exp209 の 3アーム提出NB(HGB exp202 ⊕ PF exp169C ⊕ CNN exp176 + projection)を:
  - PF アーム: exp169 Blend C NB → **exp211 Blend C-decorr NB**(selector_decorr ⊕ UK救済)
  - **WARP アーム新設**: exp207_raw NB(純GR WARP 5-fold, パスは glob フォールバックへパッチ)
した 4アーム delta ブレンド + exp094 projection。weights は finalize213.py の推奨点。

Run: EXP/exp008/.venv/bin/python EXP/exp213/build_submission_nb.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
HGB_NB = os.path.join(ROOT, 'EXP', 'exp202', 'submission_exp202_nb.ipynb')
PF_NB = os.path.join(ROOT, 'EXP', 'exp211', 'submission_exp211_blendC_decorr_nb.ipynb')  # ★exp169→exp211
CNN_NB = os.path.join(ROOT, 'EXP', 'exp176', 'submission_exp176_r31_pf160_nb.ipynb')
WARP_NB = os.path.join(ROOT, 'EXP', 'exp207', 'submission_exp207_warp_raw.ipynb')          # ★新設

# finalize213.py/riskcheck213.py の確定操作点(pf/hgb/cnn/warp, pers de-shrink, projection raw_w)。
# 敵対検証WF(w2i71abhc)= GO-WITH-CAVEAT。safe=全軸頑健(warp抜きでも p95<0)、private=best CV だが warp依存。
VARIANTS = {
    # ★本命(private-safe 枠): 全軸頑健。易harm +0.11 のみ・warp を抜いても exp209 に p95−0.048 で勝つ。
    'safe':    dict(w=(0.22, 0.495, 0.22, 0.165), pers=-0.10, raw_w=0.30,
                    cv=7.640, pub=7.07, priv=7.640,
                    note='易harm制約付き安全点(warp0.165)。honest CV+proj 7.640 / exp209(8.009)−0.37。'
                         '全軸頑健(bootstrap p95−0.28 P=1.0, warp抜きでも p95−0.048)。'),
    # 積極枠(best honest CV): warp0.23。honest CV 最良だが利得の77%が warp 依存。
    'private': dict(w=(0.1725, 0.5175, 0.23, 0.23), pers=-0.15, raw_w=0.30,
                    cv=7.572, pub=6.97, priv=7.572,
                    note='best honest CV 点(warp0.23)。honest CV+proj 7.572 / exp209−0.44。'
                         'bootstrap p95−0.29 P=1.0 だが利得77%が warp 依存(reshape-only p95+0.04)。'),
}


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.splitlines(keepends=True)}


# ============ ★パス一括管理セル(冒頭)============
# 自動探索なし。ここの4行だけ実アタッチパスに書き換えれば全アームに反映される。
CONFIG_CELL = code(
    "# ================= 🗂️ exp213 データセットパス一括管理 =================\n"
    "# ★ここの4パスだけを実際のアタッチ先に書き換えれば全アーム(HGB/PF/CNN/WARP)に反映される。\n"
    "#   自動探索は無し。存在チェックだけ表示するので ⚠ が出たら該当パスを直すこと。\n"
    "#   ※他アームセル内に残る '/kaggle/input...' 文字列は未使用の旧探索関数の名残(dead code, 編集不要)。\n"
    "COMP_DIR        = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'  # コンペ本体: train/ test/ sample_submission.csv\n"
    "HGB_PARQUET     = '/kaggle/input/exp202-train-aug50/exp202_train_aug50.parquet'   # exp202 HGB train特徴(~594MB)\n"
    "CNN_WEIGHTS_DIR = '/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160'           # exp176 U2Net: fold0..4.pt + norm.pkl\n"
    "WARP_DEPLOY_DIR = '/kaggle/input/exp207-warp'                                     # exp207 WARP: deploy_warp.py + warp_raw_bundle.pt\n"
    "import os as _os\n"
    "print('=== exp213 paths ===')\n"
    "for _n, _p in [('COMP_DIR', COMP_DIR), ('HGB_PARQUET', HGB_PARQUET),\n"
    "               ('CNN_WEIGHTS_DIR', CNN_WEIGHTS_DIR), ('WARP_DEPLOY_DIR', WARP_DEPLOY_DIR)]:\n"
    "    print(('  OK        ' if _os.path.exists(_p) else '  ⚠ MISSING ') + _n + ' = ' + _p)\n"
)


def _repl_line(src, match, new):
    """match を含む行を new(1行) に置換(最初の1つ)。"""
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
    """start を含む行〜end を含む行(inclusive)を new(1行)に置換。"""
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


def patch_hgb(cells):
    """exp202: dataset_path と parquet を CONFIG から。"""
    cells = [dict(c) for c in cells]
    # 元 _find_comp() は Path を返し CFG.dataset_path / "train" 等で使われる → Path でラップ(文字列だと / 演算子で TypeError)
    cells[0] = _patch_cell(cells[0], lambda s: _repl_line(s, "dataset_path = _find_comp()", "dataset_path = Path(COMP_DIR)"))
    # parquet fast-path: slim=(glob...) → slim=[HGB_PARQUET]
    for k, c in enumerate(cells):
        if c["cell_type"] == "code" and "exp202_train_aug50.parquet" in "".join(c["source"]) and "slim = (glob" in "".join(c["source"]):
            cells[k] = _patch_cell(c, lambda s: _repl_block(s, "slim = (glob.glob", "else []))", "slim = [HGB_PARQUET]"))
            break
    return cells


def patch_cnn(cells):
    """exp176: COMP と MODELS_DIR を CONFIG から。"""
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


def patch_pf(cells):
    """exp211: INPUT_DIR = find_input_dir() → COMP_DIR。"""
    cells = [dict(c) for c in cells]
    for k, c in enumerate(cells):
        if c["cell_type"] == "code" and "INPUT_DIR = find_input_dir()" in "".join(c["source"]):
            cells[k] = _patch_cell(c, lambda s: _repl_line(s, "INPUT_DIR = find_input_dir()", "INPUT_DIR = COMP_DIR"))
            break
    return cells


def patch_warp(cells):
    """exp207 cell1: ハードコード INPUT_DIR/DEPLOY_DIR を CONFIG から(自動探索なし)。"""
    cells = [dict(c) for c in cells]
    def fn(s):
        s = _repl_line(s, "INPUT_DIR  = '/kaggle/input", "INPUT_DIR = COMP_DIR")
        s = _repl_line(s, "DEPLOY_DIR = '/kaggle/input", "DEPLOY_DIR = WARP_DEPLOY_DIR")
        return s
    cells[0] = _patch_cell(cells[0], fn)
    return cells


nb_hgb = json.load(open(HGB_NB))
nb_pf = json.load(open(PF_NB))
nb_cnn = json.load(open(CNN_NB))
nb_warp = json.load(open(WARP_NB))


def cell0(name, v):
    W = v['w']
    return md(f"""# 🛢️ exp213 — 4アーム多様性ブレンド `{name}`: PF(exp211) ⊕ HGB(exp202) ⊕ CNN(exp176) ⊕ ★WARP(exp207) + projection

= exp209(★LB 7.773)の PF を **exp169C→exp211**(selector_decorr⊕UK救済)へ差替、**exp207_raw 純GR WARP** を新アーム追加。
**重み(delta空間)**: `{W[0]:.3f}·exp211 + {W[1]:.3f}·exp202 + {W[2]:.3f}·exp176 + {W[3]:.3f}·exp207`(和={sum(W):.2f}=1−pers, pers={v['pers']:+.2f})
→ exp094 robust projection(deg4/raw_w={v['raw_w']}, 1回)。

**{v['note']}** — 773 honest CV+proj≈**{v['cv']}** / 推定 pubLB+proj≈**{v['pub']}** / 推定 privLB+proj≈**{v['priv']}**。

> WARP(純GR U2Net)は残差相関 0.46-0.51 で強く脱相関 → 多様性利得 大(honest CV bootstrap P(改善)≈1.0)。
> 判断軸=honest 773 CV(=private期待)。pf/warp は public favorable draw ゆえ public LB は更に低く出る見込み。

## アタッチ必須データセット
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ | `/kaggle/input/**`(train/ test/ sample_submission.csv 自動検出) | **必須** |
| **exp202_train_aug50.parquet** | `/kaggle/input/**/exp202_train_aug50.parquet`(~594MB) | **必須**(HGB arm) |
| exp176 U2Net 重み | `/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160/`(fold0..4.pt+norm.pkl) | **必須**(CNN arm) |
| **exp207 WARP bundle** | `deploy_warp.py`+`warp_raw_bundle.pt` を含むデータセット(glob 自動検出) | **必須**(WARP arm) |

> 🗂️ **パスは次の「パス設定」セル1つに集約**(自動探索なし)。**4パス(COMP_DIR/HGB_PARQUET/CNN_WEIGHTS_DIR/WARP_DEPLOY_DIR)を実アタッチ先に書き換えるだけ**で全アームに反映される。実行時 ⚠ MISSING が出たら該当パスを直す。

- **Accelerator**: **GPU 推奨**(U2Net×2)・**Internet**: Off 可・**出力**: `submission.csv`
- 構成: **Part1**=exp202 HGB→`hgb_df` / **Part2**=exp211 PF→`pf_df` / **Part3**=exp176 CNN→`cnn_df` / **Part4**=exp207 WARP→`warp_df` / **Part5**=delta ブレンド+projection。
- **コスト**: PF(exp211, 3 arm)+U2Net(exp176)+WARP(exp207 5-fold, 軽量数分)。★**実測 推論時間 ~5-6h**(上限9h内, PF exp211 が主因)。逼迫時は各 arm N_SEEDS→64。
""")


def blend_cell(v):
    W = v['w']
    return code(f'''# ===== exp213 Part 5: 4アーム delta ブレンド + exp094 projection → submission.csv =====
import os, glob
import numpy as np, pandas as pd
from pathlib import Path

W_PF, W_HGB, W_CNN, W_WARP = {W[0]:.6f}, {W[1]:.6f}, {W[2]:.6f}, {W[3]:.6f}   # 和={sum(W):.4f}=1-pers({v['pers']:+.2f}); delta 空間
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


CAP_HGB = code('# === exp213: capture exp202 HGB submission as hgb_df ===\n'
               'hgb_df = pred_df[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_hgb"})\n'
               'print("hgb_df:", hgb_df.shape, "| tvt mean", float(hgb_df["tvt_hgb"].mean()))\n')
CAP_PF = code('# === exp213: capture exp211 PF submission as pf_df (exp211 DEPLOY names output `sub`) ===\n'
              'pf_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_pf"})\n'
              'assert abs(float(pf_df["tvt_pf"].mean()) - float(hgb_df["tvt_hgb"].mean())) > 1e-6, \\\n'
              '    "pf_df == hgb_df: captured stale variable!"\n'
              'print("pf_df:", pf_df.shape, "| tvt mean", float(pf_df["tvt_pf"].mean()))\n')
CAP_CNN = code('# === exp213: capture exp176 CNN submission as cnn_df ===\n'
               'cnn_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_cnn"})\n'
               'assert abs(float(cnn_df["tvt_cnn"].mean()) - float(pf_df["tvt_pf"].mean())) > 1e-9, \\\n'
               '    "cnn_df == pf_df: captured stale variable!"\n'
               'print("cnn_df:", cnn_df.shape, "| tvt mean", float(cnn_df["tvt_cnn"].mean()))\n')
CAP_WARP = code('# === exp213: capture exp207 WARP submission as warp_df (exp207 DEPLOY names output `sub`) ===\n'
                'warp_df = sub[["id", "tvt"]].copy().rename(columns={"tvt": "tvt_warp"})\n'
                'assert abs(float(warp_df["tvt_warp"].mean()) - float(cnn_df["tvt_cnn"].mean())) > 1e-9, \\\n'
                '    "warp_df == cnn_df: captured stale variable!"\n'
                'print("warp_df:", warp_df.shape, "| tvt mean", float(warp_df["tvt_warp"].mean()))\n')


def build(name, v):
    cells = [cell0(name, v)]
    cells.append(md("---\n## 🗂️ パス設定(★このセルの4パスだけ書き換える) — 全アームがここを参照(自動探索なし)"))
    cells.append(CONFIG_CELL)
    cells.append(md("---\n# Part 1 · exp202 aug_top50 単一HGB → `hgb_df`(CV 8.354 / LB 8.139)"))
    cells += patch_hgb(nb_hgb["cells"][1:])
    cells.append(CAP_HGB)
    cells.append(md("---\n# Part 2 · ★exp211 Blend C-decorr(selector_decorr ⊕ 崩壊井UK救済)→ `pf_df`(CV 9.571)"))
    cells += patch_pf(nb_pf["cells"][1:])
    cells.append(CAP_PF)
    cells.append(md("---\n# Part 3 · exp176 refined31 U2Net → `cnn_df`(CV 9.259 / LB 9.107)"))
    cells += patch_cnn(nb_cnn["cells"][1:])
    cells.append(CAP_CNN)
    cells.append(md("---\n# Part 4 · ★exp207_raw 純GR WARP 5-fold → `warp_df`(CV 11.31 / LB 9.422)"))
    cells += patch_warp(nb_warp["cells"][1:])
    cells.append(CAP_WARP)
    cells.append(md(f"---\n# Part 5 · 4アーム delta ブレンド + projection → `submission.csv`(variant `{name}`)"))
    cells.append(blend_cell(v))
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_exp213_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} | cells={len(cells)} | w={v['w']} pers={v['pers']} raw_w={v['raw_w']}")


if __name__ == '__main__':
    for name, v in VARIANTS.items():
        build(name, v)

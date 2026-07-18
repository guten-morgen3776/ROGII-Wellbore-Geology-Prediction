"""
exp253 提出ノート生成: film_e6(e6 ボトルネックに GeomFiLM 追加した WARP)standalone(raw / EMA)。

exp207 [build_sub_nb.py](../exp207/build_sub_nb.py) と同一構成(可視井=物理 / 隠し井=WARP 5-fold
アンサンブル)。deploy_geom.py を import。

★アタッチ: deploy_geom.py + warp_film_e6_{raw,ema}_bundle.pt を1つのデータセットに置く。

  ../exp008/.venv/bin/python build_sub_nb.py
出力: submission_exp253_film_e6_raw.ipynb / submission_exp253_film_e6_ema.ipynb
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))


def _src(lines):
    t = "\n".join(lines).split("\n")
    return [p + "\n" for p in t[:-1]] + [t[-1]]


def md(*l): return {"cell_type": "markdown", "metadata": {}, "source": _src(l)}
def code(*l): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _src(l)}


def cell0(variant):
    cv = {"raw": "10.9135", "ema": "11.2006"}[variant]
    return md(
        f"# exp253 — film_e6 WARP standalone 提出 ({variant})",
        "",
        "**film_e6** = 純GR WARP(dTVT cumsum 積分, 6段, 100ep)の **e6 ボトルネック(唯一の迂回不能な位置)に",
        "幾何 conditioned な GeomFiLM(`y*(1+γ(geom))+β(geom)`)を追加**したモデル。exp207 の WARP に対する",
        "clean な A/B(モデルだけ差し替え、特徴・学習枠・fold は同一)。",
        "",
        f"- **honest 5-fold OOF({variant}) = {cv}**(exp207 base {'11.3089' if variant=='raw' else '11.4567'} から",
        f"  {'−0.395' if variant=='raw' else '−0.256'}。persist 15.9099✓)。",
        "- 目的 = **CV 改善が LB に転移するか**の確認。exp207 WARP raw の LB アンカーは **9.422**(CV 11.3089)。",
        "  CV −0.395 が同率転移すれば LB ≈ 9.03 の見込み。",
        "- ⚠ 5-fold の 95%CI は 0 を跨ぐ(有意未満)。単体 LB は PF系(exp201 8.604)に届かない。",
        "  価値は blend アームとしての脱相関(exp213/222 の WARP 枠差替候補)。",
        "",
        "## アタッチが必要な外部データセット",
        "| 種別 | Kaggle 上の絶対パス | 必須 |",
        "|---|---|---|",
        "| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction/` | **必須** |",
        f"| film_e6 コード+重み | `deploy_geom.py` と `warp_film_e6_{variant}_bundle.pt` を含むデータセット | **必須** |",
        "",
        "- **★次セルの `INPUT_DIR` / `DEPLOY_DIR` を実際の添付パスに書き換えて実行**(自動検知なし)。",
        "  `DEPLOY_DIR` = `deploy_geom.py` と `warp_film_e6_*_bundle.pt` を置いたデータセットのディレクトリ。",
        "- **Accelerator**: GPU(CUDA)推奨(無くても CPU 可)。 **Internet**: Off で可。 **出力**: `submission.csv`。",
    )


def cell1(variant):
    return code(
        "import os, sys, glob, time, warnings",
        "warnings.filterwarnings('ignore')",
        "import numpy as np, pandas as pd, torch",
        "",
        "# ================= 🗂️ パス設定(必要なら書き換え) =================",
        "INPUT_DIR  = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'  # コンペデータ",
        "DEPLOY_DIR = '/kaggle/input/exp253-film-e6'   # deploy_geom.py と warp_film_e6_*_bundle.pt",
        f"VARIANT    = '{variant}'   # このノートは {variant}",
        "# =================================================================",
        "",
        "for _n, _p in [('INPUT_DIR', INPUT_DIR), ('DEPLOY_DIR', DEPLOY_DIR),",
        "               ('deploy_geom.py', os.path.join(DEPLOY_DIR, 'deploy_geom.py')),",
        "               (f'bundle', os.path.join(DEPLOY_DIR, f'warp_film_e6_{VARIANT}_bundle.pt'))]:",
        "    print(('OK  ' if os.path.exists(_p) else '⚠ MISSING ') + _n + '  ->  ' + _p)",
        "",
        "TRAIN_DIR = os.path.join(INPUT_DIR, 'train'); TEST_DIR = os.path.join(INPUT_DIR, 'test')",
        "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
        "sys.path.insert(0, DEPLOY_DIR)",
        "import deploy_geom as D",
        "models = D.load_bundle(os.path.join(DEPLOY_DIR, f'warp_film_e6_{VARIANT}_bundle.pt'), DEVICE)",
        "print('device =', DEVICE, '| loaded', len(models), 'folds | film_e6', VARIANT)",
    )


CELL2 = code(
    "# ===== submission.csv 生成(可視井=物理 / 隠し井=film_e6 5-fold アンサンブル)=====",
    "def load_well(wid, base):",
    "    return (pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv')),",
    "            pd.read_csv(os.path.join(base, f'{wid}__typewell.csv')))",
    "",
    "hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))",
    "test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]",
    "sample = pd.read_csv(os.path.join(INPUT_DIR, 'sample_submission.csv'))",
    "sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)",
    "train_wids = set(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))",
    "",
    "rows = []; t0 = time.time(); n_warp = 0; n_phys = 0",
    "for wi, wid in enumerate(test_wells):",
    "    hw_te, tw_te = load_well(wid, TEST_DIR)",
    "    tvt_phys = None; tw_ref = tw_te",
    "    if wid in train_wids:                       # 可視井: 物理",
    "        try:",
    "            hw_tr, tw_tr = load_well(wid, TRAIN_DIR)",
    "            hw_te['TVT_input'] = hw_tr['TVT_input'].values",
    "            tvt_phys = D.tvt_from_contacts(hw_tr, tw_tr); tw_ref = tw_tr",
    "        except Exception:",
    "            tvt_phys = None",
    "    out_full = hw_te['TVT_input'].values.astype(float).copy()",
    "    if tvt_phys is None:                         # 隠し井: film_e6 アンサンブル",
    "        try:",
    "            S = D.build_gr_features_one(hw_te, tw_ref)",
    "            if S is not None:",
    "                out_full[S['ev_index']] = D.predict_ensemble(models, S, DEVICE)",
    "                n_warp += 1",
    "            else:",
    "                lk = hw_te['TVT_input'].dropna(); fill = float(lk.iloc[-1]) if len(lk) else 0.0",
    "                out_full = hw_te['TVT_input'].fillna(fill).values.astype(float)",
    "        except Exception as e:",
    "            lk = hw_te['TVT_input'].dropna(); fill = float(lk.iloc[-1]) if len(lk) else 0.0",
    "            out_full = hw_te['TVT_input'].fillna(fill).values.astype(float)",
    "    else:",
    "        n_phys += 1",
    "    ws = sample[sample['well'] == wid]",
    "    for _, row in ws.iterrows():",
    "        ridx = int(row['row_idx'])",
    "        tvt = float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(out_full[ridx])",
    "        rows.append({'id': row['id'], 'tvt': tvt})",
    "    if (wi + 1) % 20 == 0:",
    "        print(f'  {wi+1}/{len(test_wells)} wells  {time.time()-t0:.0f}s  (warp={n_warp} phys={n_phys})')",
    "",
    "sub = pd.DataFrame(rows); sub.to_csv('submission.csv', index=False)",
    "assert sub['id'].isin(sample['id']).all() and len(sub) == len(sample), 'id 被覆が sample と不一致'",
    "print(f'\\nDONE: {len(sub)} rows  film_e6井={n_warp} 物理井={n_phys}  {time.time()-t0:.0f}s  variant={VARIANT}')",
    "print(sub.head())",
)


def build(variant):
    nb = {"cells": [cell0(variant), cell1(variant), CELL2],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_exp253_film_e6_{variant}.ipynb")
    with open(out, "w") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    for v in ("raw", "ema"):
        build(v)

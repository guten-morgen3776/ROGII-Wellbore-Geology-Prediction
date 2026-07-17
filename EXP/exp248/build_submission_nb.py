"""exp248 提出NB生成 — e221 = full249(249特徴) + exp221系 level特徴(14) の 5fold LGB。

honest 773 CV = **7.3374**(full249 7.8770 から −0.540)。[[exp248]] README 参照。

構成(3部品の合体):
  ① exp221 の PF エンジン(env/engine/stiff/cseg/deploy)を **verbatim 再利用** し、deploy だけ patch:
     - exp219 の deploy(UK_CELL 入り)を土台に **K16_CELL(exp195)を追加**(exp221 は UK を K16 に "置換" したが、
       e221 は **uk_d と exp195_d の両方を特徴に使う**ので両方必要)。
     - `setup_globals` が UK 参照 + K16 field/κ の **両方**を構築。
     - `pf_predict`(blend だけ返す)→ **`pf_arms`(全中間出力を dict で返す)** に置換。
       ★学習時の特徴は全井 OOF だったので、**uk/k16 は gate 発火井だけでなく全井で計算**する。
  ② full249 の 249特徴を online build(yiyu source, is_train=False)= exp243 test_full249_infer.py と同一。
     ※full249 の booster は **不要**(e221 の LGB が 249 生特徴を直接食う)。source.py と feature_columns.json のみ使用。
  ③ 263特徴を組んで e221 5fold LGB で drift 予測 → TVT = last_tvt + mean(drift) → submission.csv

パスは CLAUDE.md 準拠で **先頭の CONFIG セル1つに集約**(自動探索なし)。

  EXP/exp008/.venv/bin/python EXP/exp248/build_submission_nb.py
出力: submission_exp248_e221_nb.ipynb
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in ["EXP/exp169", "EXP/exp211", "EXP/exp219", "EXP/exp221"]:
    sys.path.insert(0, os.path.join(ROOT, p))

_s = importlib.util.spec_from_file_location("b221_build", os.path.join(ROOT, "EXP", "exp221", "build_submission.py"))
B221 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B221)
B219 = B221.B219
B211 = B219.B211

CELL_ENV = B221.CELL_ENV
CELL_ENGINE = B221.CELL_ENGINE
CELL_STIFF = B221.CELL_STIFF
SEG_CELL = B221.SEG_CELL
K16_CELL = B221.K16_CELL
UK_CELL = B221.UK_CELL
LAM_CSEG = B221.LAM_CSEG

E221_FEATS = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "uk_d", "exp195_d",
              "winner211_d", "combined_d", "stiff_d", "f221_gate",
              "f221_level", "uk_level", "exp195_level", "anchor_level"]


# =============================================================== ① CONFIG(パス集約セル)
CONFIG_CELL = r'''# ===== 🗂️ パス設定 — ★ここだけ直せば全て済む(自動探索なし, CLAUDE.md 準拠)=====
import os, json
COMP_DIR    = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'   # コンペデータ(train/ test/ sample_submission.csv)
FULL249_DIR = '/kaggle/input/rogii-public-train19-lgb5fold-assets'             # yiyu full249: public_xgb_train19_source.py + feature_columns.json
E221_DIR    = '/kaggle/input/rogii-exp248-e221-lgb5fold'                       # ★我々の e221: fold{1..5}.txt + feature_columns.json

for _n, _p, _req in [('COMP_DIR', COMP_DIR, True), ('FULL249_DIR', FULL249_DIR, True), ('E221_DIR', E221_DIR, True)]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'} {_n:12s} {_p}")
for _f in [os.path.join(FULL249_DIR, 'public_xgb_train19_source.py'),
           os.path.join(FULL249_DIR, 'feature_columns.json'),
           os.path.join(E221_DIR, 'feature_columns.json')] + \
          [os.path.join(E221_DIR, f'fold{k}.txt') for k in range(1, 6)]:
    print(f"  {'OK ' if os.path.exists(_f) else '⚠ MISSING'} {_f}")

# exp221 エンジン側が使う input dir(find_input_dir を上書きして CONFIG に一本化)
def find_input_dir():
    return COMP_DIR
'''


# =============================================================== ② deploy patch(UK + K16 両方 / pf_arms)
PF_ARMS_SRC = '''def pf_arms(hw, tw, wid=None):
    """★exp248: exp221 の pf_predict を「全中間出力を返す」版に。
    学習時(exp248 build_level_feats.py)の特徴は全井 OOF なので、**uk/k16 は gate 発火井だけでなく全井で計算**する
    (exp219/exp221 の deploy は発火井のみ計算=narrow だったが、ここでは特徴として全井分が要る)。
    返り値は **絶対 TVT**(ev 点)。drift 変換 (− last_tvt) は呼出側で行う。"""
    S = prep_well(hw, tw)
    if S is None:
        return None
    ev = S['ev_index']
    preds, liks = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
    sc = {s: combine(preds, liks, s) for s in SEL_SCALES}
    p_base = sc[5.0]
    preds_s, liks_s = run_store_stiff(S, PN_STIFF, n_seeds=N_SEEDS)
    sc_s = {s: combine(preds_s, liks_s, s) for s in SEL_SCALES}
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    p_comb = combine(pc, lc, SCALE)
    beam_full = run_beam_ensemble(hw, tw); beam_ev = beam_full[ev]
    pers = S['last_known']
    code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    base_s = sc.get(scale_v, sc[5.0]); stiff_s = sc_s.get(scale_v, sc_s[5.0])
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    selector_decorr = (1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers
    cseg = run_seg_pf(S)
    anchor = (1.0 - LAM_CSEG) * selector_decorr + LAM_CSEG * cseg
    if GATE_MODE == 'decorr':
        p_decorr = (1.0 - DECORR_R) * p_base + DECORR_R * sc_s[5.0]
        dis = float(np.sqrt(np.mean((p_decorr - p_comb) ** 2)))
    else:
        dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    # ---- 救済アーム: 全井で計算(特徴として必要)。失敗時は anchor で埋める(学習時 OOF は全井有効) ----
    p_uk = None
    try:
        p_uk = uk_eval(hw, tw, wid, ev, REF, CLOUD, GPROF)
    except Exception as e:
        print('  uk_eval failed', wid, repr(e))
    if p_uk is None or len(np.asarray(p_uk)) != len(ev):
        p_uk = anchor.copy()
    p_k16 = None
    try:
        if K16_FIELD is not None:
            p_k16 = k16_eval(hw, ev)
    except Exception as e:
        print('  k16_eval failed', wid, repr(e))
    if p_k16 is None or len(np.asarray(p_k16)) != len(ev):
        p_k16 = anchor.copy()
    p_uk = np.asarray(p_uk, float); p_k16 = np.asarray(p_k16, float)
    f221 = (1.0 - g_r) * anchor + g_r * p_k16          # = exp221 winner(UK→exp195 救済)
    winner211 = (1.0 - g_r) * selector_decorr + g_r * p_uk   # = exp211 winner(cseg 無し anchor + UK 救済)
    return dict(ev=ev, last_tvt=float(S['last_tvt']),
                sel_dc=np.asarray(selector_decorr, float), cseg=np.asarray(cseg, float),
                anchor=np.asarray(anchor, float), uk=p_uk, k16=p_k16,
                combined=np.asarray(p_comb, float), stiff=np.asarray(sc_s[5.0], float),
                gate=float(g_r), f221=np.asarray(f221, float), winner211=np.asarray(winner211, float))
'''


def deploy_cell_e248(lam_cseg):
    """exp219 deploy(UK 入り, cseg anchor)を土台に K16_CELL を **追加**し、pf_predict → pf_arms に置換。"""
    cell = B219.deploy_cell_cseg(lam_cseg)
    assert UK_CELL in cell, "UK_CELL not found (exp219 deploy 前提が崩れている)"

    # (1) K16_CELL を UK_CELL の直後に追加(置換ではなく追加 = uk/k16 両方使う)
    cell = cell.replace(UK_CELL, UK_CELL + "\n\n" + K16_CELL, 1)

    # (2) setup_globals: UK 参照 + K16 field/κ を両方構築
    uk_setup = (
        "def setup_globals():\n"
        "    global REF, CLOUD, GPROF\n"
        "    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n"
        "    REF, CLOUD = build_reference(files)\n"
        "    GPROF = build_group_profiles(files)\n"
        "    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')\n"
    )
    assert uk_setup in cell, "UK setup_globals block not found"
    both_setup = (
        "def setup_globals():\n"
        "    global REF, CLOUD, GPROF, K16_FIELD, K16_KAPPA\n"
        "    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n"
        "    REF, CLOUD = build_reference(files)\n"
        "    GPROF = build_group_profiles(files)\n"
        "    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')\n"
        "    K16_FIELD, K16_KAPPA = k16_build_field_kappa(files)   # exp248: exp195(k16) も特徴に使うので構築\n"
        "    print(f'  [k16] field wells={0 if K16_FIELD is None else len(K16_FIELD)}  kappa={K16_KAPPA}')\n"
    )
    cell = cell.replace(uk_setup, both_setup, 1)

    # (3) pf_predict(blend のみ)→ pf_arms(全中間出力)に置換
    i = cell.find("def pf_predict(hw, tw, wid=None):")
    assert i > 0, "pf_predict not found"
    cell = cell[:i] + PF_ARMS_SRC

    assert "def pf_arms" in cell and "uk_eval(hw, tw, wid, ev, REF, CLOUD, GPROF)" in cell \
        and "k16_eval(hw, ev)" in cell and "k16_build_field_kappa(files)" in cell, "e248 deploy wiring failed"
    assert "def pf_predict" not in cell, "pf_predict residue"
    return cell


# =============================================================== ③ full249 特徴(online build)
FULL249_CELL = r'''# ===== full249 の 249特徴を online build(yiyu source, is_train=False)=====
# exp243/test_full249_infer.py と同一手順。manifest.json と一致する env を **import 前に**設定。
# ★full249 の booster は不要(e221 の LGB が 249 生特徴を直接食う)。source.py と feature_columns.json だけ使う。
import os, sys, json, time
from pathlib import Path
os.environ.update({
    'MODE': 'infer', 'DATA_DIR': COMP_DIR, 'N_JOBS': '4',
    'LIKPF_MSEED': '8', 'MULTISCALE': '0', 'POSTERIOR': '0', 'DIPFUSE': '0', 'TRAJ': '0',
    'LINMDZ': '0', 'GRFEATS2': '0', 'PMF': '1', 'REPSECTION': '0', 'SELFCORR': '0',
    'GEOSPECTRUM': '0', 'RATEFEAT': '0', 'DETERMINISTIC': '0', 'EVALCAL': '0',
    'GLOBALDECODE': '0', 'GEOPEARSON': '0', 'NMODES': '3', 'MODESK': '1', 'MODECONF': '1',
    'PNS': '48', 'PNP': '400',
})
os.environ.pop('SMOKE_WELLS', None)
if FULL249_DIR not in sys.path:
    sys.path.insert(0, FULL249_DIR)
import public_xgb_train19_source as pub

_t0 = time.time()
_si, _dfield = pub._build_imputers(_t0)
print(f'[full249 imputers] {time.time()-_t0:.1f}s', flush=True)
df_test = pub._build_full(Path(COMP_DIR) / 'test', False, _si, _dfield, _t0, 'test')
print(f'[full249 feats] {df_test.shape}  elapsed={time.time()-_t0:.1f}s', flush=True)
BASE249 = json.load(open(os.path.join(FULL249_DIR, 'feature_columns.json')))
assert len(BASE249) == 249, len(BASE249)
assert all(c in df_test.columns for c in BASE249), 'full249 特徴が欠けている'
assert 'last_tvt' in df_test.columns and 'id' in df_test.columns
'''


# =============================================================== ④ arms → 特徴 → e221 予測 → submission
ASSEMBLE_CELL = r'''# ===== exp221系 level特徴(14)を test 井ごとに計算 → 263特徴 → e221 5fold LGB → submission.csv =====
import os, glob, json, time
import numpy as np, pandas as pd
import lightgbm as lgb

TRAIN_DIR = os.path.join(COMP_DIR, 'train'); TEST_DIR = os.path.join(COMP_DIR, 'test')
hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))
test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
print(f'test wells = {len(test_wells)}')

setup_globals()      # UK 参照 + k16 field/κ を構築

_t0 = time.time(); recs = []; n_ok = 0; n_fail = 0
for wi, wid in enumerate(test_wells):
    try:
        hw_te, tw_te = load_well(wid, TEST_DIR)
        A = pf_arms(hw_te, tw_te, wid)
    except Exception as e:
        print('  pf_arms failed', wid, repr(e)); A = None
    if A is None:
        n_fail += 1; continue
    n_ok += 1
    lt = A['last_tvt']; ev = A['ev']; n = len(ev)
    d = lambda a: np.asarray(a, float) - lt          # ★学習と同じ drift 空間(TVT − last_tvt)
    f221 = d(A['f221']); anchor = d(A['anchor']); uk = d(A['uk']); k16 = d(A['k16'])
    recs.append(pd.DataFrame({
        'id': [f'{wid}_{int(i)}' for i in ev],
        'f221_d': f221, 'f221_anchor_d': anchor, 'sel_dc_d': d(A['sel_dc']), 'cseg_d': d(A['cseg']),
        'uk_d': uk, 'exp195_d': k16, 'winner211_d': d(A['winner211']),
        'combined_d': d(A['combined']), 'stiff_d': d(A['stiff']),
        'f221_gate': np.full(n, A['gate']),
        'f221_level': np.full(n, f221.mean()), 'uk_level': np.full(n, uk.mean()),
        'exp195_level': np.full(n, k16.mean()), 'anchor_level': np.full(n, anchor.mean()),
    }))
    if (wi + 1) % 10 == 0:
        print(f'  arms {wi+1}/{len(test_wells)}  {time.time()-_t0:.0f}s (ok={n_ok} fail={n_fail})', flush=True)

E = pd.concat(recs, ignore_index=True)
print(f'[arms] {E.shape}  ok={n_ok} fail={n_fail}  {time.time()-_t0:.0f}s')

work = df_test.merge(E, on='id', how='left')
assert len(work) == len(df_test), 'merge で行数が変わった'
_miss = work['f221_d'].isna().sum()
print(f'[merge] {work.shape}  arms 欠損行={_miss} ({_miss/len(work):.2%})  ※欠損は LGB が NaN として扱う')

FEATS = json.load(open(os.path.join(E221_DIR, 'feature_columns.json')))
assert len(FEATS) == 263, len(FEATS)
assert all(c in work.columns for c in FEATS), [c for c in FEATS if c not in work.columns][:10]
X = work[FEATS].replace([np.inf, -np.inf], np.nan).astype(np.float32)
boosters = [lgb.Booster(model_file=os.path.join(E221_DIR, f'fold{k}.txt')) for k in range(1, 6)]
drift = np.mean([b.predict(X[b.feature_name()].to_numpy(np.float32)) for b in boosters], axis=0)
tvt = work['last_tvt'].to_numpy(float) + drift
print(f'[e221] drift mean/std = {drift.mean():+.3f}/{drift.std():.3f}   tvt mean/std = {tvt.mean():.1f}/{tvt.std():.1f}')

pred_map = dict(zip(work['id'].astype(str).values, tvt))
sample = pd.read_csv(os.path.join(COMP_DIR, 'sample_submission.csv'))
sample['well'] = sample['id'].str[:8]
# 評価ゾーン以外(=TVT_input 既知)の id は sample に含まれないが、念のため欠損は井の last_tvt で埋める
lt_map = dict(zip(work['id'].astype(str).values, work['last_tvt'].to_numpy(float)))
well_lt = work.groupby(work['id'].str[:8])['last_tvt'].first().to_dict()
vals = []
for i in sample['id'].astype(str).values:
    v = pred_map.get(i)
    if v is None or not np.isfinite(v):
        v = well_lt.get(i[:8], 0.0)
    vals.append(float(v))
sub = pd.DataFrame({'id': sample['id'].values, 'tvt': vals})
sub.to_csv('submission.csv', index=False)
assert sub['tvt'].notna().all() and np.isfinite(sub['tvt'].values).all(), 'NaN/inf in submission!'
print(f'\nDONE: {len(sub)} rows  {time.time()-_t0:.0f}s')
print(sub.head())
'''


MD = (
    "# ROGII Wellbore — 提出: **exp248 e221** = full249(249特徴) + exp221系 level特徴(14) の 5fold LGB\n\n"
    "**honest 773 CV = 7.3374**(full249 raw 7.8770 から **−0.540**)。level 5.434 / swing 4.931。\n"
    "[[exp248]] の公平難易度検定で **易井を含む全帯で full249 に勝つ**ことを確認済(tail 蜃気楼でない)。\n\n"
    "## 構成\n\n"
    "```text\n"
    "full249 の 249特徴(yiyu source, online build)\n"
    " + exp221系 level特徴 14(f221/anchor/sel_dc/cseg/uk/exp195/winner211/combined/stiff/gate + 4 level)\n"
    " = 263特徴 -> e221 5fold LGB(drift 回帰) -> TVT = last_tvt + mean(5fold drift)\n"
    "```\n\n"
    "exp221 の PF エンジン(env/engine/stiff/cseg/deploy)は **verbatim 再利用**。deploy のみ patch:\n"
    "- exp219 deploy(UK 入り)を土台に **K16_CELL(exp195)を追加**(exp221 は UK→K16 の *置換* だったが、\n"
    "  e221 は `uk_d` と `exp195_d` の **両方**を特徴に使うため両方必要)。\n"
    "- `pf_predict`(blend のみ)→ **`pf_arms`(全中間出力)**。★**uk/k16 は全井で計算**(学習時の特徴が全井 OOF のため。\n"
    "  exp219/221 の deploy は発火井のみ=narrow だった → ここが実行時コスト増の主因)。\n\n"
    "## 🗂️ 必要なアタッチ(先頭 CONFIG セルに集約)\n\n"
    "| データセット | Kaggle パス | 要否 |\n"
    "|---|---|---|\n"
    "| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須**(自動マウント)|\n"
    "| yiyu full249 assets | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | **必須**(`public_xgb_train19_source.py` + `feature_columns.json`。※booster は不要)|\n"
    "| ★e221 models(本exp) | `/kaggle/input/rogii-exp248-e221-lgb5fold` | **必須**(`fold{1..5}.txt` + `feature_columns.json`)|\n\n"
    "Accelerator: **CPU** / Internet: **Off** / 出力: `submission.csv`\n\n"
    "⚠ 実行時間: PF 4アーム×seed + beam + cseg(exp221 ≈3h)+ **UK/k16 全井**(exp221 は 8% のみ)+ full249 特徴 build。\n"
    "9h 制限に対する余裕は要実測(可視 3 井マウントでの smoke で per-well コストを確認すること)。\n"
)


def make_nb(md, cells):
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    for c in cells:
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                            "outputs": [], "source": c.splitlines(keepends=True)})
    return nb


def patch_env_paths(cell):
    """★CLAUDE.md 準拠: CELL_ENV の自動探索 find_input_dir を CONFIG(COMP_DIR)参照に置換。
    CONFIG セルより後に来る CELL_ENV が find_input_dir を再定義してしまい CONFIG が上書きされるため必須。"""
    i = cell.find("def find_input_dir():")
    assert i > 0, "find_input_dir not found in CELL_ENV"
    j = cell.find("\ndef ", i + 1)          # 次の def まで
    if j < 0:
        j = len(cell)
    stub = ("def find_input_dir():\n"
            "    return COMP_DIR   # exp248: CONFIG セルに集約(自動探索は廃止, CLAUDE.md 準拠)\n")
    return cell[:i] + stub + cell[j:]


def check_imports(cells):
    """★ビルド時ガード: 各セルが使う module が「そのセルまでに import 済み」かを ast で検査。
    `json` の import 漏れで Kaggle 実行が 387s(full249 build 完了後)に落ちた実害があったため追加。
    NB はセルを順に実行するので、累積で import 済みなら OK。"""
    import ast
    imported = set()
    problems = []
    for idx, src in enumerate(cells):
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            problems.append(f"cell{idx}: SyntaxError {e}")
            continue
        # このセルの import を集める(alias 名で登録)
        cur = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    cur.add(a.asname or a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    cur.add(a.asname or a.name)
        # `mod.attr` の形で使われている名前
        used = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                used.add(n.value.id)
        avail = imported | cur
        for m in ("json", "os", "sys", "glob", "time", "np", "pd", "lgb", "math", "warnings"):
            if m in used and m not in avail:
                problems.append(f"cell{idx}: `{m}` を使うが import されていない")
        imported |= cur
    return problems


def main():
    deploy = deploy_cell_e248(LAM_CSEG)
    env = patch_env_paths(CELL_ENV)
    cells = [CONFIG_CELL, env, CELL_ENGINE, CELL_STIFF, SEG_CELL, deploy, FULL249_CELL, ASSEMBLE_CELL]
    nb = make_nb(MD, cells)

    # ---- 検証: CLAUDE.md の「パス集約」ルール + 型の健全性 ----
    joined = "\n".join(cells[1:])   # CONFIG 以外
    stray = [ln.strip() for ln in joined.splitlines()
             if "/kaggle/input" in ln and not ln.strip().startswith("#")]
    if stray:
        print("⚠ CONFIG 以外に /kaggle/input のハードコードが残存(要確認):")
        for s in stray[:10]:
            print("   ", s)
    else:
        print("[ok] /kaggle/input のハードコードは CONFIG セルのみ")
    assert "def pf_arms" in deploy and "def pf_predict" not in deploy
    assert "K16_FIELD, K16_KAPPA = k16_build_field_kappa(files)" in deploy
    assert "uk_eval" in deploy and "build_reference" in deploy, "UK machinery が消えている"

    # ★import 漏れガード(json 漏れで Kaggle 387s 地点で落ちた実害あり)
    probs = check_imports(cells)
    if probs:
        for p in probs:
            print("🔴", p)
        raise AssertionError(f"import チェック失敗: {len(probs)} 件")
    print("[ok] 全セルの import チェック PASS")

    out = os.path.join(HERE, "submission_exp248_e221_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"[saved] {out}  cells={len(nb['cells'])}  deploy_len={len(deploy)}")
    print(f"  e221 feats = {len(E221_FEATS)} (263 = 249 + 14)")


if __name__ == "__main__":
    main()

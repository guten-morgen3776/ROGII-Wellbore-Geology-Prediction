"""exp250 提出NB生成 — e221_noUK = full249(249) + exp221系 level特徴10 = 259特徴 の 5fold LGB。

honest 773 CV = **7.7123**(full249 7.8770 から −0.165)。[[exp248]] e221(263, CV 7.3374)から
**生の UK族4列(uk_d/exp195_d/uk_level/exp195_level)を除去**した版。狙いは CV でなく
**favorable gap の回復**([[exp248]] は CV 最良 7.3374 でも LB 7.727 = gap +0.390 で大幅非転移)。

[[exp248]] の builder を **verbatim 再利用**し、変更は3点のみ:
  ① pf_arms を **narrow 版**に(下記 ★)
  ② 特徴 14 → **10列**(生UK族を除去)
  ③ CONFIG の models パス → exp250

★**narrow 化(exp250 最大の利点)**: 生の uk_d/exp195_d を特徴から外したので、**uk/k16 は gate 発火井
(g>0, 62井=8%)でしか要らない**。
    f221      = (1−g)·anchor  + g·k16   → g=0 なら f221 = anchor      (k16 不要)
    winner211 = (1−g)·sel_dc  + g·uk    → g=0 なら winner211 = sel_dc  (uk 不要)
学習時([[exp248]] build_level_feats.py も同じ式で全井 k16/uk から生成)と **数学的に厳密一致**したまま、
exp248 の「UK/k16 を全井計算」(= 9h 逼迫の主因)を **exp221 と同じ narrow コストへ戻せる**。

  EXP/exp008/.venv/bin/python EXP/exp250/build_submission_nb.py
出力: submission_exp250_e221_nouk_nb.ipynb
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in ["EXP/exp169", "EXP/exp211", "EXP/exp219", "EXP/exp221"]:
    sys.path.insert(0, os.path.join(ROOT, p))

# exp248 の builder を再利用(CELL_ENV/K16_CELL/UK_CELL/FULL249_CELL/make_nb/check_imports/patch_env_paths)
_s = importlib.util.spec_from_file_location("b248_build", os.path.join(ROOT, "EXP", "exp248", "build_submission_nb.py"))
B248 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B248)
B219, B221 = B248.B219, B248.B221
UK_CELL, K16_CELL, LAM_CSEG = B248.UK_CELL, B248.K16_CELL, B248.LAM_CSEG

# exp250 = exp248 の 14列 から 生UK族4列を除去した 10列(EXP/exp250/run.py の KEEP と一致)
KEEP = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "winner211_d",
        "combined_d", "stiff_d", "f221_gate", "f221_level", "anchor_level"]
DROPPED = ["uk_d", "exp195_d", "uk_level", "exp195_level"]


# =============================================================== ① CONFIG
CONFIG_CELL = r'''# ===== 🗂️ パス設定 — ★ここだけ直せば全て済む(自動探索なし, CLAUDE.md 準拠)=====
import os, json
COMP_DIR    = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'   # コンペデータ(train/ test/ sample_submission.csv)
FULL249_DIR = '/kaggle/input/rogii-public-train19-lgb5fold-assets'             # yiyu full249: public_xgb_train19_source.py + feature_columns.json
E250_DIR    = '/kaggle/input/rogii-exp250-e221-nouk-lgb5fold'                  # ★exp250: fold{1..5}.txt + feature_columns.json(259)

for _n, _p in [('COMP_DIR', COMP_DIR), ('FULL249_DIR', FULL249_DIR), ('E250_DIR', E250_DIR)]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'} {_n:12s} {_p}")
for _f in [os.path.join(FULL249_DIR, 'public_xgb_train19_source.py'),
           os.path.join(FULL249_DIR, 'feature_columns.json'),
           os.path.join(E250_DIR, 'feature_columns.json')] + \
          [os.path.join(E250_DIR, f'fold{k}.txt') for k in range(1, 6)]:
    print(f"  {'OK ' if os.path.exists(_f) else '⚠ MISSING'} {_f}")

def find_input_dir():
    return COMP_DIR
'''


# =============================================================== ② deploy(narrow pf_arms)
PF_ARMS_NARROW = '''def pf_arms(hw, tw, wid=None):
    """★exp250: exp221 の pf_predict を「中間出力を返す」版に。ただし [[exp248]] と違い **narrow**。
    exp250 は生の uk_d/exp195_d を特徴から外したので、**uk/k16 は gate 発火井(g>0, 8%)でしか要らない**:
        f221      = (1-g)*anchor + g*k16  -> g=0 なら anchor  (k16 不要)
        winner211 = (1-g)*sel_dc + g*uk   -> g=0 なら sel_dc   (uk 不要)
    学習時(exp248 build_level_feats.py, 全井 k16/uk から同式で生成)と **数学的に厳密一致**。
    exp248 の「全井計算」(9h 逼迫の主因)を exp221 と同じコストに戻す。
    返り値は **絶対 TVT**(ev 点)。drift 変換 (- last_tvt) は呼出側。"""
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
    selector_decorr = np.asarray((1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers, float)
    cseg = np.asarray(run_seg_pf(S), float)
    anchor = (1.0 - LAM_CSEG) * selector_decorr + LAM_CSEG * cseg
    if GATE_MODE == 'decorr':
        p_decorr = (1.0 - DECORR_R) * p_base + DECORR_R * sc_s[5.0]
        dis = float(np.sqrt(np.mean((p_decorr - p_comb) ** 2)))
    else:
        dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    # ---- ★narrow: g=0 なら救済項は恒等的に消えるので uk/k16 を一切呼ばない ----
    f221 = anchor.copy()
    winner211 = selector_decorr.copy()
    if g_r > 0.0:
        try:
            p_uk = uk_eval(hw, tw, wid, ev, REF, CLOUD, GPROF)
            if p_uk is not None and len(np.asarray(p_uk)) == len(ev):
                winner211 = (1.0 - g_r) * selector_decorr + g_r * np.asarray(p_uk, float)
            else:
                print('  uk_eval empty -> winner211=sel_dc', wid)
        except Exception as e:
            print('  uk_eval failed', wid, repr(e))
        try:
            if K16_FIELD is not None:
                p_k16 = k16_eval(hw, ev)
                if p_k16 is not None and len(np.asarray(p_k16)) == len(ev):
                    f221 = (1.0 - g_r) * anchor + g_r * np.asarray(p_k16, float)
                else:
                    print('  k16_eval empty -> f221=anchor', wid)
        except Exception as e:
            print('  k16_eval failed', wid, repr(e))
    return dict(ev=ev, last_tvt=float(S['last_tvt']),
                sel_dc=selector_decorr, cseg=cseg, anchor=anchor,
                combined=np.asarray(p_comb, float), stiff=np.asarray(sc_s[5.0], float),
                gate=float(g_r), f221=f221, winner211=winner211)
'''


def deploy_cell_e250(lam_cseg):
    """exp219 deploy(UK 入り, cseg anchor)に K16_CELL を追加し、pf_predict → narrow pf_arms に置換。
    UK/K16 の machinery 自体は(発火井で使うので)両方必要。"""
    cell = B219.deploy_cell_cseg(lam_cseg)
    assert UK_CELL in cell, "UK_CELL not found"
    cell = cell.replace(UK_CELL, UK_CELL + "\n\n" + K16_CELL, 1)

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
        "    K16_FIELD, K16_KAPPA = k16_build_field_kappa(files)   # 発火井の f221 救済に必要\n"
        "    print(f'  [k16] field wells={0 if K16_FIELD is None else len(K16_FIELD)}  kappa={K16_KAPPA}')\n"
    )
    cell = cell.replace(uk_setup, both_setup, 1)

    i = cell.find("def pf_predict(hw, tw, wid=None):")
    assert i > 0, "pf_predict not found"
    cell = cell[:i] + PF_ARMS_NARROW

    assert "def pf_arms" in cell and "def pf_predict" not in cell
    assert "if g_r > 0.0:" in cell and "k16_build_field_kappa(files)" in cell
    return cell


# =============================================================== ③ assemble(10列)
ASSEMBLE_CELL = r'''# ===== exp221系 level特徴(10)を test 井ごとに計算 → 259特徴 → e221_noUK 5fold LGB → submission.csv =====
import os, glob, json, time
import numpy as np, pandas as pd
import lightgbm as lgb

TRAIN_DIR = os.path.join(COMP_DIR, 'train'); TEST_DIR = os.path.join(COMP_DIR, 'test')
hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))
test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
print(f'test wells = {len(test_wells)}')

setup_globals()      # UK 参照 + k16 field/κ(発火井の救済に使う)

_t0 = time.time(); recs = []; n_ok = 0; n_fail = 0; n_fire = 0
for wi, wid in enumerate(test_wells):
    try:
        hw_te, tw_te = load_well(wid, TEST_DIR)
        A = pf_arms(hw_te, tw_te, wid)
    except Exception as e:
        print('  pf_arms failed', wid, repr(e)); A = None
    if A is None:
        n_fail += 1; continue
    n_ok += 1
    if A['gate'] > 0: n_fire += 1
    lt = A['last_tvt']; ev = A['ev']; n = len(ev)
    d = lambda a: np.asarray(a, float) - lt          # ★学習と同じ drift 空間(TVT − last_tvt)
    f221 = d(A['f221']); anchor = d(A['anchor'])
    recs.append(pd.DataFrame({
        'id': [f'{wid}_{int(i)}' for i in ev],
        'f221_d': f221, 'f221_anchor_d': anchor, 'sel_dc_d': d(A['sel_dc']), 'cseg_d': d(A['cseg']),
        'winner211_d': d(A['winner211']), 'combined_d': d(A['combined']), 'stiff_d': d(A['stiff']),
        'f221_gate': np.full(n, A['gate']),
        'f221_level': np.full(n, f221.mean()), 'anchor_level': np.full(n, anchor.mean()),
    }))
    if (wi + 1) % 10 == 0:
        print(f'  arms {wi+1}/{len(test_wells)}  {time.time()-_t0:.0f}s (ok={n_ok} fail={n_fail} gate発火={n_fire})', flush=True)

E = pd.concat(recs, ignore_index=True)
print(f'[arms] {E.shape}  ok={n_ok} fail={n_fail}  gate発火={n_fire}/{n_ok}({n_fire/max(n_ok,1):.1%}, 学習時 62/773=8%)  {time.time()-_t0:.0f}s')

work = df_test.merge(E, on='id', how='left')
assert len(work) == len(df_test), 'merge で行数が変わった'
_miss = work['f221_d'].isna().sum()
print(f'[merge] {work.shape}  arms 欠損行={_miss} ({_miss/len(work):.2%})  ※0% が正常')

FEATS = json.load(open(os.path.join(E250_DIR, 'feature_columns.json')))
assert len(FEATS) == 259, len(FEATS)
assert all(c in work.columns for c in FEATS), [c for c in FEATS if c not in work.columns][:10]
for _c in ['uk_d', 'exp195_d', 'uk_level', 'exp195_level']:
    assert _c not in FEATS, f'生UK族 {_c} が残っている(exp250 の趣旨に反する)'
X = work[FEATS].replace([np.inf, -np.inf], np.nan).astype(np.float32)
boosters = [lgb.Booster(model_file=os.path.join(E250_DIR, f'fold{k}.txt')) for k in range(1, 6)]
drift = np.mean([b.predict(X[b.feature_name()].to_numpy(np.float32)) for b in boosters], axis=0)
tvt = work['last_tvt'].to_numpy(float) + drift
print(f'[e221_noUK] drift mean/std = {drift.mean():+.3f}/{drift.std():.3f}   tvt mean/std = {tvt.mean():.1f}/{tvt.std():.1f}')

pred_map = dict(zip(work['id'].astype(str).values, tvt))
sample = pd.read_csv(os.path.join(COMP_DIR, 'sample_submission.csv'))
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
    "# ROGII Wellbore — 提出: **exp250 e221_noUK** = full249(249) + exp221系 level特徴10 = **259特徴** 5fold LGB\n\n"
    "**honest 773 CV = 7.7123**(level 5.660 / swing 5.239)。full249 raw 7.8770 から −0.165。\n\n"
    "## なぜ CV を捨てて作ったか\n\n"
    "[[exp248]] e221(263特徴)は CV **7.3374** で単体最良だったが **実測 public LB 7.727**\n"
    "(full249 raw 7.093 より **+0.634 悪化**)= 大幅非転移。gap(LB−CV)が full249 の −0.784 から **+0.390** へ。\n"
    "機序 = **生の `uk_d`/`exp195_d` を GBDT に渡し、narrow だった UK族の public 罰を全井に拡散させた**こと:\n\n"
    "| arm | CV | LB | gap |\n|---|---:|---:|---:|\n"
    "| exp117 UK | 10.6217 | 11.523 | **+0.90** |\n"
    "| exp195(k16) | 9.7766 | 10.793 | **+1.02** |\n"
    "| exp185 UK抜きGBDT | 9.0401 | 8.639 | **−0.40** |\n\n"
    "→ 本NB は **生UK族4列(`uk_d`/`exp195_d`/`uk_level`/`exp195_level`)を除去**(10列 = 259特徴)。\n"
    "**`f221_d`/`winner211_d` は残す**(UK族を含むが gate 越し8%のみ = アーム全体では public 有利 −1.20/−1.31)。\n"
    "⚠ **CV は +0.375 悪化を承知の上**。狙いは CV でなく **favorable gap の回復**で、判定は **LB 実測のみ**。\n\n"
    "## 構成\n\n"
    "```text\n"
    "full249 の 249特徴(yiyu source, online build)\n"
    " + exp221系 level特徴 10(f221/anchor/sel_dc/cseg/winner211/combined/stiff/gate + f221_level/anchor_level)\n"
    " = 259特徴 -> e221_noUK 5fold LGB(drift回帰) -> TVT = last_tvt + mean(5fold drift)\n"
    "```\n\n"
    "★**narrow 化 = [[exp248]] からの実行時間短縮**: 生 uk/exp195 を特徴から外したので\n"
    "`f221=(1−g)·anchor+g·k16` / `winner211=(1−g)·sel_dc+g·uk` より **g=0 なら救済項が恒等的に消える**。\n"
    "→ **uk/k16 は gate 発火井(8%)でのみ計算**(exp248 は全井 = 9h 逼迫の主因)。学習時と数学的に厳密一致。\n\n"
    "## 🗂️ 必要なアタッチ(先頭 CONFIG セルに集約)\n\n"
    "| データセット | Kaggle パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須**(自動)|\n"
    "| yiyu full249 assets | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | **必須**(source.py + feature_columns.json。booster 不要)|\n"
    "| ★exp250 models | `/kaggle/input/rogii-exp250-e221-nouk-lgb5fold` | **必須**(`EXP/exp250/models/` を上げる)|\n\n"
    "Accelerator: **CPU** / Internet: **Off** / 出力: `submission.csv`\n\n"
    "実行時間: full249 特徴 build ≈4.3h(200井想定, 実測 3井387s より)+ PF アーム ≈3-4h(exp221 同等)。\n"
)


def main():
    deploy = deploy_cell_e250(LAM_CSEG)
    env = B248.patch_env_paths(B248.CELL_ENV)
    cells = [CONFIG_CELL, env, B248.CELL_ENGINE, B248.CELL_STIFF, B248.SEG_CELL,
             deploy, B248.FULL249_CELL.replace("E221_DIR", "E250_DIR"), ASSEMBLE_CELL]
    nb = B248.make_nb(MD, cells)

    joined = "\n".join(cells[1:])
    stray = [ln.strip() for ln in joined.splitlines()
             if "/kaggle/input" in ln and not ln.strip().startswith("#")]
    print("[ok] /kaggle/input は CONFIG のみ" if not stray else f"⚠ stray paths: {stray[:5]}")
    probs = B248.check_imports(cells)
    if probs:
        for p in probs:
            print("🔴", p)
        raise AssertionError(f"import チェック失敗: {len(probs)} 件")
    print("[ok] 全セルの import チェック PASS")

    # 生UK族が **特徴として構築されていない**か(DataFrame のキー形 `'uk_d':` で判定。
    # 単純な `'uk_d' in cell` は assemble 内の実行時ガード行に誤ヒットするので不可)
    for c in DROPPED:
        assert f"'{c}':" not in ASSEMBLE_CELL, f"生UK族 {c} が特徴として構築されている"
    missing = [k for k in KEEP if f"'{k}':" not in ASSEMBLE_CELL]
    assert not missing, f"assemble で構築されていない KEEP 列: {missing}"
    print(f"[ok] 生UK族 {DROPPED} は特徴として構築されない / KEEP {len(KEEP)}列すべて構築される")

    out = os.path.join(HERE, "submission_exp250_e221_nouk_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"[saved] {out}  cells={len(nb['cells'])}  feats=249+{len(KEEP)}=259")


if __name__ == "__main__":
    main()

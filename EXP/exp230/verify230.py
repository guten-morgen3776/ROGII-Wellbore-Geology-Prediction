"""
exp230 提出NB 検証(ローカルでできる範囲を全部やる)。

exp230 の契約: **exp226 の PF アームだけを exp219 GPU 版に差し替えたもの**。それ以外は exp226 と同じ。
  → 検証の中心は「**変わってよいのは PF セルだけ**(+ CONFIG の preflight + GPU 衛生セル)」を機械的に担保すること。

A. exp226 の非PF code セルが **全て byte 一致** で exp230 に存在(CB/HMM/CNN/WARP/CAP/blend)。
B. exp230 の code セルは「exp226 由来 / exp219-GPU 由来 / CONFIG / 衛生」のいずれか(**素性不明セル ゼロ**)。
C. PF アームが exp219 **GPU** NB 由来(patch は env の INPUT_DIR 1 行のみ)。
D. 全 code セルが compile 可能。
E. パス型(CLAUDE.md: str を `/` 演算子で使う罠)。
F. 名前衝突(exp226 から新規発生ゼロ)。
G. CB アームが exp226(=exp218)verbatim = **NB 内で学習**していること(parquet 読み + fit が残っている)。
H. CONFIG の preflight(4パス + GPU)が実際に発火すること(GPU 非搭載の本機で exec)。

Run: EXP/exp008/.venv/bin/python EXP/exp230/verify230.py
"""
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
E226 = os.path.join(ROOT, 'EXP', 'exp226')
E218 = os.path.join(ROOT, 'EXP', 'exp218', 'submission_exp218_cb_nb.ipynb')
E219G = os.path.join(ROOT, 'EXP', 'exp219', 'gpu', 'submission_exp219_gpu_cseg_anchor_nb.ipynb')
E219N = os.path.join(ROOT, 'EXP', 'exp219', 'submission_exp219_cseg_anchor_nb.ipynb')
VARIANTS = ['safe', 'private', 'balanced']

FAIL = []


def check(name, ok, detail=""):
    print(("  ✅ " if ok else "  ❌ ") + name + (("  — " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def src(c):
    return "".join(c['source'])


def code_srcs(nb):
    return [src(c) for c in nb['cells'] if c['cell_type'] == 'code']


def exec_lines(nb):
    return "\n".join(ln for s in code_srcs(nb) for ln in s.splitlines()
                     if not ln.lstrip().startswith('#'))


nb230 = {v: json.load(open(os.path.join(HERE, f'submission_exp230_{v}_nb.ipynb'))) for v in VARIANTS}
nb226 = {v: json.load(open(os.path.join(E226, f'submission_exp226_{v}_nb.ipynb'))) for v in VARIANTS}
nb218 = json.load(open(E218))
nb219g = json.load(open(E219G))
nb219n = json.load(open(E219N))

def _embed(nb):
    """提出NB に埋め込まれる形(patch_pf 相当: INPUT_DIR = find_input_dir() → COMP_DIR)の PF セル列。"""
    return [src(c).replace('INPUT_DIR = find_input_dir()', 'INPUT_DIR = COMP_DIR', 1)
            for c in nb['cells'][1:] if c['cell_type'] == 'code']


PF_GPU = [src(c) for c in nb219g['cells'][1:] if c['cell_type'] == 'code']   # 生(patch 前)
PF_GPU_EMB = set(_embed(nb219g))        # exp230 が埋め込む形
PF_NUMBA_EMB = set(_embed(nb219n))      # exp226 が埋め込んでいた形
# ★engine/stiff/seg セルは numba 版と GPU 版で共有(GPU NB は CPU フォールバック用に同じセルを持つ)。
#   ゆえに「numba 由来か」ではなく「**numba 版にしか無いセル**(env/blendC/deploy)が残っていないか」を見る。
PF_NUMBA_ONLY = PF_NUMBA_EMB - PF_GPU_EMB
PF_GPU_ONLY = PF_GPU_EMB - PF_NUMBA_EMB

print("=" * 78)
print("A. exp226 の非PFセルが全て byte 一致で残っている(CB/HMM/CNN/WARP/CAP/blend)")
print("=" * 78)
for v in VARIANTS:
    s230 = set(code_srcs(nb230[v]))
    # exp226 から「消えてよい」= PF(numba)セル と CONFIG セル のみ
    gone = [s for s in code_srcs(nb226[v]) if s not in s230]
    gone_bad = [s for s in gone if (s not in PF_NUMBA_EMB) and ('データセットパス一括管理' not in s)]
    check(f'[{v}] exp226 から消えたのは PF(numba)+CONFIG のみ', not gone_bad,
          f'消えた={len(gone)} / 想定外={len(gone_bad)}' + (f' 先頭: {gone_bad[0][:60]!r}' if gone_bad else ''))
    # 主要セルの byte 一致(名指しで確認)
    b226 = [s for s in code_srcs(nb226[v]) if 'W_PF, W_HGB, W_CNN, W_WARP, W_HMM' in s]
    check(f'[{v}] ★blend セルが exp226 と byte 一致(数式・重み・projection)',
          len(b226) == 1 and b226[0] in s230)
    for tag, key in [('HMM code', 'run_batch_cuda'), ('HMM driver', 'tvt_hmm'),
                     ('CB 学習', 'm_es = CatBoostRegressor('), ('CB 予測', 'model_delta = model.predict(Xte)'),
                     ('CNN capture', 'tvt_cnn'), ('WARP capture', 'tvt_warp')]:
        cs = [s for s in code_srcs(nb226[v]) if key in s]
        check(f'[{v}] {tag} セルが exp226 と byte 一致', bool(cs) and all(s in s230 for s in cs))

print()
print("=" * 78)
print("B. exp230 の code セルは全て素性が判明している(exp226 / GPU PF / CONFIG / 衛生)")
print("=" * 78)
for v in VARIANTS:
    s226 = set(code_srcs(nb226[v]))
    unknown = []
    for s in code_srcs(nb230[v]):
        if s in s226:                       continue     # exp226 由来
        if s in PF_GPU:                     continue     # exp219 GPU 由来(byte 一致)
        if 'INPUT_DIR = COMP_DIR' in s:     continue     # GPU PF env(唯一の patch)
        if 'データセットパス一括管理' in s:  continue     # CONFIG(preflight 追加)
        if 'GPU 衛生' in s or 'torch cache freed' in s:  continue   # 衛生セル
        unknown.append(s[:70])
    check(f'[{v}] 素性不明の code セルがゼロ', not unknown, str(unknown[:2]))

print()
print("=" * 78)
print("C. PF アーム = exp219 GPU 版(patch は env の INPUT_DIR 1 行のみ)")
print("=" * 78)
for v in VARIANTS:
    s230 = code_srcs(nb230[v])
    n_exact = sum(1 for s in PF_GPU if s in s230)
    patched = [s for s in PF_GPU if s not in s230]
    check(f'[{v}] GPU PF の {len(PF_GPU)} セル中 {n_exact} セルが byte 一致', n_exact == len(PF_GPU) - 1)
    check(f'[{v}] patch は env の INPUT_DIR だけ',
          len(patched) == 1 and 'INPUT_DIR = find_input_dir()' in patched[0])
    el = exec_lines(nb230[v])
    check(f'[{v}] INPUT_DIR = COMP_DIR に書換済(自動探索なし)',
          'INPUT_DIR = COMP_DIR' in el and 'INPUT_DIR = find_input_dir()' not in el)
    check(f'[{v}] GPU PF 4 エンジン(base/stiff/combined/cseg)を含む',
          'build_momentum_engine' in el and 'build_seg_engine' in el)
    check(f'[{v}] LAM_CSEG=0.4(GPU 773CV argmin = LB8.143 を出した設定)', 'LAM_CSEG = 0.4' in el)
    # ★numba 版 **にしか無い** セル(env / blend-C / deploy)が残っていないこと。
    #   engine/stiff/seg は GPU NB も CPU フォールバック用に同じものを持つので「共有」であり、残っていて当然。
    leftover = [s for s in s230 if s in PF_NUMBA_ONLY]
    check(f'[{v}] numba 版 PF 固有セル({len(PF_NUMBA_ONLY)}個: env/blendC/deploy)が残っていない', not leftover,
          f'残存 {len(leftover)}')
    check(f'[{v}] GPU 版 PF 固有セル({len(PF_GPU_ONLY)}個)が全て入っている',
          all(s in s230 for s in PF_GPU_ONLY))

print()
print("=" * 78)
print("D. 構文チェック(全 code セル compile)")
print("=" * 78)
for v in VARIANTS:
    bad = []
    for i, s in enumerate(code_srcs(nb230[v])):
        try:
            compile(s, f'<{v}#{i}>', 'exec')
        except SyntaxError as e:
            bad.append((i, str(e)))
    check(f'[{v}] 全 {len(code_srcs(nb230[v]))} code セルが compile OK', not bad, str(bad[:3]))

print()
print("=" * 78)
print("E. パス型(CLAUDE.md: str 変数を `/` 演算子で使うと TypeError)")
print("=" * 78)
STR_VARS = ['COMP_DIR', 'TRAIN_PARQUET', 'CNN_WEIGHTS_DIR', 'WARP_DEPLOY_DIR']
for v in VARIANTS:
    hits = []
    for s in code_srcs(nb230[v]):
        for ln in s.splitlines():
            if ln.lstrip().startswith('#'):
                continue
            for sv in STR_VARS:
                if f'{sv} /' in ln.replace('  ', ' ') and f'Path({sv})' not in ln:
                    hits.append(ln.strip())
    check(f'[{v}] str パス変数を `/` 演算子で使っていない', not hits, str(hits[:2]))

print()
print("=" * 78)
print("F. 名前衝突(exp226 から新規発生していないこと)")
print("=" * 78)


def toplevel_names(s):
    try:
        tree = ast.parse(s)
    except SyntaxError:
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.dump(node.value)
    return out


def conflicts_of(nb):
    seen, conf = {}, []
    for i, s in enumerate(code_srcs(nb)):
        for n, d in toplevel_names(s).items():
            if n in seen and seen[n][1] != d:
                conf.append(n)
            seen[n] = (i, d)
    return sorted(set(conf))


c226 = conflicts_of(nb226['safe'])
c230 = conflicts_of(nb230['safe'])
new_conf = [n for n in c230 if n not in c226]
print(f"  exp226 の同名・別定義: {len(c226)} 個(出荷実績あり)/ exp230: {len(c230)} 個")
check('exp230 で新規に発生した名前衝突がゼロ', not new_conf, f'新規={new_conf}')

print()
print("=" * 78)
print("G. CB アームは exp226(=exp218)verbatim = NB 内で学習(★事前学習アタッチ方式は不採用)")
print("=" * 78)
cb218 = [src(c) for c in nb218['cells'][2:] if c['cell_type'] == 'code']
for v in VARIANTS:
    s230 = set(code_srcs(nb230[v]))
    check(f'[{v}] exp218 CB の {len(cb218)} セルが全て byte 一致で存在', all(s in s230 for s in cb218))
    el = exec_lines(nb230[v])
    check(f'[{v}] TRAIN_PARQUET を読む(その場学習)', 'TRAIN_PARQUET' in el and 'read_parquet' in el)
    check(f'[{v}] CatBoost を fit する', 'CatBoostRegressor(iterations=best_it' in el and '.fit(' in el)
    check(f'[{v}] 事前学習 bundle(.cbm)に依存しない', 'cb_exp218_gpu.cbm' not in el and 'CB_BUNDLE_DIR' not in el)

print()
print("=" * 78)
print("H. CONFIG の preflight(アタッチ漏れ / GPU 無し)が実際に発火する")
print("=" * 78)
for v in VARIANTS:
    cfg = [s for s in code_srcs(nb230[v]) if 'データセットパス一括管理' in s]
    check(f'[{v}] CONFIG セルが1つ', len(cfg) == 1)
    c = cfg[0] if cfg else ''
    check(f'[{v}] 4パスのアタッチ漏れを assert', 'assert not _missing' in c and 'TRAIN_PARQUET' in c)
    check(f'[{v}] GPU(numba.cuda + torch.cuda)を assert', 'assert all(_gpu.values())' in c
          and 'numba.cuda' in c and 'torch.cuda' in c)
    hy = [s for s in code_srcs(nb230[v]) if 'GPU 衛生' in s]
    check(f'[{v}] GPU 衛生セル2つ(HMM後 / PF後), memory_manager を clear, try/except',
          len(hy) == 2 and all('memory_manager' in s and 'except Exception' in s for s in hy))

try:
    g = {}
    exec(compile([s for s in code_srcs(nb230['safe']) if 'データセットパス一括管理' in s][0], '<cfg>', 'exec'), g)
    check('preflight 実挙動: 未アタッチ/GPU無しで停止する', False, 'assert が発火しなかった')
except AssertionError as e:
    check('preflight 実挙動: 未アタッチ/GPU無しで AssertionError', True, str(e)[:55])
except Exception as e:
    check('preflight 実挙動: 未アタッチ/GPU無しで AssertionError', False, repr(e)[:80])

print()
print("=" * 78)
print(("🎉 ALL PASS" if not FAIL else f"❌ FAILED {len(FAIL)}: {FAIL}"))
print("=" * 78)
sys.exit(1 if FAIL else 0)

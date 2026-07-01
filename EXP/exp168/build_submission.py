"""
exp168 提出 NB 生成 — base-default + leak-free combined/kde rescue gate。

エンジンは exp166/build_submissions.py の共有セル(CELL_ENV / CELL_ENGINE / CELL_DEPLOY)を
**そのまま再利用**(= exp166 で honest CV を測った当のエンジンと bit 一致)。本 exp が足すのは
gate セル(VAR_GATE)のみ:

  各隠し井で base / combined / kde の 3 arm を同一 seed(SeedSequence 12345, 128seed, scale5,
  spread2, 500part)で走らせ, leak-free な arm 不一致
      dis = RMS_eval(p_base - p_combined)
  を gate にして
      g = clip(alpha*((dis-mu)/sd - tau), 0, 1)
      pred = (1-g)*p_base + g*(0.55*p_combined + 0.45*p_kde)
  でブレンド。mu/sd/alpha/tau は exp168 final_gate.py が 773 honest CV で確定した定数。

deploy は exp011/exp160/exp166 と同一(可視井=物理モデル / 隠し井=PF)。自己完結(コンペデータのみ)。
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
EXP166 = os.path.abspath(os.path.join(HERE, '..', 'exp166'))

# exp166 build_submissions.py の共有セルを取り込む(末尾の NB 書き出しループは除外=副作用なし)
_src = open(os.path.join(EXP166, 'build_submissions.py')).read()
_marker = '\nfor name, (md, code_cells) in PLAN.items():'
_ns = {'__file__': os.path.join(EXP166, 'build_submissions.py')}
exec(_src.split(_marker)[0], _ns)
CELL_ENV = _ns['CELL_ENV']
CELL_ENGINE = _ns['CELL_ENGINE']
CELL_DEPLOY = _ns['CELL_DEPLOY']
VAR_KDE = _ns['VAR_KDE']
make_nb = _ns['make_nb']

# deploy_params.json と一致する gate 定数(final_gate.py 出力)
P = json.load(open(os.path.join(HERE, 'deploy_params.json')))
assert P['score'] == 'dis_base_combined'
GATE_HEADER = (
    "# ===== exp168 gate: base-default + leak-free combined/kde rescue =====\n"
    "# gate 定数 = exp168 final_gate.py が 773 honest CV で確定(deploy_params.json と一致):\n"
    f"GATE_MU, GATE_SD = {P['mu']:.6f}, {P['sd']:.6f}    # z=standardize(dis_base_combined)\n"
    f"GATE_ALPHA, GATE_TAU = {P['alpha']:.4f}, {P['tau']:.4f}  # g=clip(alpha*(z-tau),0,1)\n"
    f"R_COMB, R_KDE = {P['R'][2]:.2f}, {P['R'][3]:.2f}            # rescue 標的 = 0.55 combined + 0.45 kde\n\n"
)
# VAR_KDE の kde-bank セットアップ部(VARIANT/_extract_well_dip/setup_globals)を再利用し,
# 末尾の pf_predict のみ gate 版へ差し替え(kde arm の global bank は exp166 kde NB と同一)。
KDE_SETUP = VAR_KDE.split('def pf_predict')[0]

GATE_PREDICT = r'''def pf_predict(hw, tw):
    """隠し井: base/combined/kde の 3 arm を同一 seed で走らせ leak-free gate でブレンド。"""
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None:
        return out
    # base arm (typewell ref, gauss kernel, gauss-momentum)
    pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
    p_base = combine(pb, lb, SCALE)
    # combined arm (ramp 自ビルド×型井 ref)
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    p_comb = combine(pc, lc, SCALE)
    # kde arm (heavy-tail KDE proposal, global bank)
    pk, lk = run_store(S, 'kde', n_seeds=N_SEEDS, init_spread=SPREAD, kde=KDE_BANK)
    p_kde = combine(pk, lk, SCALE)
    # leak-free arm 不一致(eval 点 RMS)を gate に
    dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g = min(max(GATE_ALPHA * (z - GATE_TAU), 0.0), 1.0)   # 0..1
    blend = (1.0 - g) * p_base + g * (R_COMB * p_comb + R_KDE * p_kde)
    out[S['ev_index']] = blend
    return out
'''

VAR_GATE = GATE_HEADER + KDE_SETUP + GATE_PREDICT

MD = (
    "# ROGII Wellbore — 提出: PF **gate ブレンド** (exp168 / base⊕combined⊕kde)\n\n"
    "**per-well leak-free ブレンド**: 各隠し井で base/combined/kde の 3 arm を走らせ、arm 間の不一致\n"
    "`dis = RMS(p_base − p_combined)` を gate にして `w=(1−g)·base + g·(0.55·combined+0.45·kde)` で\n"
    "ブレンド。arms が一致する易井(全体の ~93%)は **base のまま=悪化させず**、arms が乖離する崩壊井\n"
    "(~7%)でのみ combined/kde の救済を入れる(発散層 div 42.06→39.88)。\n\n"
    f"exp168 honest 773 CV: **gate = {P['oof_ALL']:.4f}**(base {P['base_ALL']:.4f} から **{P['oof_ALL']-P['base_ALL']:+.4f}**)、"
    f"**易井 harm {P['oof_easy_harm']:+.4f}(=悪化なし)**。gate 定数(mu/sd/alpha/tau)は final_gate.py が 5-fold で確定。\n\n"
    "## アタッチが必要な外部データセット\n"
    "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
    "| 外部モデル/コード | — | **不要**(自己完結) |\n\n"
    "- **Accelerator**: **CPU**(numba `@njit`+`prange`。GPU 不要) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
    "- **PF エンジン**: exp160 numba_grid(`@njit` はノート制約で `cache=True` を外す)。numba 不可時は numpy フォールバック(同一数式)。\n"
    "- **deploy**: 可視井=物理モデル(exp011 tvt_from_contacts) / 隠し井=PF gate ブレンド。exp011/exp160/exp166 と同一 deploy。\n"
    "- **コスト**: 隠し井あたり PF を **3 arm**(base/combined/kde, 各 128 seed)走らせる。単一 arm NB の ~3 倍。\n"
    "  9hr で間に合わない場合は `N_SEEDS` を 64 等に下げる(gate 定数は 128 seed で確定なので軽微にズレる)。\n"
)


# ============================================================ 2 本版(base + combined, kde 不使用)
P2 = json.load(open(os.path.join(HERE, 'deploy_params2.json')))
assert P2['score'] == 'dis_base_combined' and P2['R'] == [0.0, 0.0, 1.0, 0.0]
GATE2_HEADER = (
    "# ===== exp168 gate(2本版): base-default + combined-only rescue(kde 不使用)=====\n"
    "# gate 定数 = exp168 final_gate2.py が 773 honest CV で確定(deploy_params2.json と一致):\n"
    f"GATE_MU, GATE_SD = {P2['mu']:.6f}, {P2['sd']:.6f}    # z=standardize(dis_base_combined)\n"
    f"GATE_ALPHA, GATE_TAU = {P2['alpha']:.4f}, {P2['tau']:.4f}  # g=clip(alpha*(z-tau),0,1)\n\n"
)
GATE2_PREDICT = r'''def setup_globals():
    pass   # 2 本版は kde bank 不要

def pf_predict(hw, tw):
    """隠し井: base/combined の 2 arm を同一 seed で走らせ leak-free gate でブレンド(kde 不使用)。"""
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None:
        return out
    pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
    p_base = combine(pb, lb, SCALE)
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    p_comb = combine(pc, lc, SCALE)
    dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))   # leak-free arm 不一致(eval 点 RMS)
    z = (dis - GATE_MU) / GATE_SD
    g = min(max(GATE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    blend = (1.0 - g) * p_base + g * p_comb                 # rescue = combined 100%
    out[S['ev_index']] = blend
    return out
'''
VAR_GATE2 = GATE2_HEADER + GATE2_PREDICT

MD2 = (
    "# ROGII Wellbore — 提出: PF **2本 gate ブレンド** (exp168 / base⊕combined, kde 不使用)\n\n"
    "**per-well leak-free ブレンド(2 arm 版)**: 各隠し井で base/combined の 2 arm を走らせ、arm 間の不一致\n"
    "`dis = RMS(p_base − p_combined)` を gate にして `w=(1−g)·base + g·combined` でブレンド。\n"
    "arms が一致する易井(~93%)は **base のまま=悪化させず**、arms が乖離する崩壊井でのみ combined を入れる。\n\n"
    f"exp168 honest 773 CV: **gate2 = {P2['oof_ALL']:.4f}**(base {P2['base_ALL']:.4f} から **{P2['oof_ALL']-P2['base_ALL']:+.4f}**)、"
    f"**易井 harm {P2['oof_easy_harm']:+.4f}(=悪化なし)**。3 本版(10.464)と実質同値だが **kde を走らせないので ~2/3 コスト**・kde の thin-tail リスクも排除。\n\n"
    "## アタッチが必要な外部データセット\n"
    "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
    "| 外部モデル/コード | — | **不要**(自己完結) |\n\n"
    "- **Accelerator**: **CPU**(numba `@njit`+`prange`) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
    "- **deploy**: 可視井=物理モデル / 隠し井=PF 2本 gate。exp011/exp160/exp166 と同一 deploy。\n"
    "- **コスト**: 隠し井あたり PF **2 arm**(base/combined, 各 128 seed)= 単一 arm NB の ~2 倍(3本版の 2/3)。\n"
)


def main():
    nb = make_nb(MD, [CELL_ENV, CELL_ENGINE, VAR_GATE, CELL_DEPLOY])
    path = os.path.join(HERE, 'submission_gate_nb.ipynb')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path, 'cells:', len(nb['cells']))
    print(f'  3本 gate const: mu={P["mu"]:.4f} sd={P["sd"]:.4f} alpha={P["alpha"]} tau={P["tau"]} '
          f'R=[.., {P["R"][2]}, {P["R"][3]}]')

    nb2 = make_nb(MD2, [CELL_ENV, CELL_ENGINE, VAR_GATE2, CELL_DEPLOY])
    path2 = os.path.join(HERE, 'submission_gate2_nb.ipynb')
    json.dump(nb2, open(path2, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path2, 'cells:', len(nb2['cells']))
    print(f'  2本 gate const: mu={P2["mu"]:.4f} sd={P2["sd"]:.4f} alpha={P2["alpha"]} tau={P2["tau"]} R=combined100%')


if __name__ == '__main__':
    main()

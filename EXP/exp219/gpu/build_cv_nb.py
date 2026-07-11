"""
exp219 GPU CV NB 生成 — GPU 実現の 773 honest CV で **ブレンド比率 λ をサーチ**する Kaggle ノート。

blend 機構は numba 版と同一(anchor=(1-λ)·selector_decorr + λ·cseg, gate=dis(decorr,combined), UK 崩壊救済)。
PF 4本(base/stiff/combined/cseg)を GPU batched(exp180/184 + 新 cseg kernel)で 773 井分 precompute し、
CPU 側(beam/selector/UK/pers)+ true と合わせて **per-well 残差 3-arm 内積**を作り、
  ①anchor-only λ 掃引(rescue 無し)= λ の効果を直接
  ②full rescue-OOF λ 掃引(leak-free UK, tw-group 5-fold)= deploy 一致の honest CV
を出す。★RNG(xoroshiro)ゆえ numba から ~+0.09 シフト(exp186)。λ の plateau/argmin が numba(0.35)と
一致するかを確認する(絶対値でなく λ 依存の形状が判断軸)。

leak-free UK: tw-group 5-fold で REF を fold 除外して構築(uk_eval は test 用 group 割当だが train でも
自 fold を参照から外せば leak-free)。健全性: base pooled≈10.81(exp181)/persist=15.9099。

build_submit_nb のセル(env/engine/stiff/seg/vp/gpu/selector/uk)を再利用 + CV driver を追加。
  EXP/exp008/.venv/bin/python EXP/exp219/gpu/build_cv_nb.py
"""
import os
import json
import importlib.util
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b219gpu_submit", os.path.join(HERE, "build_submit_nb.py"))
BS = importlib.util.module_from_spec(spec); spec.loader.exec_module(BS)

make_nb = BS.make_nb

# CV 版 env: TEST hooks を CV hooks に(CV_LIMIT で井数制限)
ENV_CV = BS.CELL_ENV + BS.ENV_EXTRA + (
    "\nCV_LIMIT = 0        # >0 で先頭 N 井のみ(smoke 用)。本番 0=773 全井\n"
    "LAM_GRID = [round(0.20+0.025*i,3) for i in range(15)]   # 0.20..0.55\n"
)

# ---- CV driver ----
CV_DRIVER = r'''# ===== exp219 GPU CV: 773 train で λ をサーチ(anchor-only & full rescue-OOF)=====
setup_globals_done = False
def _combine_np(preds, liks, scale):
    w = np.exp((liks - liks.max()) / scale); w /= w.sum(); return (w[:, None] * preds).sum(0)

def cv_precompute(preps, wids):
    """{wid: dict(base={s:pred}, stiff={s:pred}, comb=pred, cseg=pred)}。GPU→numba fallback。"""
    cache = {}
    if GPU_ENGINES is not None:
        try:
            for w in wids:
                S = preps[w]
                bs = build_setup_gpu(S['_hw'], S['n'], S['_evX'], S['_evY'])
                if bs.get('has_build'): S.update(bs)
            base_p = GPU_ENGINES['base']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=SEL_SCALES)
            stiff_p = GPU_ENGINES['stiff']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=SEL_SCALES)
            comb_p = GPU_ENGINES['combined']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=(5.0,))
            cseg_p = GPU_ENGINES['cseg']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=(5.0,))
            cuda.synchronize()
            for w in wids:
                cache[w] = dict(base=base_p[w], stiff=stiff_p[w], comb=comb_p[w][5.0], cseg=cseg_p[w][5.0])
            print(f'[gpu] CV precompute OK: {len(wids)} 井 × 4 arm')
            return cache
        except Exception as e:
            import traceback; print(f'[gpu] 失敗 -> numba fallback: {e!r}'); traceback.print_exc()
    for i, w in enumerate(wids):
        S = preps[w]
        pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
        base = {s: combine(pb, lb, s) for s in SEL_SCALES}
        ps, ls = run_store_stiff(S, PN_STIFF, n_seeds=N_SEEDS)
        stiff = {s: combine(ps, ls, s) for s in SEL_SCALES}
        bs = build_setup(S['_hw'])
        pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
        cache[w] = dict(base=base, stiff=stiff, comb=combine(pc, lc, SCALE), cseg=run_seg_pf(S))
        if (i + 1) % 50 == 0: print(f'  numba PF {i+1}/{len(wids)}')
    return cache

# ---- 773 train prep(+true, +combined prep 用 hw/evXY)----
train_files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
train_wells = [os.path.basename(f).split('__')[0] for f in train_files]
if CV_LIMIT: train_wells = train_wells[:CV_LIMIT]
preps = {}; trues = {}; HW = {}; TW = {}
for wid in train_wells:
    hw, tw = load_well(wid, TRAIN_DIR)
    if 'TVT' not in hw.columns: continue
    S = prep_well(hw, tw)
    if S is None: continue
    ev = hw[hw['TVT_input'].isna()]
    tr = hw['TVT'].values.astype(float)[ev.index]
    if not np.isfinite(tr).all(): continue
    S['_hw'] = hw; S['_evX'] = ev['X'].values; S['_evY'] = ev['Y'].values
    preps[wid] = S; trues[wid] = tr; HW[wid] = hw; TW[wid] = tw
wids = list(preps); print(f'CV wells={len(wids)}')

t0 = time.time(); cache = cv_precompute(preps, wids)
print(f'PF precompute {len(cache)} 井  {time.time()-t0:.0f}s')

# ---- tw-group 5-fold(typewell group; UK_CELL の TRAIN_GROUPS を流用)----
GRP = {str(k): int(v) for k, v in TRAIN_GROUPS.items()}
groups = sorted(set(GRP.get(w, -1) for w in wids))
gfold = {g: i % 5 for i, g in enumerate(groups)}
fold = np.array([gfold[GRP.get(w, -1)] for w in wids])

# ---- leak-free UK: fold 除外 REF で predict(uk_eval)----
uk_pred = {}
for f in range(5):
    tr_files = [os.path.join(TRAIN_DIR, f'{w}__horizontal_well.csv')
                for k, w in enumerate(wids) if fold[k] != f]
    REF_f, CLOUD_f = build_reference(tr_files); GPROF_f = build_group_profiles(tr_files)
    te = [w for k, w in enumerate(wids) if fold[k] == f]
    for w in te:
        try:
            p = uk_eval(HW[w], TW[w], w, preps[w]['ev_index'], REF_f, CLOUD_f, GPROF_f)
            uk_pred[w] = p if (p is not None and len(p) == preps[w]['n'] and np.isfinite(p).all()) \
                         else np.full(preps[w]['n'], preps[w]['last_tvt'])
        except Exception:
            uk_pred[w] = np.full(preps[w]['n'], preps[w]['last_tvt'])
    print(f'  [UK leak-free] fold{f}: ref={len(tr_files)} te={len(te)}')

# ---- per-well 残差 3-arm 内積(selector_decorr / cseg / uk)+ gate 信号 ----
A=np.zeros(len(wids)); Bb=np.zeros(len(wids)); Cc=np.zeros(len(wids))
AB=np.zeros(len(wids)); AC=np.zeros(len(wids)); BC=np.zeros(len(wids))
NN=np.zeros(len(wids)); SIG=np.zeros(len(wids))
POOL_base=0.0; POOL_cseg=0.0; POOL_sd=0.0; NTOT=0
for k, w in enumerate(wids):
    S = preps[w]; c = cache[w]; tr = trues[w]
    beam_ev = run_beam_ensemble(HW[w], TW[w])[S['ev_index']]
    pers = S['last_tvt']
    code, variant = selector_well_code(HW[w]); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    key = float(round(scale_v))
    base_s = c['base'].get(key, c['base'][5.0]); stiff_s = c['stiff'].get(key, c['stiff'][5.0])
    base_dc_s = (1.0-DECORR_R)*base_s + DECORR_R*stiff_s
    selector_decorr = (1.0-hold_w)*((1.0-beam_w)*base_dc_s + beam_w*beam_ev) + hold_w*pers
    r_sd = selector_decorr - tr; r_cs = c['cseg'] - tr; r_uk = uk_pred[w] - tr
    A[k]=r_sd@r_sd; Bb[k]=r_cs@r_cs; Cc[k]=r_uk@r_uk
    AB[k]=r_sd@r_cs; AC[k]=r_sd@r_uk; BC[k]=r_cs@r_uk; NN[k]=len(tr)
    p_decorr = (1.0-DECORR_R)*c['base'][5.0] + DECORR_R*c['stiff'][5.0]
    SIG[k] = np.sqrt(np.mean((p_decorr - c['comb'])**2))
    rb = c['base'][5.0]-tr; POOL_base += rb@rb; POOL_cseg += r_cs@r_cs; POOL_sd += r_sd@r_sd; NTOT += len(tr)

print(f'\n[parity] base pooled={np.sqrt(POOL_base/NTOT):.4f} (exp181 GPU≈10.81) '
      f'cseg={np.sqrt(POOL_cseg/NTOT):.4f} selector_decorr={np.sqrt(POOL_sd/NTOT):.4f}')

# ---- ① anchor-only λ 掃引(g=0)----
def anchor_pooled(lam):
    sse = (1-lam)**2*A + 2*lam*(1-lam)*AB + lam**2*Bb
    return np.sqrt(sse.sum()/NN.sum())
print('\n== ① anchor-only λ 掃引(rescue 無し)==')
best=(None,1e9)
for lam in LAM_GRID:
    p=anchor_pooled(lam); best=min(best,(lam,p),key=lambda x:x[1]) if p<best[1] else best
    print(f'   λ={lam:.3f}  {p:.4f}')
print(f'   → anchor-only argmin λ={best[0]}  {best[1]:.4f}  (selector_decorr={anchor_pooled(0.0):.4f})')

# ---- ② full rescue-OOF λ 掃引(leak-free UK, gate=dis(decorr,combined))----
def rescue_oof_pooled(lam, alpha=RESCUE_ALPHA, tau=GATE_TAU):
    sse=np.zeros(len(wids))
    for f in range(5):
        trm = fold!=f; tem = fold==f
        mu=SIG[trm].mean(); sd=SIG[trm].std()+1e-9
        g=np.clip(alpha*((SIG[tem]-mu)/sd - tau),0,1)
        a=(1-lam); b=lam
        anchor_AA=a*a*A[tem]+2*a*b*AB[tem]+b*b*Bb[tem]
        anchor_AC=a*AC[tem]+b*BC[tem]
        sse[tem]=(1-g)**2*anchor_AA + 2*(1-g)*g*anchor_AC + g*g*Cc[tem]
    return np.sqrt(sse.sum()/NN.sum())
print('\n== ② full rescue-OOF λ 掃引(leak-free UK)==')
best2=(None,1e9)
for lam in LAM_GRID:
    p=rescue_oof_pooled(lam); best2=min(best2,(lam,p),key=lambda x:x[1]) if p<best2[1] else best2
    nfire=int(((SIG-SIG.mean())/(SIG.std()+1e-9)-GATE_TAU>0).sum())
    print(f'   λ={lam:.3f}  {p:.4f}')
lam0=[l for l in LAM_GRID if abs(l-0.0)<1e-9]
print(f'   → rescue-OOF argmin λ={best2[0]}  {best2[1]:.4f}  '
      f'(λ=0=exp211 winner GPU: {rescue_oof_pooled(0.0):.4f})')
print(f'\n★GPU honest 773 CV: exp211 winner(λ=0)={rescue_oof_pooled(0.0):.4f} → '
      f'exp219 winner(λ={best2[0]})={best2[1]:.4f}  Δ={best2[1]-rescue_oof_pooled(0.0):+.4f}')
print(f'   (numba: winner 9.5710 → 9.3519, Δ-0.219。GPU は ~+0.09 レベルシフトだが λ 依存の形状/argmin を比較)')

# ---- 図 ----
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    la=[anchor_pooled(l) for l in LAM_GRID]; lr=[rescue_oof_pooled(l) for l in LAM_GRID]
    ax[0].plot(LAM_GRID,la,'o-'); ax[0].axvline(best[0],ls='--',c='r'); ax[0].set_title('anchor-only pooled RMSE vs lambda'); ax[0].set_xlabel('lambda'); ax[0].grid(alpha=.3)
    ax[1].plot(LAM_GRID,lr,'o-',color='#e8734c'); ax[1].axvline(best2[0],ls='--',c='r'); ax[1].set_title('full rescue-OOF pooled RMSE vs lambda (GPU 773 CV)'); ax[1].set_xlabel('lambda'); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig('exp219_gpu_lambda_cv.png',dpi=110); print('saved exp219_gpu_lambda_cv.png')
except Exception as e:
    print('plot skip', repr(e))
'''


def md_cell():
    return (
        "# ROGII Wellbore — exp219 GPU: **ブレンド比率 λ を 773 honest CV でサーチ**\n\n"
        "exp219 winner の anchor `= (1−λ)·selector_decorr + λ·cseg`(+ gate + UK 救済)の λ を、**PF 4本を GPU batched**"
        "(base/stiff/combined/cseg, exp180/184 + 新 cseg kernel, xoroshiro128p f32)で回した **GPU 実現の 773 honest CV** でサーチ。\n\n"
        "出力: ①anchor-only λ 掃引(rescue 無し=λ の直接効果)②full rescue-OOF λ 掃引(leak-free UK, tw-group 5-fold=deploy 一致)。\n"
        "★RNG(xoroshiro)ゆえ numba(winner 9.5710→9.3519, Δ−0.219, λ=0.35 plateau)から絶対値は ~+0.09 シフト([[exp186]])。"
        "**判断軸は λ 依存の形状/argmin が numba と一致するか**(level でなく)。健全性: base pooled≈10.81(exp181)/persist 15.9099。\n\n"
        "## アタッチが必要な外部データセット\n"
        "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
        "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/` | **必須** |\n"
        "| 外部モデル/コード | — | **不要**(全インライン) |\n\n"
        "- **Accelerator**: **GPU T4 x2**。無ければ numba CPU fallback(遅い; CV_LIMIT で井数制限し smoke 可)。\n"
        "- 出力: 標準出力に λ 掃引 CV + `exp219_gpu_lambda_cv.png`。submission.csv は生成しない(CV 専用)。\n"
        "- **コスト**: PF 4本 batched(~数分/本, exp181)+ leak-free UK 5-fold。全体 ~20-40 分見込み。\n"
    )


def main():
    cells = [ENV_CV, BS.CELL_ENGINE, BS.CELL_STIFF, BS.SEG_CELL, BS.VP_CELL,
             BS.GPU_CELL, BS.SEL_MACHINERY, BS.UK_CELL, CV_DRIVER]
    nb = make_nb(md_cell(), cells)
    nb["metadata"]["accelerator"] = "GPU"
    path = os.path.join(HERE, "submission_exp219_gpu_cv_nb.ipynb")
    json.dump(nb, open(path, "w"), ensure_ascii=False, indent=1)
    print("wrote", path, "cells:", len(nb["cells"]))


if __name__ == "__main__":
    main()

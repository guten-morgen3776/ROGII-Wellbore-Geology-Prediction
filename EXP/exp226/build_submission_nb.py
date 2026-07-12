"""
exp226 — 提出NB生成: exp222 の5アーム提出NBに HMM(exp224 numba.cuda GPU版)を6本目として制約付き追加。

= exp222 の 4モデルアーム提出NB(CB/PF/CNN/WARP)+ HMM(numba.cuda)を合体し、
  delta ブレンド重み = exp226 の制約付き追加(exp222比率×0.84 + HMM α=0.16)。
  ★HMM は Part1 に置く(numba.cuda を clean GPU で先に回し torch とのメモリ競合回避)。

variant(exp222同様 safe/private/balanced, いずれも HMM α=0.16 制約付き追加):
  safe     : exp222 7.586 → 7.4325 (in-sample proj, honest OOS ~4割transfer ≈7.51)
  private  : exp222 7.540 → 7.3798
  balanced : exp222 7.576 → 7.4179 (public特化 warp厚)

Run: EXP/exp008/.venv/bin/python EXP/exp226/build_submission_nb.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
E224 = os.path.join(ROOT, 'EXP', 'exp224')
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp222'))
import build_submission_nb as B222   # reuse: patch_*, nb_*, CAP_*, CONFIG_CELL, md, code
md, code = B222.md, B222.code

# exp226 delta-weights (pf/cb/cnn/warp/hmm) = 0.84×exp222 + HMM 0.16。CV は optimize226 実測(in-sample proj)。
VARIANTS = {
    'safe':     dict(w=(0.1848, 0.4158, 0.1848, 0.1386), hmm=0.16, pers=-0.084, raw_w=0.30,
                     cv_hmm=7.4325, cv_exp222=7.586, oos='~7.51',
                     note='本命(private-safe枠)。exp222 safe(7.586)に HMM を制約付き追加(α0.16, base比率不変)。'
                          'in-sample proj 7.4325 / nested OOS ~4割transfer≈7.51。HMMはPF発散井を救済(残差corr0.51, [[exp225]])。'),
    'private':  dict(w=(0.1449, 0.4347, 0.1932, 0.1932), hmm=0.16, pers=-0.126, raw_w=0.30,
                     cv_hmm=7.3798, cv_exp222=7.540, oos='~7.47',
                     note='積極枠(warp0.19厚)。exp222 private(7.540)+HMM。in-sample proj 7.3798=best honest CV。tail集中(favorable-draw)。'),
    'balanced': dict(w=(0.2772, 0.3780, 0.1008, 0.2520), hmm=0.16, pers=-0.168, raw_w=0.30,
                     cv_hmm=7.4179, cv_exp222=7.576, oos='~7.42',
                     note='public特化枠(warp0.25/pf0.28厚)。exp222 balanced(7.576)+HMM。public LB狙い(warp/pf public-favorable, [[exp175]]軸2)だが warp依存でprivate回帰リスク。'),
}

# ---- HMM 実装 inline(exp224 hmm2_gpu prep/tables + hmm2_cuda kernels)----
_gpu_src = open(os.path.join(E224, 'hmm2_gpu.py')).read()          # _prep/_build_tables/_identity_pad_tables(torch有=Kaggle可)
_cuda_src = open(os.path.join(E224, 'hmm2_cuda.py')).read()
_cuda_src = _cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")
assert 'from hmm2_gpu import' not in _cuda_src
assert 'cache=True' not in (_gpu_src + _cuda_src), 'njit cache=True 混入(Kaggleノートで失敗)'

HMM_CODE_CELL = code(
    "# ===== exp226 Part 1 · HMM implementation (exp224: hmm2_gpu prep/tables + hmm2_cuda 融合カーネル) =====\n"
    "# ★Kaggle T4 GPU 必須。numba.cuda。torch は prep 側で import されるが未使用(GPUは掴まない)。\n\n"
    + _gpu_src + "\n\n# ================= numba.cuda kernels =================\n" + _cuda_src)

HMM_DRIVER_CELL = code('''# ===== exp226 Part 1 · HMM(numba.cuda)を test 全井で推論 → hmm_df =====
import os, glob, time, gc   # ★os を明示 import(冒頭 CONFIG は `import os as _os` で os 名は未束縛, かつ HMM は Part1=先頭)
import numpy as np, pandas as pd

_HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
                sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
_HMM_BUDGET_GB = 6.0    # alpha メモリ予算(clean GPU で先行実行, T4 16GB に余裕)
_HMM_TPB = 128
_HMM_TDIR = os.path.join(COMP_DIR, "test")


def _hmm_load(wid):
    hw = pd.read_csv(os.path.join(_HMM_TDIR, wid + "__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(_HMM_TDIR, wid + "__typewell.csv"))
    return hw, tw


def _hmm_buckets(preps, budget_gb):
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur); Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * 41 * 4 > budget_gb * 1e9 and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


try:
    from numba import cuda as _cuda
    assert _cuda.is_available(), "GPU(T4)を ON に(Settings→Accelerator→GPU)"
    _twells = sorted(os.path.basename(f).split("__")[0]
                     for f in glob.glob(os.path.join(_HMM_TDIR, "*__horizontal_well.csv")))
    print("[HMM] test wells:", len(_twells))
    _preps = []
    for _w in _twells:
        _hw, _tw = _hmm_load(_w)
        _S = _prep(_hw, _tw, **_HMM_CFG)
        if _S is None:
            continue
        _S["_wid"] = _w
        _preps.append(_S)
    _bk = _hmm_buckets(_preps, _HMM_BUDGET_GB)
    print(f"[HMM] {len(_preps)} wells, {len(_bk)} buckets (sizes {min(len(b) for b in _bk)}-{max(len(b) for b in _bk)})")
    _rows = []; _t0 = time.time()
    for _bi, _b in enumerate(_bk):
        _res = run_batch_cuda([_preps[i] for i in _b], tpb=_HMM_TPB)
        for _i, (_mean, _std) in zip(_b, _res):
            _S = _preps[_i]; _ev = _S["ev_index"]
            for _idx, _val in zip(_ev, _mean):
                _rows.append((f"{_S['_wid']}_{int(_idx)}", float(_val)))
        if (_bi + 1) % 10 == 0:
            print(f"[HMM] bucket {_bi+1}/{len(_bk)}  {time.time()-_t0:.0f}s")
    hmm_df = pd.DataFrame(_rows, columns=["id", "tvt_hmm"])
    assert hmm_df["tvt_hmm"].notna().all() and len(hmm_df) > 0
    print(f"[HMM] hmm_df {hmm_df.shape} | tvt mean {float(hmm_df['tvt_hmm'].mean()):.2f} | {time.time()-_t0:.0f}s")
    del _preps, _rows; gc.collect()
except Exception as _e:
    # フォールバック: HMM 失敗時は persistence(last_tvt)で埋める → blend は 0.84×exp222 相当に劣化(crashしない)
    print("[HMM] ⚠ FAILED, fallback to persistence:", repr(_e))
    _rows = []
    for _f in sorted(glob.glob(os.path.join(_HMM_TDIR, "*__horizontal_well.csv"))):
        _w = os.path.basename(_f).split("__")[0]; _hw = pd.read_csv(_f)
        _kn = _hw[_hw["TVT_input"].notna()]; _ev = _hw[_hw["TVT_input"].isna()]
        _lt = float(_kn["TVT_input"].iloc[-1]) if len(_kn) else 0.0
        for _idx in _ev.index.values:
            _rows.append((f"{_w}_{int(_idx)}", _lt))
    hmm_df = pd.DataFrame(_rows, columns=["id", "tvt_hmm"])
    print("[HMM] fallback hmm_df", hmm_df.shape)
''')


def blend6_cell(v):
    W = v['w']; H = v['hmm']
    tot = sum(W) + H
    T = '''# ===== exp226 Part 6 · 5モデルアーム delta ブレンド + exp094 projection → submission.csv =====
import os, glob
import numpy as np, pandas as pd
from pathlib import Path

W_PF, W_HGB, W_CNN, W_WARP, W_HMM = __WPF__, __WHGB__, __WCNN__, __WWARP__, __WHMM__   # 和=__TOT__=1-pers(__PERS__); delta空間
# W_PF=exp219(cseg) / W_HGB=exp218(CatBoost) / W_CNN=exp176 / W_WARP=exp207 / W_HMM=exp224(numba.cuda HMM)
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, __RAWW__, 4

DATA = Path(COMP_DIR)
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
          .merge(cnn_df, on="id", how="outer").merge(warp_df, on="id", how="outer")
          .merge(hmm_df, on="id", how="outer"))
arms = ["tvt_pf", "tvt_hgb", "tvt_cnn", "tvt_warp", "tvt_hmm"]
n_missing = {a: int(m[a].isna().sum()) for a in arms}
row_mean = m[arms].mean(axis=1)
for a in arms:
    m[a] = m[a].fillna(row_mean)
m["well"] = m["id"].str[:8]
m["row_idx"] = m["id"].str[9:].astype(int)

out = {}
n_proj = 0; n_raw = 0
for wid, g in m.groupby("well", sort=False):
    gi = g.sort_values("row_idx")
    ids = gi["id"].values
    d_pf = gi["tvt_pf"].values.astype(float); d_hgb = gi["tvt_hgb"].values.astype(float)
    d_cnn = gi["tvt_cnn"].values.astype(float); d_warp = gi["tvt_warp"].values.astype(float)
    d_hmm = gi["tvt_hmm"].values.astype(float)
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
              + W_CNN * (d_cnn - last_tvt) + W_WARP * (d_warp - last_tvt)
              + W_HMM * (d_hmm - last_tvt))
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
        final = (W_PF * d_pf + W_HGB * d_hgb + W_CNN * d_cnn + W_WARP * d_warp + W_HMM * d_hmm); n_raw += 1
    for rid, val in zip(ids, final):
        out[rid] = float(val)

blend_df = pd.DataFrame({"id": list(out.keys()), "tvt": list(out.values())})
sample = pd.read_csv(DATA / "sample_submission.csv")[["id"]]
submission = sample.merge(blend_df, on="id", how="left")
n_fill = int(submission["tvt"].isna().sum())
if n_fill:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(blend_df["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"[blend] wrote submission.csv {submission.shape} | arm_missing={n_missing} "
      f"wells_proj={n_proj} wells_raw={n_raw} sample_filled={n_fill} "
      f"| tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f}")
assert len(submission) == len(sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
'''
    T = (T.replace('__WPF__', f'{W[0]:.6f}').replace('__WHGB__', f'{W[1]:.6f}')
          .replace('__WCNN__', f'{W[2]:.6f}').replace('__WWARP__', f'{W[3]:.6f}')
          .replace('__WHMM__', f'{H:.6f}').replace('__TOT__', f'{tot:.4f}')
          .replace('__PERS__', f'{v["pers"]:+.3f}').replace('__RAWW__', f'{v["raw_w"]}'))
    return code(T)


def cell0(name, v):
    W = v['w']; H = v['hmm']
    return md(f"""# 🛢️ exp226 — 5モデルアーム多様性ブレンド `{name}`: ★HMM(exp224) ⊕ PF(exp219) ⊕ CB(exp218) ⊕ CNN(exp176) ⊕ WARP(exp207) + projection

= exp222(★team 最良 LB 7.348 系)の 4モデルアームに **HMM(exp223 厳密FBスムーサー, exp224 numba.cuda GPU版)** を6本目として制約付き追加。
**重み(delta空間)**: `{W[0]:.4f}·exp219 + {W[1]:.4f}·exp218CB + {W[2]:.4f}·exp176 + {W[3]:.4f}·exp207 + {H:.4f}·HMM`(和={sum(W)+H:.3f}=1−pers, pers={v['pers']:+.3f})
→ exp094 robust projection(deg4/raw_w={v['raw_w']})。

**{v['note']}**

> HMM は PF発散井を厳密marginalizationで救済([[exp225]] 残差corr0.51<PF内部床0.88=別軸)。制約付き追加(base重み不変+α_HMM0.16)。
> **CV(in-sample proj)= {v['cv_hmm']}**(exp222 {v['cv_exp222']} から −{v['cv_exp222']-v['cv_hmm']:.3f})。honest期待(nested OOS ~4割transfer)≈ {v['oos']}。
> tail-weighted PF-family gain(favorable-draw, exp219/222系譜)ゆえ **LB は要提出**。judge=honest 773 CV。

## アタッチ必須データセット(exp222 と同一 — HMM は追加アタッチ不要=自己完結)
| データ | Kaggle パス(冒頭 CONFIG セル)| 要否 |
|---|---|---|
| コンペデータ | `COMP_DIR`(train/ test/ sample_submission.csv)| **必須**(全アーム + HMM)|
| exp202_train_aug50.parquet | `TRAIN_PARQUET`(~594MB)| **必須**(CB arm)|
| exp176 U2Net 重み | `CNN_WEIGHTS_DIR`(fold0..4.pt+norm.pkl)| **必須**(CNN arm)|
| exp207 WARP bundle | `WARP_DEPLOY_DIR`(deploy_warp.py+warp_raw_bundle.pt)| **必須**(WARP arm)|

> 🗂️ パスは次の「パス設定」セル1つに集約。**HMM は COMP_DIR のみ(外部重みなし)**。
- **Accelerator: GPU(T4)必須**(HMM numba.cuda / CB combo / U2Net)・**Internet**: Off 可・**出力**: `submission.csv`
- 構成: **Part1**=HMM(numba.cuda, clean GPUで先行, ~8-15分)→`hmm_df` / **Part2**=CB→`hgb_df` / **Part3**=PF exp219→`pf_df` / **Part4**=CNN→`cnn_df` / **Part5**=WARP→`warp_df` / **Part6**=delta ブレンド+projection。
- **コスト**: HMM(~8-15分)+PF(exp219 CPU numba ~3-4h, 逼迫時 GPU版20分へ)+CB(数分)+U2Net+WARP。**推定 ~4-6h**(9h内, PF律速)。
""")


def build(name, v):
    cells = [cell0(name, v)]
    cells.append(md("---\n## 🗂️ パス設定(★このセルの4パスだけ書き換える) — 全アームがここを参照(自動探索なし)"))
    cells.append(B222.CONFIG_CELL)
    cells.append(md("---\n# Part 1 · ★HMM(exp224 numba.cuda, 厳密FBスムーサー)→ `hmm_df` ★clean GPU で先行実行"))
    cells.append(HMM_CODE_CELL)
    cells.append(HMM_DRIVER_CELL)
    cells.append(md("---\n# Part 2 · ★exp218 tuned CatBoost(GPU, aug_top50)→ `hgb_df`(CV 8.225 / LB 8.011)"))
    cells += B222.patch_cb(B222.nb_cb["cells"][2:])
    cells.append(B222.CAP_CB)
    cells.append(md("---\n# Part 3 · ★exp219 cseg-anchor PF → `pf_df`(CV 9.352 / LB 8.098)"))
    cells += B222.patch_pf(B222.nb_pf["cells"][1:])
    cells.append(B222.CAP_PF)
    cells.append(md("---\n# Part 4 · exp176 refined31 U2Net → `cnn_df`(CV 9.259 / LB 9.107)"))
    cells += B222.patch_cnn(B222.nb_cnn["cells"][1:])
    cells.append(B222.CAP_CNN)
    cells.append(md("---\n# Part 5 · exp207_raw 純GR WARP 5-fold → `warp_df`(CV 11.31 / LB 9.422)"))
    cells += B222.patch_warp(B222.nb_warp["cells"][1:])
    cells.append(B222.CAP_WARP)
    cells.append(md(f"---\n# Part 6 · 5モデルアーム delta ブレンド + projection → `submission.csv`(variant `{name}`)"))
    cells.append(blend6_cell(v))
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_exp226_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    # 健全性(HMM由来のみ。cache=True は CB/CNN arm NB に既存=exp222で提出実績あり、対象外)
    txt = json.dumps(nb)
    assert "from hmm2_gpu import" not in txt, "HMM cross-import 残存"
    assert "run_batch_cuda" in txt and "tvt_hmm" in txt and "W_HMM" in txt
    print(f"wrote {out} | cells={len(cells)} | w={v['w']}+hmm{v['hmm']} pers={v['pers']} cv={v['cv_hmm']}")


if __name__ == '__main__':
    for name, v in VARIANTS.items():
        build(name, v)

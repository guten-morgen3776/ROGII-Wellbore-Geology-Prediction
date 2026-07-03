"""
exp179 — 提出NB生成(純 public-LB 特化, private 不問)。土台=公開NB lb7295(no-override, LB 7.244)。

① light  : lb7295 出力を α=1.10 de-shrink + exp094 projection(deg4/raw_w0.40)。推定 public LB ~7.02。
            NB = 公開NB 全セル + 後処理1セル(numpy/pandas のみ・追加計算ゼロ)。
② aggressive: lb7295 ⊕ exp169C ⊕ selector の affine de-shrink(w=1.2/0.13/-0.2, pers-0.13)+ projection。
            推定 public LB ~6.91(CV 9.00)。NB = 公開NB + exp169 engine(selector 露出)+ 独自 deploy + blend。
            ★負重み外挿+public ρ<full で楽観・不確実(README)。重い(~4-6h)。

Run: EXP/exp008/.venv/bin/python EXP/exp179/build_lbspec_nb.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PUB_NB = os.path.join(ROOT, 'pub_nb', 'rogii-lb7295-public-rebuild-NO-OVERLAP-OVERRIDE.ipynb')
E169_BS = os.path.join(ROOT, 'EXP', 'exp169', 'build_submission.py')
E169C_NB = os.path.join(ROOT, 'EXP', 'exp169', 'submission_blendC_nb.ipynb')

ALPHA = 1.10                     # ① de-shrink
W_LB, W_PF, W_SEL = 1.2, 0.13, -0.2   # ② affine (pers = 1-Σ = -0.13, delta=0)
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, 0.40, 4


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ---- exp169 engine cells (CELL_ENV / CELL_ENGINE / GATE_C), selector を _SEL_STORE に露出 ----
import sys
for _p in ('exp169', 'exp166', 'exp160', 'exp023', 'exp117'):
    sys.path.insert(0, os.path.join(ROOT, 'EXP', _p))
_ns = {'__name__': 'notmain', '__file__': E169_BS}
exec(compile(open(E169_BS).read(), E169_BS, 'exec'), _ns)
CELL_ENV = _ns['CELL_ENV']; CELL_ENGINE = _ns['CELL_ENGINE']; GATE_C = _ns['GATE_C']
_OLD = "    out[S['ev_index']] = blend\n    return out"
assert _OLD in GATE_C, "GATE_C pf_predict tail not found"
GATE_C_MOD = GATE_C.replace(
    _OLD,
    "    out[S['ev_index']] = blend\n"
    "    _SEL_STORE[wid] = (np.asarray(S['ev_index']).copy(), np.asarray(selector, float).copy())\n"
    "    return out")
# exp169C DEPLOY cell (verbatim) から流用
_nbc = json.load(open(E169C_NB))
DEPLOY_SRC = ''.join(_nbc['cells'][-1]['source'])


PROJ_FN = f'''
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = {PROJ_DEG}, {PROJ_RAW_W}, {PROJ_ITERS}
def _find_comp():
    import glob as _g
    for base in ["/kaggle/input", "input", "."]:
        if not os.path.isdir(base):
            continue
        for d in [base] + sorted(_g.glob(base + "/*")):
            if os.path.isdir(os.path.join(d, "test")) and os.path.exists(os.path.join(d, "sample_submission.csv")):
                return d
    raise FileNotFoundError("competition data not found")
def _robfit(s, y, deg=PROJ_DEG, iters=PROJ_ITERS):
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(iters):
        r = y - np.polyval(c, s); sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2); c = np.polyfit(s, y, deg, w=w)
    return np.polyval(c, s)
def _read_working_submission():
    import glob as _g
    for p in ["/kaggle/working/submission.csv", "submission.csv"] + _g.glob("**/submission.csv", recursive=True):
        if os.path.exists(p):
            return pd.read_csv(p)[["id", "tvt"]].copy()
    raise FileNotFoundError("lb7295 submission.csv not found")
'''


# ================= ① light: de-shrink + projection post-process =================
LIGHT_CELL = code(f'''# ===== exp179 ① light: lb7295 を α={ALPHA} de-shrink + projection → submission.csv(純LB特化)=====
import os, numpy as np, pandas as pd
ALPHA = {ALPHA}
{PROJ_FN}
DATA = _find_comp()
lb = _read_working_submission()            # lb7295 (no-override) predictions
lb["well"] = lb["id"].str[:8]; lb["row_idx"] = lb["id"].str[9:].astype(int)
out = {{}}; n_proj = 0; n_raw = 0
for wid, g in lb.groupby("well", sort=False):
    gi = g.sort_values("row_idx"); ids = gi["id"].values; pred = gi["tvt"].values.astype(float)
    try:
        hw = pd.read_csv(os.path.join(DATA, "test", wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]; last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values; Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = ALPHA * (pred - last_tvt)             # de-shrink delta
        if len(kn) >= 5 and len(s) >= PROJ_DEG + 2:
            dU = bd + (Z - z_ps); fit = _robfit(s, dU); delta_fit = fit - (Z - z_ps)
            final = last_tvt + (PROJ_RAW_W * bd + (1.0 - PROJ_RAW_W) * delta_fit); n_proj += 1
        else:
            final = last_tvt + bd; n_raw += 1
        if not np.all(np.isfinite(final)):
            final = last_tvt + bd
    except Exception as e:
        print("light fallback", wid, repr(e)); final = pred; n_raw += 1
    for rid, v in zip(ids, final):
        out[rid] = float(v)
res = pd.DataFrame({{"id": list(out.keys()), "tvt": list(out.values())}})
sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))[["id"]]
submission = sample.merge(res, on="id", how="left")
nf = int(submission["tvt"].isna().sum())
if nf:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(res["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"[① light] wrote submission.csv {{submission.shape}} α={{ALPHA}} proj_raw_w={{PROJ_RAW_W}} "
      f"wells_proj={{n_proj}} raw={{n_raw}} filled={{nf}} | tvt mean={{submission['tvt'].mean():.2f}}")
assert len(submission) == len(sample) and submission["tvt"].notna().all()
submission.head()
''')


# ================= ② aggressive: lb7295 ⊕ exp169C ⊕ selector affine + projection =================
CAP_LB = code('# ===== exp179 ②: capture lb7295 (public NB output) BEFORE exp169 deploy overwrites submission.csv =====\n'
              'import os, pandas as pd, glob as _g\n'
              '_p = next((p for p in ["/kaggle/working/submission.csv","submission.csv"]+_g.glob("**/submission.csv",recursive=True) if os.path.exists(p)), None)\n'
              'assert _p, "lb7295 submission.csv not found"\n'
              'lb7295_df = pd.read_csv(_p)[["id","tvt"]].copy().rename(columns={"tvt":"tvt_lb7295"})\n'
              'print("lb7295_df:", lb7295_df.shape, "| mean", float(lb7295_df["tvt_lb7295"].mean()))\n')

DEPLOY2 = code('# ===== exp179 ②: exp169 deploy (FORCE_HIDDEN=True → selector 全井計算) → exp169C_df + selector_df =====\n'
               'FORCE_HIDDEN = True\n'
               '_SEL_STORE = {}\n'
               + DEPLOY_SRC +
               '\n# capture exp169C (Blend C) and selector\n'
               'exp169C_df = sub[["id","tvt"]].copy().rename(columns={"tvt":"tvt_pf"})\n'
               '_sr = []\n'
               'for _wid,(_ev,_sel) in _SEL_STORE.items():\n'
               '    for _k,_ri in enumerate(_ev):\n'
               '        _sr.append((f"{_wid}_{int(_ri)}", float(_sel[_k])))\n'
               'selector_df = pd.DataFrame(_sr, columns=["id","tvt_sel"])\n'
               'print("exp169C_df:", exp169C_df.shape, "selector_df:", selector_df.shape)\n')

AGG_CELL = code(f'''# ===== exp179 ② aggressive: affine de-shrink blend + projection → submission.csv =====
import os, numpy as np, pandas as pd
W_LB, W_PF, W_SEL = {W_LB}, {W_PF}, {W_SEL}   # lb7295 / exp169C / selector (pers=1-Σ delta=0)
{PROJ_FN}
DATA = _find_comp()
m = lb7295_df.merge(exp169C_df, on="id", how="outer").merge(selector_df, on="id", how="outer")
for c in ["tvt_lb7295","tvt_pf","tvt_sel"]:
    m[c] = m[c].fillna(m[["tvt_lb7295","tvt_pf","tvt_sel"]].mean(axis=1))
m["well"] = m["id"].str[:8]; m["row_idx"] = m["id"].str[9:].astype(int)
out = {{}}; n_proj = 0; n_raw = 0
for wid, g in m.groupby("well", sort=False):
    gi = g.sort_values("row_idx"); ids = gi["id"].values
    d_lb = gi["tvt_lb7295"].values.astype(float); d_pf = gi["tvt_pf"].values.astype(float); d_sel = gi["tvt_sel"].values.astype(float)
    try:
        hw = pd.read_csv(os.path.join(DATA, "test", wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]; last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values; Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = W_LB*(d_lb-last_tvt) + W_PF*(d_pf-last_tvt) + W_SEL*(d_sel-last_tvt)   # affine de-shrink delta
        if len(kn) >= 5 and len(s) >= PROJ_DEG + 2:
            dU = bd + (Z - z_ps); fit = _robfit(s, dU); delta_fit = fit - (Z - z_ps)
            final = last_tvt + (PROJ_RAW_W*bd + (1.0-PROJ_RAW_W)*delta_fit); n_proj += 1
        else:
            final = last_tvt + bd; n_raw += 1
        if not np.all(np.isfinite(final)):
            final = last_tvt + bd
    except Exception as e:
        print("agg fallback", wid, repr(e)); final = last_tvt + bd if 'last_tvt' in dir() else d_lb; n_raw += 1
    for rid, v in zip(ids, final):
        out[rid] = float(v)
res = pd.DataFrame({{"id": list(out.keys()), "tvt": list(out.values())}})
sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))[["id"]]
submission = sample.merge(res, on="id", how="left")
nf = int(submission["tvt"].isna().sum())
if nf:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(res["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"[② agg] wrote submission.csv {{submission.shape}} w=({{W_LB}}/{{W_PF}}/{{W_SEL}}) "
      f"wells_proj={{n_proj}} raw={{n_raw}} filled={{nf}} | tvt mean={{submission['tvt'].mean():.2f}}")
assert len(submission) == len(sample) and submission["tvt"].notna().all()
submission.head()
''')


ATTACH1 = md(f"""# 🛢️ exp179 ① — 純LB特化: lb7295 de-shrink(α={ALPHA})+ projection

公開NB lb7295(no-override, **public LB 7.244**)の出力を **α={ALPHA} で de-shrink**(last へ縮み過ぎを戻す)し、
exp094 robust projection(deg4/raw_w{PROJ_RAW_W})を後処理。**推定 public LB ~7.02**(CV 9.06, α1.05でCV改善=lb7295は僅か過収縮)。
private は不問(ユーザ指示・LB特化実験)。

## アタッチ（公開NB lb7295 と同一 + 追加なし）
| データ | 要否 |
|---|---|
| コンペデータ | **必須** |
| lb7295 公開NB が要する添付(koolbox 等・**あなたが 7.244 を出した時と同一**) | **必須** |

- Accelerator/attach は **公開NB lb7295 のまま**。**Part 1** = 公開NB 全セル(submission.csv=lb7295)、**Part 2** = 後処理1セル(de-shrink+proj, numpy/pandas のみ・追加モデル計算ゼロ)。出力 `submission.csv`。
""")

ATTACH2 = md(f"""# 🛢️ exp179 ② — 純LB特化(aggressive): lb7295 ⊕ exp169C ⊕ selector affine de-shrink + projection

`{W_LB}·lb7295 + {W_PF}·exp169C − {abs(W_SEL)}·selector`(delta, pers de-shrink)+ projection。**推定 public LB ~6.91 / CV 9.00**。
⚠ **負重み外挿 + public ρ<full-773 で楽観・不確実**(README §頑健性)。private 不問。

## アタッチ
| データ | 要否 |
|---|---|
| コンペデータ | **必須** |
| lb7295 公開NB の添付(koolbox 等) | **必須**(Part 1) |
| 追加モデル/コード | **不要**(exp169 engine=numba/UK インライン) |

- **Part 1** = 公開NB(lb7295)→ submission.csv、**capture** → `lb7295_df`、**Part 2** = exp169 engine deploy(FORCE_HIDDEN=True で selector 全井)→ `exp169C_df`+`selector_df`、**Part 3** = affine blend+proj → `submission.csv`。
- コスト: lb7295(~2-3h)+ exp169 PF/UK(~30-45min)=~4-6h(≤9h)。Accelerator=公開NB に準ずる(CPU 可)。
""")


def build():
    pub = json.load(open(PUB_NB))["cells"]
    # ① light
    nb1 = {"cells": [ATTACH1, md("---\n# Part 1 · 公開NB lb7295(no-override)= submission.csv")] + pub
                     + [md("---\n# Part 2 · de-shrink + projection 後処理"), LIGHT_CELL],
           "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    p1 = os.path.join(HERE, "submission_exp179_light_nb.ipynb")
    json.dump(nb1, open(p1, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {p1} | cells={len(nb1['cells'])} (α={ALPHA}, proj raw_w={PROJ_RAW_W})")

    # ② aggressive
    cells2 = [ATTACH2, md("---\n# Part 1 · 公開NB lb7295")] + pub + [CAP_LB,
              md("---\n# Part 2 · exp169 engine(selector 露出)+ deploy"),
              code(CELL_ENV), code(CELL_ENGINE), code(GATE_C_MOD), DEPLOY2,
              md("---\n# Part 3 · affine de-shrink blend + projection"), AGG_CELL]
    nb2 = {"cells": cells2,
           "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    p2 = os.path.join(HERE, "submission_exp179_aggressive_nb.ipynb")
    json.dump(nb2, open(p2, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {p2} | cells={len(nb2['cells'])} (w={W_LB}/{W_PF}/{W_SEL})")


if __name__ == '__main__':
    build()

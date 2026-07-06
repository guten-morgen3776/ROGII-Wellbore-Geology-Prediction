"""
exp187 — lb7295 の selector-PF(sub_2)を exp169 Blend C に差し替えた提出NB生成(最終手段)。

構成([[exp178]] パターン=各pipelineは自己完結セルを verbatim, 共有は blendC_df=DataFrame のみ):
  Part A = exp169 Blend C(submission_blendC_nb cells1-4)→ blendC_df(id,tvt)
  Part B = lb7295 no-override NB cells1-17(setup + sub_1 GBDT)
  inject = sub_2 = blendC_df  (★公開 sub_2 deploy=cell18-19 を捨て Blend C を使用=TIMEOVER回避)
  Part C = lb7295 cells20-37(sp45=proj(0.3·sub_1+0.7·BlendC)+ fleongg + 0.55/0.45 blend)
  Part D = exp179 light 後処理(de-shrink α1.10 + exp094 projection deg4/raw_w0.40)

fleongg(cells25-33)は build_well(likpf_map=None)で自前 likpf を計算=sub_2 と独立(検証済)。
cells20-37 は cell18 の globals を sub_2 以外に使わない(rows は later で再定義)=差し替え安全(検証済)。

Run: EXP/exp008/.venv/bin/python EXP/exp187/build_swap_nb.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BLENDC_NB = os.path.join(ROOT, "EXP", "exp169", "submission_blendC_nb.ipynb")
LB7295_NB = os.path.join(ROOT, "pub_nb", "rogii-lb7295-public-rebuild-NO-OVERLAP-OVERRIDE.ipynb")
OUT = os.path.join(HERE, "submission_exp187_swap_nb.ipynb")

ALPHA = 1.10       # exp179 light de-shrink(据え置き)
RAW_W = 0.40       # exp179 light projection raw_w(据え置き)


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


nb_bc = json.load(open(BLENDC_NB))     # cells: [md, CELL_ENV, CELL_ENGINE, GATE_C, DEPLOY]
nb_lb = json.load(open(LB7295_NB))     # 40 cells

intro = md(f"""# 🛢️ exp187 — lb7295 の selector-PF を我々の exp169 Blend C に差し替え(最終手段)

exp179 light(lb7295 + de-shrink + projection = 実LB **7.211**)の **sub_2(公開 selector-PF, honest 10.445)を
我々の exp169 Blend C(CV 9.77 / LB 8.593)に差し替え**。GBDT(sub_1/fleongg)・後処理は据え置き。
`sp45 = projection(0.3·sub_1 + 0.7·**BlendC**)`, `lb7295' = 0.55·sp45 + 0.45·fleongg`, 後処理 = de-shrink α{ALPHA} + projection。
**OOF 見積り: +de-shrink+proj で CV 8.73(exp179 light 9.06 から −0.33)→ 推定 LB ~6.9-7.1(7.211 更新)**。

## アタッチ(exp179 light[= lb7295 公開NB]と同一 + 追加なし)
| データ | 要否 |
|---|---|
| コンペデータ | **必須** |
| lb7295 公開NB の添付(koolbox 等・あなたが 7.211 を出した時と同一) | **必須** |
| 追加モデル/コード | **不要**(exp169 Blend C engine=numba/UK インライン) |

- **Accelerator**: 公開NB lb7295 に準ずる(CPU 可)。出力 `submission.csv`。
- ★**TIMEOVER 回避**: 公開 sub_2(selector-PF, ~2-3h)を**計算せず** Blend C(~1-2h)に置換 → lb7295 より軽い(≤9h 見込み)。
  逼迫時は Part A の `N_SEEDS` を 64 へ。
- 構成: Part A=exp169 Blend C→`blendC_df` / Part B=lb7295 sub_1 / inject `sub_2=blendC_df` / Part C=lb7295 sp45+fleongg / Part D=exp179 light 後処理。
""")

# ---- Part A: exp169 Blend C ----
capA = code(
    "# === exp187: capture exp169 Blend C as blendC_df(=lb7295 sub_2 の差し替え先)===\n"
    "blendC_df = sub[['id', 'tvt']].copy()\n"
    "print('blendC_df(exp169 Blend C):', blendC_df.shape, '| tvt mean', float(blendC_df['tvt'].mean()))\n")

# ---- inject: sub_2 <- Blend C ----
inject = code(
    "# === exp187: ★sub_2 を公開 selector-PF から exp169 Blend C へ差し替え ===\n"
    "sub_2 = blendC_df.copy()\n"
    "assert list(sub_2.columns) == ['id', 'tvt'] and len(sub_2) == len(sub_1), 'sub_2/sub_1 shape mismatch'\n"
    "print('sub_2 <- exp169 Blend C:', sub_2.shape, '| sub_1:', sub_1.shape)\n")

# ---- Part D: exp179 light post-proc (de-shrink + projection) ----
postD = code(f'''# === exp187 Part D: exp179 light 後処理(de-shrink α{ALPHA} + exp094 projection deg4/raw_w{RAW_W})===
import os, glob as _g, numpy as np, pandas as pd
ALPHA = {ALPHA}; PROJ_DEG = 4; PROJ_RAW_W = {RAW_W}; PROJ_ITERS = 4

def _find_comp():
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
DATA = _find_comp()
_p = next((p for p in ["/kaggle/working/submission.csv", "submission.csv"]
           + _g.glob("**/submission.csv", recursive=True) if os.path.exists(p)), None)
assert _p, "lb7295'(swapped) submission.csv not found"
sw = pd.read_csv(_p)[["id", "tvt"]].copy()          # lb7295'(sub_2=BlendC) 出力
sw["well"] = sw["id"].str[:8]; sw["row_idx"] = sw["id"].str[9:].astype(int)
out = {{}}; n_proj = 0; n_raw = 0
for wid, gg in sw.groupby("well", sort=False):
    gi = gg.sort_values("row_idx"); ids = gi["id"].values; pred = gi["tvt"].values.astype(float)
    try:
        hw = pd.read_csv(os.path.join(DATA, "test", wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]; last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values; Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = ALPHA * (pred - last_tvt)              # de-shrink delta
        if len(kn) >= 5 and len(s) >= PROJ_DEG + 2:
            dU = bd + (Z - z_ps); fit = _robfit(s, dU); delta_fit = fit - (Z - z_ps)
            final = last_tvt + (PROJ_RAW_W * bd + (1.0 - PROJ_RAW_W) * delta_fit); n_proj += 1
        else:
            final = last_tvt + bd; n_raw += 1
        if not np.all(np.isfinite(final)):
            final = last_tvt + bd
    except Exception as e:
        print("post-proc fallback", wid, repr(e)); final = pred; n_raw += 1
    for rid, v in zip(ids, final):
        out[rid] = float(v)
res = pd.DataFrame({{"id": list(out.keys()), "tvt": list(out.values())}})
sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))[["id"]]
submission = sample.merge(res, on="id", how="left")
nf = int(submission["tvt"].isna().sum())
if nf:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(res["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"[exp187] wrote submission.csv {{submission.shape}} α={{ALPHA}} raw_w={{PROJ_RAW_W}} "
      f"wells_proj={{n_proj}} raw={{n_raw}} filled={{nf}} | tvt mean={{submission['tvt'].mean():.2f}}")
assert len(submission) == len(sample) and submission["tvt"].notna().all()
submission.head()
''')

cells = [intro,
         md("---\n# Part A · exp169 Blend C(selector-PF + UK rescue)→ `blendC_df`")]
cells += nb_bc["cells"][1:5]     # CELL_ENV, CELL_ENGINE, GATE_C, DEPLOY
cells += [capA,
          md("---\n# Part B · lb7295 setup + sub_1(GBDT ridge stack)")]
cells += nb_lb["cells"][1:18]    # lb7295 cells 1-17 (setup + sub_1); skip cell0 md
cells += [md("---\n# ★swap: sub_2 ← Blend C(公開 selector-PF は計算しない)"), inject,
          md("---\n# Part C · lb7295 sp45=proj(0.3·sub_1+0.7·BlendC) + fleongg + 0.55/0.45 blend")]
cells += nb_lb["cells"][20:38]   # lb7295 cells 20-37 (skip 18-19 public sub_2 deploy)
cells += [md("---\n# Part D · exp179 light 後処理(de-shrink + projection)"), postD]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT} | cells={len(cells)} (Part A exp169 BlendC + lb7295[1-17,20-37]−sub2 + Part D)")

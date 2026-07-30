#!/usr/bin/env python3
"""exp279 deploy: exp279 のブレンド4手法それぞれの提出NBを生成する(手法ごとに1ファイル)。

ユーザ依頼(2026-07-24): fold揃えた線形ブレンド / winsor±12のみ / winsor±12→2次 /
κ=1.25·spread→3次 の4つを提出用 .ipynb にする。

★設計:
  - 4アームを test 上で作る重い処理([exp265](../exp265/submission_exp265_4arm_sdf.ipynb) の
    cell 2-5 = full249 / WARP / CNN-SDF / HMM)は **byte 完全一致で verbatim 流用**。
    → LB 6.004 を出した配備コードと同一のアームが出ることを保証。
  - 変えるのは (a) config セルの重み + 後処理パラメタ、(b) 最終ブレンドセルの後処理だけ。
  - 後処理は全て閉形式(median/clip/多項式)。追加学習・追加 attach 無し。

★係数([EXP/exp279/deploy_coefs.json](deploy_coefs.json) = 全773 honest OOF で fit、
  exp279 champion.json と一致を検算済み):
  - m3(winsor±12→2次): drift_final = C1·v + C2·v|v|
  - m4(κ=1.25·spread→3次): drift_final = C1·v + C2·v|v| + C3·v³
  v = Σ w_i · clip(drift_i, median±width) は各 test 行で 4アーム drift から閉形式に計算。

  python3 EXP/exp279/build_submission_nbs.py
    -> submission_m1_linear_geo.ipynb / _m2_winsor12.ipynb / _m3_winsor12_quad.ipynb / _m4_kappa_cubic.ipynb
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP265_NB = HERE.parents[0] / "exp265" / "submission_exp265_4arm_sdf.ipynb"
COEFS = json.load(open(HERE / "deploy_coefs.json"))

# ---------------------------------------------------------------- 手法定義
# 重みは (W_F249, W_WARP, W_HMM, W_SDF) の順(config セルの変数順)
# POST は drift_f249/hmm/warp/sdf → drift_final を作る後処理コード。
C3 = COEFS["m4"]; C2Q = COEFS["m3"]

METHODS = [
    dict(
        key="m1_linear",
        title="M1 — 線形ブレンド基準 .40/.05/.15/.40(= exp265, LB6.004)",
        weights=(0.40, 0.05, 0.15, 0.40),
        cv=COEFS["honest"]["linear"],   # 6.8087(geo OOF)。M2-M4 と同一重み基盤
        desc="M2/M3/M4 と同一の .40/.05/.15/.40(exp279 実験の基準・exp265 と同一=実測 LB 6.004)。"
             "winsor 後処理なし(= 素の凸ブレンド)。exp275 が geo 揃えでもこの重みが最適と追認済み。",
        method_params='METHOD = "linear"    # 素の線形ブレンド(後処理なし)',
        post='''# --- M1: 素の凸ブレンド(後処理なし)---
drift_final = (W_F249 * drift_f249 + W_WARP * drift_warp
               + W_HMM * drift_hmm + W_SDF * drift_sdf).astype(np.float32)''',
    ),
    dict(
        key="m2_winsor12",
        title="M2 — winsor±12ft のみ(c 無し)【public 保守案】",
        weights=(0.40, 0.05, 0.15, 0.40),
        cv=COEFS["honest"]["m2"],
        desc="各アーム drift を「4アーム中央値 ±12ft」にクリップしてから凸ブレンド。スケールは掛けない。"
             "易井(Q1)を −0.175 と改善する唯一の構成 = public で分の良い賭け。",
        method_params='METHOD = "winsor"    # winsor±TAU のみ\nTAU    = 12.0        # クリップ幅 (ft)',
        post='''# --- M2: winsor±TAU → 凸ブレンド(スケールなし)---
P   = np.vstack([drift_f249, drift_hmm, drift_warp, drift_sdf]).astype(np.float64)
Wv  = np.array([W_F249, W_HMM, W_WARP, W_SDF], np.float64)   # ★P の行順に一致
med = np.median(P, axis=0)
v   = Wv @ np.clip(P, med - TAU, med + TAU)
drift_final = v.astype(np.float32)''',
    ),
    dict(
        key="m3_winsor12_quad",
        title="M3 — winsor±12ft → 2次 de-shrink【バランス案】",
        weights=(0.40, 0.05, 0.15, 0.40),
        cv=COEFS["honest"]["m3"],
        desc="winsor±12ft の後に奇関数2次多項式 f(v)=C1·v+C2·v|v| で de-shrink。Q1 損傷ほぼ無し(+0.072)。",
        method_params=(f'METHOD = "winsor_poly"   # winsor±TAU → 多項式 de-shrink\n'
                       f'TAU    = 12.0\n'
                       f'C1, C2, C3 = {C2Q["c1"]!r}, {C2Q["c2"]!r}, 0.0   # 2次まで(C3=0)'),
        post='''# --- M3: winsor±TAU → 2次 de-shrink f(v)=C1·v + C2·v|v| ---
P   = np.vstack([drift_f249, drift_hmm, drift_warp, drift_sdf]).astype(np.float64)
Wv  = np.array([W_F249, W_HMM, W_WARP, W_SDF], np.float64)
med = np.median(P, axis=0)
v   = Wv @ np.clip(P, med - TAU, med + TAU)
drift_final = (C1 * v + C2 * v * np.abs(v) + C3 * v ** 3).astype(np.float32)''',
    ),
    dict(
        key="m4_kappa_cubic",
        title="M4 — κ=1.25·spread → 3次 de-shrink【773最良チャンピオン】",
        weights=(0.40, 0.05, 0.15, 0.40),
        cv=COEFS["honest"]["m4"],
        desc="クリップ幅を行ごとに「4アームの標準偏差×1.25」に適応させ、奇3次 f(v)=C1·v+C2·v|v|+C3·v³ で de-shrink。"
             "honest 6.5775(exp265 −0.231, P=1.000)。★Q1 を +0.174 悪化させるので public 転移は不確実。",
        method_params=(f'METHOD = "adaptive_poly" # κ·spread クリップ → 3次 de-shrink\n'
                       f'KAPPA  = 1.25\n'
                       f'C1, C2, C3 = {C3["c1"]!r}, {C3["c2"]!r}, {C3["c3"]!r}'),
        post='''# --- M4: κ·spread winsor → 3次 de-shrink f(v)=C1·v+C2·v|v|+C3·v³ ---
P      = np.vstack([drift_f249, drift_hmm, drift_warp, drift_sdf]).astype(np.float64)
Wv     = np.array([W_F249, W_HMM, W_WARP, W_SDF], np.float64)
med    = np.median(P, axis=0)
spread = P.std(axis=0)
v      = Wv @ np.clip(P, med - KAPPA * spread, med + KAPPA * spread)
drift_final = (C1 * v + C2 * v * np.abs(v) + C3 * v ** 3).astype(np.float32)''',
    ),
]

ATTACH_MD = """## 🗂️ アタッチが必要な外部データセット(full249/WARP は ★geo再学習版 に差替)

| 用途 | データセット名 | Kaggle 上の絶対パス | 必須 |
|---|---|---|---|
| コンペデータ | rogii-wellbore-geology-prediction | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ |
| ★**geo再学習 full249+WARP** | **rogii-geo-arms**(新規) | `/kaggle/input/rogii-geo-arms/{full249,warp}` | ✅ |
| CNN-SDF コード + 5fold 重み | rogii-cnn-sdf-v31 | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ |
| HMM | — | 不要(実装はこの NB に inline) | — |

- **Accelerator = GPU (T4)** 必須(HMM の numba.cuda)。WARP は CPU 強制、CNN-SDF は GPU/CPU 自動。
- 出力: `submission.csv`(id, tvt)。パスは次の「🗂️ パス設定」セル1つに集約(自動探索なし)。
- ★アーム計算コードは exp265 と byte 同一。**モデルのみ geo_kmeans 再学習版(full249=exp270 / WARP=exp271)**に差替(OOF が exp276 anchor と完全一致を検証済)。違いは重み・最終後処理。
"""


def header_md(m):
    return f"""# exp279 {m['title']}

full249 + WARP + HMM + CNN-SDF の4アームを [exp265](../exp265/README.md)(LB **6.004**)と
**同一コードで** test 上に作り、最後に **{m['title'].split('—')[1].strip()}** を適用する提出 NB。

{m['desc']}

| 項目 | 値 |
|---|---|
| 手法 | `{m['key']}` |
| 773 honest CV | **{m['cv']:.4f}** |
| 4アーム重み(f249/warp/hmm/sdf) | {m['weights'][0]}/{m['weights'][1]}/{m['weights'][2]}/{m['weights'][3]} |
| 後処理 | {'なし(素の線形)' if m['key'].startswith('m1') else 'winsor + 多項式 de-shrink(閉形式)'} |
| 由来 | exp279 STEP1-3([BLEND_GUIDE.md](BLEND_GUIDE.md)) |

> 全手法の比較(773 honest OOF・geo fold): 線形 6.8087 → 大域c 6.7049 →
> **M2** winsor±12 6.7446 → **M3** →2次 6.6084 → **M4** κ→3次 **6.5775**。
> ⚠ public は静かな井(favorable)に偏るので、易井を改善する **M2 が public 最安全**、
> M4 は 773/private 最良だが易井を痛める。提出順は M2 → M3 を推奨(README §採否)。

{ATTACH_MD}"""


def patch_config(src: str, m) -> str:
    """exp265 config セルの重み行を差し替え、後処理パラメタ block を注入する。"""
    lines = src.splitlines()
    out = []
    for ln in lines:
        if ln.startswith("BASE_ASSET ="):
            out.append('BASE_ASSET = Path("/kaggle/input/rogii-geo-arms/full249")'
                       '   # ★geo_kmeans 再学習(exp270)。特徴gen=yiyuと同一・modelsのみgeo')
            continue
        if ln.startswith("WARP_ASSET ="):
            out.append('WARP_ASSET = Path("/kaggle/input/rogii-geo-arms/warp")'
                       '       # ★geo_kmeans 再学習(exp271 raw)。deploy_warp.py + warp_raw_bundle.pt')
            continue
        if ln.startswith("W_F249, W_WARP, W_HMM, W_SDF ="):
            w = m["weights"]
            out.append(f"W_F249, W_WARP, W_HMM, W_SDF = {w[0]}, {w[1]}, {w[2]}, {w[3]}"
                       f"      # exp279 {m['key']} / 773 honest CV {m['cv']:.4f}")
            out.append("")
            out.append("# ---- exp279 後処理(この block だけ手法で変わる。詳細は先頭 markdown)----")
            for pl in m["method_params"].splitlines():
                out.append(pl)
        else:
            out.append(ln)
    return "\n".join(out)


def blend_cell(m) -> str:
    diag = '''
# === アーム別 drift 統計 ===
for nm, d in [("full249", drift_f249), ("warp", drift_warp),
              ("hmm", drift_hmm), ("sdf", drift_sdf), ("blend", drift_final)]:
    print(f"  {nm:8s} mean={float(np.mean(d)):+.4f} std={float(np.std(d)):.4f} "
          f"min={float(np.min(d)):+.2f} max={float(np.max(d)):+.2f}")
_arms = {"f249": drift_f249, "warp": drift_warp, "hmm": drift_hmm, "sdf": drift_sdf}
print("=== アーム間 drift 相関(test)===")
for a in _arms:
    print("  " + a.ljust(6) + " ".join(f"{np.corrcoef(_arms[a], _arms[b])[0,1]:6.3f}" for b in _arms))

tvt = (last_tvt + drift_final).astype(np.float32)
assert np.isfinite(tvt).all(), "tvt に NaN/inf"

out = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
sample = pd.read_csv(COMP_DIR / "sample_submission.csv")
out = sample[["id"]].merge(out, on="id", how="left")     # ★id 照合(順序貼り付けはしない)
n_na = int(out["tvt"].isna().sum())
if n_na:
    print(f"⚠ 予測が無い id: {n_na} → 中央値で補完")
    out["tvt"] = out["tvt"].fillna(float(np.nanmedian(tvt)))
assert out["tvt"].isna().sum() == 0
out.to_csv("submission.csv", index=False)
print(f"\\n[done] {METHOD} → submission.csv rows={len(out)} "
      f"| tvt mean={out['tvt'].mean():.3f} std={out['tvt'].std():.3f} | elapsed={time.time()-T0:.0f}s")
print(out.head())'''
    return (f"# ===== exp279 最終ブレンド({m['key']})→ submission.csv =====\n"
            f"# 4アーム drift(drift_f249/warp/hmm/sdf, 各 test 行)から drift_final を閉形式で作る。\n"
            f"{m['post']}\n{diag}")


def main():
    base = json.load(open(EXP265_NB))
    cells = base["cells"]
    # arm cells 2-5 を verbatim 流用(W_ 非参照を検証)
    arm_cells = [copy.deepcopy(cells[i]) for i in (2, 3, 4, 5)]
    for c in arm_cells:
        assert "W_F249" not in "".join(c["source"]), "アームセルが重みを参照している(流用不可)"
    config_src = "".join(cells[1]["source"])

    def mk_cell(ctype, src):
        return {"cell_type": ctype, "metadata": {},
                **({"source": src.splitlines(keepends=True), "outputs": [], "execution_count": None}
                   if ctype == "code" else {"source": src.splitlines(keepends=True)})}

    for m in METHODS:
        nb = {"cells": [], "metadata": copy.deepcopy(base["metadata"]),
              "nbformat": base["nbformat"], "nbformat_minor": base["nbformat_minor"]}
        nb["cells"].append(mk_cell("markdown", header_md(m)))
        nb["cells"].append(mk_cell("code", patch_config(config_src, m)))
        nb["cells"].extend(copy.deepcopy(arm_cells))
        nb["cells"].append(mk_cell("code", blend_cell(m)))

        # 検証: 後処理コードで参照する変数/係数が config に居るか
        cfg = "".join(nb["cells"][1]["source"])
        blend = "".join(nb["cells"][-1]["source"])
        for tok in (["METHOD"] +
                    (["TAU"] if "TAU" in blend else []) +
                    (["KAPPA"] if "KAPPA" in blend else []) +
                    (["C1", "C2", "C3"] if "C1" in blend else [])):
            assert tok in cfg, f"{m['key']}: {tok} が config に無い"
        assert "median±τ" not in blend
        assert nb["cells"][-1]["source"], "blend セルが空"

        out = HERE / f"submission_{m['key']}.ipynb"
        json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
        print(f"[ok] {out.name:38s} cells={len(nb['cells'])} CV={m['cv']:.4f} "
              f"W={m['weights']}")

    print("\n生成完了。各 NB は exp265 と同一の attach(4データセット + GPU)で走る。")


if __name__ == "__main__":
    main()

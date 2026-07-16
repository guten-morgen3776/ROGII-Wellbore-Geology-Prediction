"""exp243 — 提出NB生成: exp234a / exp234 の構成に full249([[exp242]], yiyu) を8本目アームとして追加。

exp234 の6/7アームNB(HMM/exp233/CB/geo/PF/CNN/WARP)を **verbatim 再利用**し、変更は3点のみ:
  ① CONFIG に **FULL249_DIR** を追加(yiyu の full249 アセット: source.py + models/fold{1..5}.txt + feature_columns.json)
  ② **Part 6: full249 セル**を追加 — test 特徴(249)を build(is_train=False)→ 5fold 平均 drift → `full249_df`
  ③ blend を **8アーム**に(W_FULL249 追加)、重みは exp243 の最適 β(制約付き)

2モード × 3variant = 6NB:
  exp243  = exp234(m23add CB + geo M3 arm) + full249   … private 本命(honest CV 最良)
  exp243a = exp234a(m23add CB, geo=0) + full249         … public 枠(est LB 最良, geo の public 罰なし)

honest 773 CV(+proj, in-sample) / est LB は EXP/exp243/README.md 参照。full249 の test 推論は
EXP/exp243/test_full249_infer.py でローカル検証済(3井, corr 0.9666 vs train OOF)。

Run: EXP/exp008/.venv/bin/python EXP/exp243/build_submission_nb.py
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

_spec = importlib.util.spec_from_file_location("b234_build", os.path.join(ROOT, "EXP", "exp234", "build_submission_nb.py"))
B234 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B234)
B222, B226 = B234.B222, B234.B226
md, code = B234.md, B234.code

# ---- exp234 の base 重み(7アーム: pf/hgb/cnn/warp/pers/hmm/geo) — exp243 で (1−β)倍 + full249=β ----
W234A = {  # A のみ(geo=0)= exp226 重み据置
    "safe":     dict(pf=0.1848, hgb=0.4158, cnn=0.1848, warp=0.1386, pers=-0.084, hmm=0.16, geo=0.0),
    "balanced": dict(pf=0.2772, hgb=0.3780, cnn=0.1008, warp=0.2520, pers=-0.168, hmm=0.16, geo=0.0),
    "private":  dict(pf=0.1449, hgb=0.4347, cnn=0.1932, warp=0.1932, pers=-0.126, hmm=0.16, geo=0.0),
}
W234 = {   # A+B(geo=m3_d, 制約付き α)
    "safe":     dict(pf=0.158928, hgb=0.357588, cnn=0.158928, warp=0.119196, pers=-0.07224, hmm=0.1376, geo=0.14),
    "balanced": dict(pf=0.221760, hgb=0.302400, cnn=0.080640, warp=0.201600, pers=-0.13440, hmm=0.1280, geo=0.20),
    "private":  dict(pf=0.124614, hgb=0.373842, cnn=0.166152, warp=0.166152, pers=-0.10836, hmm=0.1376, geo=0.14),
}
BETA = {  # exp243 で見つけた full249 の最適 β(honest CV+proj 最小)
    "ab": dict(safe=0.24, balanced=0.26, private=0.26),
    "a":  dict(safe=0.28, balanced=0.32, private=0.28),
}
CV243 = {  # exp243_results.csv の CV+proj
    ("ab", "safe"): 7.2154, ("ab", "balanced"): 7.1268, ("ab", "private"): 7.1630,
    ("a", "safe"): 7.2644, ("a", "balanced"): 7.2025, ("a", "private"): 7.2060,
}
ESTLB243 = {
    ("ab", "safe"): 7.117, ("ab", "balanced"): 6.959, ("ab", "private"): 7.044,
    ("a", "safe"): 7.000, ("a", "balanced"): 6.785, ("a", "private"): 6.928,
}
CV234 = {  # base(full249=0)の CV+proj(参考)
    ("ab", "safe"): 7.2872, ("ab", "balanced"): 7.2184, ("ab", "private"): 7.2448,
    ("a", "safe"): 7.3578, ("a", "balanced"): 7.3582, ("a", "private"): 7.3128,
}
ARMS7 = ["pf", "hgb", "cnn", "warp", "pers", "hmm", "geo"]


def weights(mode, name):
    base = W234[name] if mode == "ab" else W234A[name]
    b = BETA[mode][name]
    w = {k: round((1 - b) * v, 6) for k, v in base.items()}
    w["full249"] = b
    tot = sum(w[a] for a in ARMS7) + w["full249"]
    assert abs(tot - 1.0) < 1e-6, f"重み和≠1: {tot}"
    return w, b


# =============================================================================
#  🗂️ CONFIG(exp222 の4パス + FULL249_DIR)= 全アームがここを参照
# =============================================================================
CONFIG_CELL_243 = code(
    "# ================= 🗂️ exp243 データセットパス一括管理(★ここだけ書き換える) =================\n"
    "#   自動探索なし。存在チェックのみ表示。⚠ が出たら該当パスを直すこと。\n"
    "COMP_DIR        = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'  # コンペ本体: train/ test/ sample_submission.csv\n"
    "TRAIN_PARQUET   = '/kaggle/input/exp202-train-aug50/exp202_train_aug50.parquet'   # exp218 CB train特徴(~594MB)\n"
    "CNN_WEIGHTS_DIR = '/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160'           # exp176 U2Net: fold0..4.pt + norm.pkl\n"
    "WARP_DEPLOY_DIR = '/kaggle/input/exp207-warp'                                     # exp207 WARP: deploy_warp.py + warp_raw_bundle.pt\n"
    "FULL249_DIR     = '/kaggle/input/rogii-full249'                                   # ★yiyu full249: public_xgb_train19_source.py + models/fold1..5.txt + feature_columns.json\n"
    "import os as _os\n"
    "print('=== exp243 paths ===')\n"
    "for _n, _p in [('COMP_DIR', COMP_DIR), ('TRAIN_PARQUET', TRAIN_PARQUET),\n"
    "               ('CNN_WEIGHTS_DIR', CNN_WEIGHTS_DIR), ('WARP_DEPLOY_DIR', WARP_DEPLOY_DIR),\n"
    "               ('FULL249_DIR', FULL249_DIR)]:\n"
    "    print(('  OK        ' if _os.path.exists(_p) else '  ⚠ MISSING ') + _n + ' = ' + _p)\n"
)


# =============================================================================
#  Part 6: full249(yiyu)test 推論 → full249_df
#  test_full249_infer.py で検証済(3井 corr 0.9666 vs train OOF)。numba cache 用に source を
#  writable(/kaggle/working)へコピーしてから import。失敗しても full249_df を NaN で作り
#  blend の fillna(row_mean) にフォールバックさせる(NB 全体は落とさない)。
# =============================================================================
FULL249_CELL = code(r'''# ===== exp243 Part 6 · full249(yiyu 249特徴 LGB 5fold)test 推論 → full249_df =====
import os, sys, time, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

def _build_full249_df():
    src_py = Path(FULL249_DIR) / "public_xgb_train19_source.py"
    feat_json = Path(FULL249_DIR) / "feature_columns.json"
    model_dir = Path(FULL249_DIR) / "models"
    for p in [src_py, feat_json, model_dir]:
        if not p.exists():
            raise FileNotFoundError(f"full249 asset 不足: {p}")
    # numba njit の disk cache は source 隣の __pycache__ に書くため writable へコピー(read-only input 回避)
    work = Path("/kaggle/working/f249_src"); work.mkdir(parents=True, exist_ok=True)
    shutil.copy(str(src_py), str(work / "public_xgb_train19_source.py"))
    # manifest と同一の feature env を import 前に設定
    os.environ.update({
        "MODE": "infer", "DATA_DIR": str(COMP_DIR),
        "N_JOBS": str(max(1, (os.cpu_count() or 4))),
        "LIKPF_MSEED": "8", "MULTISCALE": "0", "POSTERIOR": "0", "DIPFUSE": "0", "TRAJ": "0",
        "LINMDZ": "0", "GRFEATS2": "0", "PMF": "1", "REPSECTION": "0", "SELFCORR": "0",
        "GEOSPECTRUM": "0", "RATEFEAT": "0", "DETERMINISTIC": "0", "EVALCAL": "0",
        "GLOBALDECODE": "0", "GEOPEARSON": "0", "NMODES": "3", "MODESK": "1", "MODECONF": "1",
        "PNS": "48", "PNP": "400",
    })
    os.environ.pop("SMOKE_WELLS", None)
    if str(work) not in sys.path:
        sys.path.insert(0, str(work))           # joblib worker が実名 import できるように
    import public_xgb_train19_source as pub
    import lightgbm as lgb
    t0 = time.time()
    si, dfield = pub._build_imputers(t0)         # train 773井から surface/dip imputer(~6s)
    df_test = pub._build_full(Path(COMP_DIR) / "test", False, si, dfield, t0, "test")  # is_train=False
    print(f"[full249] test feats {df_test.shape} ({time.time()-t0:.0f}s)", flush=True)
    feats = json.load(open(feat_json))
    X = df_test[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    boosters = [lgb.Booster(model_file=str(model_dir / f"fold{k}.txt")) for k in range(1, 6)]
    drift = np.mean([b.predict(X[b.feature_name()].to_numpy(np.float32)) for b in boosters], axis=0)
    tvt = df_test["last_tvt"].to_numpy(np.float64) + drift    # last_tvt は生値ブロードキャスト
    return pd.DataFrame({"id": df_test["id"].values, "tvt_full249": tvt})

try:
    full249_df = _build_full249_df()
    print(f"[full249] full249_df {full249_df.shape}  tvt mean={full249_df['tvt_full249'].mean():.1f} "
          f"finite={np.isfinite(full249_df['tvt_full249']).all()}")
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"[full249] ⚠ FAILED: {e!r} → full249_df を NaN で作成(blend が row_mean で補完)")
    _sample = pd.read_csv(Path(COMP_DIR) / "sample_submission.csv")[["id"]]
    full249_df = pd.DataFrame({"id": _sample["id"].values, "tvt_full249": np.nan})
full249_df.head()
''')


def blend8_cell(mode, name):
    w, beta = weights(mode, name)
    T = r'''# ===== exp243 Part 7 · 7モデルアーム + full249 の 8アーム delta ブレンド + exp094 projection =====
import numpy as np, pandas as pd
from pathlib import Path

W_PF, W_HGB, W_CNN, W_WARP, W_HMM, W_GEO, W_FULL249 = __WPF__, __WHGB__, __WCNN__, __WWARP__, __WHMM__, __WGEO__, __WF249__
# exp234(a) の構成を (1−β) 倍 + full249=β=__BETA__(exp243 の honest CV+proj 最小)。和=__TOT__=1−pers(__PERS__)
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, __RAWW__, 4
DATA = Path(COMP_DIR)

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
          .merge(hmm_df, on="id", how="outer").merge(geo_df, on="id", how="outer")
          .merge(full249_df, on="id", how="outer"))
arms = ["tvt_pf", "tvt_hgb", "tvt_cnn", "tvt_warp", "tvt_hmm", "tvt_geo", "tvt_full249"]
n_missing = {a: int(m[a].isna().sum()) for a in arms}
row_mean = m[arms].mean(axis=1)
for a in arms:
    m[a] = m[a].fillna(row_mean)
m["well"] = m["id"].str[:8]
m["row_idx"] = m["id"].str[9:].astype(int)

out = {}
n_proj = 0; n_raw = 0
for wid, g in m.groupby("well", sort=False):
    gi = g.sort_values("row_idx"); ids = gi["id"].values
    d_pf = gi["tvt_pf"].values.astype(float); d_hgb = gi["tvt_hgb"].values.astype(float)
    d_cnn = gi["tvt_cnn"].values.astype(float); d_warp = gi["tvt_warp"].values.astype(float)
    d_hmm = gi["tvt_hmm"].values.astype(float); d_geo = gi["tvt_geo"].values.astype(float)
    d_f249 = gi["tvt_full249"].values.astype(float)
    try:
        hw = pd.read_csv(DATA / "test" / (wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]; last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values
        Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = (W_PF * (d_pf - last_tvt) + W_HGB * (d_hgb - last_tvt)
              + W_CNN * (d_cnn - last_tvt) + W_WARP * (d_warp - last_tvt)
              + W_HMM * (d_hmm - last_tvt) + W_GEO * (d_geo - last_tvt)
              + W_FULL249 * (d_f249 - last_tvt))
        if len(kn) < 5 or len(s) < PROJ_DEG + 2:
            final = last_tvt + bd; n_raw += 1
        else:
            dU = bd + (Z - z_ps); fit = _robfit(s, dU); delta_fit = fit - (Z - z_ps)
            final = last_tvt + (PROJ_RAW_W * bd + (1.0 - PROJ_RAW_W) * delta_fit)
            if not np.all(np.isfinite(final)):
                final = last_tvt + bd; n_raw += 1
            else:
                n_proj += 1
    except Exception as e:
        print("[blend] geom fallback", wid, repr(e))
        final = (W_PF * d_pf + W_HGB * d_hgb + W_CNN * d_cnn + W_WARP * d_warp
                 + W_HMM * d_hmm + W_GEO * d_geo + W_FULL249 * d_f249); n_raw += 1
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
    tot = sum(w[a] for a in ARMS7) + w["full249"]
    reps = {"__WPF__": w["pf"], "__WHGB__": w["hgb"], "__WCNN__": w["cnn"], "__WWARP__": w["warp"],
            "__WHMM__": w["hmm"], "__WGEO__": w["geo"], "__WF249__": w["full249"]}
    for k, val in reps.items():
        T = T.replace(k, f"{val:.6f}")
    T = (T.replace("__TOT__", f"{tot:.4f}").replace("__PERS__", f"{w['pers']:+.4f}")
          .replace("__RAWW__", "0.30").replace("__BETA__", f"{beta:.2f}"))
    return code(T)


def cell0_243(mode, name):
    w, beta = weights(mode, name)
    is_ab = mode == "ab"
    base_lbl = "exp234(A+B: m23add CB + geo M3 arm)" if is_ab else "exp234a(A: m23add CB, geo=0)"
    slot = "private 本命(honest CV 最良)" if is_ab else "public 枠(est LB 最良, geo の public 罰なし)"
    wstr = " + ".join(f"{w[a]:.4f}·{lbl}" for a, lbl in
                      [("pf", "exp219PF"), ("hgb", "CB(m23add)"), ("cnn", "exp176CNN"),
                       ("warp", "exp207WARP"), ("hmm", "HMM"), ("geo", "exp233M3"), ("full249", "★full249")]
                      if abs(w[a]) > 1e-6)
    return md(f"""# 🛢️ exp243{'' if is_ab else 'a'} — {base_lbl} に **full249(yiyu)** を追加 `{name}`

[exp242](../exp242/README.md) で移植した **full249**(yiyu の 249特徴 LGB 5fold, honest CV 7.877)を
**8本目の独立アーム**として {base_lbl} に制約付き(既存 ×(1−β) + full249=β)で追加。**{slot}**。

- full249 は既存アームと**脱相関**(残差 ρ warp0.51/hmm0.49/geo0.62)かつ **public 有利度 −0.83**
  (LB 7.0-7.1 << CV 7.877)→ private・public 両方を改善(geo と違い public を痛めない)。
- **β={beta:.2f}**(exp243 で honest CV+proj 最小)。bootstrap P(改善)=0.98-0.999。

**重み(delta 空間)**: `{wstr}`（和={sum(w[a] for a in ARMS7)+w['full249']:.3f} = 1−pers({w['pers']:+.4f})）
→ exp094 robust projection(deg4/raw_w=0.30)

> **honest 773 CV(+proj, in-sample)= {CV243[(mode, name)]}**（base {CV234[(mode, name)]} から −{CV234[(mode, name)]-CV243[(mode, name)]:.3f}、
> exp226 balanced 7.4179 比 −{7.4179-CV243[(mode, name)]:.3f}）、**推定 public LB = {ESTLB243[(mode, name)]}**（full249 anchor 7.05）。
> 判断軸は honest CV = private 期待。⚠full249 CV は特徴軽微リーク(yiyu §6.6)でやや楽観 → CV 利得は割引くべき、
> 一方 est LB は実測アンカーで確度高。

## アタッチ必須データセット（exp234 の4点 + ★full249 の1点）
| データ | Kaggle パス(冒頭 CONFIG セル)| 要否 |
|---|---|---|
| コンペデータ | `COMP_DIR`(train/ test/ sample_submission.csv)| **必須**（全アーム）|
| exp202_train_aug50.parquet | `TRAIN_PARQUET`(~594MB)| **必須**（CB arm）|
| exp176 U2Net 重み | `CNN_WEIGHTS_DIR`(fold0..4.pt+norm.pkl)| **必須**（CNN arm）|
| exp207 WARP bundle | `WARP_DEPLOY_DIR`(deploy_warp.py+warp_raw_bundle.pt)| **必須**（WARP arm）|
| **★full249(yiyu)** | `FULL249_DIR`(`public_xgb_train19_source.py` + `models/fold1..5.txt` + `feature_columns.json`)| **必須**（full249 arm）|

> 🗂️ パスは次の「パス設定」セル1つに集約(自動探索なし)。**full249 セルは train CSV から imputer を作り
> test 特徴(249)をその場で build → 5fold 平均**(private-safe: test は 5fold 平均, 隠れ真値不使用)。
- **Accelerator: GPU(T4)必須**・**Internet: Off 可**・**出力**: `submission.csv`
- 構成: Part1=HMM / Part2a=exp233(M2/M3) / Part2=CB(52列) / Part2b=geo capture / Part3=PF / Part4=CNN /
  Part5=WARP / **Part6=★full249** / Part7=8アーム delta ブレンド+projection
- **コスト目安**: exp234(~4-6h)+ **full249 特徴build(test)~15-30分**(phys/lik-PF が律速, CPU)≒ **5-7h**(9h 内)。
  ⚠full249 の特徴生成は重いので、実 test 規模次第で時間が伸びる。9h 逼迫時は full249 を外す(=exp234)判断も。
""")


def build(name, mode):
    w, beta = weights(mode, name)
    prefix = "exp243" if mode == "ab" else "exp243a"
    cells = [cell0_243(mode, name)]
    cells.append(md("---\n## 🗂️ パス設定(★このセルの5パスだけ書き換える) — 全アームがここを参照(自動探索なし)"))
    cells.append(CONFIG_CELL_243)
    cells.append(md("---\n# Part 1 · HMM(exp224 numba.cuda)→ `hmm_df` ★clean GPU で先行実行"))
    cells.append(B226.HMM_CODE_CELL)
    cells.append(B226.HMM_DRIVER_CELL)
    cells.append(md("---\n# Part 2a · ★exp233(公開NB v2)M2/M3 — CB 特徴(m23add)+ geo アームの供給源"))
    cells.append(B234.EXP233_CELL)
    cells.append(md("---\n# Part 2 · exp218 tuned CatBoost(GPU)+ exp233 特徴併用(AUG52)→ `hgb_df`"))
    cells += B234.patch_cb234(B222.nb_cb["cells"][2:])
    cells.append(B222.CAP_CB)
    cells.append(md("---\n# Part 2b · ★geo アーム(exp233 M3)capture → `geo_df`"))
    cells.append(B234.GEO_CAP)
    cells.append(md("---\n# Part 3 · exp219 cseg-anchor PF → `pf_df`"))
    cells += B222.patch_pf(B222.nb_pf["cells"][1:])
    cells.append(B222.CAP_PF)
    cells.append(md("---\n# Part 4 · exp176 refined31 U2Net → `cnn_df`"))
    cells += B222.patch_cnn(B222.nb_cnn["cells"][1:])
    cells.append(B222.CAP_CNN)
    cells.append(md("---\n# Part 5 · exp207_raw 純GR WARP 5-fold → `warp_df`"))
    cells += B222.patch_warp(B222.nb_warp["cells"][1:])
    cells.append(B222.CAP_WARP)
    cells.append(md("---\n# Part 6 · ★full249(yiyu 249特徴 LGB 5fold)test 推論 → `full249_df`\n"
                    "test 特徴(249)を build(is_train=False)→ 5fold 平均 drift。ローカル検証: 3井 corr 0.9666 vs train OOF([[exp242]])"))
    cells.append(FULL249_CELL)
    cells.append(md(f"---\n# Part 7 · 8アーム delta ブレンド + projection → `submission.csv`(variant `{name}`, β={beta:.2f})"))
    cells.append(blend8_cell(mode, name))

    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_{prefix}_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)

    txt = json.dumps(nb)
    for must in ["AUG52", "exp233_eval", "tvt_geo", "W_GEO", "run_batch_cuda", "full249_df",
                 "_build_full249_df", "W_FULL249", "FULL249_DIR"]:
        assert must in txt, f"生成NBに {must} が無い"
    assert "cache=True" not in json.dumps(FULL249_CELL), "full249 セルにインライン njit cache=True 混入(source.py 側は可)"
    # 文字列変数を / 演算子で使っていないか(CLAUDE.md の型ルール)は full249 セルは Path() 経由なので OK
    print(f"wrote {out}\n  cells={len(cells)}  β={beta:.2f}  w={ {a: w[a] for a in ARMS7+['full249'] if abs(w[a])>1e-6} }  "
          f"Σ={sum(w[a] for a in ARMS7)+w['full249']:.4f}  CV={CV243[(mode,name)]}  estLB={ESTLB243[(mode,name)]}")


if __name__ == "__main__":
    for mode in ["ab", "a"]:
        lbl = "exp243(exp234+full249, private本命)" if mode == "ab" else "exp243a(exp234a+full249, public枠)"
        print(f"\n===== mode={mode} — {lbl} =====")
        for name in ["safe", "balanced", "private"]:
            build(name, mode)

#!/usr/bin/env python3
"""exp250: e221 から「生の UK族特徴」を抜いて再学習(= e221_noUK)。

背景([[exp248]] 実測 LB 7.727 = full249 raw 7.093 より +0.634 悪化):
  e221(full249 249 + exp221系 14 = 263)は honest CV 7.337 で単体最良なのに **public LB 最悪**。
  gap(LB−CV)が full249 の −0.784 から **+0.390 へ +1.17 悪化**。
  ★機序 = **生の uk_d / exp195_d を GBDT に渡したこと**。両者は public 不利族:
      exp117 UK   CV 10.6217 → LB 11.523  gap **+0.90**
      exp195(k16) CV  9.7766 → LB 10.793  gap **+1.02**
  一方 f221(exp221 winner)/winner211(exp211 winner)は UK族を **gate 越しの 8%(62井)でしか使わない**ので
  アーム全体では public 有利(gap −1.20 / −1.31)。
  ★決定的な点: f221 = (1−g)·anchor + g·k16 なので **g>0 の 8% では k16 は f221/anchor/gate から復元可能**。
  生の exp195_d が新たに与えるのは **g=0 の残り 92%(= exp221 が「使わない」と判断した井)での UK族予測** =
  narrow だった public 罰の封印を外す本体。[[exp185]]「UK抜き GBDT は gap −0.40」の適用漏れ。

本実験: **生の UK族 4列(uk_d / exp195_d / uk_level / exp195_level)だけを抜く**。
  gate 越しに UK族を含む f221_d / winner211_d は **残す**(アームとして public 有利なため)。
  → 10列 = 249 + 10 = **259特徴**。他は exp248 と完全に同一(同じ level_feats.parquet / 同じ full249 レシピ /
  同じ GroupKFold(5) / seed 42+fold)= clean A/B(変えたのは「生 UK族を抜いた」ことだけ)。

⚠ 判断軸: **CV は下がる公算**(uk/exp195 は CV には効いていた)。本実験の狙いは CV でなく
  **favorable gap の回復**なので、最終判断は **LB 実測**でしかできない。

出力: models/fold{1..5}.txt + feature_columns.json + manifest.json + artifacts/{cv.csv, oof.npz}
  EXP/exp008/.venv/bin/python EXP/exp250/run.py
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
LF = REPO / "EXP/exp248/artifacts/level_feats.parquet"      # exp248 で検証済(parity済)の level 特徴を再利用
MODELS = REPO / "EXP/exp250/models"
ART = REPO / "EXP/exp250/artifacts"
N_SPLITS = 5

# full249 出荷レシピ(exp248 run.py / train_save.py と bit 同一)
BASE_PARAMS = dict(
    objective="regression", metric="rmse",
    learning_rate=0.02, n_estimators=8000, num_leaves=127,
    min_child_samples=80, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
    max_bin=256, n_jobs=-1, verbosity=-1,
)

E221_FEATS = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "uk_d", "exp195_d",
              "winner211_d", "combined_d", "stiff_d", "f221_gate",
              "f221_level", "uk_level", "exp195_level", "anchor_level"]          # exp248 = 14
DROP_RAW_UK = ["uk_d", "exp195_d", "uk_level", "exp195_level"]                   # ★生の UK族 = 抜く
KEEP = [c for c in E221_FEATS if c not in DROP_RAW_UK]                           # 10列


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def level_swing(well, pred, y):
    w = pd.DataFrame({"well": well, "pred": pred, "target": y})
    m = w.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    lv = rmse(m["pred"].to_numpy(), m["target"].to_numpy())
    sw = rmse((w["pred"].to_numpy() - m["pred"].to_numpy()),
              (w["target"].to_numpy() - m["target"].to_numpy()))
    return lv, sw


def main():
    t0 = time.time()
    MODELS.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
    assert len(KEEP) == 10, KEEP

    df = pd.read_parquet(XY)
    base_feats = [c for c in df.columns if c not in ("target", "well", "id")]
    y = df["target"].to_numpy(np.float32)
    well = df["well"].astype(str).to_numpy()
    lf = pd.read_parquet(LF)
    work = pd.concat([df[base_feats].reset_index(drop=True), lf.reset_index(drop=True)], axis=1)
    work = work.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    feats = base_feats + KEEP
    x = work[feats]
    assert len(feats) == 259, len(feats)
    assert not any(c in feats for c in DROP_RAW_UK), "生UK族が残っている"
    print(f"[load] feats={len(feats)} (249 + {len(KEEP)}) rows={len(x):,}  drop={DROP_RAW_UK}  ({time.time()-t0:.0f}s)", flush=True)

    oof = np.full(len(y), np.nan, np.float32)
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(x, y, well), 1):
        m = lgb.LGBMRegressor(random_state=42 + fold, **BASE_PARAMS)
        m.fit(x.iloc[tr], y[tr], eval_set=[(x.iloc[va], y[va])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va] = m.predict(x.iloc[va], num_iteration=m.best_iteration_).astype(np.float32)
        m.booster_.save_model(str(MODELS / f"fold{fold}.txt"), num_iteration=m.best_iteration_)
        rows.append({"fold": fold, "best_iteration": int(m.best_iteration_ or 0),
                     "rmse": rmse(y[va], oof[va])})
        print(f"  fold{fold} iters={rows[-1]['best_iteration']} rmse={rows[-1]['rmse']:.6f}", flush=True)

    r = rmse(y, oof); lv, sw = level_swing(well, oof, y)
    print(f"\n=== exp250 e221_noUK (259特徴) ===", flush=True)
    print(f"OOF pooled rmse={r:.6f}  level={lv:.4f}  swing={sw:.4f}", flush=True)
    print(f"  vs exp248 e221 (263, CV 7.3374, LB 7.727) : Δ={r-7.337388:+.4f}", flush=True)
    print(f"  vs full249     (249, CV 7.8770, LB 7.093) : Δ={r-7.876978:+.4f}", flush=True)
    print(f"⚠ 判断軸は CV でなく favorable gap の回復 → LB 実測が必要", flush=True)

    pd.DataFrame(rows + [{"fold": 0, "best_iteration": 0, "rmse": r}]).assign(
        level=[None]*len(rows) + [lv], swing=[None]*len(rows) + [sw]
    ).to_csv(ART / "cv.csv", index=False)
    np.savez_compressed(ART / "oof_e221_nouk.npz", well=well,
                        id=df["id"].astype(str).to_numpy(), target=y, oof=oof)
    (MODELS / "feature_columns.json").write_text(json.dumps(feats, indent=2) + "\n")
    (MODELS / "manifest.json").write_text(json.dumps({
        "recipe": "full249_249 + exp221_level10 (e221_noUK, 生UK族を除去) lgb5fold",
        "n_features": len(feats), "base_features": len(base_feats),
        "level_features": KEEP, "dropped_raw_uk": DROP_RAW_UK,
        "cv_rmse": r, "cv_level": lv, "cv_swing": sw,
        "parent": "exp248 e221 (263, CV 7.3374, LB 7.727, gap +0.390)",
        "rationale": "生の uk_d/exp195_d は public 不利族(gap +0.90/+1.02)。gate 越し(8%)の f221/winner211 は残す",
        "lgb_params": BASE_PARAMS, "folds": rows, "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2) + "\n")
    print(f"\n[saved] {MODELS} + {ART}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""exp299 STEP1 — **ModelB(441列)と同一の特徴量で CatBoost を学習**し、773井 honest OOF を出す.

ユーザ依頼(2026-08-05):
  「exp295 f6 をベースに ModelB の LGBM と同じ特徴量で CatBoost も加えて
    最終段の線形ブレンドに加える」

方法 = **exp293/train_modelb_m2upf.py をそのまま呼び、`train()` だけ CatBoost 版に差し替える**。

  build_matrix  … exp283/train_modelb.py `--features v6arm`(431列) + exp289 UPF10 = **441列**
                  → exp293 の wrap をそのまま使う(exp293 のファイルは1バイトも改変しない)
  fold          … exp276 `foldmap_geo.json`(geo_kmeans 5fold)= 全アームと同一
  target / 行順 … 同上 → 出力 oof.npy は exp293 `arm_upf_s42/oof.npy` と**行が1:1対応**する

★変えるのは学習器だけ。特徴・行・fold・target は ModelB441 と bit 同一。

ハイパラは **LGBM → CatBoost の 1:1 機械的写像**(チューニングしない。[[exp218]] と同じ流儀):

  num_leaves 127        → depth 7 (対称木 2^7 = 128 葉)
  learning_rate 0.02    → learning_rate 0.02
  n_estimators 4000     → iterations 4000
  min_child_samples 80  → min_data_in_leaf 80
  subsample 0.8 (freq1) → subsample 0.8 + bootstrap_type="Bernoulli"
  colsample_bytree 0.6  → rsm 0.6
  reg_lambda 10         → l2_leaf_reg 10
  reg_alpha 1.0         → (CatBoost に L1 は無い。写像不能 = 唯一の非対応)
  max_bin 256           → border_count 254
  early_stopping 200    → early_stopping_rounds 200
  seed 42+fold          → random_seed 42+fold

RAM 16GB 対策(exp283 の memmap 方式を踏襲・強化):
  ① 特徴行列全体を float32 memmap(6.7GB)へ書き、`work` を解放
  ② fold ごとに train/val スライスを**別 memmap ファイル**へチャンク転送し、
     np.memmap のまま `Pool()` へ渡す(fancy index の 5.3GB in-RAM コピーを作らない)
  ③ `Pool.quantize()` 直後に生 memmap を閉じて unlink(量子化後は 1.3GB)

使い方:
  EXP/exp008/.venv/bin/python EXP/exp299/train_modelb_cb.py --seed 42 --tag cb441_s42
  EXP/exp008/.venv/bin/python EXP/exp299/train_modelb_cb.py --smoke   # 配線確認(40井)
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parents[1]
E293 = REPO / "EXP" / "exp293"
ART = E / "artifacts"

# ---------------------------------------------------------------- CB ハイパラ
# ★LGBM 既定値(exp283 parse_args)からの 1:1 写像。チューニングしない。
CB_PARAMS = dict(
    loss_function="RMSE",
    eval_metric="RMSE",
    iterations=4000,
    learning_rate=0.02,
    depth=7,                 # num_leaves 127 -> 2^7 = 128 葉
    l2_leaf_reg=10.0,        # reg_lambda 10
    min_data_in_leaf=80,     # min_child_samples 80
    subsample=0.8,           # subsample 0.8
    bootstrap_type="Bernoulli",
    rsm=0.6,                 # colsample_bytree 0.6
    border_count=254,        # max_bin 256
    boosting_type="Plain",   # 3.7M行で Ordered は非現実的(既定も Plain)
    allow_writing_files=False,
    thread_count=8,          # CLAUDE.md: ローカル並列は 4-8
)
EARLY_STOPPING = 200
LOG_PERIOD = 200
CHUNK = 262_144
RESUME = False   # --resume で True。完了済み fold の oof_partial / model_fold*.cbm を引き継ぐ


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gather_to_memmap(src: np.memmap, idx: np.ndarray, path: Path) -> np.memmap:
    """src[idx] を新しい memmap ファイルへチャンク転送する(in-RAM 全体コピーを作らない)."""
    dst = np.memmap(path, dtype=np.float32, mode="w+", shape=(len(idx), src.shape[1]), order="C")
    for s in range(0, len(idx), CHUNK):
        e = min(s + CHUNK, len(idx))
        dst[s:e] = src[idx[s:e]]
    dst.flush()
    return dst


def _close(mm: np.memmap | None, path: Path) -> None:
    if mm is not None:
        try:
            mm._mmap.close()
        except Exception:
            pass
    try:
        path.unlink()
    except OSError:
        pass


def make_cb_train(tm):
    """exp283 train_modelb の `train()` と同じ契約で CatBoost 版を返す."""

    def train(holder: list, feats: list[str], a: argparse.Namespace, out_dir: Path) -> dict:
        from catboost import CatBoostRegressor, Pool

        out_dir.mkdir(parents=True, exist_ok=True)
        work = holder[0]
        y = work["target"].to_numpy(np.float32)
        groups = work["well"].astype(str).to_numpy()
        nrow, ncol = len(work), len(feats)

        # ---- ① 全体を memmap へ(exp283 train() と同じ手順・同じ NaN 掃除) ----
        mm_path = out_dir / "_X.f32.memmap"
        xv = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(nrow, ncol), order="C")
        cols = [work[c].to_numpy(np.float32, copy=False) for c in feats]
        nbad = 0
        for s in range(0, nrow, CHUNK):
            e = min(s + CHUNK, nrow)
            block = np.empty((e - s, ncol), dtype=np.float32)
            for j, cvv in enumerate(cols):
                block[:, j] = cvv[s:e]
            m = ~np.isfinite(block)
            if m.any():
                nbad += int(m.sum())
                block[m] = np.nan
            xv[s:e] = block
            del block, m
        del cols
        xv.flush()
        if nbad:
            print(f"[clean] non-finite -> NaN: {nbad}", flush=True)
        holder[0] = None
        del work
        gc.collect()
        print(f"[matrix] X memmap shape=({nrow},{ncol}) "
              f"({nrow * ncol * 4 / 1e9:.2f} GB float32 on disk)  RSS_peak={tm._rss_gb():.2f} GB",
              flush=True)

        # ---- fold(exp283 と同一。geo_kmeans map 駆動・行別) ----
        geo = json.loads(Path(a.foldmap_geo).read_text())["fold_of"]
        missing = sorted({w for w in groups if w not in geo})
        assert not missing, f"geo fold が引けない well: {missing[:5]} (計 {len(missing)})"
        row_fold = np.fromiter((geo[w] for w in groups), dtype=np.int64, count=nrow)
        sizes = {int(f): int((row_fold == f).sum()) for f in range(int(a.n_splits))}
        print(f"[foldmap-geo] {a.foldmap_geo} 行別fold分布={sizes} "
              f"wells={len(set(groups))} 未割当0", flush=True)
        splits = [(f + 1, np.nonzero(row_fold != f)[0], np.nonzero(row_fold == f)[0])
                  for f in range(int(a.n_splits))]

        params = dict(CB_PARAMS)
        params["iterations"] = int(a.n_estimators)
        params["learning_rate"] = float(a.learning_rate)
        if a.smoke:
            params["iterations"] = min(params["iterations"], 200)
            params["learning_rate"] = max(params["learning_rate"], 0.06)
        es = min(int(a.early_stopping), 50) if a.smoke else int(a.early_stopping)

        oof = np.full(nrow, np.nan, dtype=np.float32)
        rows, imps = [], []
        tr_path, va_path = out_dir / "_Xtr.memmap", out_dir / "_Xva.memmap"
        bd_path = out_dir / "_borders.tsv"

        # ---- 再開(--resume): 完了済み fold の OOF / 重要度を引き継ぐ ----
        #   ★ゲート: 行数・列数・fold の n_val が一致し、当該 fold の OOF が全行有限であること。
        #     1つでも合わなければ引き継がず最初から回す(黙って混ぜない)。
        done: dict[int, dict] = {}
        pp, ps = out_dir / "oof_partial.npy", out_dir / "summary_partial.csv"
        if RESUME and pp.exists() and ps.exists():
            prev_oof = np.load(pp)
            prev = pd.read_csv(ps)
            if prev_oof.shape != oof.shape:
                print(f"[resume] ⚠ 行数不一致 {prev_oof.shape} vs {oof.shape} -> 引き継がない",
                      flush=True)
            else:
                from catboost import CatBoostRegressor as _CBR
                for _, r in prev.iterrows():
                    f = int(r["fold"])
                    if not 1 <= f <= len(splits):
                        continue
                    vi = splits[f - 1][2]
                    if (int(r["n_val"]) != len(vi) or int(r["n_features"]) != ncol
                            or not np.isfinite(prev_oof[vi]).all()):
                        print(f"[resume] ⚠ fold {f} のゲート不成立 -> 引き継がない", flush=True)
                        continue
                    oof[vi] = prev_oof[vi]
                    # ★numpy スカラーのまま summary.json に入れると json.dumps が落ちる
                    done[f] = {k: (r[k].item() if hasattr(r[k], "item") else r[k])
                               for k in prev.columns}
                    mp = out_dir / f"model_fold{f}.cbm"
                    if mp.exists():
                        _m = _CBR()
                        _m.load_model(str(mp))
                        imps.append(pd.DataFrame({
                            "feature": feats, "fold": f, "split": 0.0,
                            "gain": _m.get_feature_importance(type="PredictionValuesChange")}))
                        del _m
                    else:
                        print(f"[resume] ⚠ {mp.name} が無い -> fold {f} の重要度は欠測", flush=True)
                print(f"[resume] 引き継いだ fold = {sorted(done)} / 残り = "
                      f"{[f for f, _, _ in splits if f not in done]}", flush=True)

        for fold, tr, va in splits:
            if fold in done:
                rows.append(done[fold])
                print(f"fold {fold}: [resume] 既存の結果を使用 rmse={done[fold]['rmse']:.6f} "
                      f"best_iter={int(done[fold]['best_iteration'])}", flush=True)
                continue
            t0 = time.time()
            p = dict(params)
            p["random_seed"] = int(a.seed) + fold      # LGBM 版 seed=42+fold と同じ系列

            xtr = _gather_to_memmap(xv, tr, tr_path)
            dtr = Pool(xtr, label=y[tr], feature_names=list(feats))
            dtr.quantize(border_count=p["border_count"])
            # ★val は **train と同じ境界**で量子化する(独立に切ると学習/評価が食い違う)
            dtr.save_quantization_borders(str(bd_path))
            _close(xtr, tr_path)
            del xtr
            gc.collect()

            xva = _gather_to_memmap(xv, va, va_path)
            dva = Pool(xva, label=y[va], feature_names=list(feats))
            dva.quantize(input_borders=str(bd_path))
            _close(xva, va_path)
            del xva
            gc.collect()
            print(f"[fold {fold}] pool ready ntr={len(tr)} nva={len(va)} "
                  f"({time.time()-t0:.0f}s) RSS_peak={tm._rss_gb():.2f} GB", flush=True)

            model = CatBoostRegressor(**p)
            model.fit(dtr, eval_set=dva, use_best_model=es > 0,
                      early_stopping_rounds=(es if es > 0 else None),
                      verbose=LOG_PERIOD)
            bi = int(model.get_best_iteration() or 0) + 1 if es > 0 else int(p["iterations"])
            pred = model.predict(dva).astype(np.float32)
            oof[va] = pred
            model.save_model(str(out_dir / f"model_fold{fold}.cbm"))
            imps.append(pd.DataFrame({
                "feature": feats,
                "gain": model.get_feature_importance(type="PredictionValuesChange"),
                "split": 0.0,
                "fold": fold,
            }))
            del dtr, dva, model
            gc.collect()

            diag = tm.diagnose_level_shape(groups[va], pred, y[va])
            row = {"fold": fold, "n_train": int(len(tr)), "n_val": int(len(va)),
                   "n_features": len(feats), "best_iteration": bi,
                   "rmse": tm.rmse(y[va], pred), "elapsed_s": round(time.time() - t0, 1), **diag}
            rows.append(row)
            warn = "  ⚠ hit iterations (early stopping did not trigger)" \
                if bi >= int(p["iterations"]) else ""
            print(f"fold {fold}: rmse={row['rmse']:.6f} level={diag['level_resid']:.6f} "
                  f"swing={diag['swing_resid']:.6f} best_iter={bi} ({row['elapsed_s']}s) "
                  f"RSS_peak={tm._rss_gb():.2f} GB{warn}", flush=True)
            np.save(out_dir / "oof_partial.npy", oof)
            pd.DataFrame(rows).to_csv(out_dir / "summary_partial.csv", index=False)
            del pred
            gc.collect()

        _close(xv, mm_path)
        del xv
        try:
            bd_path.unlink()
        except OSError:
            pass
        gc.collect()

        if not np.isfinite(oof).all():
            raise RuntimeError("OOF contains NaN")
        pooled = {"fold": 0, "n_val": nrow, "n_features": len(feats), "rmse": tm.rmse(y, oof),
                  **tm.diagnose_level_shape(groups, oof, y)}
        rows.append(pooled)

        np.save(out_dir / "oof.npy", oof)
        imp = (pd.concat(imps, ignore_index=True)
                 .groupby("feature", as_index=False)[["gain", "split"]].sum()
                 .sort_values("gain", ascending=False))
        imp["gain_pct"] = 100.0 * imp["gain"] / imp["gain"].sum()
        imp.to_csv(out_dir / "feature_importances.csv", index=False)
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
        (out_dir / "features.json").write_text(json.dumps(feats, indent=2) + "\n", encoding="utf-8")
        (out_dir / "cb_params.json").write_text(
            json.dumps({"params": params, "early_stopping_rounds": es}, indent=1) + "\n")
        for f in ("oof_partial.npy", "summary_partial.csv"):
            try:
                (out_dir / f).unlink()
            except OSError:
                pass
        return {"folds": rows, "pooled": pooled, "top_features": imp.head(30).to_dict("records")}

    return train


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="exp299 — ModelB441 と同一特徴の CatBoost")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--variant", default="v6arm",
                    help="exp293 の variant。既定 v6arm = 431+UPF10 = 441列(= ModelB441)")
    ap.add_argument("--depth", type=int, default=CB_PARAMS["depth"])
    ap.add_argument("--thread-count", type=int, default=CB_PARAMS["thread_count"])
    ap.add_argument("--resume", action="store_true",
                    help="完了済み fold(oof_partial.npy + summary_partial.csv + model_fold*.cbm)を"
                         "引き継ぎ、未処理 fold だけ回す")
    a, rest = ap.parse_known_args(argv)

    global RESUME
    RESUME = bool(a.resume)
    CB_PARAMS["depth"] = int(a.depth)
    CB_PARAMS["thread_count"] = max(1, min(8, int(a.thread_count)))
    tag = a.tag or f"cb{a.variant}_s{a.seed}"

    # ★exp293 の wrap をそのまま使う。load_mod をフックして
    #   exp283 側の train() だけ CatBoost 版へ差し替える(どちらのファイルも改変しない)。
    w = load_mod(E293 / "train_modelb_m2upf.py", "exp293_wrap")
    w.ART = ART            # gates_{tag}.json を exp293 でなく exp299 配下へ
    orig_load = w.load_mod

    def load_and_patch(path: Path, name: str):
        mod = orig_load(path, name)
        if name == "exp283_train_modelb":
            mod.train = make_cb_train(mod)
            print("[exp299] exp283 train_modelb.train -> CatBoost 版に差し替え", flush=True)
        return mod

    w.load_mod = load_and_patch

    # exp293.main は argv2 の後ろに rest を連結する = 同名オプションは**後勝ち**。
    # out-root / tag をここで上書きして exp299 配下へ出す。
    extra = ["--out-root", str(ART / "modelb_cb"), "--tag", tag,
             "--early-stopping", str(EARLY_STOPPING)] + rest
    print(f"=== exp299 CatBoost ModelB  variant={a.variant} seed={a.seed} tag={tag} "
          f"depth={CB_PARAMS['depth']} threads={CB_PARAMS['thread_count']} ===", flush=True)
    rc = w.main(["--variant", a.variant, "--seed", str(a.seed), "--tag", tag] + extra)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

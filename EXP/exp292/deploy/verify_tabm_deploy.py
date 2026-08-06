#!/usr/bin/env python3
"""exp292 deploy — ★推論経路の検証: 自前実装が学習時の OOF を再現するか.

deploy 側は Kaggle でのバージョン差事故を避けるため、
  - QuantileTransformer を **quantiles_/references_ の2配列から自前で再現**(`_qt_apply`)
  - TabM を **state_dict から自前クラスで復元**(`_TabM`)
している。これが学習時と一致しなければ提出が壊れるので、**実データ 421列**で照合する。

検証方法(per-model):
  fold k の held 行に対し、`tabm_s{seed}_fold{k}.pt` + `prep_s{seed}_fold{k}.npz` を
  deploy 経路で通した予測が、学習時に保存した `oof_s{seed}.npy` の同じ行と一致するか。
  ★deploy 本番は 10モデル平均なので直接は比べられないが、**構成要素ごとに一致すれば
    平均も一致する**。

さらに:
  - `_qt_apply` vs sklearn `QuantileTransformer.transform` を実データで直接照合
  - 10モデル平均 = blend6.json の `tabm_mean` になっているかを OOF 空間で確認

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/deploy/verify_tabm_deploy.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

HERE = Path(__file__).resolve().parent
E292 = HERE.parent
DS = HERE / "datasets" / "rogii-exp292-tabm"
sys.path.insert(0, str(E292))
sys.path.insert(0, str(HERE))
from common292 import load_data421  # noqa: E402

N_SAMPLE = 30_000       # 検証に使う行数(fold ごと)
TOL_QT = 1e-6
TOL_PRED = 2e-3         # float32 保存の state_dict + MPS/CPU 差を許容


def load_deploy_funcs():
    """build_nb.py の TABM_FUNC を **そのまま exec** して、配る本物のコードを試す."""
    import build_nb
    src = build_nb.TABM_FUNC % {"names": repr(build_nb.UPF_NAMES)}
    ns = {"np": np, "torch": torch, "json": json, "Path": Path}
    exec(compile(src, "<TABM_FUNC>", "exec"), ns)
    return ns


def main() -> int:
    ns = load_deploy_funcs()
    _qt_apply, _TabM = ns["_qt_apply"], ns["_TabM"]
    meta = json.loads((DS / "meta.json").read_text())
    X, y, well, fold, feats = load_data421()
    assert feats == meta["feats"], "特徴名が meta.json と不一致"
    arch = meta["arch"]
    dev = torch.device("cpu")   # ★CPU で検証(Kaggle は cuda だが数値は同等のはず)
    rng = np.random.default_rng(0)

    print(f"[cfg] feats={len(feats)} seeds={meta['seeds']} arch={arch}", flush=True)
    worst_qt, worst_pred = 0.0, 0.0

    for seed in meta["seeds"]:
        oof = np.load(DS / f"oof_s{seed}.npy").astype(np.float64)
        for k in range(5):
            va = np.flatnonzero(fold == k)
            sel = np.sort(rng.choice(va, min(N_SAMPLE, len(va)), replace=False))
            Xs = np.asarray(X[sel], np.float64)

            pz = np.load(DS / f"prep_s{seed}_fold{k}.npz")

            # ---- ① _qt_apply vs sklearn(実データ照合)
            qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal")
            qt.quantiles_ = pz["quantiles"].astype(np.float64)
            qt.references_ = pz["references"].astype(np.float64)
            qt.n_features_in_ = Xs.shape[1]
            ref = qt.transform(Xs)
            mine = _qt_apply(Xs, pz["quantiles"], pz["references"])
            dq = float(np.max(np.abs(ref - mine)))
            worst_qt = max(worst_qt, dq)

            # ---- ② deploy 経路の予測 vs 学習時 OOF
            m = _TabM(len(feats), k=arch["k"], width=arch["width"], depth=arch["depth"],
                      dropout=arch["dropout"]).to(dev)
            m.load_state_dict(torch.load(DS / f"tabm_s{seed}_fold{k}.pt", map_location=dev))
            m.eval()
            Z = mine.astype(np.float32)
            out = np.empty(len(Z), np.float64)
            with torch.no_grad():
                for s in range(0, len(Z), 4096):
                    out[s:s + 4096] = m(torch.as_tensor(Z[s:s + 4096])).mean(0).numpy()
            pred = out * float(pz["sd"]) + float(pz["mu"])
            dp = float(np.max(np.abs(pred - oof[sel])))
            worst_pred = max(worst_pred, dp)
            print(f"  s{seed} fold{k}: QT max|Δ|={dq:.2e}  予測 max|Δ|={dp:.2e}  "
                  f"rms={float(np.sqrt(np.mean((pred-oof[sel])**2))):.2e}", flush=True)

    # ---- ③ 10モデル平均が blend6 の tabm_mean と一致するか(OOF 空間)
    mean_ds = np.load(DS / "oof_mean.npy").astype(np.float64)
    a = np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
    b = np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)
    dmean = float(np.max(np.abs(mean_ds - 0.5 * (a + b))))

    print(f"\n[検証] _qt_apply vs sklearn      max|Δ| = {worst_qt:.3e}  "
          f"{'OK' if worst_qt < TOL_QT else '★NG'}")
    print(f"[検証] deploy 予測 vs 学習 OOF   max|Δ| = {worst_pred:.3e}  "
          f"{'OK' if worst_pred < TOL_PRED else '★NG'}")
    print(f"[検証] oof_mean vs (s42+s43)/2   max|Δ| = {dmean:.3e}  "
          f"{'OK' if dmean < 1e-5 else '★NG'}")
    ok = worst_qt < TOL_QT and worst_pred < TOL_PRED and dmean < 1e-5
    print(f"\n{'[ok] 推論経路は学習と一致する' if ok else '[NG] 推論経路に不一致がある'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

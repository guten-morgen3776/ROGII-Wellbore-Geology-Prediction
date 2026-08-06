"""exp298 — seed 42/43 の OOF を平均して本番アーム `oof_u2net421_mean.npy` を作る。

[[multiseed-transfers-to-lb-architecture-noise-does-not]] に従い、提出/評価に使うのは seed 平均。
seed 幅(σ)も同時に記録する(事前登録 P10 の検証)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common298 as C  # noqa: E402


def main() -> int:
    _, y, fold, _, _ = C.load_matrix()
    seeds, oofs, info = [42, 43], [], {}
    for s in seeds:
        p = C.ART / f"oof_u2net421_s{s}.npy"
        if not p.exists():
            print(f"⚠ 未完成: {p.name}")
            continue
        a = np.load(p).astype(np.float64)
        oofs.append(a)
        info[f"s{s}"] = {"pooled": C.pooled_rmse(a, y),
                         "fold": {k: C.pooled_rmse(a[fold == k], y[fold == k]) for k in range(5)}}
        print(f"  s{s}: pooled={info[f's{s}']['pooled']:.4f} "
              f"fold={[round(info[f's{s}']['fold'][k],4) for k in range(5)]}")
    assert oofs, "OOF が1本も無い"
    mean = np.mean(oofs, axis=0)
    info["mean"] = {"pooled": C.pooled_rmse(mean, y),
                    "fold": {k: C.pooled_rmse(mean[fold == k], y[fold == k]) for k in range(5)}}
    if len(oofs) == 2:
        info["seed_spread_cv"] = abs(info["s42"]["pooled"] - info["s43"]["pooled"])
        info["rho_between_seeds"] = float(np.corrcoef(oofs[0] - y, oofs[1] - y)[0, 1])
    np.save(C.ART / "oof_u2net421_mean.npy", mean.astype(np.float32))
    (C.ART / "arm_u2net421_mean.json").write_text(json.dumps(info, indent=2))
    print(f"★ seed平均 pooled = {info['mean']['pooled']:.4f}")
    if "seed_spread_cv" in info:
        print(f"  seed 幅 = {info['seed_spread_cv']:.4f} / 残差相関 = {info['rho_between_seeds']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

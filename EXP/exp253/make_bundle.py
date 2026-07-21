"""
exp253 — film_e6 の 5-fold 重み + fold 別 norm を1ファイルに束ねる(提出用)。

train_5fold.py は state_dict しか保存していないので、**norm は exp204 の cache から再計算**する
(`compute_norm(tr)` は決定論的 = 学習時と厳密に同じ値になる。verify_deploy.py で OOF 一致により検証)。

  ../exp008/.venv/bin/python make_bundle.py            # seed49(既定)
  ../exp008/.venv/bin/python make_bundle.py --seed 777 # seed 複製版
出力: warp_film_e6[_s{seed}]_{raw,ema}_bundle.pt
      形式 = {fold: {"state":..., "fmean":..., "fstd":..., "tmean":..., "tstd":...}}(exp207 と同形式)

★norm は seed に依存しない(compute_norm は fold の train 集合だけの関数)ので seed 間で共通。
"""
import sys, argparse
from pathlib import Path
import torch
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
from train_warp import compute_norm  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=49, help="49=既定(接尾辞なし) / 777=seed複製版")
    args = ap.parse_args()
    tag = "film_e6" if args.seed == 49 else f"film_e6_s{args.seed}"

    wells = joblib.load(CACHE)
    for variant in ("raw", "ema"):
        bundle = {}
        for f in range(5):
            p = HERE / f"warp_{tag}_{variant}_fold{f}.pt"
            assert p.exists(), f"{p} が無い"
            tr = [w for w in wells if w["fold"] != f]
            norm = compute_norm(tr)          # 学習時と同一(決定論的)
            bundle[f] = dict(state=torch.load(p, map_location="cpu"),
                             fmean=norm["fmean"], fstd=norm["fstd"],
                             tmean=norm["tmean"], tstd=norm["tstd"])
        out = HERE / f"warp_{tag}_{variant}_bundle.pt"
        torch.save(bundle, out)
        print(f"[exp253] {out.name}  ({out.stat().st_size/1e6:.1f} MB, {len(bundle)} folds)")


if __name__ == "__main__":
    main()

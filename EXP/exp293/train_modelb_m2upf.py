#!/usr/bin/env python3
"""exp293 STEP2 — ModelB を **UPF10 + M2** の両方入りで再学習する.

ユーザ依頼(2026-08-03):
  「ModelB を M2 系特徴を追加したバージョンで再学習して、M2 を ModelB に入れたバージョンと、
    線形ブレンド層と ModelB の両方に入れたバージョンとで CV を計測」
  「exp283 が ModelB 特徴版を実測済みならその方法を踏襲。ただし当時 UPF が入っていないので再学習は必要」

方法 = **exp283 の train_modelb.py をそのまま使い、exp289 と同型の wrap で UPF10 を足す**。
  - exp283 `--features v6arm` = v5na(411)+ **A層 `m2_base_d` 1列 + C層 cross 19列** = **431列**
    (exp283 の最良 variant。CV 6.5697、v5na 6.7735 比 −0.204)
  - そこに exp289 `upf_columns.add_columns(variant="upf10")` で 10列 → **441列**

★ファイルは1バイトも改変しない(exp283/train_modelb.py も exp289/upf_columns.py も import のみ)。

variant:
  v6arm  … 431 + UPF10 = **441**   ★本命(M2 予測値 + cross)
  v6ctl  … 411 + UPF10 = **421**   ★対照(M2 を含まない。exp289 upf10 と bit 一致するはず = 再現ゲート)
  v6mat  … 426 + UPF10 = **436**   B層材料15列(参考)

使い方:
  EXP/exp008/.venv/bin/python EXP/exp293/train_modelb_m2upf.py --variant v6arm --seed 42
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parent
REPO = E.parents[1]
E283 = REPO / "EXP" / "exp283"
E289 = REPO / "EXP" / "exp289"
ART = E / "artifacts"
PATHS_DIR = E289 / "results-18"          # upf_family_paths_outer{0..4}.npy

# exp283 の各 variant が返す列数(UPF10 を足す前)
# ★実測値(exp283 の summary.json より)。v6ctl は 411 ではなく **414**
#   = exp283 が「死列の修理」で 3列足しているため(2026-08-03 に assert が検出)
BASE_COLS = {"v6arm": 431, "v6mat": 426, "v6full": 447, "v6ctl": 414, "v5na": 411}


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v6arm",
                    choices=["v6arm", "v6mat", "v6full", "v6ctl", "v5na"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    a, rest = ap.parse_known_args(argv)

    tag = a.tag or f"{a.variant}_upf_s{a.seed}"
    expect = BASE_COLS[a.variant] + 10
    ART.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(E289))
    import upf_columns as UC  # noqa: E402

    for k in range(5):
        p = PATHS_DIR / f"upf_family_paths_outer{k}.npy"
        assert p.exists(), f"UPF path が無い: {p}"

    tm = load_mod(E283 / "train_modelb.py", "exp283_train_modelb")
    orig_build = tm.build_matrix
    info: dict = {"variant": a.variant, "seed": a.seed, "expect_cols": expect}

    def build_with_upf(args):
        work, feats, meta = orig_build(args)
        assert len(feats) == BASE_COLS[a.variant], \
            f"{a.variant} の土台が {BASE_COLS[a.variant]} 列でない: {len(feats)}"
        new, gates = UC.add_columns(work, "upf10", PATHS_DIR)
        info["upf_gates"] = gates
        meta = dict(meta)
        meta["n_added_upf"] = len(new)
        meta["exp293_variant"] = a.variant
        out = list(dict.fromkeys(list(feats) + new))
        assert len(out) == expect, f"{expect} 列のはずが {len(out)}"
        print(f"[exp293] {a.variant} {len(feats)}列 + UPF10 = {len(out)}列", flush=True)
        return work, out, meta

    tm.build_matrix = build_with_upf

    argv2 = ["--features", a.variant, "--expect-cols", str(expect),
             "--seed", str(a.seed), "--tag", tag,
             "--out-root", str(ART / "modelb"),
             "--foldmap-geo", str(REPO / "EXP/exp276/foldmap_geo.json")] + rest
    print(f"=== exp293 {tag} expect_cols={expect} ===\n  argv={argv2}", flush=True)
    rc = tm.main(argv2)
    (ART / f"gates_{tag}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1,
                                                      default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

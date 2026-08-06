#!/usr/bin/env python3
"""exp289 step0 — UPF(4ファミリ PF)をローカルで実際に動かし、単価を実測する.

同梱の code/upf_fg2_deploy/ をそのまま import して、train 井の一部に対して
4ファミリを回す。目的は2つ:
  (1) ローカルで動くのか(依存が閉じているか)を確かめる
  (2) 1井あたりの秒数を出して 773井 × {1,5} outer に外挿する

使用例:
  EXP/exp008/.venv/bin/python EXP/exp289/bench_upf.py --wells 32
  EXP/exp008/.venv/bin/python EXP/exp289/bench_upf.py --wells 32 --device mps
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

E = Path(__file__).resolve().parent
REPO = E.parent.parent
PKG = REPO / "yiyu_" / "ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731" / "code" / "upf_fg2_deploy"
DATA = REPO / "input"
ART = E / "artifacts"

# cv_runner._find_root は train/ と test/ を持つディレクトリを探す
os.environ.setdefault("ROGII_ROOT", str(DATA))
os.environ.setdefault("DATA_DIR", str(DATA))
sys.path.insert(0, str(PKG))

FAMILIES = (
    ("struct_hybrid_revert", 16, 120, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs055_revert", 32, 300, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs060_rate075_revert", 16, 120, "pf_scale_8", 1.0 / 3.0),
    ("struct_hybrid_softobs060_rate075_starttight_revert", 16, 120, "pf_scale_8", 1.0 / 3.0),
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=32, help="ベンチする井数(chunk=32 なので 32 推奨)")
    ap.add_argument("--device", default=None, choices=[None, "cpu", "mps"], help="motion.DEV を上書き")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch のスレッド数。M5 では 4(スーパーコア数)が最速で既定16より速い")
    ap.add_argument("--chunk", type=int, default=32, help="pf_by_scale_for_wells の chunk")
    a = ap.parse_args()

    if a.threads:
        import torch
        torch.set_num_threads(a.threads)

    t0 = time.time()
    import cv_runner  # noqa: E402
    import pf_torch_motion_prior_exact as motion  # noqa: E402
    from cv_runner import WellStore  # noqa: E402
    t_import = time.time() - t0
    print(f"[import] ok  {t_import:.1f}s  DEV={motion.DEV}  SUBW={motion.SUBW} KQ={motion.KQ}", flush=True)

    cv_runner.DATA_ROOT = DATA
    if a.device:
        motion.DEV = a.device
        print(f"[device] override → {motion.DEV}", flush=True)

    t0 = time.time()
    store = WellStore(DATA)
    t_store = time.time() - t0
    print(f"[store] wells={len(store.wells)}  {t_store:.1f}s", flush=True)

    t0 = time.time()
    motion._STRUCT_CLOUD = None
    motion._init_struct_cloud(store)
    t_cloud = time.time() - t0
    npts = sum(len(v["s"]) for v in motion._STRUCT_CLOUD.values())
    print(f"[cloud] formations={len(motion._STRUCT_CLOUD)} points={npts} {t_cloud:.1f}s", flush=True)

    ids = store.ids()[: a.wells]
    wells = [store.wells[w] for w in ids]
    print(f"[bench] wells={len(wells)} rows={sum(len(w.md) for w in wells)}", flush=True)

    fam_times = {}
    for variant, seeds, particles, column, _prior in FAMILIES:
        t0 = time.time()
        packs = [motion.pack_well(w, store, variant) for w in wells]
        t_pack = time.time() - t0
        bad = [w.well_id for w, p in zip(wells, packs) if p is None]
        if bad:
            raise RuntimeError(f"{variant}: pack failed {bad[:5]}")
        t0 = time.time()
        out = motion.pf_by_scale_for_wells(packs, seeds, particles, chunk=a.chunk)
        t_pf = time.time() - t0
        fam_times[variant] = {"pack_s": t_pack, "pf_s": t_pf,
                              "seeds": seeds, "particles": particles}
        print(f"[fam] {variant:52s} pack={t_pack:6.1f}s pf={t_pf:7.1f}s "
              f"({(t_pack+t_pf)/len(wells):.2f} s/井)", flush=True)
        _ = out[0][column]   # 触って形を確認

    per_well = sum(v["pack_s"] + v["pf_s"] for v in fam_times.values()) / len(wells)
    res = {
        "device": motion.DEV, "threads": a.threads, "chunk": a.chunk,
        "n_wells_bench": len(wells),
        "import_s": t_import, "store_s": t_store, "cloud_s": t_cloud,
        "families": fam_times,
        "per_well_s_all4families": per_well,
        "extrapolation": {
            "test_200wells_min": 200 * per_well / 60,
            "cv_773wells_1pass_min": 773 * per_well / 60,
            "cv_773wells_5outer_h": 5 * 773 * per_well / 3600,
        },
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / f"bench_upf_{motion.DEV}_t{a.threads or 0}_c{a.chunk}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["extrapolation"], indent=2), flush=True)
    print('[write]', ART)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

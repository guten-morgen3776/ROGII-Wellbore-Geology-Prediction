"""exp298 STEP0 — 構造ゲート(README §9 の G1/G2/G10 + 容量確認)。

    EXP/exp008/.venv/bin/python EXP/exp298/gates298.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common298 as C  # noqa: E402


def main() -> int:
    C.ART.mkdir(parents=True, exist_ok=True)
    res = {}
    X, y, fold, well, meta = C.load_matrix()
    print(f"[data] X={X.shape} y={y.shape} fold={fold.shape} well={well.shape}")

    # G1 flat persistence
    per = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    res["G1_persistence"] = per
    ok1 = abs(per - C.EXPECT_PERSISTENCE) < 1e-3
    print(f"[G1] flat persistence pooled RMSE = {per:.4f} (期待 15.9099) {'OK' if ok1 else 'NG'}")

    # G2 系列構造
    starts, ends, wids = C.well_segments(well)
    j = meta["feats"].index("md_since")
    md = np.asarray(X[:, j])
    dmin, dmax, mono = np.inf, -np.inf, True
    lens = ends - starts
    for s, e in zip(starts, ends):
        d = np.diff(md[s:e])
        if d.size:
            dmin = min(dmin, float(d.min()))
            dmax = max(dmax, float(d.max()))
            if not (d > 0).all():
                mono = False
    ok2 = mono and abs(dmin - 1.0) < 1e-6 and abs(dmax - 1.0) < 1e-6 and int(lens.sum()) == C.N_ROWS
    res["G2"] = {"n_segments": int(len(starts)), "d_min": dmin, "d_max": dmax,
                 "len_min": int(lens.min()), "len_med": float(np.median(lens)),
                 "len_max": int(lens.max()), "sum": int(lens.sum())}
    print(f"[G2] segments={len(starts)} md_since diff=[{dmin},{dmax}] "
          f"len min/med/max={lens.min()}/{np.median(lens):.0f}/{lens.max()} {'OK' if ok2 else 'NG'}")

    # 窓数(コスト見積の実測)
    keep_all = np.ones(len(starts), bool)
    w_all = C.build_windows(starts, ends, keep_all)
    res["n_windows_all"] = int(len(w_all))
    print(f"[cost] 全井の窓数(W=512,S=256) = {len(w_all):,}  "
          f"→ 4/5 fold で ~{int(len(w_all)*0.8):,} / batch32 = {int(len(w_all)*0.8)//32:,} step/epoch")

    # G10 fold 同一性(exp292 arms_base.npz と突合)
    base = np.load(C.E292 / "arms_base.npz", allow_pickle=True)
    f_ref = base["folds"].astype(np.int8)
    w_ref = base["wells"].astype(str)
    ok10 = bool((f_ref == fold).all()) and bool((w_ref == well).all())
    sizes = {int(k): int((fold == k).sum()) for k in range(5)}
    res["G10"] = {"fold_match": bool((f_ref == fold).all()),
                  "well_match": bool((w_ref == well).all()), "sizes": sizes}
    print(f"[G10] fold sizes={sizes} / exp292 と一致: fold={res['G10']['fold_match']} "
          f"well={res['G10']['well_match']} {'OK' if ok10 else 'NG'}")

    # truth との整合。★ブレンドの truth は **drift 空間**(rms 15.9099)であり、
    #   y.npy と同一のはず = U2Net の出力(delta)をそのままアームにできる。
    t = base["truth"].astype(np.float64)
    dmaxabs = float(np.max(np.abs(t - y.astype(np.float64))))
    res["truth_vs_y_maxabs"] = dmaxabs
    okT = dmaxabs < 1e-3
    print(f"[G2b] max|truth(exp292 arms_base) - y(exp280)| = {dmaxabs:.3e} "
          f"→ ブレンドの目的変数と U2Net の target は同一空間 {'OK' if okT else 'NG'}")

    # 非有限
    nbad = int(meta.get("n_nonfinite", -1))
    print(f"[G2c] meta n_nonfinite = {nbad}")

    # 容量
    du = shutil.disk_usage(str(C.REPO))
    need_gb = C.N_ROWS * C.N_COLS * 2 / 1e9
    res["disk_free_gb"] = du.free / 1e9
    res["scratch_need_gb"] = need_gb
    print(f"[disk] free={du.free/1e9:.1f}GB / scratch(fp16)必要={need_gb:.2f}GB "
          f"{'OK' if du.free/1e9 > need_gb + 10 else 'NG'}")

    allok = ok1 and ok2 and ok10 and okT
    res["all_pass"] = bool(allok)
    (C.ART / "gates298.json").write_text(json.dumps(res, indent=2))
    print(f"\n{'='*60}\nSTEP0 gates: {'ALL PASS' if allok else 'FAIL'}\n{'='*60}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())

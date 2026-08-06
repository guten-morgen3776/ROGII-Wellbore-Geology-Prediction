"""exp295 / STEP 2 — 井ごとの eval 予測を **canonical 行順の drift 空間**へ変換する。

[exp284/blend_value.py](../exp284/blend_value.py) の `build_exp284_arms` と**同一手順**:

    arm = (pred_abs - true_abs) + target        target = exp178/arms178.npz の canonical target

★G5(本 STEP の要): 自前で再構築した `avg2_argmin` が
  [exp284](../exp284/README.md) `artifacts/arm284_canonical.npz["e284_avg_argmin"]`
  (= [exp292](../exp292/README.md) `arms_base.npz["sdf"]` そのもの)と一致するかを検査する。
  ここが通れば「port / decode / 行順 / drift 変換」の全経路が exp284 と同一と保証できる。

出力: artifacts/arm295_canonical.npz, artifacts/canon_gate.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
A284 = REPO / "EXP" / "exp284" / "artifacts"

# canonical 行順の権威(exp178)。exp292 arms_base.npz["wells"] と順序一致を確認済(2026-08-04)。
CANON178 = REPO / "EXP" / "exp178" / "arms178.npz"

CELLS = (
    [f"{v}_{d}" for v in ("v31", "v351", "v37", "avg2", "avg3")
     for d in ("argmin", "argmin_sg", "vit_best", "fused")]
    + [f"{v}_argmin" for v in ("avg2b", "avg2c")]
)
GATE_PAIRS = {          # 自前再構築 -> exp284 の記録キー
    "avg2_argmin": "e284_avg_argmin",
    "avg2_argmin_sg": "e284_avg_argmin_sg",
    "avg2_fused": "e284_avg_fused",
    "v351_argmin": "e284_v351_argmin",
}
GATE_TOL = 1e-5


def main() -> int:
    z178 = np.load(CANON178, allow_pickle=True)
    well = z178["well"].astype(str)
    target = z178["target"].astype(np.float64)
    N = len(well)

    z = np.load(ART / "oof_preds.npz")
    have = {c for c in CELLS if any(k.endswith(f"__{c}") for k in z.files[:64])} or set(CELLS)

    # canonical の「井の初出順」と各井の行数
    uniq, first, counts = np.unique(well, return_index=True, return_counts=True)
    order = np.argsort(first)
    wells, ns = uniq[order], counts[order]
    print(f"canonical N={N:,}  wells={len(wells)}", flush=True)

    acc = {c: [] for c in CELLS}
    true = []
    for wid, n in zip(wells, ns):
        df = pd.read_csv(REPO / "input" / "train" / f"{wid}__horizontal_well.csv",
                         usecols=["TVT", "TVT_input"])
        m = df["TVT_input"].isna().values
        assert int(m.sum()) == n, f"{wid}: n_eval {m.sum()} != canonical {n}"
        true.append(df["TVT"].values[m].astype(np.float64))
        for c in CELLS:
            p = z[f"{wid}__{c}"].astype(np.float64)
            assert len(p) == n, f"{wid}/{c}: len {len(p)} != {n}"
            acc[c].append(p)
    tr = np.concatenate(true)
    out = {f"e295_{c}": ((np.concatenate(v) - tr) + target).astype(np.float32)
           for c, v in acc.items()}
    out["_true_abs"] = tr.astype(np.float64)

    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - target) ** 2)))  # noqa: E731
    gates = {"N": int(N), "n_wells": int(len(wells)),
             "G6_flat_persistence": rmse(np.zeros(N))}
    print(f"[G6] flat persistence = {gates['G6_flat_persistence']:.4f} (期待 15.9099)")

    # ---- G5: exp284 の canonical 配列と一致するか
    z284 = np.load(A284 / "arm284_canonical.npz")
    g5 = {}
    for mine, theirs in GATE_PAIRS.items():
        a = out[f"e295_{mine}"].astype(np.float64)
        b = z284[theirs].astype(np.float64)
        d = float(np.abs(a - b).max())
        g5[mine] = {"vs": theirs, "max_abs_diff": d, "rmse_mine": rmse(a),
                    "rmse_theirs": rmse(b), "ok": d < GATE_TOL}
        print(f"[G5] {mine:16s} vs {theirs:20s} max|Δ|={d:.3e}  "
              f"RMSE {rmse(a):.4f} / {rmse(b):.4f}  {'OK' if d < GATE_TOL else '✗ FAIL'}")
    gates["G5"] = g5
    gates["G5_pass"] = all(v["ok"] for v in g5.values())

    # ---- G2(井内 (true-target) が一定 = drift フレーム整列)
    d = pd.DataFrame({"well": well, "d": tr - target}).groupby("well")["d"]
    spread = float((d.max() - d.min()).max())
    gates["G2_drift_spread"] = spread
    print(f"[G2] 井内 (true-target) ばらつき max = {spread:.3e} ft -> {spread < 1e-3}")
    assert spread < 1e-3

    gates["standalone"] = {c: rmse(out[f"e295_{c}"]) for c in CELLS}
    print("\n=== standalone (canonical drift 空間 773 CV) ===")
    for c in CELLS:
        print(f"  {c:18s} {gates['standalone'][c]:7.4f}")

    ART.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ART / "arm295_canonical.npz", **out)
    (ART / "canon_gate.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2))
    print(f"\n[ok] {ART/'arm295_canonical.npz'} / {ART/'canon_gate.json'}")
    return 0 if gates["G5_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

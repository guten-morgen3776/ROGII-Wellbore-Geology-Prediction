#!/usr/bin/env python3
"""exp288 — 事前登録 P7: 単体 CV の変化が exp287 の4アームブレンドへ何%残るかを測る.

★[exp287](../exp287/README.md) の savgol で「単体は良いのにブレンドで逆転」が起きたので、
  その逆(単体は悪いのにブレンドで良い = 脱相関が増えた)も起こりうる。単体だけで捨てない。
"""
from __future__ import annotations
import json, sys
import numpy as np
from pathlib import Path

E = Path(__file__).resolve().parent
REPO = E.parent.parent
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, CANON  # noqa: E402

can = np.load(CANON); t = can["truth"].astype(np.float64); fold = can["folds"].astype(np.int8)
A = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
wo = np.load(REPO / "EXP" / "exp271" / "oof_raw_geo.npz")
W = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
hm = np.load(REPO / "EXP" / "exp223" / "cv773_hmm.npz")
H = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
S = np.load(REPO / "EXP" / "exp284" / "artifacts" / "arm284_canonical.npz")["e284_avg_argmin_sg"].astype(np.float64)
r = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))

out = {}
base = None
for v in ("none", "msign", "msr", "full"):
    mb = np.load(E / "artifacts" / "modelb" / f"{v}_s42" / "oof.npy").astype(np.float64)
    res, _ = run_blend([mb, W, H, S], t, fold, True, True)
    st, bl = r(mb), res["cv"]
    if v == "none":
        base = (st, bl)
    d_st, d_bl = st - base[0], bl - base[1]
    tr = (d_bl / d_st) if abs(d_st) > 1e-9 else float("nan")
    out[v] = {"standalone": st, "blend_p3": bl, "d_standalone": d_st, "d_blend": d_bl,
              "transfer": tr, "resid_corr_with_sdf": float(np.corrcoef(mb - t, S - t)[0, 1])}
    print(f'{v:6s} standalone={st:.4f} (Δ{d_st:+.4f})  blend={bl:.4f} (Δ{d_bl:+.4f})  '
          f'転移率={tr:6.1%}  corr(res_mb,res_sdf)={out[v]["resid_corr_with_sdf"]:.4f}', flush=True)
(E / "artifacts" / "blend_transfer.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

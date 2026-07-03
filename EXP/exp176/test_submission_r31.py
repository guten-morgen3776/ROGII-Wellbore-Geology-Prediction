"""
exp176 提出NB検証: (1) NBの exp160 lik_pf override が学習 pf160_feats と likpf parity か,
(2) 5段モデルが exp176 重みを読めるか, (3) end-to-end で submission.csv 生成(input/test sample)。
Run: EXP/exp008/.venv/bin/python EXP/exp176/test_submission_r31.py
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.pop(v, None)
from pathlib import Path
import numpy as np, pandas as pd, joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import make_submission_r31_nb as M  # ENGINE / MODEL5 / DRIVER 文字列

# --- 建てた NB の cell1(core) を取得 ---
nb = json.load(open(HERE / "submission_exp176_r31_pf160_nb.ipynb"))
cell1 = "".join(nb["cells"][1]["source"])

ns = {}
print("[1] exec cell1 (core, njit compile) ...", flush=True)
t0 = time.time()
exec(compile(cell1, "<cell1>", "exec"), ns)
print(f"    cell1 ok ({time.time()-t0:.0f}s). old lik_pf={ns['lik_pf'].__doc__[:40]!r}", flush=True)

print("[2] exec ENGINE + MODEL5 (override lik_pf, 5段model) ...", flush=True)
exec(compile(M.ENGINE + "\n" + M.MODEL5, "<cell2-defs>", "exec"), ns)
print(f"    override lik_pf={ns['lik_pf'].__doc__[:40]!r}", flush=True)

# ---------- (1) likpf parity vs pf160_feats ----------
sys.path.insert(0, str(ROOT / "EXP" / "exp160"))
import pf_common as C
pf160 = joblib.load(HERE / "pf160_feats.pkl")
wells = C.list_train_wells()
picks = [w for w in ["00e12e8b", "000d7d20", "00bbac68", "01869cd4"] if w in wells]
print("\n[3] likpf parity: NB lik_pf(exp160 override) vs 学習 pf160_feats", flush=True)
maxd = 0.0
for wid in picks:
    hw, tw = C.load_well(wid, C.train_dir())
    out, evidx = ns["lik_pf"](hw, tw)
    for sc, key in [(3, "likpf_s3"), (5, "likpf_s5"), (8, "likpf_s8"), (12, "likpf_s12")]:
        nb_abs = out[f"pf_scale_{sc}"]
        tr_abs = np.asarray(pf160[wid][key], np.float64)  # pf160_feats は絶対TVT
        if len(nb_abs) != len(tr_abs):
            print(f"    {wid} s{sc}: LEN MISMATCH {len(nb_abs)} vs {len(tr_abs)}"); continue
        d = float(np.max(np.abs(nb_abs - tr_abs)))
        maxd = max(maxd, d)
    print(f"    {wid}: n={len(nb_abs)} max|Δ| over 4 scales so far={maxd:.3e}", flush=True)
print(f"  ★ likpf parity global max|Δ| = {maxd:.3e}  ({'BIT-MATCH' if maxd < 1e-6 else 'MISMATCH!'})", flush=True)

# ---------- (2) 5段モデルが重みを読めるか ----------
import torch
print("\n[4] 5段モデル load 重み ...", flush=True)
mdl = ns["SCA_U2Net_Reg_5"](ns["UNetRegConfig"](in_ch=31))
sd = torch.load(HERE / "retrain" / "r31_pf160" / "fold0.pt", map_location="cpu", weights_only=True)
mdl.load_state_dict(sd); mdl.eval()
npar = sum(p.numel() for p in mdl.parameters())
print(f"    fold0 loaded OK, params={npar:,} (5段想定 331,311)", flush=True)

# ---------- (3) end-to-end: driver を input/test で実行 ----------
print("\n[5] end-to-end driver (input/test sample) ...", flush=True)
t0 = time.time()
exec(compile(M.DRIVER, "<driver>", "exec"), ns)
print(f"    driver done ({time.time()-t0:.0f}s)", flush=True)
sub = pd.read_csv("submission.csv")
samp = pd.read_csv(ROOT / "input" / "sample_submission.csv")
print(f"    submission rows={len(sub)} sample rows={len(samp)} match={len(sub)==len(samp)}", flush=True)
print(f"    id一致={set(sub['id'])==set(samp['id'])}  NaN={int(sub['tvt'].isna().sum())}  "
      f"tvt range=[{sub['tvt'].min():.1f},{sub['tvt'].max():.1f}]", flush=True)
os.replace("submission.csv", HERE / "submission_smoke.csv")
print("  saved smoke -> EXP/exp176/submission_smoke.csv", flush=True)

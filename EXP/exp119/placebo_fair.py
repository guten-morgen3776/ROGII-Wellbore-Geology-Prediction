"""
exp119 / placebo_fair.py — 検証agentの指摘に応える「公平な per-well matched-energy placebo」。

旧 placebo(analysis_robust.py)は real augment delta の per-well RMS の **中央値**を一様 Gaussian std として
ランダム19井に与えていた。real delta は右に重い(91db7070 等が突出)ので、これは null を過小パワー化し、
real(−0.0312)が z=−0.98 と「特別」に見えていた。

公平な null: real augment が動かす 19井の **実 per-well delta-RMS の集合**を、ランダム19井へ**シャッフルして割当**
(エネルギー分布=歪みを保存)→ gate 再学習 → Δproj。これを多数 trial。real spillover が分布のどこに来るか。

usage: EXP/exp008/.venv/bin/python EXP/exp119/placebo_fair.py
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
import combiner as C
import postproc as PP
import analysis_robust as AR   # reuse gated_weights / build_stats_arrays

BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
COMP034 = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
UKAUG = os.path.join(HERE, "uk_aug_aligned.npz")
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
W_BLEND = 0.85
N_TRIAL = 40


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str); tgt = b["target"].astype(np.float64)
    sel = b["sel"].astype(np.float64); uk0 = b["uk"].astype(np.float64)
    sub75 = b["sub75"].astype(np.float64)
    ss = np.load(COMP034, allow_pickle=True)["sel_seed_std"].astype(np.float64)
    za = np.load(UKAUG, allow_pickle=True)
    uk_aug = za["uk_aug"].astype(np.float64)
    changed = list(za["changed_wells"].astype(str))
    pdf = pq.read_table(PARQUET, columns=["well", "md_since", "dz"]).to_pandas()
    md_since = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)

    def proj_of(a_pt, b_pt, uk):
        d41 = a_pt * sel + b_pt * uk
        blend = W_BLEND * d41 + (1 - W_BLEND) * sub75
        return PP.projection(blend, well, md_since, dz, deg=4, raw_w=0.45)

    def pooled(d):
        return float(np.sqrt(np.mean((d - tgt) ** 2)))

    # real per-well delta-RMS for the 19 changed wells (the energy DISTRIBUTION to match)
    delta = uk_aug - uk0
    real_rms = []
    for w in changed:
        m = well == w
        real_rms.append(float(np.sqrt(np.mean(delta[m] ** 2))))
    real_rms = np.array(real_rms)
    log(f"real augment per-well delta RMS: n=19 min={real_rms.min():.3f} med={np.median(real_rms):.3f} "
        f"max={real_rms.max():.3f} (right-skewed)")

    # baseline + real full-refit spillover reference
    aw0, bw0 = AR.gated_weights(sel, uk0, ss, tgt, well, "tw", 0, 0)
    aw1, bw1 = AR.gated_weights(sel, uk_aug, ss, tgt, well, "tw", 0, 0)
    a0 = np.array([aw0[w] for w in well]); b0 = np.array([bw0[w] for w in well])
    a1 = np.array([aw1[w] for w in well]); b1 = np.array([bw1[w] for w in well])
    base = pooled(proj_of(a0, b0, uk0))
    real = pooled(proj_of(a1, b1, uk_aug)) - base
    log(f"base proj={base:.4f}  real full-refit Δ={real:+.4f}")

    uwells = np.unique(well); rng = np.random.default_rng(0)
    null = []
    for trial in range(N_TRIAL):
        pick = rng.choice(uwells, 19, replace=False)
        stds = rng.permutation(real_rms)  # assign real energies (shuffled) -> preserves skew
        uk_p = uk0.copy()
        for w, sd in zip(pick, stds):
            m = well == w
            uk_p[m] = uk0[m] + sd * rng.standard_normal(int(m.sum()))
        aw_p, bw_p = AR.gated_weights(sel, uk_p, ss, tgt, well, "tw", 0, 0)
        ap = np.array([aw_p[w] for w in well]); bp = np.array([bw_p[w] for w in well])
        null.append(pooled(proj_of(ap, bp, uk_p)) - base)
        if (trial + 1) % 10 == 0:
            log(f"  trial {trial+1}/{N_TRIAL}")
    null = np.array(null)
    z = (real - null.mean()) / (null.std() + 1e-9)
    pct = float(np.mean(null <= real)) * 100
    log("\n=== FAIR per-well matched-energy placebo ===")
    log(f"  null Δproj: mean={null.mean():+.4f} std={null.std():.4f} "
        f"min={null.min():+.4f} max={null.max():+.4f}")
    log(f"  real full-refit Δ={real:+.4f}  →  z={z:+.2f}  percentile={pct:.0f}% "
        f"(frac_null<=real={pct/100:.2f})")
    log(f"  => real spillover は公平 null の {pct:.0f} パーセンタイル "
        f"= {'churn と区別不能' if 25 <= pct <= 75 else '判定保留'}")
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

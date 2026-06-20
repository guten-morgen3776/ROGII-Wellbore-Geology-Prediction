"""bandpass GRマッチング検証: 多井・サロゲート補正・CV・honest confidence(AUC)。
全773井をprep→マッチ可能井で各帯域のreal/surrogate dominance・err・best を収集→npzへ。
"""
import sys, time
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match

SEED = 20260619
rng = np.random.default_rng(SEED)

# 帯域定義: (name, lo_wl(長波長カット=高域通過), hi_wl(短波長カット=低域通過))
BANDS = [
    ("broadband", None, None),
    ("HP<32", 32, None),
    ("HP<16", 16, None),
    ("HP<8", 8, None),
    ("BP8-24", 24, 8),
    ("BP4-16", 16, 4),
    ("LP>16", None, 16),
]
N_SURR = 8        # サロゲート反復数(偽マッチnull)
MAX_SHIFT = 40    # ±20ft 盲探索
CORRECT_FT = 2.0  # 正解判定 ±2ft

fs = _lib.hz_files()
records = []  # 1井1行 dict
t0 = time.time()
n_prep = 0
for ip, p in enumerate(fs):
    try:
        d = _match.prep_well(p)
    except Exception:
        d = None
    if d is None:
        continue
    n_prep += 1
    h, tw = d["h"], d["tw"]
    rec = {"wid": d["wid"], "span": d["span"]}
    for name, lo, hi in BANDS:
        hb = _match.bandpass(h, lo, hi) if (lo or hi) else h
        twb = _match.bandpass(tw, lo, hi) if (lo or hi) else tw
        sh, c = _match.match_curve(hb, twb, max_shift=MAX_SHIFT)
        err, dom, best = _match.dominance(sh, c)
        rec[f"{name}_err"] = err
        rec[f"{name}_dom"] = dom
        rec[f"{name}_best"] = best
        # サロゲート: hをphase-randomizeしてからbandpass→同じマッチ手順(真の対応を壊す)
        sdoms, serrs = [], []
        for _ in range(N_SURR):
            hs = _match.phase_surrogate(h, rng)
            hsb = _match.bandpass(hs, lo, hi) if (lo or hi) else _match.bandpass(hs, None, None)
            shs, cs = _match.match_curve(hsb, twb, max_shift=MAX_SHIFT)
            es, ds, bs = _match.dominance(shs, cs)
            sdoms.append(ds); serrs.append(es)
        rec[f"{name}_sdom"] = np.nanmean(sdoms)
        rec[f"{name}_serr_hit"] = np.nanmean(np.array(serrs) <= CORRECT_FT)
    records.append(rec)
    if n_prep % 50 == 0:
        print(f"  prep={n_prep} (scanned {ip+1}/{len(fs)}) {time.time()-t0:.0f}s", flush=True)

print(f"matchable wells: {n_prep} / {len(fs)}  ({time.time()-t0:.0f}s)")

# 集約してnpz保存
import pickle
with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_records.pkl", "wb") as f:
    pickle.dump({"records": records, "bands": [b[0] for b in BANDS], "seed": SEED,
                 "n_surr": N_SURR, "correct_ft": CORRECT_FT}, f)
print("saved bandpass_records.pkl")

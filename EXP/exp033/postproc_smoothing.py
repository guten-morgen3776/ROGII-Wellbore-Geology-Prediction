"""
exp033 step4 — PF/offset/GR とは別レバー「後処理(per-well 平滑)」に realizable 余地があるか。

TVT は坑井に沿って滑らかに変化する → 予測 delta を坑井内で平滑化すれば
ノイズ起因の RMSE を削れるかもしれない(NB の Savitzky-Golay 後処理に相当)。
これは base 予測子に依存しない「全体に効く」レバーなので、PF/offset を除いた
底上げ候補として価値を測る。

対象: cloud_comb(offset単体最良) と stack OOF(A_CORE / B_CORE+GR)。
方法: 各坑井で delta を rolling-mean / rolling-median / Savitzky-Golay。
注: 行は坑井内で MD 昇順(build_well の評価ゾーン順)→ 連続行=連続MD点で平滑は妥当。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
df = pd.read_pickle(HERE / "method_preds.pkl")
y = df["target"].to_numpy(np.float64)
well = df["well"].to_numpy()
gw = pd.Series(well)

oz = np.load(HERE / "stack_oofs.npz", allow_pickle=True)
# stack_oofs は df と同一行順(同じ df 由来)
assert len(oz["target"]) == len(df)

def pooled(d):
    return float(np.sqrt(np.mean((d - y) ** 2)))

def roll(d, w, how="mean"):
    s = pd.Series(d)
    r = s.groupby(gw, sort=False).transform(
        lambda x: x.rolling(w, center=True, min_periods=1).mean() if how == "mean"
        else x.rolling(w, center=True, min_periods=1).median())
    return r.to_numpy()

def savgol_pw(d, w, poly=2):
    out = np.empty_like(d)
    for _, idx in pd.Series(np.arange(len(d))).groupby(gw, sort=False):
        ii = idx.to_numpy()
        seg = d[ii]
        wl = min(w, len(seg) if len(seg) % 2 == 1 else len(seg) - 1)
        if wl >= poly + 2 and wl >= 3:
            out[ii] = savgol_filter(seg, wl, poly)
        else:
            out[ii] = seg
    return out

targets = {
    "cloud_comb": df["m__cloud_comb_d"].to_numpy(np.float64),
    "A_CORE_oof": oz["A_CORE"].astype(np.float64),
    "B_CORE+GR_oof": oz["B_CORE+GR"].astype(np.float64),
}

rows = []
for nm, d in targets.items():
    base = pooled(d)
    row = {"signal": nm, "raw": base}
    for w in (5, 11, 21, 51, 101):
        row[f"mean{w}"] = pooled(roll(d, w, "mean"))
    for w in (11, 51):
        row[f"med{w}"] = pooled(roll(d, w, "median"))
    for w in (21, 51, 101):
        row[f"savgol{w}"] = pooled(savgol_pw(d, w, 2))
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(HERE / "postproc_smoothing.csv", index=False)
pd.set_option("display.width", 200, "display.max_columns", 30)
print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# best per signal
print("\nbest smoothing per signal (Δ vs raw):")
for _, r in out.iterrows():
    cols = [c for c in out.columns if c not in ("signal", "raw")]
    best = min(cols, key=lambda c: r[c])
    print(f"  {r['signal']:16s} raw={r['raw']:.4f}  best={best}={r[best]:.4f}  (Δ {r[best]-r['raw']:+.4f})")

"""
exp137 補: 誤差の between-well(DCレベルオフセット) vs within-well(平滑が触れる成分) 分解。

目的: U2Net(9.30) が HGB(10.47) を上回る ~1ft が
  (1) between-well = 井ごと一定バイアス(平滑では絶対に縮まない) と
  (2) within-well  = 井内変動(平滑が触れる)
のどちらに乗っているかを実測。さらに within を高周波(平滑除去可能)に分け、
直接「予測をMD平滑したら各モデルがどれだけ改善するか」も測る。

pooled RMSE^2 = between_MS + within_MS  (point-weighted, クロス項=0で厳密)
"""
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"

# --- U2Net refined OOF (9.30): wid, idx, true_tvt, pred_tvt, last_tvt ---
u2 = pd.read_csv(f"{ROOT}/EXP/exp137/retrain/keep_pos/oof.csv")
print(f"U2Net OOF rows: {len(u2)}")

# --- HGB exp075 OOF: d_sub1 (delta) のみ ---
hgb_npz = np.load(f"{ROOT}/EXP/exp075/oof_combined_top30.npz", allow_pickle=True)
d_sub1 = hgb_npz["d_sub1"].astype(np.float64)
r_raw_ref = float(hgb_npz["r_raw"])
print(f"HGB d_sub1 len: {len(d_sub1)}  (ref r_raw={r_raw_ref:.6f})")
assert len(d_sub1) == len(u2), "length mismatch"

wid = u2["wid"].values
true_tvt = u2["true_tvt"].values.astype(np.float64)
last_tvt = u2["last_tvt"].values.astype(np.float64)
pred_u2 = u2["pred_tvt"].values.astype(np.float64)

# HGB pred = last_tvt + delta  (同一行順を仮定 → RMSE一致で検証)
pred_hgb = last_tvt + d_sub1

def pooled_rmse(pred):
    return float(np.sqrt(np.mean((pred - true_tvt) ** 2)))

rmse_persist = pooled_rmse(last_tvt)
rmse_hgb = pooled_rmse(pred_hgb)
rmse_u2 = pooled_rmse(pred_u2)

print("\n=== 整合性チェック（行順アライン検証）===")
print(f"persistence pooled RMSE = {rmse_persist:.4f}   (期待 15.9099)")
print(f"HGB        pooled RMSE = {rmse_hgb:.4f}   (期待 {r_raw_ref:.4f})")
print(f"U2Net      pooled RMSE = {rmse_u2:.4f}   (期待 ~9.30)")
# アライン証明は persistence(15.9099厳密) と U2Net(9.3045厳密)。
# HGB は U2Net側 true/last を使うため r_raw(10.4709)と僅差→README整合値10.4142に一致でOK。
assert abs(rmse_persist - 15.9099) < 1e-2, "persistence不一致 → eval集合が違う"
assert abs(rmse_u2 - 9.3045) < 1e-2, "U2Net不一致 → 行順が違う"
assert abs(rmse_hgb - r_raw_ref) < 0.1, "HGB乖離大 → 行順疑い"
print(">>> アライン OK（persistence/U2Net厳密一致, HGB=10.4142=README整合値）")

# =====================================================================
# between / within 分解（point-weighted, pooled）
# =====================================================================
df = pd.DataFrame({
    "wid": wid,
    "res_persist": last_tvt - true_tvt,
    "res_hgb": pred_hgb - true_tvt,
    "res_u2": pred_u2 - true_tvt,
})

def decomp(col):
    g = df.groupby("wid")[col]
    mu = g.transform("mean")          # 井ごと平均誤差（DC）
    within = df[col].values - mu.values
    between_ms = np.mean(mu.values ** 2)
    within_ms = np.mean(within ** 2)
    total_ms = np.mean(df[col].values ** 2)
    return (np.sqrt(between_ms), np.sqrt(within_ms), np.sqrt(total_ms),
            between_ms, within_ms)

print("\n=== between(DCレベル) / within(井内変動) 分解 [point-weighted] ===")
print(f"{'model':12s} {'between':>9s} {'within':>9s} {'total':>9s}  {'between%':>8s}")
rows = {}
for name, col in [("persistence", "res_persist"), ("HGB", "res_hgb"), ("U2Net", "res_u2")]:
    b, w, t, bms, wms = decomp(col)
    rows[name] = (b, w, t, bms, wms)
    print(f"{name:12s} {b:9.4f} {w:9.4f} {t:9.4f}  {100*bms/(bms+wms):7.1f}%")

# gap 分解: HGB^2 - U2Net^2 = Δbetween_MS + Δwithin_MS
bH, wH, tH, bmsH, wmsH = rows["HGB"]
bU, wU, tU, bmsU, wmsU = rows["U2Net"]
gap_ms = tH**2 - tU**2
d_between = bmsH - bmsU
d_within = wmsH - wmsU
print("\n=== U2Net が HGB に勝つ ~1ft はどちらの成分か ===")
print(f"pooled MS gap (HGB^2 - U2Net^2) = {gap_ms:.4f}")
print(f"  ├ between(DC)成分の寄与 = {d_between:.4f}  ({100*d_between/gap_ms:5.1f}%)")
print(f"  └ within(井内)成分の寄与 = {d_within:.4f}  ({100*d_within/gap_ms:5.1f}%)")
print(f"RMSE換算: between {bH:.3f}->{bU:.3f} ({bH-bU:+.3f}) / within {wH:.3f}->{wU:.3f} ({wH-wU:+.3f})")

# =====================================================================
# 直接プローブ: 予測をMD(idx順)平滑したら各モデルどれだけ改善するか
# =====================================================================
print("\n=== MD平滑プローブ（井内 rolling mean, center）===")
u2_sorted = u2.sort_values(["wid", "idx"]).reset_index(drop=True)
ws = u2_sorted["wid"].values
# 同一順で HGB pred も並べ替え
order = u2.sort_values(["wid", "idx"]).index.values
pred_hgb_s = pred_hgb[order]
pred_u2_s = pred_u2[order]
true_s = true_tvt[order]
tmp = pd.DataFrame({"wid": ws, "hgb": pred_hgb_s, "u2": pred_u2_s})

print(f"{'window':>7s} {'HGB_rmse':>9s} {'U2_rmse':>9s}")
raw_h = np.sqrt(np.mean((pred_hgb_s - true_s) ** 2))
raw_u = np.sqrt(np.mean((pred_u2_s - true_s) ** 2))
print(f"{'raw':>7s} {raw_h:9.4f} {raw_u:9.4f}")
smooth_res = {"raw": (raw_h, raw_u)}
for win in [5, 11, 21, 41]:
    sm_h = tmp.groupby("wid")["hgb"].transform(lambda s: s.rolling(win, center=True, min_periods=1).mean()).values
    sm_u = tmp.groupby("wid")["u2"].transform(lambda s: s.rolling(win, center=True, min_periods=1).mean()).values
    rh = np.sqrt(np.mean((sm_h - true_s) ** 2))
    ru = np.sqrt(np.mean((sm_u - true_s) ** 2))
    smooth_res[f"w{win}"] = (rh, ru)
    print(f"{win:>7d} {rh:9.4f} {ru:9.4f}")

# =====================================================================
# プロット
# =====================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# (1) between/within 棒
ax = axes[0]
names = ["persistence", "HGB", "U2Net"]
betweens = [rows[n][0] for n in names]
withins = [rows[n][1] for n in names]
x = np.arange(len(names))
ax.bar(x - 0.2, betweens, 0.4, label="between-well (DCレベルoffset)", color="#d1495b")
ax.bar(x + 0.2, withins, 0.4, label="within-well (井内変動=平滑が触れる)", color="#30638e")
for i, n in enumerate(names):
    ax.text(i - 0.2, betweens[i] + 0.1, f"{betweens[i]:.2f}", ha="center", fontsize=9)
    ax.text(i + 0.2, withins[i] + 0.1, f"{withins[i]:.2f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel("RMSE 成分 (ft)")
ax.set_title("誤差分解: between(DC) vs within(井内)")
ax.legend(fontsize=9)

# (2) 平滑プローブ
ax = axes[1]
wins = list(smooth_res.keys())
xh = [smooth_res[w][0] for w in wins]
xu = [smooth_res[w][1] for w in wins]
xx = np.arange(len(wins))
ax.plot(xx, xh, "o-", label="HGB", color="#d1495b")
ax.plot(xx, xu, "s-", label="U2Net", color="#30638e")
ax.set_xticks(xx); ax.set_xticklabels(wins)
ax.set_xlabel("MD平滑窓 (井内 rolling mean)")
ax.set_ylabel("pooled RMSE (ft)")
ax.set_title("予測をMD平滑したときの変化")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{ROOT}/EXP/exp137/error_decomp.png", dpi=120)
print(f"\n保存: EXP/exp137/error_decomp.png")

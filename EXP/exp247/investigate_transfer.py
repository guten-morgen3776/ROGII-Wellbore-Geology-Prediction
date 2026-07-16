#!/usr/bin/env python3
"""exp247 追加調査: UPF-level が CV は改善(7.877→7.574)するのに LB は悪化(7.093→7.474)する
非転移の per-well シグナルを解剖する。

仮説(ユーザ): 一部の井を大きく改善するが、それ以外(or一部)で悪化するシグナルがあるはず。
本スクリプトは full249(exp242 OOF)と full249+UPF(exp247 OOF)を井単位で比較し:
  1. 井別 RMSE / level / swing の delta 分布(改善 vs 悪化の二極性・重テール)
  2. UPF が適用した level 移動 vs 実際に必要だった補正 の整合(bet の当たり外れ)
  3. ★核心検定: full249 の level が既に良い井 で UPF はどう振る舞うか
     (public 52井[exp236]は full249-favorable = level が既に良い井 という仮説の検証)
  4. 悪化を予言する UPF サイドカー特徴(entropy/top_prob/near-tie/mode_std/level_vs_base)
出力: artifacts/transfer_perwell.csv + exp247_transfer.png
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

REPO = Path(__file__).resolve().parents[2]
A = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
B = np.load(REPO / "EXP/exp247/artifacts/oof_full249_upflevel.npz", allow_pickle=True)
SIDE = REPO / "yiyu_/full249_upflevel/cache/upf_level_cached_gap6_features.parquet"
ART = REPO / "EXP/exp247/artifacts"


def rmse(x):
    return float(np.sqrt(np.mean(x ** 2)))


well = A["well"].astype(str)
tgt = A["target"].astype(np.float64)
pf = A["oof"].astype(np.float64)      # full249
pu = B["oof"].astype(np.float64)      # full249 + UPF

# UPF サイドカー(位置合わせ = Xy順 = oof順)
side = pd.read_parquet(SIDE)
assert len(side) == len(well)

df = pd.DataFrame({
    "well": well, "tgt": tgt, "pf": pf, "pu": pu,
    "upf_level_vs_base": side["upf_level_vs_full249_base"].to_numpy(np.float64),
    "upf_entropy": side["upf_entropy"].to_numpy(np.float64),
    "upf_top_prob": side["upf_top_prob"].to_numpy(np.float64),
    "upf_neartie": side["upf_neartie_10_25"].to_numpy(np.float64),
    "upf_mode_std": side["upf_mode_std"].to_numpy(np.float64),
    "upf_top2_gap": side["upf_top2_gap_ft"].to_numpy(np.float64),
})

# ---- 井単位集計 ----
g = df.groupby("well", sort=False)
rows = []
for w, s in g:
    t = s["tgt"].to_numpy(); a = s["pf"].to_numpy(); b = s["pu"].to_numpy()
    n = len(s)
    lvl_f = a.mean() - t.mean()          # full249 の井平均(level)誤差(符号付)
    lvl_u = b.mean() - t.mean()          # upf の level 誤差
    sw_f = rmse((a - a.mean()) - (t - t.mean()))
    sw_u = rmse((b - b.mean()) - (t - t.mean()))
    rows.append({
        "well": w, "n": n,
        "rmse_f": rmse(a - t), "rmse_u": rmse(b - t),
        "abslvl_f": abs(lvl_f), "abslvl_u": abs(lvl_u),
        "lvl_f": lvl_f, "lvl_u": lvl_u,
        "sw_f": sw_f, "sw_u": sw_u,
        "upf_move": b.mean() - a.mean(),          # UPF が動かした level 量(符号付)
        "needed": t.mean() - a.mean(),            # full249 が必要だった補正(符号付)
        "upf_level_vs_base": s["upf_level_vs_base"].mean(),
        "upf_entropy": s["upf_entropy"].mean(),
        "upf_top_prob": s["upf_top_prob"].mean(),
        "upf_neartie": s["upf_neartie"].mean(),
        "upf_mode_std": s["upf_mode_std"].mean(),
        "upf_top2_gap": s["upf_top2_gap"].mean(),
    })
W = pd.DataFrame(rows)
W["d_rmse"] = W["rmse_u"] - W["rmse_f"]         # <0 = 改善
W["d_abslvl"] = W["abslvl_u"] - W["abslvl_f"]   # <0 = level 改善
W.to_csv(ART / "transfer_perwell.csv", index=False)

n = len(W)
print(f"=== 井数 {n} ===")
imp = (W.d_rmse < 0).sum(); deg = (W.d_rmse > 0).sum()
print(f"[井別RMSE] 改善 {imp} ({imp/n:.1%}) / 悪化 {deg} ({deg/n:.1%}) / 中央値Δ {W.d_rmse.median():+.4f} 平均Δ {W.d_rmse.mean():+.4f}")
print(f"  改善側 合計SSE削減 {(-W.loc[W.d_rmse<0,'d_rmse']*W.loc[W.d_rmse<0,'n']).sum():.0f}  悪化側 合計SSE増 {(W.loc[W.d_rmse>0,'d_rmse']*W.loc[W.d_rmse>0,'n']).sum():.0f}")
# 重テール: 悪化上位
worst = W.sort_values("d_rmse", ascending=False).head(10)
best = W.sort_values("d_rmse").head(10)
print("\n[悪化 top10]"); print(worst[["well","n","rmse_f","rmse_u","d_rmse","lvl_f","upf_move","needed","upf_neartie","upf_entropy"]].to_string(index=False))
print("\n[改善 top10]"); print(best[["well","n","rmse_f","rmse_u","d_rmse","lvl_f","upf_move","needed","upf_neartie","upf_entropy"]].to_string(index=False))

# UPF move が needed と整合しているか
r_move = np.corrcoef(W.upf_move, W.needed)[0, 1]
print(f"\n[bet 整合] corr(upf_move, needed) = {r_move:.3f}  (1に近いほど正しく補正)")
print(f"  UPF move |mean| {W.upf_move.abs().mean():.3f}ft  needed |mean| {W.needed.abs().mean():.3f}ft")
# 補正の当たり: move が needed と同符号かつ over/under
same_sign = (np.sign(W.upf_move) == np.sign(W.needed)).mean()
print(f"  move が needed と同符号の井 = {same_sign:.1%}")

# ★核心検定: full249 の level が既に良い井 で UPF は悪化させるか
print("\n=== ★核心: full249 level 誤差の大小別に UPF の効果 ===")
W["bin"] = pd.qcut(W.abslvl_f, 4, labels=["Q1(良)", "Q2", "Q3", "Q4(悪)"])
for bn, s in W.groupby("bin", observed=True):
    wsse_f = (s.rmse_f**2 * s.n).sum(); wsse_u = (s.rmse_u**2 * s.n).sum()
    rf = np.sqrt(wsse_f/s.n.sum()); ru = np.sqrt(wsse_u/s.n.sum())
    print(f"  {bn}: 井{len(s)} abslvl_f中央{s.abslvl_f.median():.2f}ft | full249 {rf:.3f} → upf {ru:.3f} (Δ{ru-rf:+.3f}) | 悪化井{(s.d_rmse>0).mean():.0%}")

# 悪化を予言する UPF 特徴
print("\n=== d_rmse と UPF サイドカー特徴の相関(+ = 悪化と連動) ===")
for c in ["upf_entropy","upf_top_prob","upf_neartie","upf_mode_std","upf_top2_gap","abslvl_f","upf_level_vs_base"]:
    print(f"  corr(d_rmse, {c}) = {np.corrcoef(W.d_rmse, W[c])[0,1]:+.3f}")

# ---- 図 ----
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# (1) d_rmse ヒスト(二極性・重テール)
ax[0,0].hist(W.d_rmse.clip(-6, 6), bins=80, color="#4C72B0")
ax[0,0].axvline(0, color="k", lw=1); ax[0,0].axvline(W.d_rmse.mean(), color="crimson", ls="--", label=f"平均Δ {W.d_rmse.mean():+.3f}")
ax[0,0].set_title(f"井別 RMSE 変化 (UPF − full249)  改善{imp/n:.0%}/悪化{deg/n:.0%}")
ax[0,0].set_xlabel("Δ RMSE (ft, <0=改善)"); ax[0,0].set_ylabel("井数"); ax[0,0].legend()

# (2) UPF move vs needed
ax[0,1].scatter(W.needed, W.upf_move, s=8, alpha=0.4, color="#55A868")
lim = 20; ax[0,1].plot([-lim,lim],[-lim,lim], "k--", lw=1, label="完全補正 y=x")
ax[0,1].plot([-lim,lim],[0,0], color="gray", lw=0.7)
ax[0,1].set_xlim(-lim,lim); ax[0,1].set_ylim(-lim,lim)
ax[0,1].set_title(f"UPF の level 移動 vs 必要補正  corr={r_move:.2f}")
ax[0,1].set_xlabel("needed = target − full249 (ft)"); ax[0,1].set_ylabel("UPF move (ft)"); ax[0,1].legend()

# (3) 核心: full249 level 良否別の効果
bins = ["Q1(良)","Q2","Q3","Q4(悪)"]
rf_l, ru_l = [], []
for bn in bins:
    s = W[W.bin==bn]
    rf_l.append(np.sqrt((s.rmse_f**2*s.n).sum()/s.n.sum()))
    ru_l.append(np.sqrt((s.rmse_u**2*s.n).sum()/s.n.sum()))
xp = np.arange(4); w = 0.36
ax[1,0].bar(xp-w/2, rf_l, w, label="full249", color="#999")
ax[1,0].bar(xp+w/2, ru_l, w, label="full249+UPF", color="#C44E52")
ax[1,0].set_xticks(xp); ax[1,0].set_xticklabels(bins)
ax[1,0].set_title("★full249 の level 誤差 四分位別 の UPF 効果")
ax[1,0].set_xlabel("full249 井別level誤差(小←→大)"); ax[1,0].set_ylabel("pooled RMSE (ft)"); ax[1,0].legend()
for i,(a_,b_) in enumerate(zip(rf_l, ru_l)):
    ax[1,0].text(i+w/2, b_+0.03, f"{b_-a_:+.2f}", ha="center", fontsize=9, color="#C44E52")

# (4) ★LB代理: full249-favorable 井部分集合での効果(public 52 = full249-good-level)
ks = [52, 100, 200, 400, 773]
rf_k, ru_k = [], []
for k in ks:
    fav = W.nsmallest(k, "abslvl_f")
    rf_k.append(np.sqrt((fav.rmse_f**2*fav.n).sum()/fav.n.sum()))
    ru_k.append(np.sqrt((fav.rmse_u**2*fav.n).sum()/fav.n.sum()))
xp = np.arange(len(ks)); w = 0.36
ax[1,1].bar(xp-w/2, rf_k, w, label="full249", color="#999")
ax[1,1].bar(xp+w/2, ru_k, w, label="full249+UPF", color="#C44E52")
ax[1,1].set_xticks(xp); ax[1,1].set_xticklabels([f"best{k}" for k in ks])
ax[1,1].set_title("★LB代理: full249-favorable な best-level k 井 での効果\n(public 52井=full249-good → UPFで悪化)")
ax[1,1].set_xlabel("full249 level が良い井 上位 k(左=public 52 代理)"); ax[1,1].set_ylabel("pooled RMSE (ft)"); ax[1,1].legend()
for i,(a_,b_) in enumerate(zip(rf_k, ru_k)):
    ax[1,1].text(i+w/2, b_+0.03, f"{b_-a_:+.2f}", ha="center", fontsize=9, color="#C44E52")
ax[1,1].text(0.5, 0.95, "実測LB: full249 7.093 → exp247 7.474 (+0.38)\nbest52代理: +0.32(整合)",
             transform=ax[1,1].transAxes, fontsize=9, va="top", ha="center",
             bbox=dict(boxstyle="round", fc="#fff3cd", ec="#ffc107"))

plt.tight_layout()
out = REPO / "EXP/exp247/exp247_transfer.png"
plt.savefig(out, dpi=110)
print("\nsaved", out)

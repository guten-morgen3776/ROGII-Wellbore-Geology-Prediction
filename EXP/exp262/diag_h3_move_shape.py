"""H3 追撃: 我々の move が 7.678ft で頭打ちになる理由を特定する。"""
from __future__ import annotations
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import common

EXP = Path(__file__).resolve().parent
OUT = EXP / "artifacts" / "diag"
PACK = EXP.parents[1] / "yiyu_" / "rogii_exp1_exp2_full_local_repro_B_20260718" / "data"
SIDE = EXP / "artifacts" / "sidecars" / "full249_sg_path_features.parquet"

t = pd.read_parquet(PACK / "targets.parquet")
wells = t["well"].astype(str).to_numpy(); y = t["target"].to_numpy(np.float64)
ch = np.empty(len(wells), bool); ch[0] = True; ch[1:] = wells[1:] != wells[:-1]
starts = np.flatnonzero(ch); order = wells[starts]
n = np.diff(np.r_[starts, len(wells)]); nw = len(order)
wi = np.repeat(np.arange(nw), n)

oof = np.load(PACK / "oof_candidates.npz")
anchor = oof["full249"].astype(np.float64)
yiyu = oof["sg_prop"].astype(np.float64)
sd = pq.read_table(SIDE, columns=["sg_prop_d", "sg_move_d", "sg_abs_move_d"]).to_pandas()
our = sd["sg_prop_d"].to_numpy(np.float64)
our_move_col = sd["sg_move_d"].to_numpy(np.float64)

om = our - anchor
ym = yiyu - anchor

res = {}
# sg_move_d 列と実測 move が一致するか
res["sg_move_d_matches_prop_minus_anchor_maxdiff"] = float(np.max(np.abs(our_move_col - om)))

# 井内で move は一定か(=レベルシフト)
def within(v):
    mu = np.bincount(wi, weights=v, minlength=nw) / np.bincount(wi, minlength=nw)
    return v - mu[wi]
res["our_move_within_well_std"] = float(np.std(within(om)))
res["yiyu_move_within_well_std"] = float(np.std(within(ym)))
res["our_move_betweenwell_std"] = float(np.std(np.bincount(wi, weights=om, minlength=nw)/n))
res["yiyu_move_betweenwell_std"] = float(np.std(np.bincount(wi, weights=ym, minlength=nw)/n))

# 井別の |move| 最大
amax_o = np.array([np.max(np.abs(om[wi == i])) for i in range(nw)])
amax_y = np.array([np.max(np.abs(ym[wi == i])) for i in range(nw)])
res["ourwell_absmove_max_p50"] = float(np.percentile(amax_o, 50))
res["ourwell_absmove_max_p99"] = float(np.percentile(amax_o, 99))
res["ourwell_absmove_max_max"] = float(amax_o.max())
res["yiyuwell_absmove_max_p50"] = float(np.percentile(amax_y, 50))
res["yiyuwell_absmove_max_max"] = float(amax_y.max())
res["n_wells_our_absmax_gt_7"] = int((amax_o > 7.0).sum())
res["n_wells_our_absmax_gt_7_6"] = int((amax_o > 7.6).sum())
res["n_wells_yiyu_absmax_gt_10"] = int((amax_y > 10.0).sum())
res["n_wells_yiyu_absmax_gt_20"] = int((amax_y > 20.0).sum())

# move の離散性: ユニーク値の数(グリッド量子化の検出)
res["our_move_n_unique_round3"] = int(len(np.unique(np.round(om, 3))))
res["yiyu_move_n_unique_round3"] = int(len(np.unique(np.round(ym, 3))))

# 上位パーセンタイル表
qs = [50, 75, 90, 95, 99, 99.9, 100]
res["absmove_percentiles"] = {
    "q": qs,
    "our": [float(np.percentile(np.abs(om), q)) for q in qs],
    "yiyu": [float(np.percentile(np.abs(ym), q)) for q in qs],
}
# yiyu が大きく動く点で我々は何をしているか
big = np.abs(ym) > 10
res["yiyu_big_move_frac"] = float(big.mean())
res["our_absmove_where_yiyu_big_mean"] = float(np.mean(np.abs(om[big])))
res["our_absmove_where_yiyu_small_mean"] = float(np.mean(np.abs(om[~big])))
# その領域での効果
res["anchor_rmse_on_yiyubig"] = float(np.sqrt(np.mean((anchor[big]-y[big])**2)))
res["our_rmse_on_yiyubig"] = float(np.sqrt(np.mean((our[big]-y[big])**2)))
res["yiyu_rmse_on_yiyubig"] = float(np.sqrt(np.mean((yiyu[big]-y[big])**2)))

# 「我々の move を最適スカラー倍したら」= 方向が正しいなら改善するか
for tag, mv in (("our", om), ("yiyu", ym)):
    a = float(np.sum(mv * (y - anchor)) / np.sum(mv * mv))
    res[f"{tag}_optimal_move_scale"] = a
    res[f"{tag}_rmse_at_optimal_scale"] = float(np.sqrt(np.mean((anchor + a*mv - y)**2)))

print(json.dumps(res, indent=2))
(OUT / "move_shape.json").write_text(json.dumps(res, indent=2))

# ---- plot ----
common.setup_japanese_font()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
a = ax[0]
a.hist(np.abs(om), bins=np.linspace(0, 45, 200), alpha=.6, label="我々", log=True)
a.hist(np.abs(ym), bins=np.linspace(0, 45, 200), alpha=.6, label="yiyu", log=True)
a.axvline(7.678, color="r", ls="--", label="我々の上限 7.678ft")
a.set_xlabel("|move| (ft)"); a.set_ylabel("点数(log)"); a.legend()
a.set_title("move 上限: 我々は 7.678ft で頭打ち")
a = ax[1]
a.scatter(amax_y, amax_o, s=10, alpha=.5)
a.axhline(7.678, color="r", ls="--")
a.set_xlabel("yiyu 井別 |move| 最大 (ft)"); a.set_ylabel("我々 井別 |move| 最大 (ft)")
a.set_title("井別 move 上限の比較")
a = ax[2]
sc = np.linspace(-0.5, 2.5, 121)
ro = [np.sqrt(np.mean((anchor + s*om - y)**2)) for s in sc]
ry = [np.sqrt(np.mean((anchor + s*ym - y)**2)) for s in sc]
a.plot(sc, ro, label="我々 move"); a.plot(sc, ry, label="yiyu move")
a.axhline(float(np.sqrt(np.mean((anchor-y)**2))), color="k", ls="--", label="anchor 7.877")
a.set_xlabel("move スケール倍率"); a.set_ylabel("全体 RMSE"); a.legend()
a.set_title("move 方向の質(最適倍率での到達点)")
fig.suptitle("exp262 H3 追撃: move の形状比較", fontsize=14)
fig.tight_layout(); fig.savefig(OUT / "move_shape.png", dpi=120)
print("saved", OUT / "move_shape.png")

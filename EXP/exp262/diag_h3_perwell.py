"""exp262 H3: 我々の sg_prop と yiyu の sg_prop を井別に比較する。

出力: artifacts/diag/perwell_compare.{json,png}
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common  # setup_japanese_font

EXP = Path(__file__).resolve().parent
OUT = EXP / "artifacts" / "diag"
OUT.mkdir(parents=True, exist_ok=True)

PACK = EXP.parents[1] / "yiyu_" / "rogii_exp1_exp2_full_local_repro_B_20260718" / "data"
SIDE = EXP / "artifacts" / "sidecars" / "full249_sg_path_features.parquet"


def rmse_by(g, idx, nw):
    """g: 二乗誤差, idx: well index -> 井別 RMSE"""
    s = np.bincount(idx, weights=g, minlength=nw)
    c = np.bincount(idx, minlength=nw)
    return np.sqrt(s / c), c


def main():
    # ---------------- load ----------------
    t = pd.read_parquet(PACK / "targets.parquet")
    wells = t["well"].astype(str).to_numpy()
    y = t["target"].to_numpy(np.float64)

    change = np.empty(wells.shape[0], bool)
    change[0] = True
    change[1:] = wells[1:] != wells[:-1]
    starts = np.flatnonzero(change)
    order = wells[starts]
    n = np.diff(np.r_[starts, len(wells)])
    nw = len(order)
    wi = np.repeat(np.arange(nw), n)

    oof = np.load(PACK / "oof_candidates.npz")
    anchor = oof["full249"].astype(np.float64)
    yiyu_sg = oof["sg_prop"].astype(np.float64)

    sd = pq.read_table(
        SIDE, columns=["sg_prop_d", "sg_base_d", "sg_move_d",
                       "sg_candidate_disagree_std", "sg_candidate_disagree_range"]
    ).to_pandas()
    our_sg = sd["sg_prop_d"].to_numpy(np.float64)
    our_base = sd["sg_base_d"].to_numpy(np.float64)
    dis_std = sd["sg_candidate_disagree_std"].to_numpy(np.float64)
    dis_rng = sd["sg_candidate_disagree_range"].to_numpy(np.float64)

    caches = pickle.loads((PACK / "well_caches.pkl").read_bytes())
    assert [str(c["well"]) for c in caches] == list(order)

    # ---------------- global ----------------
    def R(p):
        return float(np.sqrt(np.mean((p - y) ** 2)))

    glob = {
        "anchor_full249": R(anchor),
        "our_sg_prop": R(our_sg),
        "yiyu_sg_prop": R(yiyu_sg),
        "our_sg_base": R(our_base),
    }
    print("GLOBAL", json.dumps(glob, indent=2))

    # sg_base_d が anchor と一致しているか(パイプライン健全性)
    base_vs_anchor = float(np.max(np.abs(our_base - anchor)))
    print("max|sg_base_d - anchor| =", base_vs_anchor)

    # ---------------- per well ----------------
    r_anchor, cnt = rmse_by((anchor - y) ** 2, wi, nw)
    r_our, _ = rmse_by((our_sg - y) ** 2, wi, nw)
    r_yiyu, _ = rmse_by((yiyu_sg - y) ** 2, wi, nw)

    # move = sg_prop - anchor
    our_move = our_sg - anchor
    yiyu_move = yiyu_sg - anchor
    # 井ごとの代表 move(評価区間の中央値)と絶対 move 平均
    def med_by(v):
        return np.array([np.median(v[wi == i]) for i in range(nw)])

    # 高速化: bincount ベースの平均/最大絶対
    def mean_by(v):
        return np.bincount(wi, weights=v, minlength=nw) / cnt

    our_move_mean = mean_by(our_move)
    yiyu_move_mean = mean_by(yiyu_move)
    our_absmove_mean = mean_by(np.abs(our_move))
    yiyu_absmove_mean = mean_by(np.abs(yiyu_move))

    # GR 欠損率(評価区間)。dz/gr は well_caches の全長。
    gr_nan = np.array([float(np.mean(~np.isfinite(c["gr"]))) for c in caches])
    md_span = np.array([float(c["md"][-1] - c["md"][0]) for c in caches])
    sigma = np.array([float(c["sigma"]) for c in caches])

    dis_std_w = mean_by(dis_std)
    dis_rng_w = mean_by(dis_rng)

    # SSE 寄与
    sse_anchor = cnt * r_anchor**2
    sse_our = cnt * r_our**2
    sse_yiyu = cnt * r_yiyu**2

    df = pd.DataFrame({
        "well": order, "n_eval": cnt,
        "rmse_anchor": r_anchor, "rmse_our_sg": r_our, "rmse_yiyu_sg": r_yiyu,
        "d_our_minus_anchor": r_our - r_anchor,
        "d_yiyu_minus_anchor": r_yiyu - r_anchor,
        "d_our_minus_yiyu": r_our - r_yiyu,
        "our_move_mean": our_move_mean, "yiyu_move_mean": yiyu_move_mean,
        "our_absmove_mean": our_absmove_mean, "yiyu_absmove_mean": yiyu_absmove_mean,
        "sse_anchor": sse_anchor, "sse_our": sse_our, "sse_yiyu": sse_yiyu,
        "dsse_our": sse_our - sse_anchor, "dsse_yiyu": sse_yiyu - sse_anchor,
        "gr_nan_frac": gr_nan, "md_span": md_span, "sigma": sigma,
        "cand_disagree_std": dis_std_w, "cand_disagree_range": dis_rng_w,
    })
    df.to_csv(OUT / "perwell_compare.csv", index=False)

    # ---------------- 4. 改善/悪化カウント ----------------
    eps = 1e-9
    def counts(r):
        better = int(np.sum(r < r_anchor - eps))
        worse = int(np.sum(r > r_anchor + eps))
        same = nw - better - worse
        return {"better": better, "worse": worse, "unchanged": same}

    tally = {"our": counts(r_our), "yiyu": counts(r_yiyu)}
    # 「動いた」井だけに絞ったカウント
    moved_our = our_absmove_mean > 1e-6
    moved_yiyu = yiyu_absmove_mean > 1e-6
    tally["our_moved_wells"] = int(moved_our.sum())
    tally["yiyu_moved_wells"] = int(moved_yiyu.sum())
    tally["our_moved_better"] = int(np.sum(moved_our & (r_our < r_anchor - eps)))
    tally["our_moved_worse"] = int(np.sum(moved_our & (r_our > r_anchor + eps)))
    tally["yiyu_moved_better"] = int(np.sum(moved_yiyu & (r_yiyu < r_anchor - eps)))
    tally["yiyu_moved_worse"] = int(np.sum(moved_yiyu & (r_yiyu > r_anchor + eps)))
    print("TALLY", json.dumps(tally, indent=2))

    # ---------------- 1. 局在性 ----------------
    ds = np.sort(df["dsse_our"].to_numpy())[::-1]
    pos = ds[ds > 0]
    tot_pos = pos.sum()
    total_excess = float(sse_our.sum() - sse_anchor.sum())
    conc = {
        "total_excess_sse_our": total_excess,
        "n_wells_positive_dsse": int((df.dsse_our > 0).sum()),
        "top1_well_share_of_positive": float(pos[0] / tot_pos) if len(pos) else 0.0,
        "top5_share_of_positive": float(pos[:5].sum() / tot_pos),
        "top10_share_of_positive": float(pos[:10].sum() / tot_pos),
        "top20_share_of_positive": float(pos[:20].sum() / tot_pos),
        "top50_share_of_positive": float(pos[:50].sum() / tot_pos),
    }
    # 上位N井を除いたときの我々 sg_prop の全体 RMSE
    ordr = np.argsort(-df["dsse_our"].to_numpy())
    for k in (1, 5, 10, 20, 50):
        drop = set(ordr[:k].tolist())
        m = ~np.isin(wi, list(drop))
        conc[f"our_rmse_excl_top{k}"] = float(np.sqrt(np.mean((our_sg[m] - y[m]) ** 2)))
        conc[f"anchor_rmse_excl_top{k}"] = float(np.sqrt(np.mean((anchor[m] - y[m]) ** 2)))
        conc[f"yiyu_rmse_excl_top{k}"] = float(np.sqrt(np.mean((yiyu_sg[m] - y[m]) ** 2)))
    print("CONC", json.dumps(conc, indent=2))

    # ---------------- 2. 壊滅井の特徴 ----------------
    worst = df.iloc[ordr[:20]].copy()
    healthy = df.iloc[ordr[100:]]
    feat_cols = ["n_eval", "rmse_anchor", "gr_nan_frac", "md_span", "sigma",
                 "our_absmove_mean", "yiyu_absmove_mean",
                 "cand_disagree_std", "cand_disagree_range"]
    profile = {c: {"worst20_median": float(worst[c].median()),
                   "rest_median": float(healthy[c].median()),
                   "all_median": float(df[c].median())} for c in feat_cols}
    print("PROFILE", json.dumps(profile, indent=2))

    # 相関
    corrs = {c: float(np.corrcoef(df[c], df["d_our_minus_anchor"])[0, 1]) for c in feat_cols}

    # ---------------- 3. move 分布 ----------------
    mv = {
        "our_abs_move_mean": float(np.mean(np.abs(our_move))),
        "yiyu_abs_move_mean": float(np.mean(np.abs(yiyu_move))),
        "our_abs_move_p50": float(np.percentile(np.abs(our_move), 50)),
        "yiyu_abs_move_p50": float(np.percentile(np.abs(yiyu_move), 50)),
        "our_abs_move_p99": float(np.percentile(np.abs(our_move), 99)),
        "yiyu_abs_move_p99": float(np.percentile(np.abs(yiyu_move), 99)),
        "our_abs_move_max": float(np.max(np.abs(our_move))),
        "yiyu_abs_move_max": float(np.max(np.abs(yiyu_move))),
        # 方向: 誤差を減らす向きに動いているか
        # ideal move = y - anchor. cos(move, ideal)
        "our_move_ideal_corr": float(np.corrcoef(our_move, y - anchor)[0, 1]),
        "yiyu_move_ideal_corr": float(np.corrcoef(yiyu_move, y - anchor)[0, 1]),
        "our_vs_yiyu_move_corr": float(np.corrcoef(our_move, yiyu_move)[0, 1]),
        # 井別 move の相関
        "our_move_ideal_corr_wellmean": float(
            np.corrcoef(our_move_mean, mean_by(y - anchor))[0, 1]),
        "yiyu_move_ideal_corr_wellmean": float(
            np.corrcoef(yiyu_move_mean, mean_by(y - anchor))[0, 1]),
    }
    # 有効性分解: SSE変化 = -2*move*(y-anchor) + move^2
    err0 = y - anchor
    for tag, mvv in (("our", our_move), ("yiyu", yiyu_move)):
        mv[f"{tag}_align_term"] = float(np.sum(-2 * mvv * err0))   # 負が良い
        mv[f"{tag}_magnitude_term"] = float(np.sum(mvv ** 2))       # 常に正=罰
        mv[f"{tag}_net_dsse"] = mv[f"{tag}_align_term"] + mv[f"{tag}_magnitude_term"]
    print("MOVE", json.dumps(mv, indent=2))

    res = {"global": glob, "max_abs_sgbase_minus_anchor": base_vs_anchor,
           "tally": tally, "concentration": conc, "worst20_profile": profile,
           "corr_with_degradation": corrs, "move": mv,
           "worst20_wells": worst[["well"] + feat_cols +
                                  ["rmse_our_sg", "rmse_yiyu_sg", "dsse_our", "dsse_yiyu"]
                                  ].to_dict("records")}
    (OUT / "perwell_compare.json").write_text(json.dumps(res, indent=2))

    # ---------------- plot ----------------
    common.setup_japanese_font()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(19, 11))

    a = ax[0, 0]
    a.scatter(r_anchor, r_our, s=8, alpha=.5, label="我々 sg_prop")
    a.scatter(r_anchor, r_yiyu, s=8, alpha=.5, label="yiyu sg_prop")
    lim = [0, max(r_anchor.max(), r_our.max()) * 1.05]
    a.plot(lim, lim, "k--", lw=1)
    a.set_xlabel("anchor(full249) 井別RMSE"); a.set_ylabel("sg_prop 井別RMSE")
    a.set_title("井別 RMSE: anchor vs sg_prop"); a.legend()

    a = ax[0, 1]
    bins = np.linspace(-15, 15, 121)
    a.hist(np.clip(df.d_our_minus_anchor, -15, 15), bins=bins, alpha=.6, label="我々 −anchor")
    a.hist(np.clip(df.d_yiyu_minus_anchor, -15, 15), bins=bins, alpha=.6, label="yiyu −anchor")
    a.axvline(0, color="k", lw=1)
    a.set_yscale("log"); a.set_xlabel("井別 RMSE 差 (ft)"); a.set_ylabel("井数(log)")
    a.set_title("sg pass による井別 RMSE 変化"); a.legend()

    a = ax[0, 2]
    cum = np.cumsum(pos) / tot_pos
    a.plot(np.arange(1, len(cum) + 1), cum, lw=2)
    a.axhline(.5, color="r", ls="--", lw=1)
    a.set_xscale("log")
    a.set_xlabel("悪化井(ΔSSE降順) 上位N"); a.set_ylabel("悪化SSE累積比")
    a.set_title("劣化の集中度")

    a = ax[1, 0]
    a.hist(np.clip(np.abs(our_move), 0, 60), bins=100, alpha=.6, label="我々", log=True)
    a.hist(np.clip(np.abs(yiyu_move), 0, 60), bins=100, alpha=.6, label="yiyu", log=True)
    a.set_xlabel("|move| = |sg_prop − anchor| (ft)"); a.set_ylabel("点数(log)")
    a.set_title("move の大きさ分布"); a.legend()

    a = ax[1, 1]
    ss = np.random.default_rng(0).choice(len(y), 40000, replace=False)
    a.scatter(err0[ss], our_move[ss], s=2, alpha=.15, label="我々")
    a.scatter(err0[ss], yiyu_move[ss], s=2, alpha=.15, label="yiyu")
    xl = np.array([-40, 40]); a.plot(xl, xl, "k--", lw=1, label="理想 move")
    a.set_xlim(-40, 40); a.set_ylim(-40, 40)
    a.set_xlabel("理想 move = y − anchor (ft)"); a.set_ylabel("実際の move (ft)")
    a.set_title("move の向き(理想との一致)"); a.legend(markerscale=6)

    a = ax[1, 2]
    sc = a.scatter(df.rmse_anchor, df.d_our_minus_anchor, c=df.cand_disagree_std,
                   s=14, cmap="viridis")
    a.axhline(0, color="k", lw=1)
    plt.colorbar(sc, ax=a, label="候補不一致 std")
    a.set_xlabel("anchor 井別RMSE"); a.set_ylabel("我々 sg − anchor (ft)")
    a.set_title("劣化はどの井で起きるか")

    fig.suptitle("exp262 H3: 我々 sg_prop vs yiyu sg_prop 井別比較 (anchor=full249, 773井)",
                 fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "perwell_compare.png", dpi=120)
    print("saved", OUT / "perwell_compare.png")


if __name__ == "__main__":
    main()

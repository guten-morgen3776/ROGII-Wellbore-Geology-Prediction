"""
exp102 step1 — POS(=TVT+Z) 回帰の土台づくり + 「pos の方が滑らか/直線的」という前提の実証。

やること:
  1. exp075 の precomputed train table(`exp075_train_top50.parquet`, npz点順=CV厳密一致)を読む。
     列: well, id, target(=ΔTVT=TVT-last_known_tvt), last_known_tvt, + 50特徴。
  2. id から row_index を取り、各 well の horizontal_well.csv から Z を引く。
     - last_known_Z = PS点(=TVT_input が最後に既知の行)の Z。
     - dz_cum = Z_eval - last_known_Z  (= 既知の累積鉛直変位。eval点で完全に既知=リーク無し)。
  3. target_pos = target + dz_cum  (= ΔPOS = (TVT+Z)-(last_known_tvt+last_known_Z))。
     → これを `pos_data.npz`(npz点順, well/id/target/target_pos/dz_cum/last_known_*) に保存し run 側で再利用。
  4. ★前提の検証: eval zone 内で per-well に
        - TVT(=last_known_tvt+target) vs MD
        - pos(=TVT+Z)        vs MD
     の「直線からの残差 std(=非直線性)」と「2階差分 std(=ラフネス/曲率)」を比較。
     pos の方が小さければユーザ前提「pos の方が滑らか/直線的」を支持。図 + 集計を出力。

usage: EXP/exp008/.venv/bin/python EXP/exp102/build_pos_data.py
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PARQUET = os.path.join(ROOT, "EXP", "exp075", "exp075_train_top50.parquet")
TRAIN_DIR = os.path.join(ROOT, "input", "train")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    log("loading parquet (well/id/target/last_known_tvt) ...")
    tbl = pq.read_table(PARQUET, columns=["well", "id", "target", "last_known_tvt"])
    df = tbl.to_pandas()
    n = len(df)
    log(f"rows={n:,}")
    well = df["well"].to_numpy().astype(str)
    ids = df["id"].to_numpy().astype(str)
    target = df["target"].to_numpy(np.float64)               # = ΔTVT
    last_known_tvt = df["last_known_tvt"].to_numpy(np.float64)

    # row_index を id から取る: id = "{well}_{rowindex}"
    ridx = np.array([int(s.rsplit("_", 1)[1]) for s in ids], dtype=np.int64)

    # last_known_tvt が well 内で一定であることの確認(=PS点アンカー)
    g = pd.Series(last_known_tvt).groupby(well, sort=False)
    spread = (g.max() - g.min()).abs().max()
    log(f"last_known_tvt per-well spread max={spread:.6f} (expect 0 = constant anchor)")

    # 各 well の CSV から Z を引く
    uwells = pd.unique(well)
    log(f"reading Z from {len(uwells)} horizontal CSVs ...")
    Z = np.full(n, np.nan)
    lkZ = np.full(n, np.nan)          # last_known_Z (PS点の Z), well内一定
    MD = np.full(n, np.nan)
    # well -> 行位置(npz点順での連続塊とは限らないので boolean mask で対応)
    idx_by_well = {}
    for i, w in enumerate(well):
        idx_by_well.setdefault(w, []).append(i)
    miss = 0
    for k, w in enumerate(uwells):
        f = os.path.join(TRAIN_DIR, f"{w}__horizontal_well.csv")
        c = pd.read_csv(f, usecols=["MD", "Z", "TVT_input"])
        zc = c["Z"].to_numpy(np.float64)
        mdc = c["MD"].to_numpy(np.float64)
        tin = c["TVT_input"].to_numpy(np.float64)
        known = np.where(np.isfinite(tin))[0]
        ps = known.max()                      # PS点 = TVT_input が最後に既知の行
        lz = zc[ps]
        rows = idx_by_well[w]
        for i in rows:
            ri = ridx[i]
            Z[i] = zc[ri]; MD[i] = mdc[ri]; lkZ[i] = lz
        if not np.isfinite(zc).all():
            miss += 1
        if (k + 1) % 200 == 0:
            log(f"  {k+1}/{len(uwells)} wells")
    log(f"Z filled. wells_with_any_Z_nan={miss}, total_Z_nan={int(np.isnan(Z).sum())}")

    dz_cum = Z - lkZ                          # 既知の累積鉛直変位(eval点で既知=リーク無し)
    target_pos = target + dz_cum             # ΔPOS = ΔTVT + ΔZ
    tvt_eval = last_known_tvt + target        # 復元した真の TVT(eval)
    pos_eval = tvt_eval + Z                   # pos = TVT + Z = 構造高度(SE)相当

    out = os.path.join(HERE, "pos_data.npz")
    np.savez_compressed(out, well=well, id=ids, ridx=ridx, target=target,
                        target_pos=target_pos, dz_cum=dz_cum, Z=Z, MD=MD,
                        last_known_tvt=last_known_tvt, last_known_Z=lkZ)
    log(f"saved {out}")

    # ---- 前提検証: per-well eval zone での直線性/滑らかさ ----
    log("validating premise: per-well linearity & roughness (TVT vs pos) ...")

    def linres_std(y, x):
        """直線フィット残差の std(=非直線性の指標)。"""
        if len(y) < 5:
            return np.nan
        A = np.vstack([x - x.mean(), np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(np.std(y - A @ coef))

    def d2_std(y):
        """2階差分の std(=ラフネス/曲率の指標, MDは1ft等間隔)。"""
        if len(y) < 5:
            return np.nan
        return float(np.std(np.diff(y, 2)))

    rows = []
    for w in uwells:
        ii = np.array(idx_by_well[w])
        # eval zone は MD 昇順に並べ直す(id の row_index で整列)
        order = np.argsort(ridx[ii])
        jj = ii[order]
        md = MD[jj]; tvt = tvt_eval[jj]; pos = pos_eval[jj]; z = Z[jj]
        if len(jj) < 30:
            continue
        rows.append(dict(
            well=w, n=len(jj),
            tvt_linres=linres_std(tvt, md), pos_linres=linres_std(pos, md),
            tvt_d2=d2_std(tvt), pos_d2=d2_std(pos),
            tvt_range=float(np.ptp(tvt)), pos_range=float(np.ptp(pos)),
            z_range=float(np.ptp(z)),
            tvt_std=float(np.std(tvt)), pos_std=float(np.std(pos)),
        ))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "premise_stats.csv"), index=False)

    def summ(col):
        return f"median={R[col].median():.3f}  mean={R[col].mean():.3f}"

    log("\n=== 前提検証(eval zone, per-well, 773井) ===")
    log(f"非直線性=直線残差std [ft]:  TVT {summ('tvt_linres')}   |  POS {summ('pos_linres')}")
    log(f"ラフネス=2階差分std [ft]:    TVT {summ('tvt_d2')}      |  POS {summ('pos_d2')}")
    frac_lin = float((R["pos_linres"] < R["tvt_linres"]).mean())
    frac_d2 = float((R["pos_d2"] < R["tvt_d2"]).mean())
    log(f"POS の方が直線的(linres小)な井の割合 = {frac_lin*100:.1f}%")
    log(f"POS の方が滑らか(d2小)な井の割合     = {frac_d2*100:.1f}%")
    log(f"[参考] レンジ: TVT median={R['tvt_range'].median():.1f}ft  POS median={R['pos_range'].median():.1f}ft  Z median={R['z_range'].median():.1f}ft")

    # ---- 図 ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    # (a)(b)(c) 例示井: linres 改善が中央値付近の3井
    R2 = R.copy(); R2["improve"] = R2["tvt_linres"] - R2["pos_linres"]
    R2s = R2.sort_values("improve")
    picks = [R2s.iloc[len(R2s)//4]["well"], R2s.iloc[len(R2s)//2]["well"], R2s.iloc[3*len(R2s)//4]["well"]]
    for ax, w in zip(axes[0], picks):
        ii = np.array(idx_by_well[w]); order = np.argsort(ridx[ii]); jj = ii[order]
        md = MD[jj]
        ax2 = ax.twinx()
        l1, = ax.plot(md, tvt_eval[jj], color="#d62728", lw=1.2, label="TVT")
        l2, = ax2.plot(md, pos_eval[jj], color="#1f77b4", lw=1.2, label="POS=TVT+Z")
        ax.set_title(f"well {w[:8]} (n={len(jj)})", fontsize=10)
        ax.set_xlabel("MD [ft]"); ax.set_ylabel("TVT [ft]", color="#d62728")
        ax2.set_ylabel("POS [ft]", color="#1f77b4")
        ax.legend(handles=[l1, l2], fontsize=8, loc="best")
    # (d) linres 散布
    ax = axes[1, 0]
    ax.scatter(R["tvt_linres"], R["pos_linres"], s=8, alpha=0.4)
    m = max(R["tvt_linres"].quantile(0.98), R["pos_linres"].quantile(0.98))
    ax.plot([0, m], [0, m], "k--", lw=1)
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    ax.set_xlabel("TVT 直線残差std [ft]"); ax.set_ylabel("POS 直線残差std [ft]")
    ax.set_title(f"非直線性: 対角線下=POSが直線的\n({frac_lin*100:.0f}% の井で POS<TVT)", fontsize=10)
    # (e) d2 散布
    ax = axes[1, 1]
    ax.scatter(R["tvt_d2"], R["pos_d2"], s=8, alpha=0.4, color="#2ca02c")
    m = max(R["tvt_d2"].quantile(0.98), R["pos_d2"].quantile(0.98))
    ax.plot([0, m], [0, m], "k--", lw=1)
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    ax.set_xlabel("TVT 2階差分std [ft]"); ax.set_ylabel("POS 2階差分std [ft]")
    ax.set_title(f"ラフネス: 対角線下=POSが滑らか\n({frac_d2*100:.0f}% の井で POS<TVT)", fontsize=10)
    # (f) ヒストグラム(改善量)
    ax = axes[1, 2]
    ax.hist(R["tvt_linres"] - R["pos_linres"], bins=60, color="#9467bd", alpha=0.8)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("TVT_linres − POS_linres [ft]  (>0 = POSが直線的)")
    ax.set_ylabel("井数")
    ax.set_title(f"直線性の改善分布\nmedian={float((R['tvt_linres']-R['pos_linres']).median()):+.3f}ft", fontsize=10)
    fig.suptitle("exp102 前提検証: POS(=TVT+Z) は eval zone で TVT より滑らか/直線的か", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(HERE, "fig_premise.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    log(f"saved {p} / premise_stats.csv")


if __name__ == "__main__":
    main()

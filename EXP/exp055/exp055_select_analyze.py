"""
exp055(続) — 方向考慮の近傍選択 sweep の解析 + honest typewell-group holdout + 機序検証

入力: exp055_select_results.pkl (exp055_select.py --mode sweep)
出力: exp055_select_report.txt + fig5..fig8(日本語 japanize)
実行: EXP/exp008/.venv/bin/python EXP/exp055/exp055_select_analyze.py

問い:
  (1) 距離+方向(ベクトル和)で近傍を選ぶと全773 pooled RMSE は baseline(距離のみ K=4=10.6414)を超えるか
  (2) honest holdout(typewell群で λ を学習→別群で評価)で baseline を**頑健に**超えるか(非転移の罠回避)
  (3) 機序: 選択は実際に R(外挿度)を下げるか / per-well で ΔR<0 は ΔRMSE<0 を生むか(=ユーザー仮説の実証)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent
OUT = []
def say(s=""):
    print(s); OUT.append(str(s))


def pooled(rmse, n, mask=None):
    r = rmse if mask is None else rmse[mask]
    nn = n if mask is None else n[mask]
    return float(np.sqrt(np.sum(r ** 2 * nn) / nn.sum())) if nn.sum() else float("nan")


def main():
    blob = pd.read_pickle(HERE / "exp055_select_results.pkl")
    CONFIGS = blob["configs"]; R = blob["results"]
    ids = [c["id"] for c in CONFIGS]
    base = R["distance"]
    wid = base.index
    n = base["n"].values
    base_pool = pooled(base["rmse"].values, n)

    say("=" * 96)
    say("exp055(続) — 方向考慮の近傍選択(距離つき外挿度 J=D̄(1+λR) 最小化)")
    say(f"wells={len(base)}  eval_points={int(n.sum())}  baseline(distance K=4) pooled={base_pool:.4f}"
        f"  {'✓10.6414再現' if abs(base_pool-10.6414)<0.02 else '✗ harnessズレ'}")
    say("=" * 96)

    # ---- (1) 全配置 pooled + Δ + 機序量 ----
    say("\n【1】全773 pooled RMSE(baseline比)・達成 meanR(外挿度)・meanDbar(平均距離)")
    say("  ★pooled(RMSE=尾敏感) vs medΔ(井別中央ΔRMSE) の乖離に注目: 方向選択は典型井を助けても尾で負ける")
    say(f"  {'config':16} {'pooled':>9} {'Δbase':>8} {'medΔ':>8} {'meanR':>7} {'meanDbar':>9} {'wins/773':>9}")
    table = {}
    for cid in ids:
        d = R[cid]; nn = d["n"].values
        p = pooled(d["rmse"].values, nn)
        mr = float((d["R"].values * nn).sum() / nn.sum())
        mdb = float((d["Dbar"].values * nn).sum() / nn.sum())
        medd = float(np.median(d["rmse"].values - base["rmse"].values))
        wins = int(np.sum(d["rmse"].values < base["rmse"].values))
        table[cid] = p
        say(f"  {cid:16} {p:>9.4f} {p-base_pool:>+8.4f} {medd:>+8.4f} {mr:>7.3f} {mdb:>9.0f} {wins:>5}/773")
    best_cid = min((c for c in ids if c != "distance"), key=lambda c: table[c])
    say(f"  → 全データ最良(非distance, leaky上限) = {best_cid}: {table[best_cid]:.4f} "
        f"(Δ={table[best_cid]-base_pool:+.4f})")
    # 機序/図に使う「実際に選択を動かす」最良配置(λ=0/distance を除く=meanRがbaseと異なる)
    def changed(cid):
        return float((R[cid]['R'].values * R[cid]['n'].values).sum() / R[cid]['n'].values.sum()) \
            < float((base['R'].values * base['n'].values).sum() / base['n'].values.sum()) - 1e-4
    active = [c for c in ids if c != "distance" and changed(c)]
    best_active = min(active, key=lambda c: table[c]) if active else best_cid
    say(f"  → 選択を実際に動かす最良(機序検証用) = {best_active}: {table[best_active]:.4f} "
        f"(Δ={table[best_active]-base_pool:+.4f}, wins={int(np.sum(R[best_active]['rmse'].values<base['rmse'].values))}/773 "
        f"=典型井は助かるが pooled は悪化)")

    # ---- (2) honest typewell-group holdout ----
    say("\n【2】honest holdout: typewell群を2分割 → train群で最良λ(config)選択 → test群で評価")
    grp = base["tw_group"].values
    gids = sorted(set(grp[~pd.isna(grp)].tolist()))
    A = set(gids[::2]); B = set(gids[1::2])
    mA = base["tw_group"].isin(A).values; mB = base["tw_group"].isin(B).values
    dir_ids = [c for c in ids if c != "distance"]
    dir_M12 = [c for c in dir_ids if c.startswith("dir_M12")]

    def holdout(train_m, test_m, pool_ids, name):
        # train で pool_ids の最良(test非参照)
        tr = {c: pooled(R[c]["rmse"].values, n, train_m) for c in pool_ids}
        pick = min(pool_ids, key=lambda c: tr[c])
        te_pick = pooled(R[pick]["rmse"].values, n, test_m)
        te_base = pooled(base["rmse"].values, n, test_m)
        say(f"  [{name}] train最良={pick}(train {tr[pick]:.4f}) → "
            f"test {te_pick:.4f}  vs base test {te_base:.4f}  Δ={te_pick-te_base:+.4f} "
            f"{'✓改善' if te_pick<te_base-1e-6 else '✗非改善'}")
        return te_pick - te_base

    say(" — 候補プール = dir_M12 λグリッド —")
    d1 = holdout(mA, mB, dir_M12, "A→B")
    d2 = holdout(mB, mA, dir_M12, "B→A")
    say(" — 候補プール = 全dir(M12+M20+λ) —")
    d3 = holdout(mA, mB, dir_ids, "A→B")
    d4 = holdout(mB, mA, dir_ids, "B→A")
    say(f"  ★honest 平均Δ(dir_M12)= {(d1+d2)/2:+.4f}  (全dir)= {(d3+d4)/2:+.4f}  "
        f"{'→ 頑健に改善' if max(d1,d2,d3,d4)<0 else '→ baseline(距離のみ)を超えない'}")

    # ---- (3) 機序: ΔR ↔ ΔRMSE(ユーザー仮説: 外挿度↓→誤差↓ か) ----
    say(f"\n【3】機序検証: 選択は R(外挿度)を下げるか / 下げると ΔRMSE は減るか(=仮説の実証)")
    say("  正なら『R下げ=誤差減』=仮説支持 / 負なら『R下げ=誤差増(距離の犠牲が勝つ)』=反証")
    for cid in [best_active, "sector"]:
        if cid not in R:
            continue
        d = R[cid]
        dR = d["R"].values - base["R"].values
        dRMSE = d["rmse"].values - base["rmse"].values
        dDb = d["Dbar"].values - base["Dbar"].values
        moved = dR < -0.02
        cc = np.corrcoef(dR, dRMSE)[0, 1] if np.std(dR) > 0 else float("nan")
        say(f"  ── {cid} ──")
        say(f"    R: base平均={base['R'].mean():.3f} → {d['R'].mean():.3f}"
            f"(下げた井={int(np.sum(dR<-1e-6))}/773, 中央ΔR={np.median(dR):+.3f}); "
            f"Dbar犠牲 中央+{np.median(dDb):.0f}ft")
        say(f"    ★corr(ΔR,ΔRMSE)={cc:+.3f}  / 井別 中央ΔRMSE={np.median(dRMSE):+.3f} "
            f"平均ΔRMSE={dRMSE.mean():+.3f}")
        if moved.sum():
            say(f"    R を実際に下げた {int(moved.sum())} 井: ΔRMSE 中央={np.median(dRMSE[moved]):+.3f} "
                f"平均={dRMSE[moved].mean():+.3f}  改善した井={int(np.sum(dRMSE[moved]<0))}/{int(moved.sum())}")
    # 図には best_active を使う
    da = R[best_active]
    dR_a = da["R"].values - base["R"].values
    dRMSE_a = da["rmse"].values - base["rmse"].values
    _figs(CONFIGS, R, base, n, base_pool, table, best_active, dR_a, dRMSE_a)
    (HERE / "exp055_select_report.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\n[done] exp055_select_report.txt + fig5..fig8")


def _figs(CONFIGS, R, base, n, base_pool, table, best_cid, dR, dRMSE):
    def lam_of(cid): return float(cid.split("_l")[1]) if "_l" in cid else np.nan
    M12 = sorted([c["id"] for c in CONFIGS if c["id"].startswith("dir_M12")], key=lam_of)
    M20 = sorted([c["id"] for c in CONFIGS if c["id"].startswith("dir_M20")], key=lam_of)

    # fig5: pooled RMSE vs λ
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(base_pool, color="k", ls="--", label=f"baseline 距離K=4 ({base_pool:.3f})")
    if M12:
        ax.plot([lam_of(c) for c in M12], [table[c] for c in M12], "o-", color="tab:green",
                label="dir M=12")
    if M20:
        ax.plot([lam_of(c) for c in M20], [table[c] for c in M20], "s-", color="tab:orange",
                label="dir M=20")
    if "sector" in table:
        ax.scatter([0], [table["sector"]], marker="*", s=160, color="tab:red", zorder=5,
                   label=f"sector ({table['sector']:.3f})")
    ax.set(xlabel="λ(距離つき外挿度 J=D̄(1+λR) の方向ペナルティ)", ylabel="全773 pooled RMSE (ft)",
           title="exp055-select: 方向考慮の近傍選択 vs baseline")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig5_rmse_vs_lambda.png", dpi=120); plt.close(fig)

    # fig6: meanR(外挿度) と pooled RMSE を λ で twin軸(機序: R下がるがRMSE上がる)
    fig, ax = plt.subplots(figsize=(8, 5))
    if M12:
        lams = [lam_of(c) for c in M12]
        mrs = [float((R[c]["R"].values * n).sum() / n.sum()) for c in M12]
        rms = [table[c] for c in M12]
        ax.plot(lams, mrs, "o-", color="tab:blue", label="達成 meanR(外挿度)")
        ax.set(xlabel="λ", ylabel="meanR(外挿度=ベクトル和)", title="exp055-select 機序: R は下がるが…")
        ax.legend(loc="upper right"); ax.grid(alpha=.3)
        ax2 = ax.twinx()
        ax2.plot(lams, rms, "s--", color="tab:red", label="pooled RMSE")
        ax2.axhline(base_pool, color="k", ls=":", lw=1)
        ax2.set_ylabel("pooled RMSE (ft)", color="tab:red")
        ax2.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(HERE / "fig6_mechanism_R_vs_rmse.png", dpi=120); plt.close(fig)

    # fig7: per-well ΔR vs ΔRMSE(ユーザー仮説の action-level 実証)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(dR, dRMSE, s=10, alpha=.35, color="tab:purple")
    ax.axhline(0, color="k", lw=.8); ax.axvline(0, color="k", lw=.8)
    cc = np.corrcoef(dR, dRMSE)[0, 1]
    ax.set(xlabel=f"ΔR = R({best_cid}) − R(base)  (<0 = 外挿度を下げた)",
           ylabel="ΔRMSE = rmse(dir) − rmse(base)  (<0 = 改善)",
           title=f"exp055-select: 外挿度を下げると誤差は減るか\ncorr(ΔR,ΔRMSE)={cc:+.2f}"
                 f"（左下象限に集まれば仮説支持）")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig7_dR_vs_dRMSE.png", dpi=120); plt.close(fig)

    # fig8: 達成meanR vs pooled RMSE 全配置(囲うほど良いのか=散布)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in [cc["id"] for cc in CONFIGS]:
        nn = R[c]["n"].values
        mr = float((R[c]["R"].values * nn).sum() / nn.sum())
        col = "k" if c == "distance" else ("tab:red" if c == "sector" else "tab:green")
        ax.scatter(mr, table[c], s=70, color=col)
        ax.annotate(c.replace("dir_", ""), (mr, table[c]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(base_pool, color="k", ls="--", lw=1)
    ax.set(xlabel="達成 meanR(外挿度. 左=囲う/内挿寄り)", ylabel="全773 pooled RMSE (ft)",
           title="exp055-select: 外挿度を下げた配置ほど RMSE は良いか")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig8_R_vs_pooled.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()

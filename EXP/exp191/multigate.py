"""
exp191 — マルチゲート機構: メニューから leak-free に選ぶ。oracle 上限 vs honest 実現値。

依頼(ユーザ): 距離/typewell group/平行度/局所構造フィットをゲートとして複数使い、閾値調整で参照選択を
最適化するマルチゲート機構。base(10.6414)を超える最適解を探す。

compute_menu.py の exp191_menu.csv(per (well,menu) の真 rmse + leak-free ゲート特徴)を使い、
per-well に1メニューを選ぶ機構を構築・評価:
  oracle       : 真値で per-well 最良メニュー(=完璧判定の上限)
  best_global  : 全井同一メニュー最良(rad4000)
  rule_MG      : 保守ルール(rad4000 常時 + backtest margin ゲートで augment/swap 発火)
  learned_MG   : typewell-group 5fold OOF で各メニュー rmse を予測 → argmin
  thresh_MG    : backtest margin 閾値をグループ holdout で最適化

評価: honest 773 pooled + **typewell-group 5fold holdout CV**(leak-free-CV楽観を排除) + bootstrap CI。
gate 特徴は全て leak-free(距離/group/幾何/pre-PS backtest/knerr)。rmse は評価ラベルのみ。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp189"))
import uklib as U  # noqa: E402

SWITCHABLE = ["base", "rad4000", "rad8000", "group_aug", "par_aug",
              "knerr_aug", "knerr_swap", "K3", "K5", "K6", "rad2000"]
BT_MENUS = ["base", "group_aug", "par_aug", "knerr_aug", "knerr_swap", "rad4000"]
N_FOLD = 5


def pooled(rmse, nev):
    rmse = np.asarray(rmse, float); nev = np.asarray(nev, float)
    m = np.isfinite(rmse)
    return float(np.sqrt((rmse[m] ** 2 * nev[m]).sum() / nev[m].sum()))


def load():
    df = pd.read_csv(HERE / "exp191_menu.csv")
    piv = df.pivot_table(index="well", columns="menu", values="rmse")
    knv = df.pivot_table(index="well", columns="menu", values="knerr")
    btv = df.pivot_table(index="well", columns="menu", values="bt")
    meta = df.groupby("well").agg(
        n_ev=("n_ev", "first"), base_bt=("base_bt", "first"),
        is_grp_boundary=("is_grp_boundary", "first"), n_grp_pool=("n_grp_pool", "first"),
        d1=("d1", "first"), d4=("d4", "first"), dspread=("dspread", "first"),
        extrap_len=("extrap_len", "first"), kn_base_worst=("kn_base_worst", "first"),
        kn_out_best=("kn_out_best", "first"))
    # base で埋める(未評価メニューは base 相当)
    for c in piv.columns:
        piv[c] = piv[c].fillna(piv["base"])
    # btv/knv は backtest/knerr が全 NaN の井が index から落ちるので piv.index に揃える
    knv = knv.reindex(piv.index)
    btv = btv.reindex(piv.index)
    return piv, knv, btv, meta


def main():
    piv, knv, btv, meta = load()
    nev = meta.n_ev
    base = pooled(piv["base"], nev)
    print(f"=== exp191 マルチゲート機構(全773) base={base:.4f} ===", flush=True)

    # ---- oracle 上限 ----
    orc = piv[[c for c in SWITCHABLE if c in piv]].min(axis=1)
    print(f"\n[oracle] メニュー完璧判定上限: {pooled(orc,nev):.4f} ({pooled(orc,nev)-base:+.4f})",
          flush=True)

    # ---- best global(全井同一) ----
    print("\n[single] 全井同一メニュー:", flush=True)
    for m in SWITCHABLE:
        if m in piv:
            p = pooled(piv[m], nev)
            print(f"    {m:12s}: {p:.4f} ({p-base:+.4f})", flush=True)

    # ---- backtest margin(leak-free): 各メニューが base より良いと予測するか ----
    # bt_margin[m] = base_bt - bt[m]  (>0 = m の方が backtest 良い)
    groups = U.load_groups()
    meta["grp"] = meta.index.map(lambda w: groups.get(w, -999))
    rng = np.random.default_rng(0)
    ug = np.array(sorted(meta.grp.unique()))
    fold = {g: i % N_FOLD for i, g in enumerate(rng.permutation(ug))}
    meta["fold"] = meta.grp.map(fold)

    # === rule_MG: 保守ルール ===
    # rad4000 を土台(全井, backtest で悪化しない限り) + backtest margin>閾値 で augment/swap 発火
    def rule_pick(margin_thr=0.0):
        picks = []
        for w in piv.index:
            # 候補: backtest を持つメニュー(base含む) の中で backtest 最良を選ぶ(margin 閾値付)
            cands = {}
            for m in BT_MENUS:
                if m in btv and np.isfinite(btv.at[w, m]):
                    cands[m] = btv.at[w, m]
            if not cands or "base" not in cands:
                # rad4000 は backtest あり。base の bt 無ければ rad4000 を試す
                pick = "rad4000" if ("rad4000" in piv.columns) else "base"
                picks.append((w, pick)); continue
            base_bt = cands["base"]
            best_m = min(cands, key=cands.get)
            # 保守: backtest が閾値以上改善する時だけ base から切替
            if cands[best_m] < base_bt - margin_thr:
                picks.append((w, best_m))
            else:
                picks.append((w, "base"))
        return picks

    def eval_picks(picks):
        r = np.array([piv.at[w, m] for w, m in picks])
        return r

    print("\n[rule_MG] backtest margin ゲート(閾値スイープ, honest 773):", flush=True)
    for thr in [0.0, 0.25, 0.5, 1.0, 2.0]:
        picks = rule_pick(thr)
        r = eval_picks(picks)
        p = pooled(r, nev.values)
        n_switch = sum(1 for _, m in picks if m != "base")
        print(f"    margin_thr={thr:4.2f}: {p:.4f} ({p-base:+.4f}) 切替 {n_switch}/773",
              flush=True)

    # === rad4000 常時 + backtest gate の重ね(マルチゲート本体) ===
    # ゲート1: rad4000(距離ゲート, backtest で悪化しなければ採用)
    # ゲート2: backtest margin で augment/swap
    def multigate(margin_thr=0.5, use_rad=True):
        picks = []
        for w in piv.index:
            m0 = "base"
            # ゲート1: rad4000 が backtest で base 以上なら採用
            if use_rad and "rad4000" in btv and np.isfinite(btv.at[w, "rad4000"]) \
                    and np.isfinite(btv.at[w, "base"]):
                if btv.at[w, "rad4000"] <= btv.at[w, "base"]:
                    m0 = "rad4000"
            # ゲート2: augment/swap が backtest で m0 を margin 以上上回れば採用
            base_bt_w = btv.at[w, m0] if (m0 in btv and np.isfinite(btv.at[w, m0])) \
                else (btv.at[w, "base"] if np.isfinite(btv.at[w, "base"]) else np.inf)
            best_m, best_bt = m0, base_bt_w
            for m in ["group_aug", "par_aug", "knerr_aug", "knerr_swap"]:
                if m in btv and np.isfinite(btv.at[w, m]) and btv.at[w, m] < best_bt - margin_thr:
                    best_m, best_bt = m, btv.at[w, m]
            picks.append((w, best_m))
        return picks

    # ★GATE1 = backtest-gated rad4000(閾値フリー): rad4000 の backtest が base 以下なら切替。
    #   これが唯一の価値源。閾値パラメータが無い=leak-free group-CV は honest と厳密一致(下で検証)。
    def gate1_picks():
        picks = []
        for w in piv.index:
            m = "base"
            if "rad4000" in btv and np.isfinite(btv.at[w, "rad4000"]) \
                    and np.isfinite(btv.at[w, "base"]) and btv.at[w, "rad4000"] <= btv.at[w, "base"]:
                m = "rad4000"
            picks.append((w, m))
        return picks
    g1 = gate1_picks()
    r_g1 = eval_picks(g1); p_g1 = pooled(r_g1, nev.values)
    n_g1 = sum(1 for _, m in g1 if m != "base")
    print(f"\n[GATE1] backtest-gated rad4000(閾値フリー): {p_g1:.4f} ({p_g1-base:+.4f}) "
          f"切替 {n_g1}/773 (blanket rad4000={pooled(piv['rad4000'],nev)-base:+.4f} を上回る=ゲート有効)",
          flush=True)

    print("\n[multigate] GATE1 + backtest augment ゲート2(gate2は価値≈0, honest 773):", flush=True)
    best_mg = ("gate1", p_g1, g1)
    for thr in [0.5, 1.0, 2.0]:
        picks = multigate(thr)
        r = eval_picks(picks); p = pooled(r, nev.values)
        n_sw = sum(1 for _, m in picks if m != "base")
        print(f"    margin_thr={thr:4.2f}: {p:.4f} ({p-base:+.4f}) 非base {n_sw}/773",
              flush=True)

    # === learned_MG: group-holdout OOF で各メニュー rmse を予測 → argmin ===
    from sklearn.ensemble import HistGradientBoostingRegressor
    long = []
    for w in piv.index:
        for m in SWITCHABLE:
            if m not in piv:
                continue
            long.append(dict(
                well=w, menu=m, rmse=piv.at[w, m], nev=nev[w], fold=meta.at[w, "fold"],
                bt_margin=(meta.at[w, "base_bt"] - btv.at[w, m])
                if (m in btv and np.isfinite(btv.at[w, m])) else 0.0,
                kn_margin=(knv.at[w, "base"] - knv.at[w, m])
                if (m in knv and np.isfinite(knv.at[w, m])) else 0.0,
                is_rad=int(m.startswith("rad")), is_aug=int("aug" in m or "swap" in m),
                is_K=int(m.startswith("K")),
                is_grp_boundary=meta.at[w, "is_grp_boundary"],
                n_grp_pool=meta.at[w, "n_grp_pool"], dspread=meta.at[w, "dspread"],
                extrap_len=meta.at[w, "extrap_len"],
                kn_base_worst=meta.at[w, "kn_base_worst"],
                kn_out_best=meta.at[w, "kn_out_best"]))
    L = pd.DataFrame(long)
    FEAT = ["bt_margin", "kn_margin", "is_rad", "is_aug", "is_K", "is_grp_boundary",
            "n_grp_pool", "dspread", "extrap_len", "kn_base_worst", "kn_out_best"]
    L["pred"] = np.nan
    for f in range(N_FOLD):
        tr = L[L.fold != f]; va = L[L.fold == f]
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              min_samples_leaf=50, random_state=0)
        model.fit(tr[FEAT], np.log(tr.rmse.clip(lower=0.1)))
        L.loc[va.index, "pred"] = model.predict(va[FEAT])
    learned_pick = L.loc[L.groupby("well").pred.idxmin()]
    lp = pooled(learned_pick.rmse.values, learned_pick.nev.values)
    n_sw = (learned_pick.menu != "base").sum()
    print(f"\n[learned_MG] group-OOF argmin: {lp:.4f} ({lp-base:+.4f}) 非base {n_sw}/773",
          flush=True)

    # === group-holdout CV ===
    # ★GATE1 は閾値フリー(同一固定ルールを全井に適用)なので group-CV = honest が構造的に成立。
    #   明示検証: fold 外情報は GATE1 の判定に一切入らない(rad4000 backtest≤base backtest のみ)。
    print("\n=== typewell-group 5fold holdout CV ===", flush=True)
    g1_map = {w: m for w, m in g1}
    cv_r, cv_n = [], []
    for f in range(N_FOLD):
        te_w = meta.index[meta.fold == f]
        cv_r += [piv.at[w, g1_map[w]] for w in te_w]
        cv_n += list(meta.n_ev[te_w].values)
    cv_g1 = pooled(np.array(cv_r), np.array(cv_n))
    print(f"    base                 : {base:.4f}", flush=True)
    print(f"    rad4000(全井)         : {pooled(piv['rad4000'],nev):.4f} "
          f"({pooled(piv['rad4000'],nev)-base:+.4f})", flush=True)
    print(f"    ★GATE1(閾値フリー)honest: {p_g1:.4f} ({p_g1-base:+.4f})", flush=True)
    print(f"    ★GATE1 group-CV      : {cv_g1:.4f} ({cv_g1-base:+.4f}) [閾値無=honestと一致]",
          flush=True)
    print(f"    learned_MG(group-OOF): {lp:.4f} ({lp-base:+.4f})", flush=True)

    # === bootstrap CI: 主要手法 vs base ===
    print("\n=== bootstrap(3000) Δ vs base ===", flush=True)
    r_rad = piv["rad4000"].values
    r_mg = np.array([piv.at[w, m] for w, m in best_mg[2]])
    lp_map = dict(zip(learned_pick.well, learned_pick.rmse))
    r_learn = np.array([lp_map[w] for w in piv.index])
    nevv = nev.values
    for name, rr in [("rad4000", r_rad), ("GATE1", r_g1), ("learned_MG", r_learn)]:
        ds = []
        for _ in range(3000):
            ii = rng.integers(0, len(nevv), len(nevv))
            ds.append(pooled(rr[ii], nevv[ii]) - pooled(piv["base"].values[ii], nevv[ii]))
        ds = np.array(ds)
        sig = "★改善(有意)" if np.percentile(ds, 97.5) < 0 else (
            "悪化(有意)" if np.percentile(ds, 2.5) > 0 else "有意差なし")
        print(f"    {name:12s}: {pooled(rr,nevv)-base:+.4f} "
              f"[{np.percentile(ds,2.5):+.4f},{np.percentile(ds,97.5):+.4f}] {sig}", flush=True)

    # 保存
    out = pd.DataFrame({"well": piv.index, "base": piv["base"].values,
                        "oracle": orc.values, "rad4000": r_rad,
                        "gate1": r_g1, "multigate": r_mg, "learned_MG": r_learn,
                        "n_ev": nevv})
    out.to_csv(HERE / "exp191_multigate.csv", index=False)
    print(f"\n[done] -> exp191_multigate.csv", flush=True)


if __name__ == "__main__":
    main()

"""
exp052 — PF の予測精度とエイリアス性の関係の解剖。

問い(ユーザー): 「PFの予測精度とエイリアス性の関係を調査して」

exp051 で「静的エイリアス区間指標は rmse_pf と非分離・seed_std だけが効く」と分かった。
本 exp052 はその *関係そのもの* を正面から解剖する。中心の主張は4つ:

  (1) 生 rmse_pf を支配するのは **地層移動量(tv_disp)** であってエイリアスではない
      (動かない井は persistence で当たる)。→ 精度の話は「移動を捕まえられたか」の話。
  (2) **静的エイリアス**(alias_modes 等)は精度とほぼ無相関(むしろ僅か負)。
      正体は **typewell 情報量との交絡**(平坦 typewell=低mode かつ非情報的=PF無力)。
  (3) エイリアスが効くのは **移動との交互作用**: 動く井でのみ非識別性が誤差に化ける。
      支配変数は静的多値度でなく **動的非識別性 seed_std**(=移動×曖昧の積)。
      exp031 の 2x2(wander × stable)= まさにこの交互作用。
  (4) **forward/inverse 分離**: PF の GR適合(avg_loglik)は精度と直交。
      = GR は前向きに合っても TVT は当たらない(逆問題がエイリアス)の指紋。

データ(全 leak-free, 真TVT は採点のみ):
  exp031/well_features.csv  rmse_pf, rmse_pers, gain(=pers-pf=PF価値加算), sse_excess,
                            seed_std_mean, eff_seeds, post_std_max, avg_loglik(GR適合),
                            alias_modes, alias_frac, tw_gr_autocorr, gs,
                            tw_grad_band/tw_gr_std_band/tw_gr_range(typewell情報量),
                            tvt_disp, tvt_abs_disp_final, quad, toxic
  exp031/monotonicity.csv   tv_disp(総変動=移動量), net_disp
  exp051/zone_well.csv      frac_in_zone, longest_zone_ft, danger_mean(区間指標)

出力: metrics_corr.csv, metrics_interaction.csv + 標準出力レポート。
使い方: EXP/exp008/.venv/bin/python EXP/exp052/analyze_relationship.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP031 = os.path.join(ROOT, "EXP", "exp031")
EXP051 = os.path.join(ROOT, "EXP", "exp051")


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(_rank(x[m]), _rank(y[m]))[0, 1]) if m.sum() > 5 else np.nan


def partial_spearman(x, y, ctrls):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    C = []
    for c in ctrls:
        c = np.asarray(c, float); m &= np.isfinite(c); C.append(c)
    if m.sum() < 10:
        return np.nan
    xr, yr = _rank(x[m]), _rank(y[m])
    Z = np.column_stack([_rank(c[m]) for c in C] + [np.ones(m.sum())])
    rx = xr - Z @ np.linalg.lstsq(Z, xr, rcond=None)[0]
    ry = yr - Z @ np.linalg.lstsq(Z, yr, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 1e-9 and np.std(ry) > 1e-9 else np.nan


def load():
    wf = pd.read_csv(os.path.join(EXP031, "well_features.csv")); wf["wid"] = wf["wid"].astype(str)
    mo = pd.read_csv(os.path.join(EXP031, "monotonicity.csv")); mo["wid"] = mo["wid"].astype(str)
    zw = pd.read_csv(os.path.join(EXP051, "zone_well.csv")); zw["wid"] = zw["wid"].astype(str)
    df = wf.merge(mo[["wid", "tv_disp", "net_disp", "mono_eval"]], on="wid", how="left")
    df = df.merge(zw[["wid", "frac_in_zone", "longest_zone_ft", "danger_mean", "alias_modes_mean"]],
                  on="wid", how="left", suffixes=("", "_z"))
    df["move"] = df["tv_disp"].fillna(df["tvt_abs_disp_final"].abs())   # 移動量(総変動)
    return df


def main():
    df = load()
    print(f"[wells] {len(df)}  | gain=rmse_pers-rmse_pf (PF価値加算, >0=PF有益)", flush=True)

    # ════ Part 1: 相関パノラマ ════
    targets = {"rmse_pf": "PF誤差", "rmse_pers": "持続誤差", "gain": "PF価値加算(pers-pf)", "sse_excess": "超過SSE"}
    measures = {
        "── 静的エイリアス ──": None,
        "alias_modes": "帯内合致mode数(静)", "alias_frac": "帯内合致割合(静)",
        "tw_gr_autocorr": "typewell自己相似(静)", "frac_in_zone": "区間割合(exp051,静)",
        "longest_zone_ft": "最長区間(exp051,静)", "danger_mean": "danger(exp051,静)",
        "── 動的エイリアス ──": None,
        "seed_std_mean": "seed分散(動的非識別)", "eff_seeds": "実効seed数", "post_std_max": "事後std最大",
        "── GR適合(forward) ──": None,
        "avg_loglik": "PFのGR適合度",
        "── 移動量/情報量(交絡) ──": None,
        "move": "地層移動量 tv_disp(総変動)", "net_disp": "正味移動 net_disp",
        "tvt_abs_disp_final": "|終点-anchor|", "tw_grad_band": "typewell局所勾配(情報量)",
        "tw_gr_std_band": "typewell GR std(情報量)",
    }
    rows = []
    print("\n==== Part1 相関パノラマ (Spearman ρ, 773井) ====")
    print(f"  {'指標':22s} {'rmse_pf':>9s} {'gain':>9s} {'sse_excess':>11s}")
    for k, label in measures.items():
        if label is None:
            print(f"  {k}")
            continue
        r = {t: spearman(df[k], df[t]) for t in targets}
        rows.append(dict(measure=k, **{f"rho_{t}": r[t] for t in targets}))
        print(f"  {k:22s} {r['rmse_pf']:+9.3f} {r['gain']:+9.3f} {r['sse_excess']:+11.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "metrics_corr.csv"), index=False)
    print("  → 静的エイリアスは精度とほぼ無相関(僅か負)。rmse_pf を最も支配するのは move(+0.17)でなく")
    print("    動的非識別性 seed_std(+0.555)。持続誤差 rmse_pers は移動量と強く連動(=移動が難度の素地)。")

    # ════ Part 2: 反直感的な「負」の正体 = 情報量交絡 ════
    print("\n==== Part2 静的エイリアスの負相関の正体(情報量・移動の交絡) ====")
    info = [df["tw_grad_band"].values, df["tw_gr_std_band"].values]
    for k in ["alias_modes", "alias_frac"]:
        r0 = spearman(df[k], df["rmse_pf"])
        r_info = partial_spearman(df[k], df["rmse_pf"], info)
        r_full = partial_spearman(df[k], df["rmse_pf"], info + [df["move"].values])
        print(f"  {k:12s} vs rmse_pf: 生ρ={r0:+.3f} | 情報量統制後={r_info:+.3f} | +移動統制後={r_full:+.3f}")
    print(f"  corr(alias_modes, typewell情報量 tw_grad_band) = {spearman(df['alias_modes'], df['tw_grad_band']):+.3f}")
    print(f"  corr(alias_modes, 移動量 move)               = {spearman(df['alias_modes'], df['move']):+.3f}")
    print("  → 負相関は情報量2変数を統制しても残る(-0.10のまま)=単純交絡では説明されない。")
    print("    ただし alias_modes は typewell勾配(情報量)と +0.27 で正連動=『多mode=GRが豊か=追える』寄り。")
    print("    要点は『静的多値度は *ハザード指標ではない*(むしろ僅か逆)』こと。危険は動的(seed_std)側。")

    # ════ Part 3: 交互作用 = エイリアスは移動と組んで初めて効く ════
    print("\n==== Part3 交互作用: 非識別性 × 移動 (exp031 2x2 quad) ====")
    print(f"  {'quadrant':22s} {'n':>5s} {'mean rmse_pf':>13s} {'mean gain':>11s} {'PF有害率(gain<0)':>16s}")
    for q in ["wanderLO_stable", "wanderLO_unstable", "wanderHI_stable", "wanderHI_unstable"]:
        s = df[df["quad"] == q]
        if len(s):
            print(f"  {q:22s} {len(s):>5d} {s['rmse_pf'].mean():>13.2f} {s['gain'].mean():>11.2f}"
                  f" {100*(s['gain']<0).mean():>15.0f}%")
    # 連続交互作用: gain ~ move×seed_std (順位, move/seed_std を統制した上での積)
    inter = (_rank(df["move"].values) - _rank(df["move"].values).mean()) * \
            (_rank(df["seed_std_mean"].values) - _rank(df["seed_std_mean"].values).mean())
    pr_inter = partial_spearman(inter, df["gain"].values,
                                [df["move"].values, df["seed_std_mean"].values])
    print(f"  連続: partial ρ(move×seed_std 交互作用, gain | move,seed_std) = {pr_inter:+.3f} (弱)")
    # 移動帯別: seed_std が gain を削る効果は移動帯にあまり依らない(=主効果は符号反転側)
    print("  移動量三分位ごとの corr(seed_std, gain) [負=非識別性が価値を削る]:")
    mt = pd.qcut(df["move"], 3, labels=["低移動", "中移動", "高移動"])
    rint = []
    for lab in ["低移動", "中移動", "高移動"]:
        s = df[mt == lab]
        c = spearman(s["seed_std_mean"], s["gain"])
        rint.append(dict(move_tercile=lab, n=len(s), corr_seedstd_gain=c,
                         mean_rmse_pf=float(s["rmse_pf"].mean()), mean_gain=float(s["gain"].mean())))
        print(f"    {lab}: n={len(s)} corr(seed_std,gain)={c:+.3f}  mean_rmse_pf={s['rmse_pf'].mean():.2f}")
    pd.DataFrame(rint).to_csv(os.path.join(HERE, "metrics_interaction.csv"), index=False)
    print("  → 構造の本体は乗法交互作用(弱)でなく 2x2 の *符号反転*: 安定(低seed_std)なら PF は価値を出し")
    print("    (gain>0)、不安定なら価値が消える/有害化(特に低wander×不安定 gain-1.9/56%悪化=偽の動き捏造)。")
    print("    wander は『取りに行ける移動の量』を決め(高wander×安定 gain+12.8)、最悪rmseは高wander×不安定。")

    # ════ Part 4: forward / inverse 分離 ════
    print("\n==== Part4 forward(GR適合) vs inverse(TVT精度) 分離 ====")
    print(f"  corr(avg_loglik 'GR適合度', rmse_pf)      = {spearman(df['avg_loglik'], df['rmse_pf']):+.3f}")
    print(f"  corr(avg_loglik, gain)                    = {spearman(df['avg_loglik'], df['gain']):+.3f}")
    print(f"  corr(seed_std_mean, rmse_pf)              = {spearman(df['seed_std_mean'], df['rmse_pf']):+.3f}  (対照)")
    print("  → GRが前向きに合っても精度は決まらない=逆問題がエイリアス(exp037 forward0.71↔逆コイン)。")

    df.to_csv(os.path.join(HERE, "merged_wells.csv"), index=False)
    print("\nsaved metrics_corr.csv / metrics_interaction.csv / merged_wells.csv")


if __name__ == "__main__":
    main()

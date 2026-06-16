"""
exp072 — exp071(単一HGB, 195特徴)から **寄与の小さい特徴を刈り込み** honest tw-fold OOF で RMSE 再算出。
目的: これから何度も学習を回すので、RMSE を保ったまま特徴数を減らして高速化する。

★刈り込み方針(permutation importance は冗長特徴を過小評価するので2段階):
  ① 冗長クラスタ畳み込み: |corr|>DEDUP_THRESH の特徴群を「最重要1本」に畳む(exp071 で地層別TVTフィット48本が
     family内|corr|0.996=ほぼ完全重複だった等を除去)。importance×|corr_target| 降順で代表を選ぶ。
  ② importance 下位カット: 畳んだ代表を importance×|corr_target| でランクし top-K を採用。
  ③ **各セットを exp071 と完全同一の honest tw-fold OOF(single HGB, warm_start well-holdout 早停止)で実測**
     → 刈り込みが効いたかは最終 RMSE が真実(importance ランキングが多少ノイジーでも検証で担保)。

評価: sub_1 単体 honest pooled RMSE(raw delta / apply_pp 後)。参考: exp041 出力との best blend も併記。
baseline(195特徴)= exp071 の OOF キャッシュ(11.0415)を再利用(同一コード・プロトコル)。

usage: python3 EXP/exp072/exp072_run.py
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071"))
import exp071_run as E   # reuse honest OOF machinery (identical protocol)

DEDUP_THRESH = 0.95
KS = [50, 30, 20, 12]
FTAB = os.path.join(ROOT, "EXP", "exp071", "feature_table.csv")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_sets(df, feats):
    """importance×|corr_target| 降順ランク → 冗長畳み込み(dedup) → top-K 候補セットを返す。"""
    tab = pd.read_csv(FTAB, index_col=0)
    tab = tab.loc[[f for f in feats if f in tab.index]]
    order = tab.sort_values(["perm_importance", "abs_corr_target"], ascending=False).index.tolist()
    # 冗長畳み込み(100k サブサンプルで相関)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(df), min(100_000, len(df)), replace=False)
    Cabs = df.iloc[sub][feats].corr().abs()
    dedup = []
    for f in order:
        if all(Cabs.loc[f, k] <= DEDUP_THRESH for k in dedup):
            dedup.append(f)
    log(f"dedup@{DEDUP_THRESH}: {len(feats)} -> {len(dedup)} (近重複 {len(feats)-len(dedup)} 本除去)")
    sets = {"full195": feats, f"dedup{len(dedup)}": dedup}
    for k in KS:
        sets[f"top{k}"] = dedup[:k]
    return sets, order


def main():
    # 1) canonical 点順 + exp041 OOF(blend 用)
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 per-point OOF = {r41:.4f}  flat={np.sqrt(np.mean(tgt**2)):.4f}")

    # 2) parquet
    df = E.load_aligned(well, tgt)
    feats = [c for c in df.columns if c not in ("well", "id", "target")]
    assert len(feats) == 195
    well_arr = df["well"].to_numpy().astype(str)
    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)

    sets, order = build_sets(df, feats)

    def pooled(dd):
        return float(np.sqrt(np.mean((dd - tgt) ** 2)))

    def best_blend(d_sub1):
        ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
        vals = [(w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws]
        wb, bb = min(vals, key=lambda x: x[1])
        b90 = pooled(0.90 * d41 + 0.10 * d_sub1)
        return wb, bb, b90

    rows = []
    for name, fs in sets.items():
        cache = os.path.join(HERE, f"oof_{name}.npz")
        if name == "full195":
            # exp071 のキャッシュ(同一プロトコル)を流用
            z = np.load(os.path.join(ROOT, "EXP", "exp071", "sub1_oof_hgb.npz"))
            d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"]); fit_t = float("nan")
            log(f"[{name}] n={len(fs)} (exp071 キャッシュ流用)")
        elif os.path.exists(cache):
            z = np.load(cache); d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"]); fit_t = float(z["fit_t"])
            log(f"[{name}] n={len(fs)} (cached)")
        else:
            log(f"[{name}] n={len(fs)} training honest tw-fold OOF ...")
            t0 = time.time()
            model_delta = E.train_hgb_oof(df, fs, well_arr, fmap_tw)
            fit_t = time.time() - t0
            r_raw = float(np.sqrt(np.mean((model_delta - tgt) ** 2)))
            d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
            np.savez_compressed(cache, d_sub1=d_sub1, r_raw=r_raw, fit_t=fit_t)
        r_pp = pooled(d_sub1)
        wb, bb, b90 = best_blend(d_sub1)
        rows.append(dict(set=name, n=len(fs), raw_rmse=r_raw, pp_rmse=r_pp,
                         best_blend=bb, w_best=wb, blend_w90=b90, fit_sec=fit_t))
        log(f"  -> n={len(fs):3d}  raw={r_raw:.4f}  apply_pp={r_pp:.4f}  "
            f"best_blend={bb:.4f}@w{wb:.2f}  blend@.90={b90:.4f}  fit={fit_t:.0f}s")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "prune_results.csv"), index=False)
    print("\n=== exp072 特徴刈り込み × honest RMSE ===")
    print(res.to_string(index=False))

    # save chosen feature lists
    import json
    json.dump({k: v for k, v in sets.items() if k != "full195"},
              open(os.path.join(HERE, "feature_sets.json"), "w"), ensure_ascii=False, indent=1)

    # ---- 図: n_features vs honest RMSE ----
    res_s = res.sort_values("n")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(res_s["n"], res_s["pp_rmse"], "o-", color="#1f77b4", label="sub_1 単体 honest (apply_pp)")
    ax.plot(res_s["n"], res_s["raw_rmse"], "s--", color="#9ecae1", alpha=0.8, label="raw delta (apply_pp前)")
    ax.plot(res_s["n"], res_s["best_blend"], "^-", color="#2ca02c", alpha=0.8, label="best blend (×exp041)")
    base = res.loc[res["set"] == "full195", "pp_rmse"].iloc[0]
    ax.axhline(base, color="crimson", ls=":", label=f"195特徴 baseline = {base:.3f}")
    ax.axhline(r41, color="purple", ls=":", alpha=0.6, label=f"exp041 単体 = {r41:.3f}")
    for _, rr in res_s.iterrows():
        ax.annotate(f"{rr['set']}\n{rr['pp_rmse']:.3f}", (rr["n"], rr["pp_rmse"]),
                    textcoords="offset points", xytext=(4, 6), fontsize=8)
    ax.set_xlabel("特徴数"); ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
    ax.set_title("exp072: 特徴刈り込み × honest RMSE\n(寄与小の特徴を落としても RMSE はほぼ不変か?)", fontsize=12)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(HERE, "fig_prune_rmse.png"); fig.savefig(p, dpi=130); plt.close(fig)
    log(f"saved {p} / prune_results.csv / feature_sets.json")


if __name__ == "__main__":
    main()

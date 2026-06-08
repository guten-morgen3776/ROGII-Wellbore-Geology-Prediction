"""
exp030: self-ensemble 検証 — 解析パート

exp030_compute.py が出力した exp030_preds.npz(全config×全eval点の予測)と
exp030_vgm_params.csv(seed別 variogram パラメータ)を読み、依頼の2問に定量回答する。

  Part0  seed が効く工程の特定 + variogram パラメータの seed ばらつき + UK重みのスケール不変性実証
  Part1  seed のばらつき → 予測のばらつき(点毎std)と seed self-ensemble 利得(分散分解で厳密化)
  Part2  主要パラメータの最適点 + 周辺ばらつき(感度曲線)と 近傍 self-ensemble 利得
  Part3  複合 self-ensemble(最良の組合せ)と production(10.641)比較・転移リスク注記

self-ensemble の利得は **pooled MSE 恒等式**で厳密に分解できる:
    MSE(平均予測) = mean_s MSE(各メンバ) − mean_point Var_s(予測)
  → ensemble の MSE 削減量 = 「メンバ間の点毎分散の平均」(= diversity)。
    これが小さければ平均しても得は無い。さらに ensemble が **最良単体**を超えて初めて実利得。
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NPZ = HERE / "exp030_preds.npz"

# compute モジュールを import(krige_uk のスケール不変性実証に使う)
_spec = importlib.util.spec_from_file_location("e30c", HERE / "exp030_compute.py")
e30c = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(e30c)

PROD_CV = 10.6414  # exp029 production(JSON variogram, K=4)の全773 pooled RMSE


def prmse(P, truth):
    """pooled RMSE。P が1次元=単体, 2次元=メンバ平均(self-ensemble)。"""
    P = np.asarray(P, np.float64)
    if P.ndim == 2:
        P = P.mean(0)
    return float(np.sqrt(np.mean((P - truth) ** 2)))


def main():
    d = np.load(NPZ, allow_pickle=True)
    preds = d["preds"].astype(np.float64)       # (n_cfg, n_pts)
    truth = d["truth"].astype(np.float64)
    names = list(d["names"]); groups = list(d["groups"])
    vgm_keys = list(d["vgm_keys"]); pvals = d["pvals"]
    n_cfg, n_pts = preds.shape
    assert not np.isnan(preds).any(), "preds に NaN(valid well の取りこぼし)"
    idx = {nm: i for i, nm in enumerate(names)}
    rms = np.array([prmse(preds[i], truth) for i in range(n_cfg)])

    out = []
    def p(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)

    p("=" * 78)
    p("exp030  self-ensemble 検証   (eval_points={:,}, configs={})".format(n_pts, n_cfg))
    p("  production(JSON variogram, K=4) pooled RMSE =", f"{rms[idx['prod_json']]:.4f}",
      f"(参照 exp029={PROD_CV})")
    p("=" * 78)

    # ===================================================================
    # Part0: seed が効く工程 + variogram パラメータの seed ばらつき
    # ===================================================================
    p("\n" + "#" * 78)
    p("# Part0  seed が効く工程の特定")
    p("#" * 78)
    p("""
予測パイプラインで乱数を使う工程は **fit_global_variograms() の経験バリオグラム推定のみ**:
  np.random.default_rng(seed) で  (a)250/773井を無作為抽出  (b)各近傍点群を250点に間引き
  (c)バリオグラムのペアを40万に間引き  → 経験バリオグラムを作り {c0,c,a}×6地層 を global fit。
predict_well(近傍選択/UKソルブ/anchor/damp/drift cap)は **完全に決定的**。
→ seed は variogram の {c0,c,a} を通じてしか予測に影響しない。
★ production は partA_variogram.json を凍結読込しているので、現状 seed 影響は厳密に 0。
   seed self-ensemble するには variogram 再推定(seed可変)を有効化する必要がある。""")

    # --- UK 重みのスケール不変性 実証 ---
    rng = np.random.default_rng(0)
    Xs = rng.uniform(0, 5000, 30); Ys = rng.uniform(0, 5000, 30)
    vs = rng.uniform(-50, 50, 30); Xt = rng.uniform(0, 5000, 200); Yt = rng.uniform(0, 5000, 200)
    base = dict(model="exp", c0=60.0, c=180.0, a=2500.0)
    p_base = e30c.krige_uk(Xs, Ys, vs, Xt, Yt, base)
    p_scaled = e30c.krige_uk(Xs, Ys, vs, Xt, Yt, dict(base, c0=600.0, c=1800.0))  # ×10
    p_ratio = e30c.krige_uk(Xs, Ys, vs, Xt, Yt, dict(base, c0=120.0))             # nugget比↑
    p_range = e30c.krige_uk(Xs, Ys, vs, Xt, Yt, dict(base, a=1500.0))            # range↓
    p("UK重みのスケール不変性(数値実証):")
    p(f"  γ→10×γ(絶対スケール変更)   での予測差 max|Δ| = {np.abs(p_base-p_scaled).max():.3e} ft  → 不変")
    p(f"  nugget比 c0 60→120 での予測差 max|Δ| = {np.abs(p_base-p_ratio).max():.3f} ft  → 変化")
    p(f"  range a 2500→1500 での予測差 max|Δ| = {np.abs(p_base-p_range).max():.3f} ft  → 変化")
    p("  ⇒ seed が動かす c0/c の絶対値は無関係。効くのは nugget比 c0/(c0+c) と range a の形状のみ。")

    # --- variogram パラメータの seed ばらつき ---
    vg = pd.read_csv(HERE / "exp030_vgm_params.csv")
    seedvg = vg[vg.vgm.str.startswith("seed")]
    g = seedvg.groupby("form").agg(
        ratio_mean=("ratio", "mean"), ratio_std=("ratio", "std"),
        a_mean=("a", "mean"), a_std=("a", "std"),
        model_nuniq=("model", "nunique")).round(3)
    p("\nvariogram パラメータ(seed0..7)の form 別ばらつき:")
    for f, r in g.iterrows():
        p(f"  {f:<6s} nugget比={r.ratio_mean:.3f}±{r.ratio_std:.3f} "
          f"({100*r.ratio_std/r.ratio_mean:.0f}%)  range a={r.a_mean:.0f}±{r.a_std:.0f}ft "
          f"({100*r.a_std/r.a_mean:.0f}%)  model種類={int(r.model_nuniq)}")
    jvg = vg[vg.vgm == "json"]
    p(f"  [参考] production JSON: nugget比={jvg.ratio.mean():.3f}  range a={jvg.a.mean():.0f}ft (K=3 fit を凍結)")

    # ===================================================================
    # Part1: seed → 予測ばらつき & seed self-ensemble
    # ===================================================================
    p("\n" + "#" * 78)
    p("# Part1  seed のばらつきが予測に伝播する量 & seed self-ensemble 利得")
    p("#" * 78)
    sidx = [i for i in range(n_cfg) if groups[i] == "seed"]
    S = len(sidx)
    P = preds[sidx]                                   # (S, n_pts)
    seed_rmse = rms[sidx]
    p(f"\nseed別 pooled RMSE (S={S}):")
    p("  " + "  ".join(f"{names[i]}={rms[i]:.4f}" for i in sidx))
    p(f"  単体RMSE: mean={seed_rmse.mean():.4f}  std={seed_rmse.std():.4f}  "
      f"min={seed_rmse.min():.4f}  max={seed_rmse.max():.4f}  (幅={seed_rmse.max()-seed_rmse.min():.4f})")

    mean_p = P.mean(0)
    var0 = P.var(0)                                   # 点毎の seed間分散
    std0 = np.sqrt(var0)
    p("\nseed が動かす予測量(点毎std, ft) の分布:")
    p("  " + "  ".join(f"{lab}={np.percentile(std0, q):.4f}"
                       for q, lab in [(50, "p50"), (90, "p90"), (99, "p99"), (100, "max")]))
    p(f"  mean点毎std={std0.mean():.4f} ft   (参考: 予測誤差RMSE≈{rms[idx['prod_json']]:.1f} ft, "
      f"std0/RMSE≈{100*std0.mean()/rms[idx['prod_json']]:.2f}%)")

    mse_ens = np.mean((mean_p - truth) ** 2)
    mse_avg_single = np.mean((P - truth[None, :]) ** 2)
    diversity = var0.mean()                           # = mse_avg_single - mse_ens (恒等式)
    rmse_ens = np.sqrt(mse_ens)
    p("\nseed self-ensemble(8seed平均)の利得:")
    p(f"  平均予測 pooled RMSE        = {rmse_ens:.4f}")
    p(f"  単体メンバ平均 RMSE         = {seed_rmse.mean():.4f}")
    p(f"  最良単体 RMSE               = {seed_rmse.min():.4f}")
    p(f"  ensemble vs 最良単体        = {rmse_ens - seed_rmse.min():+.4f} ft  "
      f"({'改善' if rmse_ens < seed_rmse.min() else '悪化/同等'})")
    p(f"  MSE分解: 平均単体MSE {mse_avg_single:.4f} − diversity {diversity:.4f} = ensembleMSE {mse_ens:.4f} "
      f"(恒等式の検算 residual={abs(mse_avg_single-diversity-mse_ens):.2e})")
    p(f"  ⇒ seed の diversity(点毎分散の平均)= {diversity:.4f} ft²。RMSE換算の削減余地はこの平方根オーダーで微小。")

    # ===================================================================
    # Part2: 主要パラメータの最適点 + 周辺ばらつき + 近傍 self-ensemble
    # ===================================================================
    p("\n" + "#" * 78)
    p("# Part2  主要パラメータの最適点・周辺ばらつき・近傍 self-ensemble")
    p("#" * 78)
    # production 値(最適点)
    OPT = {"K": 4, "N_CAP": 200, "BLEND_L": 40000, "DRIFT_CAP": 100, "DAMP_DEN": 20}
    # 各 group の near-optimal subset(値で指定)。prod_json が最適値メンバを兼ねる。
    NEAR = {
        "K":        [3, 4, 5],
        "N_CAP":    [150, 200, 300],
        "BLEND_L":  [30000, 40000, 60000],
        "DRIFT_CAP":[80, 100, 150],
        "DAMP_DEN": [15, 20, 25],
    }

    def cfg_at(group, val):
        """group の param が val の config index を返す(最適値は prod_json)。"""
        if val == OPT[group]:
            return idx["prod_json"]
        for i in range(n_cfg):
            if groups[i] == group and abs(pvals[i] - val) < 1e-6:
                return i
        return None

    param_ens_summary = []
    for group in ["K", "N_CAP", "BLEND_L", "DRIFT_CAP", "DAMP_DEN"]:
        # 感度曲線(この group の全 config + 最適点)
        members = [(pvals[i], i) for i in range(n_cfg) if groups[i] == group]
        members.append((float(OPT[group]), idx["prod_json"]))
        members = sorted(set(members))
        p(f"\n[{group}]  最適={OPT[group]}  感度曲線(値→pooled RMSE):")
        curve = "   " + "  ".join(f"{v:g}:{rms[i]:.4f}" + ("*" if i == idx['prod_json'] else "")
                                  for v, i in members)
        p(curve)
        rmin, rmax = min(rms[i] for _, i in members), max(rms[i] for _, i in members)
        p(f"   周辺ばらつき(grid全体): RMSE幅={rmax-rmin:.4f}  最適={rms[idx['prod_json']]:.4f}  "
          f"最良grid点={min(members,key=lambda m:rms[m[1]])[0]:g}({rmin:.4f})")

        # near-optimal self-ensemble
        ni = [cfg_at(group, v) for v in NEAR[group]]
        ni = [i for i in ni if i is not None]
        if len(ni) >= 2:
            Pn = preds[ni]
            r_ens = prmse(Pn, truth)
            r_best = min(rms[i] for i in ni)
            div = Pn.var(0).mean()
            p(f"   near-optimal {NEAR[group]} の self-ensemble: "
              f"平均={r_ens:.4f}  最良単体={r_best:.4f}  Δ(ens−best)={r_ens-r_best:+.4f}  "
              f"diversity={div:.3f} ft²")
            param_ens_summary.append((group, r_ens, r_best, r_ens - r_best, div))

    # ===================================================================
    # Part3: 複合 self-ensemble の探索
    # ===================================================================
    p("\n" + "#" * 78)
    p("# Part3  複合 self-ensemble(最良の組合せ探索)")
    p("#" * 78)
    prod = idx["prod_json"]

    def ens(name_list):
        return prmse(preds[[idx[n] for n in name_list]], truth)

    cands = {
        "prod単体":                 [["prod_json"]],
        "K{3,4,5}":                 [["K3", "prod_json", "K5"]],
        "K{3,4,5,6}":               [["K3", "prod_json", "K5", "K6"]],
        "K{2,3,4,5,6,8}全":         [["K2", "K3", "prod_json", "K5", "K6", "K8"]],
        "seed8平均":                [[names[i] for i in sidx]],
        "K{3,4,5}+seed8":           [["K3", "prod_json", "K5"] + [names[i] for i in sidx]],
        "prod+K3+K5+blend30k+ncap300": [["prod_json", "K3", "K5", "blend30k", "ncap300"]],
    }
    p(f"\n  {'組合せ':<30s} pooled_RMSE   vs prod({rms[prod]:.4f})")
    best = None
    for label, sets in cands.items():
        for s in sets:
            r = ens(s)
            mark = "  ←最良" if (best is None or r < best[1]) else ""
            if best is None or r < best[1]:
                best = (label, r)
            p(f"  {label:<30s} {r:.4f}     {r-rms[prod]:+.4f}{mark}")
    p(f"\n  最良の self-ensemble = {best[0]}  RMSE={best[1]:.4f}  (prod比 {best[1]-rms[prod]:+.4f})")

    p("\n" + "#" * 78)
    p("# 結論サマリ(数値は本文参照)")
    p("#" * 78)
    p(f"""
- seed: 効く工程は variogram推定のみ・現状 production は JSON凍結で影響0。UK重みはスケール不変で
  nugget比/range のみに反応。8seed平均の点毎std≈{std0.mean():.3f}ft / diversity={diversity:.3f}ft²
  → ensemble利得は最良単体比 {rmse_ens-seed_rmse.min():+.4f}ft。{'実質ゼロ' if abs(rmse_ens-seed_rmse.min())<0.02 else '小'}。
- param: 各主要パラメータの感度・近傍ensemble は本文の通り。near-optimal平均が最良単体を超えるかが実利得の判定基準。
- 複合最良 = {best[0]} ({best[1]:.4f}, prod比{best[1]-rms[prod]:+.4f})。
- ★転移注記: これは全て leak-free 773 CV。MEMORY([[rogii-exp024-uk-variance]][[rogii-exp027-error-trend]])の通り
  CV利得が LB に乗らない例が多い。ただし self-ensemble は「CV特有の構造を追う overfit」ではなく
  分散低減なので非転移リスクは比較的低い。採否は実LB 1本で確認すること。""")

    (HERE / "exp030_report.txt").write_text("\n".join(out))
    print(f"\n[save] {HERE/'exp030_report.txt'}")


if __name__ == "__main__":
    main()

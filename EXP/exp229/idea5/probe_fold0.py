"""
exp229 idea5 — multi-seed deep ensemble の fold0 プローブ(効果の安価ゲート)。

案5(独立seedのWARPを平均)が exp203(PF seed decorrelation 非レバー, seed corr0.966)の
再来か否かを、fold0 だけ別seedで追加学習して seed間残差相関 ρ で判定する。

- seed49 = 既存 exp207/warp_raw_fold0.pt(=oof_raw の fold0 val, CV 9.3834)を再利用。
- seed1049 / seed2049 = 本スクリプトで fold0 のみ新規学習(exp207 train_ema.train_fold を
  **そのまま import**、seed だけ差し替え。損失=RMSE・100ep・batch8・lmax2560・lr1e-3・decay0.999
  すべて exp207 と同一 = seed 以外完全同一の clean sibling)。raw-best checkpoint を採用(baseline と同基準)。

判定(fold0 val 169井):
  ρ(seed間残差) > ~0.95  → exp203 型・共有決定論支配 → 期待利得 <0.1 で案5 中止候補。
  ρ ~ 0.85-0.9           → 本物の run-noise → S=3 で分散 ~2/3 削減、フル実行の価値あり。
  併せて S=1(単seed平均CV)→ S=2,3 のアンサンブルCV削減 と corr_PF 変化を実測。

  ../../exp008/.venv/bin/python probe_fold0.py
出力: seed_preds.npz, probe_results.json, fig_idea5_probe.png, warp_raw_fold0_seed*.pt
"""
import os, sys, json, time, shutil
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import joblib
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
EXP204 = ROOT / "EXP" / "exp204"
EXP207 = ROOT / "EXP" / "exp207"
EXP201 = ROOT / "EXP" / "exp201" / "blend_cache.npz"
CACHE = EXP204 / "gr_features_cache.pkl"
sys.path.insert(0, str(EXP207))
import train_ema as te                       # exp207 学習コード(=同一枠組み, RMSE 損失)

te.HERE = HERE                                # 重み保存先を idea5 に(exp207 非汚染)
NEW_SEEDS = [1049, 2049]                      # 追加学習する seed(既存 seed49 と合わせ S=3)

_ORIG_T = torch.manual_seed
_ORIG_N = np.random.seed


def force_seed(root):
    # train_fold は torch.manual_seed(49+0*1000)=49 と np.random.seed(49) を1回呼ぶ。root を強制。
    torch.manual_seed = lambda s: _ORIG_T(root)
    np.random.seed = lambda s: _ORIG_N(root)


def restore_seed():
    torch.manual_seed = _ORIG_T
    np.random.seed = _ORIG_N


def make_args():
    return SimpleNamespace(lr=1e-3, epochs=100, batch=8, lmax=2560,
                           decay=0.999, patience=10, no_typewell=False)


def train_seed(root, wells):
    print(f"\n===== train fold0 seed={root} (exp207 recipe, seed のみ差替) =====", flush=True)
    force_seed(root)
    t0 = time.time()
    oof_ema, oof_raw, best, best_raw, flat = te.train_fold(0, wells, make_args())
    restore_seed()
    # weights を seed 別名で退避(train_fold は warp_raw_fold0.pt に上書き保存する)
    for tag in ("raw", "ema"):
        src = HERE / f"warp_{tag}_fold0.pt"
        if src.exists():
            shutil.move(str(src), str(HERE / f"warp_{tag}_fold0_seed{root}.pt"))
    print(f"[seed{root}] best_raw={best_raw:.4f} best_ema={best:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return oof_raw   # {wid: pred}(raw-best)


def pooled(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def main():
    wells = joblib.load(CACHE)
    va = [w for w in wells if w["fold"] == 0]
    va_wid = [w["wid"] for w in va]
    by = {w["wid"]: w for w in va}
    true = np.concatenate([by[w]["target_tvt"].astype(np.float64) for w in va_wid])
    n = np.array([by[w]["n_eval"] for w in va_wid])
    last = np.concatenate([np.full(by[w]["n_eval"], by[w]["last_tvt"], np.float64) for w in va_wid])
    print(f"[idea5] fold0 val={len(va)} wells, {int(n.sum()):,} pts | device={te.DEVICE}")

    # ---- seed49: 既存 exp207 oof_raw の fold0 部分 ----
    b = np.load(EXP207 / "oof_raw.npz", allow_pickle=True)
    bwid = list(b["wid"]); bpred = b["pred"].astype(np.float64); bn = b["n"].astype(int)
    bedges = np.concatenate([[0], np.cumsum(bn)])
    bmap = {}
    for i, w in enumerate(bwid):
        bmap[w] = bpred[bedges[i]:bedges[i + 1]]
    seed_pred = {49: np.concatenate([bmap[w] for w in va_wid])}

    # ---- seed1049 / seed2049: 新規学習 ----
    for root in NEW_SEEDS:
        orw = train_seed(root, wells)
        seed_pred[root] = np.concatenate([orw[w] for w in va_wid])

    seeds = sorted(seed_pred)                       # [49, 1049, 2049]
    P = np.stack([seed_pred[s] for s in seeds], 0)  # (S, N)
    resid = P - true[None, :]                       # (S, N)

    # ---- PF(fold0 val 部分)----
    pf = np.load(EXP201, allow_pickle=True)
    pfmap = {}
    pn = pf["n"].astype(int); pfp = pf["base"].astype(np.float64); pwid = list(pf["wid"])
    pedges = np.concatenate([[0], np.cumsum(pn)])
    for i, w in enumerate(pwid):
        pfmap[w] = pfp[pedges[i]:pedges[i + 1]]
    pf_va = np.concatenate([pfmap[w] for w in va_wid])
    pf_resid = pf_va - true

    # ===== 指標 =====
    cvs = {int(s): pooled(seed_pred[s], true) for s in seeds}
    corr_pf = {int(s): float(np.corrcoef(resid[i], pf_resid)[0, 1]) for i, s in enumerate(seeds)}
    # seed間 pairwise 残差相関
    pair_rho = {}
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            r = float(np.corrcoef(resid[i], resid[j])[0, 1])
            pair_rho[f"{seeds[i]}-{seeds[j]}"] = r
    mean_rho = float(np.mean(list(pair_rho.values())))

    # アンサンブル CV: S=1(単seed平均), S=2({49,1049}), S=3(all)
    cv_single_mean = float(np.mean(list(cvs.values())))
    ens2 = pooled(0.5 * (seed_pred[49] + seed_pred[1049]), true)
    ens3 = pooled(P.mean(0), true)
    corr_pf_ens3 = float(np.corrcoef(P.mean(0) - true, pf_resid)[0, 1])

    # ρ から予測される S→∞ の理論床(等相関・等分散近似): var_ens/var_single = ρ + (1-ρ)/S
    # RMSE 比 ~ sqrt(ρ) (S→∞), S=3 は sqrt(ρ + (1-ρ)/3)
    rho = mean_rho
    pred_ratio_S3 = float(np.sqrt(rho + (1 - rho) / 3))
    pred_ratio_Sinf = float(np.sqrt(rho))
    # ただし CV は bias(=系統, seed不変)を含むので、実測 ens3/single が理論比より高い分が「bias床」

    # 予測の seed 分散(縮約で削れる run-noise の絶対量)
    point_seed_std = float(resid.std(0).mean())         # 点ごとの seed 間 std の平均
    # per-well offset の seed 分散
    edges = np.concatenate([[0], np.cumsum(n)]).astype(int)
    well_bias = np.stack([[float(resid[i, edges[k]:edges[k+1]].mean()) for k in range(len(n))]
                          for i in range(len(seeds))], 0)  # (S, W)
    offset_seed_std = float(well_bias.std(0).mean())    # 井別offsetの seed間 std 平均

    verdict = ("NO-GO候補(exp203型・共有決定論支配)" if rho > 0.95 else
               "GO寄り(run-noise 実在, フル価値あり)" if rho < 0.90 else "境界(要追加seed/判断)")

    print("\n" + "=" * 66)
    print(f"[fold0 seed variance probe]  S={len(seeds)} seeds {seeds}")
    for s in seeds:
        print(f"  seed{s:<5} val CV={cvs[s]:.4f}  corr_PF={corr_pf[s]:+.4f}")
    print(f"  seed間残差相関 ρ: {pair_rho}  (平均 {mean_rho:.4f})")
    print(f"  単seed平均CV={cv_single_mean:.4f} → S=2 ens={ens2:.4f} → S=3 ens={ens3:.4f} "
          f"(Δ vs 単seed {ens3-cv_single_mean:+.4f} / vs seed49 baseline9.3834 {ens3-cvs[49]:+.4f})")
    print(f"  理論RMSE比(等相関近似): S=3={pred_ratio_S3:.4f} S→∞={pred_ratio_Sinf:.4f} "
          f"(実測 S=3/単seed={ens3/cv_single_mean:.4f})")
    print(f"  corr_PF: 単seed平均={np.mean(list(corr_pf.values())):+.4f} → S=3 ens={corr_pf_ens3:+.4f}")
    print(f"  点seed std={point_seed_std:.3f}ft  井別offset seed std={offset_seed_std:.3f}ft")
    print(f"  ★判定: ρ={mean_rho:.3f} → {verdict}")

    out = dict(fold0_val_wells=len(va), n_pts=int(n.sum()), seeds=seeds,
               cv_per_seed=cvs, corr_pf_per_seed=corr_pf, pair_rho=pair_rho, mean_rho=mean_rho,
               cv_single_mean=cv_single_mean, ens2_cv=ens2, ens3_cv=ens3,
               ens3_delta_vs_single=ens3 - cv_single_mean, ens3_delta_vs_seed49=ens3 - cvs[49],
               theory_ratio_S3=pred_ratio_S3, theory_ratio_Sinf=pred_ratio_Sinf,
               measured_ratio_S3=ens3 / cv_single_mean,
               corr_pf_single_mean=float(np.mean(list(corr_pf.values()))), corr_pf_ens3=corr_pf_ens3,
               point_seed_std=point_seed_std, offset_seed_std=offset_seed_std, verdict=verdict)
    json.dump(out, open(HERE / "probe_results.json", "w"), indent=2, ensure_ascii=False)
    np.savez_compressed(HERE / "seed_preds.npz", wid=np.array(va_wid), seeds=np.array(seeds),
                        preds=P, true=true, n=n, pf=pf_va)
    make_fig(seeds, seed_pred, resid, true, cvs, cv_single_mean, ens2, ens3, pair_rho, mean_rho)
    print("\n[idea5] done -> probe_results.json / seed_preds.npz / fig_idea5_probe.png")


def make_fig(seeds, seed_pred, resid, true, cvs, cv_single_mean, ens2, ens3, pair_rho, mean_rho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    # (a) 各seed CV + ensemble
    labels = [f"seed{s}" for s in seeds] + ["S=2 ens", "S=3 ens"]
    vals = [cvs[s] for s in seeds] + [ens2, ens3]
    cols = ["#4C72B0"] * len(seeds) + ["#DD8452", "#C44E52"]
    ax[0].bar(labels, vals, color=cols)
    ax[0].axhline(cv_single_mean, ls="--", c="gray", label=f"単seed平均 {cv_single_mean:.3f}")
    ax[0].set_ylim(min(vals) - 0.3, max(vals) + 0.3)
    ax[0].set(ylabel="fold0 val CV (ft)", title="(a) 単seed vs アンサンブル CV")
    ax[0].legend(); plt.setp(ax[0].get_xticklabels(), rotation=15)
    # (b) seed残差 散布(1ペア)
    ax[1].scatter(resid[0][::37], resid[1][::37], s=4, alpha=0.3, color="#4C72B0")
    lim = np.percentile(np.abs(resid[:2]), 99)
    ax[1].plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax[1].set(xlabel=f"seed{seeds[0]} 残差 (ft)", ylabel=f"seed{seeds[1]} 残差 (ft)",
              title=f"(b) seed間残差 ρ={pair_rho[f'{seeds[0]}-{seeds[1]}']:.3f}(平均{mean_rho:.3f})")
    ax[1].set_xlim(-lim, lim); ax[1].set_ylim(-lim, lim)
    # (c) 判定サマリ(テキスト)
    ax[2].axis("off")
    txt = (f"ρ(seed間残差)平均 = {mean_rho:.3f}\n\n"
           f"S=3 ens CV = {ens3:.4f}\n単seed平均 = {cv_single_mean:.4f}\n"
           f"Δ = {ens3-cv_single_mean:+.4f} ft\n\n"
           f"理論 RMSE比 S→∞ = √ρ = {np.sqrt(mean_rho):.3f}\n"
           f"= 縮約で削れる上限\n\n"
           f"判定基準:\n ρ>0.95 → exp203型(中止候補)\n ρ<0.90 → run-noise実在(GO寄り)")
    ax[2].text(0.05, 0.95, txt, va="top", ha="left", fontsize=11, family="monospace",
               transform=ax[2].transAxes)
    ax[2].set_title("(c) 判定サマリ")
    plt.tight_layout(); plt.savefig(HERE / "fig_idea5_probe.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()

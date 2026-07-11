"""
exp220 Stage 0 (FREE, no training) — SEGN の "cost-map + mean vs mode decode" を我々のデータで確認。

SEGN の中核主張: 同じ trunk(cost-map)で readout を mode→mean にするだけで 15.17→11.36。
これを最小コスト(学習なし)で再現するため、PF grid emission(exp160)から
候補TVT上の**固定 cost-map**を各評価点に張り、3通りにデコードして 773 pooled RMSE を測る:

  各評価点 i / 候補TVT c(アンカー last_tvt 相対の窓 ±W ft):
    emission(c) = typewell GR を TVT=c で補間  (= exp160 _build_grid/_interp1 と同一 lookup)
    cost_i(c)   = ((GR_hz[i] - emission(c)) / gs)^2       (PF emission と同一, lk=exp(-0.5 cost))
    p_i(c)      = softmax(-0.5 cost_i)                    (PF と同一温度)
  decode:
    mode = argmin_c cost_i(c)          (= SEGN の mode/argmax; 自己相似GRを chase)
    mean = Σ_c p_i(c) · c              (= SEGN の posterior mean; 曖昧さを hedge)
    soft = 温度平滑 mean(T=2)           (参考)

狙い(KEY QUESTION の半分を無料で settle):
  - cost-map 枠組み自体は我々の PF grid と同型(新機構でない)。
  - mean が mode を上回る方向を再現するか(=mean-decode は汎用 readout アーティファクト)。
  - 固定 cost-map(motion prior 無し)は persistence/PF に対しどの位置か
    (GR argmin 非一意 exp073/122/159 との接続; motion/trunk が本仕事という論拠)。

判定は rho(方向)であって絶対RMSEでの采否はしない(exp012鉄則; これは Stage0=方向確認)。
出力: コンソール + plots/stage0_decode.png(japanize)。flat-persistence pooled==15.9099 検算必須。

実行: EXP/exp008/.venv/bin/python EXP/exp220/decode_meanmode.py  [--wmax 80 --step 1.0 --nwells 0]
"""
import os, sys, argparse, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "4")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp160"))
from pf_common import prep_well, list_train_wells, train_dir  # noqa: E402


def decode_well(S, wmax=80.0, step=1.0, T_soft=2.0):
    """固定 GR cost-map を候補TVT(アンカー相対窓)に張り mode/mean/soft をデコード。"""
    last = S["last_tvt"]
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    gr = S["gr_v"]                                    # (n,) 評価点の観測 GR
    # 候補TVT: アンカー相対窓(評価ゾーンTVT≈persistence=last のため last 中心)。typewell 範囲へクリップ。
    cand = last + np.arange(-wmax, wmax + 0.5 * step, step)
    cand = np.clip(cand, tw_tvt[0], tw_tvt[-1])
    emis = np.interp(cand, tw_tvt, tw_gr)             # (C,) 候補TVT での typewell GR
    # cost_i(c) = ((gr_i - emis_c)/gs)^2
    d = (gr[:, None] - emis[None, :]) / gs           # (n, C)
    cost = d * d
    np.clip(cost, 0.0, 600.0, out=cost)
    # mode
    pred_mode = cand[np.argmin(cost, axis=1)]
    # mean (PF と同一温度 lk=exp(-0.5 cost))
    logp = -0.5 * cost
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp); p /= p.sum(axis=1, keepdims=True)
    pred_mean = p @ cand
    # soft (温度 T_soft で平滑)
    logp2 = -0.5 * cost / T_soft
    logp2 -= logp2.max(axis=1, keepdims=True)
    p2 = np.exp(logp2); p2 /= p2.sum(axis=1, keepdims=True)
    pred_soft = p2 @ cand
    return pred_mode, pred_mean, pred_soft


def pooled(true_l, pred_l):
    t = np.concatenate(true_l); p = np.concatenate(pred_l)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmax", type=float, default=80.0)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--nwells", type=int, default=0, help="0=all 773")
    args = ap.parse_args()

    base = train_dir()
    wells = list_train_wells(base)
    if args.nwells > 0:
        wells = wells[: args.nwells]
    print("=" * 74)
    print(f" exp220 Stage0 固定cost-map decode  (wmax={args.wmax} step={args.step} "
          f"wells={len(wells)})")
    print("=" * 74)

    per_well = {}      # wid -> dict(true, mode, mean, soft, persist)
    t0 = time.time()
    skipped = 0
    for k, wid in enumerate(wells):
        S = prep_well(wid, base)
        if S is None or S["true"] is None:
            skipped += 1; continue
        pmode, pmean, psoft = decode_well(S, args.wmax, args.step)
        per_well[wid] = dict(
            true=S["true"], mode=pmode, mean=pmean, soft=psoft,
            persist=np.full(S["n"], S["last_tvt"]),
        )
        if (k + 1) % 100 == 0:
            print(f"  [{k+1}/{len(wells)}] elapsed {time.time()-t0:.0f}s")
    print(f"[prep] used {len(per_well)} wells, skipped {skipped}, {time.time()-t0:.0f}s")

    wl = list(per_well.keys())
    R = {name: pooled([per_well[w]["true"] for w in wl], [per_well[w][name] for w in wl])
         for name in ("persist", "mode", "mean", "soft")}

    # PF arm (exp201 base) と併置 + rho(mean/mode, PF)
    pf_line, rho_line = "", ""
    pf_cache = HERE.parent / "exp201" / "blend_cache.npz"
    if pf_cache.exists():
        d = np.load(pf_cache)
        pf_wid = d["wid"].astype(str); pf_n = d["n"]; pf_base = d["base"]; pf_true = d["true"]
        bnds = np.concatenate([[0], np.cumsum(pf_n)])
        pf_by = {w: pf_base[bnds[i]:bnds[i + 1]] for i, w in enumerate(pf_wid)}
        pft_by = {w: pf_true[bnds[i]:bnds[i + 1]] for i, w in enumerate(pf_wid)}
        common = [w for w in wl if w in pf_by]
        # pooled PF on common
        pf_rmse = pooled([pft_by[w] for w in common], [pf_by[w] for w in common])
        # true 整合チェック(同一評価点か)
        tcheck = np.mean([np.allclose(per_well[w]["true"], pft_by[w])
                          for w in common[:50]])
        pf_line = f"  PF arm (exp201 base, common {len(common)}) : {pf_rmse:.4f}   (true一致率 {tcheck:.2f})"
        # rho-between (pooled residual corr vs persist-centered? ここは生pred相関)
        # 生pred相関はアンカーlevel(井間 last_tvt)に支配され過大。脱相関の実指標は
        # residual(pred - persistence)相関(calib178 と同精神)。両方出す。
        def cat(name): return np.concatenate([per_well[w][name] for w in common])
        def catres(name): return np.concatenate([per_well[w][name] - per_well[w]["persist"]
                                                  for w in common])
        pf_cat = np.concatenate([pf_by[w] for w in common])
        pf_res = np.concatenate([pf_by[w] - per_well[w]["persist"] for w in common])
        for nm in ("mean", "mode"):
            r_raw = float(np.corrcoef(cat(nm), pf_cat)[0, 1])
            rr = catres(nm)
            r_res = float(np.corrcoef(rr, pf_res)[0, 1]) if rr.std() > 1e-9 else float("nan")
            mv = float(np.sqrt(np.mean(rr ** 2)))  # residual RMS = どれだけ persistence から動くか
            rho_line += (f"  {nm}-decode: rho_raw(PF)={r_raw:.3f}  "
                         f"rho_resid(PF)={r_res:.3f}  |move off persist| RMS={mv:.2f}ft\n")

    print("\n" + "-" * 74)
    print(f"  flat-persistence pooled : {R['persist']:.4f}   (target 15.9099; 集計検算)")
    print(f"  cost-map MODE decode    : {R['mode']:.4f}")
    print(f"  cost-map MEAN decode    : {R['mean']:.4f}   (SEGN: mean<mode を期待)")
    print(f"  cost-map SOFT decode    : {R['soft']:.4f}")
    if pf_line:
        print(pf_line)
    print("-" * 74)
    print(f"  mean vs mode gap        : {R['mode'] - R['mean']:+.4f}  "
          f"({'mean が改善(SEGN方向を再現)' if R['mean'] < R['mode'] else 'mean 改善せず(要精査)'})")
    if rho_line:
        print(rho_line.rstrip())
    print("=" * 74)

    np.savez(HERE / "stage0_decode.npz",
             wl=np.array(wl),
             **{f"rmse_{k}": v for k, v in R.items()})
    _plot(R, per_well, wl, args)
    return R


def _plot(R, per_well, wl, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    (HERE / "plots").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    labels = ["persist\n(15.91)", "MODE\n(argmin)", "MEAN\n(Σp·z)", "SOFT\n(T=2)"]
    vals = [R["persist"], R["mode"], R["mean"], R["soft"]]
    colors = ["gray", "salmon", "seagreen", "mediumseagreen"]
    bars = ax[0].bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)
    ax[0].axhline(15.9099, color="k", ls="--", lw=0.8)
    ax[0].set_ylabel("pooled TVT RMSE (ft)")
    ax[0].set_title(f"固定cost-map decode 773 (window ±{args.wmax:.0f}ft)")

    # per-well mode vs mean 散布
    pm = np.array([pooled([per_well[w]["true"]], [per_well[w]["mode"]]) for w in wl])
    pn = np.array([pooled([per_well[w]["true"]], [per_well[w]["mean"]]) for w in wl])
    ax[1].scatter(pm, pn, s=6, alpha=0.4)
    lim = [0, max(pm.max(), pn.max()) * 1.02]
    ax[1].plot(lim, lim, "r-", lw=1)
    ax[1].set_xlabel("per-well RMSE: MODE"); ax[1].set_ylabel("per-well RMSE: MEAN")
    ax[1].set_title("井別 mode vs mean(対角下=mean勝ち)")
    fig.suptitle("exp220 Stage0: SEGN cost-map の mean vs mode readout(学習なし)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE / "plots" / "stage0_decode.png", dpi=110)
    plt.close(fig)
    print(f"[save] plots/stage0_decode.png, stage0_decode.npz")


if __name__ == "__main__":
    main()

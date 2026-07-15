"""
exp224 追補 — HMM 改善案の裏付け診断(HMM再実行なし、既存OOF+生データのみ)。

検証する仮説(改善カタログの優先度付け用):
  H1. グリッド帯域の切り詰め: run_hmm2 の grid は
        gmin = max(tw_tvt.min()-40, last_tvt-band_pad)
        gmax = min(tw_tvt.max()+40, last_tvt+band_pad)   (band_pad=150)
      で clamp される。真の eval TVT が [gmin,gmax] を出る井がどれだけあり、
      その時点で不可避な誤差(クリップ距離)が HMM SSE の何割を占めるか。
  H2. eval ゾーン GR 欠損(全体31.7%, 線形補間で埋めて emission に使う設計)と
      per-well HMM RMSE の関係。欠損が多い井ほど外すなら emission masking 案の根拠。
  H3. HMM SSE のテール集中と、HMM が PF に負ける(+0.32)のはどの井か
      (易井の過平滑か / テール井か)→ readout sharpening 案のターゲット確認。

  ../exp008/.venv/bin/python diagnose_hmm_errors.py
出力: diag_wells.csv, diag_summary.json, exp224_hmm_diagnosis.png
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, "..", "exp160"))
sys.path.insert(0, EXP160)
from pf_common import load_well, train_dir  # noqa

BAND_PAD = 150.0
NPZ = os.path.join(HERE, "..", "exp223", "cv773_hmm.npz")


def main():
    d = np.load(NPZ, allow_pickle=True)
    wids = [str(w) for w in d["wid"]]
    n = d["n"].astype(int)
    true = d["true"]; hmm = d["hmm"]; pf = d["pf"]
    offs = np.concatenate([[0], np.cumsum(n)])
    base = train_dir()

    rows = []
    t0 = time.time()
    for i, wid in enumerate(wids):
        hw, tw = load_well(wid, base)
        tw_tvt = tw["TVT"].to_numpy(float)
        kn = hw[hw["TVT_input"].notna()]
        ev = hw[hw["TVT_input"].isna()]
        last_tvt = float(kn.iloc[-1]["TVT_input"])
        gmin = max(tw_tvt.min() - 40.0, last_tvt - BAND_PAD)
        gmax = min(tw_tvt.max() + 40.0, last_tvt + BAND_PAD)
        lo_bind = "tw" if tw_tvt.min() - 40.0 > last_tvt - BAND_PAD else "pad"
        hi_bind = "tw" if tw_tvt.max() + 40.0 < last_tvt + BAND_PAD else "pad"

        seg = slice(offs[i], offs[i + 1])
        t = true[seg]; h = hmm[seg]; p = pf[seg]
        assert len(t) == len(ev), f"len mismatch {wid}"

        clip_dist = np.maximum(np.maximum(gmin - t, t - gmax), 0.0)
        out_frac = float((clip_dist > 0).mean())
        sse_h = float(((h - t) ** 2).sum())
        sse_p = float(((p - t) ** 2).sum())
        sse_clip_lb = float((clip_dist ** 2).sum())  # pred∈[gmin,gmax]ゆえ不可避SSEの下限

        gr_missing = float(ev["GR"].isna().mean())
        rows.append(dict(
            wid=wid, n=len(t),
            rmse_hmm=float(np.sqrt(((h - t) ** 2).mean())),
            rmse_pf=float(np.sqrt(((p - t) ** 2).mean())),
            sse_hmm=sse_h, sse_pf=sse_p,
            out_frac=out_frac, clip_max=float(clip_dist.max()),
            sse_clip_lb=sse_clip_lb, lo_bind=lo_bind, hi_bind=hi_bind,
            margin_lo=float((t - gmin).min()), margin_hi=float((gmax - t).min()),
            gr_missing=gr_missing,
        ))
        if (i + 1) % 100 == 0:
            sys.stderr.write(f"{i+1}/{len(wids)} {time.time()-t0:.0f}s\n")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "diag_wells.csv"), index=False)

    tot_sse = df.sse_hmm.sum()
    trunc = df[df.out_frac > 0]
    near = df[(df.out_frac == 0) & (np.minimum(df.margin_lo, df.margin_hi) < 10)]

    # H3: テール集中 & HMM vs PF
    ds = df.sort_values("sse_hmm", ascending=False).reset_index(drop=True)
    cum = ds.sse_hmm.cumsum() / tot_sse
    top10_share = float(cum.iloc[9])
    top5pct_share = float(cum.iloc[int(len(ds) * 0.05) - 1])
    dd = df.rmse_hmm - df.rmse_pf
    # HMMがPFに負ける井の分布: 易井(pf rmse<5)と難井(>15)で
    easy = df[df.rmse_pf < 5]; hard = df[df.rmse_pf > 15]
    # H2: 欠損 vs rmse
    hi_miss = df[df.gr_missing > 0.5]; lo_miss = df[df.gr_missing <= 0.5]

    summary = dict(
        n_wells=len(df),
        pooled_hmm=float(np.sqrt((true - hmm) @ (true - hmm) / len(true))),
        pooled_pf=float(np.sqrt((true - pf) @ (true - pf) / len(true))),
        # H1
        n_trunc=int(len(trunc)), trunc_wids=trunc.wid.tolist(),
        trunc_sse_share=float(trunc.sse_hmm.sum() / tot_sse),
        trunc_clip_lb_share=float(df.sse_clip_lb.sum() / tot_sse),
        n_near10=int(len(near)),
        lo_bind_tw=int((df.lo_bind == "tw").sum()), hi_bind_tw=int((df.hi_bind == "tw").sum()),
        # H2
        corr_missing_rmse=float(np.corrcoef(df.gr_missing, df.rmse_hmm)[0, 1]),
        corr_missing_rmse_diff=float(np.corrcoef(df.gr_missing, dd)[0, 1]),
        rmse_himiss=float(np.sqrt(hi_miss.sse_hmm.sum() / (hi_miss.n.sum() + 1e-9))),
        rmse_lomiss=float(np.sqrt(lo_miss.sse_hmm.sum() / lo_miss.n.sum())),
        n_himiss=int(len(hi_miss)),
        # H3
        top10_sse_share=top10_share, top5pct_sse_share=top5pct_share,
        hmm_worse_wells=int((dd > 0).sum()), hmm_better_wells=int((dd < 0).sum()),
        mean_diff_easy=float(dd[easy.index].mean()), n_easy=int(len(easy)),
        mean_diff_hard=float(dd[hard.index].mean()), n_hard=int(len(hard)),
    )
    with open(os.path.join(HERE, "diag_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    ax.plot(np.arange(1, len(ds) + 1), cum.values, lw=2)
    ax.axhline(top10_share, color="r", ls="--", lw=1)
    ax.text(30, top10_share + 0.02, f"top10井 = SSEの{top10_share*100:.0f}%", color="r")
    ax.set_xscale("log"); ax.set_xlabel("井(SSE降順, log)"); ax.set_ylabel("累積SSE比")
    ax.set_title("H3: HMM standalone のテール集中")

    ax = axes[1]
    ax.scatter(df.gr_missing, df.rmse_hmm, s=8, alpha=0.4)
    ax.set_xlabel("evalゾーン GR欠損率"); ax.set_ylabel("per-well HMM RMSE (ft)")
    ax.set_title(f"H2: GR欠損 vs HMM誤差 (ρ={summary['corr_missing_rmse']:.2f})")

    ax = axes[2]
    m = np.minimum(df.margin_lo, df.margin_hi)
    ax.hist(np.clip(m, -50, 150), bins=60)
    ax.axvline(0, color="r", lw=1.5)
    ax.set_xlabel("真TVTのグリッド境界までの最小マージン (ft, 負=帯域外)")
    ax.set_title(f"H1: 帯域切り詰め (境界外={len(trunc)}井, SSE比{summary['trunc_sse_share']*100:.1f}%)")

    fig.suptitle("exp224 HMM 診断 — 改善カタログの裏付け", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "exp224_hmm_diagnosis.png"), dpi=130, bbox_inches="tight")
    print("saved exp224_hmm_diagnosis.png")


if __name__ == "__main__":
    main()

"""
exp141 — exp075 の単一HGB を「wid-fold(=U2Netと同じ緩いCV粒度)」で測り直す。

WHY
---
exp075 の honest CV は **typewell-group fold**(同フィールド井をtrain/valで厳しく分離)。
一方 exp140 の SCA-U2Net は **wid単位 GroupKFold**(同フィールド近傍井がtrain/valに跨る=緩い)。
=> exp140 U2Net(10.18)< exp075 HGB(10.41)の "勝ち" は CVプロトコル差の人工物か、真の改善か。
本exp は **同じHGB・同じ特徴・同じ後処理のまま fold粒度だけ wid に替えて**比較する。

PROTOCOLS
---------
- tw   : typewell-group 5-fold (exp075 既存キャッシュ oof_*.npz を再利用)  = 厳しい
- widA : 標準 GroupKFold(5) on wells (canonical wid-fold, ほぼ均等)         = 緩い
- widB : exp140 が復元した実分割 (per_well_rmse.csv の excl_fold をそのまま)  = U2Netと最大限同条件

各プロトコルで raw HGB OOF と apply_pp(persistence shrink) の pooled TVT RMSE を出す。
raw 同士(=モデル素出力)が U2Net 10.18 と一番フェアな比較。
サニティ: persistence pooled = sqrt(mean(target^2)) == 15.9099。
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075"))
from build_exp070_feats import EXP070_FEATS

EXP075 = os.path.join(ROOT, "EXP", "exp075")
EXP070_NPZ = os.path.join(EXP075, "exp070_feats.npz")
FEATSETS_JSON = os.path.join(EXP075, "feature_sets.json")
PERWELL_CSV = os.path.join(ROOT, "EXP", "exp140", "per_well_rmse.csv")
SETS = ["combined_top50", "combined_top30"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    # --- data (exp075 と同一の組み立て) ---
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    df = E.load_aligned(well, tgt)
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well), "e70 well order mismatch"
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    feature_sets = json.load(open(FEATSETS_JSON))
    well_arr = well
    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)

    def pooled(dd):
        return float(np.sqrt(np.mean((dd - tgt) ** 2)))

    persist = float(np.sqrt(np.mean(tgt ** 2)))
    log(f"SANITY flat-persistence pooled = {persist:.4f} (target 15.9099)")

    # --- fold maps ---
    from sklearn.model_selection import GroupKFold
    uw = np.unique(well)
    fmapA = {}
    for f, (_, te) in enumerate(GroupKFold(5).split(uw, groups=uw)):
        for i in te:
            fmapA[uw[i]] = f
    pw = pd.read_csv(PERWELL_CSV)
    fmapB = dict(zip(pw["wid"].astype(str), pw["excl_fold"].astype(int)))
    miss = [w for w in uw if w not in fmapB]
    assert not miss, f"recovered fold missing {len(miss)} wells"
    log(f"fold sizes  widA(GKF)={np.bincount([fmapA[w] for w in uw]).tolist()}  "
        f"widB(recovered)={np.bincount([fmapB[w] for w in uw]).tolist()}")

    def run_oof(setname, fs, fmap, tag):
        cache = os.path.join(HERE, f"oof_{setname}_{tag}.npz")
        if os.path.exists(cache):
            z = np.load(cache); log(f"[{setname}/{tag}] cached")
            return z["raw"], float(z["raw_rmse"]), float(z["fit_t"])
        log(f"[{setname}/{tag}] training HGB OOF (n_feat={len(fs)}) ...")
        t0 = time.time()
        raw = E.train_hgb_oof(df, fs, well_arr, fmap)
        fit_t = time.time() - t0
        raw_rmse = pooled(raw)
        np.savez_compressed(cache, raw=raw, raw_rmse=raw_rmse, fit_t=fit_t)
        return raw, raw_rmse, fit_t

    rows = []
    for setname in SETS:
        fs = feature_sets[setname]
        # tw-fold: reuse exp075 cache (raw r_raw + pp d_sub1)
        ztw = np.load(os.path.join(EXP075, f"oof_{setname}.npz"))
        tw_raw = float(ztw["r_raw"]); tw_pp = pooled(ztw["d_sub1"])
        rows.append(dict(set=setname, protocol="tw (typewell, exp075)", n=len(fs),
                         raw=tw_raw, pp=tw_pp, fit_s=float(ztw["fit_t"])))
        log(f"[{setname}/tw] raw={tw_raw:.4f} pp={tw_pp:.4f}")
        # wid folds
        for tag, fmap in [("widA", fmapA), ("widB", fmapB)]:
            raw, raw_rmse, fit_t = run_oof(setname, fs, fmap, tag)
            pp = pooled(E.apply_pp(md_since, raw, pf_delta, **E.PP))
            rows.append(dict(set=setname, protocol=f"{tag}", n=len(fs),
                             raw=raw_rmse, pp=pp, fit_s=fit_t))
            log(f"[{setname}/{tag}] raw={raw_rmse:.4f} pp={pp:.4f} ({fit_t:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "results.csv"), index=False)
    print("\n" + "=" * 78)
    print(" exp141: HGB OOF — typewell-fold vs wid-fold (U2Net=10.18 raw, wid-GroupKFold)")
    print("=" * 78)
    print(res.to_string(index=False))
    print("=" * 78)
    print(f" SANITY persistence={persist:.4f} (15.9099)   |  U2Net exp140 wid-fold raw=10.18 / exp075 tw raw=10.47")

    _plot(res, persist)
    print("[save] results.csv, fig_protocol.png")


def _plot(res, persist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    order = ["tw (typewell, exp075)", "widA", "widB"]
    colors = {"tw (typewell, exp075)": "#c0392b", "widA": "#2980b9", "widB": "#27ae60"}
    for ax, setname in zip(axes, ["combined_top50", "combined_top30"]):
        sub = res[res["set"] == setname].set_index("protocol")
        x = np.arange(len(order)); w = 0.36
        raws = [sub.loc[p, "raw"] for p in order]
        pps = [sub.loc[p, "pp"] for p in order]
        b1 = ax.bar(x - w / 2, raws, w, label="raw HGB", color=[colors[p] for p in order], alpha=0.9)
        b2 = ax.bar(x + w / 2, pps, w, label="apply_pp", color=[colors[p] for p in order], alpha=0.45)
        for bs in (b1, b2):
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                        f"{b.get_height():.2f}", ha="center", fontsize=8)
        ax.axhline(10.18, color="purple", ls="--", lw=1.5, label="U2Net exp140 (wid-fold, raw)=10.18")
        ax.set_xticks(x); ax.set_xticklabels(["tw\n(厳)", "widA\nGKF", "widB\n復元"], fontsize=9)
        ax.set_ylabel("pooled TVT RMSE (ft)"); ax.set_title(setname)
        ax.set_ylim(9.8, 11.15); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("exp141 HGB: typewell-fold(厳) → wid-fold(緩, U2Net同条件) で CV が動くか\n"
                 "U2Netの10.18<exp075の10.41がCV粒度の人工物か検証", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(HERE, "fig_protocol.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()

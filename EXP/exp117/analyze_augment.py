"""
exp117 / analyze_augment.py
唯一プラス方向だった augment_k4_a1(距離4近傍 + 同group最近傍1本追加)が
dist_k4 に対して**どの坑道で**効くかを per-well で解剖。exp115 の逸脱坑道と対応するか。
"""
import os, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import group_uk as G  # standalone module

INPUT = G.INPUT
ROOT = G.ROOT


def perwell(files, ref, cloud, vgm, sp, procs=8):
    from multiprocessing import Pool
    out = {}
    with Pool(procs, initializer=G._init, initargs=(ref, cloud, vgm)) as pool:
        for f, res in zip(files, pool.imap(_wrap, [(f, sp) for f in files])):
            if res is not None:
                out[os.path.basename(f).split("__")[0]] = res
    return out


def _wrap(args):
    f, sp = args
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    o = G.predict_well_grp(df, w, G._G["ref"], G._G["cloud"], G._G["vgm"], sp)
    if o is None:
        return None
    pred, anchor, kn = o; ev = ~kn
    return G.rmse(pred[ev], df.TVT.values[ev])


def main():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[BUILD] {len(files)} wells ...", flush=True)
    ref, cloud, clouds = G.build_reference(files)
    vgm = G.fit_global_variograms(ref, clouds, verbose=False)
    groups = G.load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))

    base = perwell(files, ref, cloud, vgm, dict(mode="distance", k=4))
    aug = perwell(files, ref, cloud, vgm, dict(mode="augment", k=4, n_aug=1))

    # 各well: 同group他井が「距離top4の外」にいて augment で追加されたか
    SZ = ref.groupby("grp").size()
    rows = []
    for w in base:
        if w not in aug:
            continue
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        order = np.argsort(d)
        top4 = set(oth.index.values[order[:4]])
        same = oth.grp.values == ref.at[w, "grp"]
        si = np.where(same)[0]
        nearest_same = oth.index.values[si[np.argsort(d[si])]][:1] if len(si) else []
        added = len(nearest_same) and nearest_same[0] not in top4  # augment が実際に1本足したか
        n_same_in_top4 = sum((nm in top4) for nm in oth.index.values[same])
        rows.append(dict(case=w, grp=int(ref.at[w, "grp"]), grp_size=int(SZ[ref.at[w, "grp"]]),
                         rmse_base=base[w], rmse_aug=aug[w], delta=aug[w] - base[w],
                         augment_added=bool(added), n_same_in_top4=int(n_same_in_top4)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "augment_perwell.csv", index=False)

    # exp115 逸脱坑道と対応
    dev_path = ROOT / "EXP" / "exp115" / "deviating_wells.csv"
    dev = set(pd.read_csv(dev_path).case) if dev_path.exists() else set()
    df["deviating"] = df.case.isin(dev)

    print(f"\n=== augment_k4_a1 vs dist_k4 per-well ===")
    print(f"pooled: base→aug 全体は matrix 参照(10.6414→10.6217)")
    print(f"augment が実際に1本追加した坑道: {df.augment_added.sum()}/{len(df)} "
          f"(残りは同group井が既にtop4内 or 同group他井なし=singleton)")
    a = df[df.augment_added]
    print(f"\n--- 追加が起きた坑道のみ(n={len(a)}) ---")
    print(f"  mean Δrmse = {a.delta.mean():+.4f}  (改善={(a.delta<0).sum()} 悪化={(a.delta>0).sum()})")
    print(f"  改善合計={a.delta[a.delta<0].sum():.2f}  悪化合計={a.delta[a.delta>0].sum():.2f}")
    na = df[~df.augment_added]
    print(f"--- 追加なし坑道(n={len(na)}): mean Δ={na.delta.mean():+.5f}(ほぼ0=同一のはず)")
    print(f"\n--- 逸脱坑道(exp115)別 ---")
    for flag, g in df.groupby("deviating"):
        ga = g[g.augment_added]
        print(f"  deviating={flag}: n={len(g)} 追加起きた={len(ga)} mean Δ(追加時)={ga.delta.mean():+.4f}")

    # plot: Δrmse の分布(追加が起きた坑道)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.hist(a.delta, bins=np.linspace(-3, 3, 60), color="C2")
    ax.axvline(0, color="k"); ax.axvline(a.delta.mean(), color="r", ls="--",
                                         label=f"mean {a.delta.mean():+.3f}")
    ax.set_xlabel("Δrmse = augment − dist_k4 (ft, 負=改善)"); ax.set_ylabel("坑道数")
    ax.set_title(f"同group井を1本追加した坑道(n={len(a)})の per-well 効果\n"
                 f"改善{(a.delta<0).sum()} / 悪化{(a.delta>0).sum()} = ほぼ拮抗(小利得)")
    ax.legend()
    ax = axes[1]
    sc = ax.scatter(a.rmse_base, a.rmse_aug, s=18, alpha=0.6,
                    c=a.deviating.map({True: "C3", False: "C0"}))
    lim = [0, max(a.rmse_base.max(), a.rmse_aug.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("dist_k4 per-well RMSE"); ax.set_ylabel("augment per-well RMSE")
    ax.set_title("対角線下=augment改善。赤=逸脱坑道(exp115)")
    fig.tight_layout(); fig.savefig(HERE / "fig_augment_perwell.png", dpi=130)
    plt.close(fig)
    print("\nsaved augment_perwell.csv, fig_augment_perwell.png")


if __name__ == "__main__":
    main()

"""exp197 gap分析: exp197(UK+κ)の巨大 CV-LB ギャップ(9.41→11.37, +1.96)を機序分析。

問い: (1)このギャップは spatial 手法の違いで説明可能か (2)なぜ exp195 の方がギャップが小さいか。

仮説: UK ドリフト = 絶対面クリギング + 大域線形trend。ランダム LOO(=全方位に密ドナー)では
  held-out 井は「内挿」で優秀。だが public test が spatial に偏ると held-out 井は「外挿(端)」に
  なり trend が暴走。exp195 の局所 kNN ドリフトは外挿しても bounded で、遠方は κ→0.11 で
  persistence(転移安全)へ退避。

決定的テスト = SPATIAL-BLOCK holdout(空間的に連続な ~50 井ブロックを丸ごと除外して予測
  → そのブロック井のドナーは片側のみ = 外挿条件, public の spatial subset の相似形)。
  vs ランダム LOO。各手法の pooled RMSE 劣化を比較。

出力: gap_analysis.log / fig_gap.png / per-block 内訳。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
sys.path.insert(0, str(ROOT / "EXP" / "exp196"))
import group_uk as guk
import attribution as at

TRAIN = at.TRAIN
THETA0 = 118.4
KBINS = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])
# exp197 deployed κ(軸A, verify_uk_kappa.py 出力)
KAP197 = np.array([0.7723, 0.7504, 0.8498, 0.6291, 0.3358])
SP = dict(mode="augment", k=4, n_aug=1)
NX, NY = 4, 4                    # 4x4 空間グリッド → ~16 ブロック(各~48井 ≈ public 52)


# ============ UK: deployed pred + raw drift(block/LOO 除外対応) ============
def uk_all(df, w, exclude, ref, cloud, vgm):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    tvt = df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=[x for x in exclude if x in ref.index], errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = guk.select_neighbors(oth.index.values, d, same, SP)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = guk._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < guk.MIN_NB_PTS:
        return None
    preds, knerr = [], []
    for c in guk.FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < guk.MIN_NB_PTS:
            continue
        form_all = guk.krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(guk.rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -guk.DRIFT_CAP, guk.DRIFT_CAP)
    # exp117 deployed: damp × exp(-dist_from_PS/40000) blend
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / 40000.0)
    deployed = wgt * (anchor + drift) + (1.0 - wgt) * anchor
    # exp197: κ(軸A=最近傍参照井距離)
    nbw_arr = list(nbw)
    nbx = ref.loc[nbw_arr, "mx"].to_numpy(); nby = ref.loc[nbw_arr, "my"].to_numpy()
    dd = np.min(np.hypot(Xe[ev, None] - nbx[None, :], Ye[ev, None] - nby[None, :]), axis=1)
    incr = np.diff(drift[ev], prepend=0.0)
    binid = np.digitize(dd, KBINS[1:-1])
    pred197 = anchor + np.cumsum(KAP197[binid] * incr)
    R0 = tvt[ev] - anchor
    dep_rel = deployed[ev] - anchor          # ★ anchor 基準の相対(R0 と揃える)
    p197_rel = pred197 - anchor
    return dict(deployed=dep_rel, p197=p197_rel, R0=R0,
                drift197=np.abs(p197_rel), drift_uk=np.abs(dep_rel))


# ============ exp195: block/LOO 除外対応(field から exclude 井群を除く) ============
def build_exp195():
    train = at._load_train(16)
    field = np.array([(wd["mid"][j, 0], wd["mid"][j, 1], wd["c"][j] / wd["proj"][j], wd["wi"])
                      for wd in train for j in range(16) if abs(wd["proj"][j]) > 0.3])
    return train, field


def knn_ex(field, exclude_idx, mid, min_dist=0.0):
    keep = ~np.isin(field[:, 3], list(exclude_idx))
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    Dh = np.empty(16); dd = np.empty(16)
    for j in range(16):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        kk = min(15, len(cand) - 1)
        sel = cand[np.argpartition(d2[cand], kk)[:15]]
        wts = np.exp(np.maximum(-d2[sel] / (2 * 500.0 ** 2), -700))
        Dh[j] = np.sum(wts * fD[sel]) / np.sum(wts); dd[j] = np.sqrt(np.median(d2[sel]))
    return Dh, dd


def fit_kappa195(train, field, exclude_fn):
    """exp195 deployed κ: buffered-LOO regimes(自井のみ除外)で全 train fit。"""
    REG = [0.0, 1000.0, 1500.0, 2000.0]
    A = np.zeros((5, 5)); y = np.zeros(5)
    for wd in train:
        for R in REG:
            Dh, dd = knn_ex(field, {wd["wi"]}, wd["mid"], min_dist=R)
            g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
            g = np.where(np.abs(wd["proj"][wd["segid"]]) < 0.35, 0.0, g)
            bstep = np.digitize(dd, KBINS[1:-1])[wd["segid"]]
            G = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(5)])
            A += G.T @ G; y += G.T @ wd["R0"]
    return np.linalg.solve(A, y)


def exp195_pred(wd, field, kappa, exclude_idx):
    Dh, dd = knn_ex(field, exclude_idx, wd["mid"], min_dist=0.0)
    g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
    g = np.where(np.abs(wd["proj"][wd["segid"]]) < 0.35, 0.0, g)
    binid = np.digitize(dd, KBINS[1:-1])
    pred = np.cumsum(kappa[binid][wd["segid"]] * g)     # = TVT - anchor
    return pred, wd["R0"]


def rmse_pool(errs):
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e ** 2)))


def main():
    t0 = time.time()
    print("[build] UK ref/vgm/groups + exp195 field ...", flush=True)
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    train195, field = build_exp195()
    kappa195 = fit_kappa195(train195, field, None)
    print(f"  exp195 κ={np.round(kappa195,3).tolist()}  ({time.time()-t0:.0f}s)")

    # --- 空間ブロック(逐次 equal-count グリッド: Xで4帯→各帯内Yで4分割=均等16ブロック) ---
    mx = ref["mx"].to_numpy(); my = ref["my"].to_numpy(); n = len(mx)
    order_x = np.argsort(mx); xband = np.empty(n, int)
    xband[order_x] = (np.arange(n) * NX // n)
    block = np.empty(n, int)
    for xb in range(NX):
        idx = np.where(xband == xb)[0]
        o = idx[np.argsort(my[idx])]
        block[o] = xb * NY + (np.arange(len(o)) * NY // len(o))
    ref["block"] = block
    wname2blk = ref["block"].to_dict()
    wname2idx = {wd["well"]: wd["wi"] for wd in train195}
    blk2idx = {}
    for wd in train195:
        blk2idx.setdefault(wname2blk[wd["well"]], []).append(wd["wi"])
    print(f"  blocks: {ref['block'].nunique()}  sizes={sorted(ref['block'].value_counts().tolist())}")

    # --- 各手法 × {LOO, block} ---
    res = {}
    for mode in ["LOO", "block"]:
        eD, e197, e195, eP = [], [], [], []
        drift197_all, driftuk_all, drift195_all, blk_err_uk = [], [], [], {}
        for i, fp in enumerate(TRAIN):
            w = os.path.basename(fp).split("__")[0]
            blk = wname2blk.get(w, -1)
            exclude_names = {w} if mode == "LOO" else set(ref.index[ref.block == blk])
            exclude_idx = {wname2idx[w]} if mode == "LOO" else set(blk2idx.get(blk, []))
            df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
            o = uk_all(df, w, exclude_names, ref, cloud, vgm)
            if o is None:
                continue
            eD.append(o["deployed"] - o["R0"]); e197.append(o["p197"] - o["R0"])
            eP.append(-o["R0"])
            drift197_all.append(o["drift197"]); driftuk_all.append(o["drift_uk"])
            blk_err_uk.setdefault(blk, []).append((o["deployed"] - o["R0"]))
            wd = train195[wname2idx[w]]
            p195, R0 = exp195_pred(wd, field, kappa195, exclude_idx)
            e195.append(p195 - R0); drift195_all.append(np.abs(p195))
            if (i + 1) % 200 == 0:
                print(f"  {mode} {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)
        res[mode] = dict(
            persist=rmse_pool(eP), uk=rmse_pool(eD), e197=rmse_pool(e197), e195=rmse_pool(e195),
            drift197=float(np.mean(np.concatenate(drift197_all))),
            driftuk=float(np.mean(np.concatenate(driftuk_all))),
            drift195=float(np.mean(np.concatenate(drift195_all))),
            blk_err_uk={b: rmse_pool(v) for b, v in blk_err_uk.items()})

    print("\n" + "=" * 72)
    print("pooled RMSE:   ランダムLOO(密ドナー) → 空間ブロック holdout(片側=外挿)")
    print("=" * 72)
    print(f"  {'method':22s} {'LOO':>9s} {'block':>9s} {'劣化Δ':>9s}   LB")
    lb = {"persist": 15.883, "uk": 11.523, "e197": 11.367, "e195": 10.793}
    cvref = {"persist": 15.9099, "uk": 10.6217, "e197": 9.4091, "e195": 9.7766}
    for key, name in [("persist", "persistence"), ("uk", "exp117 UK"),
                      ("e197", "exp197 UK+κ"), ("e195", "exp195 K16-kNN")]:
        lo = res["LOO"][key]; bl = res["block"][key]
        print(f"  {name:22s} {lo:9.4f} {bl:9.4f} {bl-lo:+9.4f}   LB={lb[key]:.3f} (実CV {cvref[key]:.3f})")
    print("-" * 72)
    print(f"  平均ドリフト量 |pred-anchor|(LOO): UK deployed={res['LOO']['driftuk']:.2f}  "
          f"exp197={res['LOO']['drift197']:.2f}  exp195={res['LOO']['drift195']:.2f} ft")
    print(f"\n[done] {time.time()-t0:.0f}s")
    _plot(res, lb, cvref)


def _plot(res, lb, cvref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    keys = ["persist", "uk", "e197", "e195"]
    names = ["persist", "exp117 UK", "exp197 UK+κ", "exp195 kNN"]
    x = np.arange(len(keys)); wd = 0.26
    ax[0].bar(x - wd, [cvref[k] for k in keys], wd, label="ランダムLOO(実CV)", color="#4c78a8")
    ax[0].bar(x, [res["block"][k] for k in keys], wd, label="空間ブロックholdout", color="#e45756")
    ax[0].bar(x + wd, [lb[k] for k in keys], wd, label="実 public LB", color="#f2b701")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=15)
    ax[0].set_ylabel("pooled RMSE (ft)"); ax[0].legend()
    ax[0].set_title("ランダムLOO vs 空間ブロックholdout vs 実LB\n(ブロックholdout が LB 順位を再現するか)")
    # gap: block-LOO 劣化 vs LB-CV gap
    dblk = [res["block"][k] - res["LOO"][k] for k in keys]
    dlb = [lb[k] - cvref[k] for k in keys]
    ax[1].scatter(dblk, dlb, s=80, color="#e45756")
    for i, n in enumerate(names):
        ax[1].annotate(n, (dblk[i], dlb[i]), fontsize=9, xytext=(4, 4), textcoords="offset points")
    lim = [min(dblk + dlb) - 0.3, max(dblk + dlb) + 0.3]
    ax[1].plot(lim, lim, "k--", lw=1, alpha=0.5)
    ax[1].set_xlabel("空間ブロック劣化 Δ (block−LOO, ft)")
    ax[1].set_ylabel("実 LB−CV ギャップ (ft)")
    ax[1].set_title("空間ブロック劣化 が LB-CV ギャップを説明するか")
    fig.tight_layout(); fig.savefig(HERE / "fig_gap.png", dpi=120)
    print(f"[plot] {HERE / 'fig_gap.png'}")


if __name__ == "__main__":
    main()

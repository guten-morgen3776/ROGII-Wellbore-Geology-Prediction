"""
exp108 — 近傍井「組み合わせ」を複数サンプリング → 各々 Kriging → 平均/重み付き結合(ensemble over neighbor-sets)

ユーザ提案: 現状は単純距離で近傍4井を固定選択。代わりに **近傍井の組み合わせを複数サンプリング**して
それぞれ Kriging 推定し、平均/重み付きで結合する。多様性要因として、単純距離以外に
**距離つきベクトル和で方向性を意識した選択**(directional/coverage-aware)も入れる。

設計(全て leak-free, 全773 honest CV, グローバルバリオグラム=exp107でlocalはNO-GO):
  各 well で M=12 最近傍井プールを作り、そこから複数の **メンバー neighbor-set** を構成:
    near_K  : K最近傍(K∈{3,4,5,6,8})           ← 現行系
    dir_K   : 距離つきベクトル和を最小化する貪欲選択(方向均衡=target を囲む)K∈{4,6}
    bag_j   : 8最近傍からの ランダム4部分集合(j∈0..4, bagging)
  各メンバー = exp104 完全パイプライン(6地層 knerr-blend + cap + damp + flat-blend)で final 予測。
  ★結合は **final レベル**(各メンバーの final を結合)→ 単一 near_4 は exp029 10.6414 を厳密再現。
  結合規則: mean / knerr加重(1/(knerr_min+1)) / inv-var(seed_std的, ここでは メンバー間分散の逆数は使えないので knerr) 。

実行: EXP/exp008/.venv/bin/python EXP/exp108/exp108_compute.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
MPOOL = 12          # 近傍プール
NEAR_KS = [3, 4, 5, 6, 8]
DIR_KS = [4, 6]
N_BAG = 5
BAG_K = 4
BAG_POOL = 8


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def directional_select(cand_names, cx, cy, ref, k):
    """距離つきベクトル和(resultant)を貪欲に最小化=target を囲む方向均衡な K 井。
       w_i=1/dist, û_i=方向。最初は最近傍、以後は running resultant のノルムを最小化する候補を追加。"""
    mx = ref.loc[cand_names, "mx"].values; my = ref.loc[cand_names, "my"].values
    d = np.hypot(mx - cx, my - cy) + 1e-9
    ux = (mx - cx) / d; uy = (my - cy) / d
    w = 1.0 / d
    vx, vy = w * ux, w * uy          # 距離つきベクトル
    chosen = [int(np.argmin(d))]     # 最近傍から
    rx, ry = vx[chosen[0]], vy[chosen[0]]
    while len(chosen) < min(k, len(cand_names)):
        best, bestnorm = None, None
        for i in range(len(cand_names)):
            if i in chosen:
                continue
            nn = np.hypot(rx + vx[i], ry + vy[i])
            if bestnorm is None or nn < bestnorm:
                bestnorm, best = nn, i
        chosen.append(best); rx += vx[best]; ry += vy[best]
    return [cand_names[i] for i in chosen]


def member_final(df, nbw_names, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn):
    """1 neighbor-set の exp104 完全パイプライン final(全点)+ knerr_min(damp用trust)。"""
    nbw = set(nbw_names)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None, None
    ax, ay = Xe[aidx], Ye[aidx]
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], df.TVT_input.values[kn]))
    if not preds:
        return None, None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    kmin = float(knerr.min())
    damp = float(np.clip(1 - (kmin - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    final = wgt * pcap + (1 - wgt) * anchor
    return final, kmin


# ---- 結合する config 群: (name, member_keys, weight_rule) ----
def build_configs():
    bag_keys = [f"bag_{j}" for j in range(N_BAG)]
    near_keys = [f"near_{k}" for k in NEAR_KS]
    cfgs = [
        ("base_near4", ["near_4"], "mean"),                       # = exp029 10.6414 健全性
        ("single_dir4", ["dir_4"], "mean"),                       # 方向選択 単体
        ("single_near8", ["near_8"], "mean"),                     # K=8単体(参考)
        ("bag5_mean", bag_keys, "mean"),                          # bagging 平均
        ("bag5_knerr", bag_keys, "knerr"),                        # bagging knerr加重
        ("kmix3456_mean", ["near_3", "near_4", "near_5", "near_6"], "mean"),
        ("kmix3456_knerr", ["near_3", "near_4", "near_5", "near_6"], "knerr"),
        ("near4_dir4_mean", ["near_4", "dir_4"], "mean"),
        ("near4_dir4_knerr", ["near_4", "dir_4"], "knerr"),
        ("full_mean", ["near_3", "near_4", "near_5", "near_6", "dir_4", "dir_6"] + bag_keys[:3], "mean"),
        ("full_knerr", ["near_3", "near_4", "near_5", "near_6", "dir_4", "dir_6"] + bag_keys[:3], "knerr"),
    ]
    return cfgs


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    aidx = np.where(kn)[0][-1]; anchor = float(df.TVT_input.values[aidx])
    TVT = df.TVT.values
    cx, cy = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - cx, oth.my.values - cy)
    order = np.argsort(dd); names = oth.index.values[order]
    pool = list(names[:MPOOL])
    if len(pool) < max(NEAR_KS):
        return None
    rng = np.random.default_rng(abs(hash(w)) % (2**32))

    # メンバー neighbor-set 構成
    msets = {}
    for k in NEAR_KS:
        msets[f"near_{k}"] = list(names[:k])
    for k in DIR_KS:
        msets[f"dir_{k}"] = directional_select(pool, cx, cy, ref, k)
    for j in range(N_BAG):
        sub = list(rng.choice(BAG_POOL, BAG_K, replace=False))
        msets[f"bag_{j}"] = [pool[i] for i in sub]

    # メンバー final + knerr 計算
    members = {}
    for key, nm in msets.items():
        fin, kmin = member_final(df, nm, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn)
        if fin is not None:
            members[key] = (fin, kmin)

    rec = {"wid": w, "n": int(ev.sum()), "flat": rmse(np.full(ev.sum(), anchor), TVT[ev])}
    # メンバー間 diversity(near_4 まわりの分散, ft^2)
    if all(k in members for k in ["near_3", "near_4", "near_5", "dir_4"]):
        stk = np.stack([members[k][0][ev] for k in ["near_3", "near_4", "near_5", "near_6", "dir_4"] if k in members])
        rec["member_div"] = float(np.mean(np.var(stk, axis=0)))

    for name, keys, rule in build_configs():
        avail = [k for k in keys if k in members]
        if not avail:
            rec[f"rmse_{name}"] = np.nan; continue
        fins = np.stack([members[k][0] for k in avail])     # (M, npts)
        if rule == "mean":
            wv = np.ones(len(avail))
        else:  # knerr
            km = np.array([members[k][1] for k in avail]); wv = 1.0 / (km + 1.0)
        wv = wv / wv.sum()
        ens = (fins * wv[:, None]).sum(0)
        rec[f"rmse_{name}"] = rmse(ens[ev], TVT[ev])
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame(res).set_index("wid")
    well.to_csv(HERE / "exp108_well.csv")
    n = well["n"].values
    def pooled(col):
        v = well[col].values; m = np.isfinite(v)
        return float(np.sqrt(np.sum(v[m] ** 2 * n[m]) / n[m].sum()))
    print(f"\n[exp108] wells={len(well)}  flat pooled={pooled('flat'):.4f} (期待15.9099)")
    if "member_div" in well:
        print(f"[exp108] メンバー間 diversity(near/dir分散) mean={well['member_div'].mean():.3f} ft^2 "
              f"(exp030 seed摂動=0.034ft^2 参考)")
    base = pooled("rmse_base_near4")
    print(f"[exp108] === ensemble config pooled RMSE (base_near4={base:.4f}, exp029=10.6414) ===")
    rows = []
    for name, _, _ in build_configs():
        v = pooled(f"rmse_{name}"); rows.append((name, v, v - base))
    for name, v, dl in sorted(rows, key=lambda t: t[1]):
        flag = "  ★改善" if dl < -0.005 else ("  (≈)" if abs(dl) <= 0.005 else "")
        print(f"   {name:20} = {v:.4f}   Δvs_base={dl:+.4f}{flag}")
    import json
    json.dump({"base": base, "configs": {n: v for n, v, _ in rows}, "flat": pooled("flat")},
              open(HERE / "exp108_summary.json", "w"), indent=2)
    print("[done] exp108_well.csv, exp108_summary.json")


if __name__ == "__main__":
    main()

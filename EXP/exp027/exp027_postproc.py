"""
exp027 — テール破滅の主因 = knerr 起因 damping による「外れアンカーへの引き戻し」の検証

forensics で判明: 多くのテール井は **raw UK が正確**(RMSE 2-16)なのに、
exp021 の後処理  pred = damp*exp(-dist/L)*pred_cap + (1-…)*anchor  の
**damp = clip(1-(knerr_best-3)/20, 0.2, 1)** が、高knerr→damp=0.2 として予測を
**82% アンカー側へ引き戻し**、アンカーが大きく外れている井で誤差を 25-58ft に膨張させる。

本スクリプト: 後処理バリアントを**全773 honest CV**(leak-free)でスイープし、
  - pooled RMSE と worst-tail への効果
  - per-well「damping 起因の誤差膨張」= final_rmse - rawcap_rmse
を定量化。damp はリーク源でない(knerr=既知ゾーンfitのみ)ので、これは正直な実利得。

実行: EXP/exp008/.venv/bin/python EXP/exp027/exp027_postproc.py --procs 9
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa: E402
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, K, MIN, CAP, L = E.FORMS, E.K, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# 各バリアントは (pred_cap, anchor, dist, knerr_best) から eval 予測を作る純関数
def variants_for(pred_cap, anchor, dist, bk):
    base_blend = np.exp(-dist / L)
    damp0 = float(np.clip(1 - (bk - 3) / 20, 0.2, 1.0))
    V = {}
    V["final"]   = damp0 * base_blend * pred_cap + (1 - damp0 * base_blend) * anchor      # exp021 現状
    V["nodamp"]  = base_blend * pred_cap + (1 - base_blend) * anchor                       # damp=1
    for fl in (0.5, 0.8):                                                                  # damp 下限引上げ
        d = float(np.clip(1 - (bk - 3) / 20, fl, 1.0))
        V[f"floor{fl}"] = d * base_blend * pred_cap + (1 - d * base_blend) * anchor
    V["noblend"] = pred_cap.copy()                                                         # 距離blendも除去
    V["nodamp_noblend"] = pred_cap.copy()                                                  # = rawcap(別名)
    return V


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = _G["ref"].drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(dd)[:K]])
    cloud = _G["cloud"]
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0]); nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, _G["vgm"][c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1 / (knerr + 1); wts /= wts.sum()
    pw = (preds * wts[:, None]).sum(0)
    bk = float(knerr.min())
    dr = np.clip(pw - anchor, -CAP, CAP); pcap = anchor + dr
    dist = np.hypot(Xe - ax, Ye - ay)
    V = variants_for(pcap, anchor, dist, bk)
    V["rawuk"] = pw
    out = {"wid": w, "n": int(ev.sum()), "knerr_best": bk, "anchor": float(anchor),
           "flat_rmse": rmse(anchor, TVT[ev]), "true_drift_mean": float(np.mean(TVT[ev] - anchor))}
    ev_pred = {k: v[ev] for k, v in V.items()}
    for k, v in ev_pred.items():
        out[f"rmse_{k}"] = rmse(v, TVT[ev])
    # per-eval-point コンポーネント(任意の floor/trust-signal を UK 再実行なしで再構成可能にする)
    comp = {
        "pcap": pcap[ev].astype(np.float32),
        "blend": np.exp(-dist[ev] / L).astype(np.float32),
        "anchor": np.full(int(ev.sum()), anchor, np.float32),
        "bk": np.full(int(ev.sum()), bk, np.float32),
        "true": TVT[ev].astype(np.float32),
        "wid": np.array([w] * int(ev.sum())),
    }
    return out, {k: v.astype(np.float32) for k, v in ev_pred.items()}, TVT[ev].astype(np.float32), comp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=9); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    recs = [r[0] for r in res]
    R = pd.DataFrame(recs).set_index("wid")
    # pooled (全点連結 = 公式集計と同一)
    vnames = ["final", "nodamp", "floor0.5", "floor0.8", "noblend", "rawuk"]
    pools = {k: [] for k in vnames}; truth = []
    comp_acc = {"pcap": [], "blend": [], "anchor": [], "bk": [], "true": [], "wid": []}
    for _, preds, t, comp in res:
        truth.append(t)
        for k in vnames:
            pools[k].append(preds[k])
        for k in comp_acc:
            comp_acc[k].append(comp[k])
    truth = np.concatenate(truth)
    np.savez_compressed(HERE / "exp027_components.npz",
                        **{k: np.concatenate(v) for k, v in comp_acc.items()})
    print("=" * 70)
    print(f"全773 honest CV pooled RMSE (eval_points={len(truth)})  ※ damp は leak-free")
    print("=" * 70)
    base = rmse(np.concatenate(pools["final"]), truth)
    for k in vnames:
        p = rmse(np.concatenate(pools[k]), truth)
        print(f"  {k:16s} = {p:.4f}   Δ_vs_final={p-base:+.4f}")
    R.to_pickle(HERE / "exp027_postproc.pkl"); R.to_csv(HERE / "exp027_postproc.csv")

    # damping 起因の膨張 = final - rawcap(noblend) per well
    R["inflation"] = R["rmse_final"] - R["rmse_noblend"]
    print("\n-- damping/blend 起因の誤差膨張(final - rawcap)が大きい井 上位15 --")
    cols = ["rmse_final", "rmse_rawuk", "rmse_noblend", "rmse_nodamp", "knerr_best",
            "flat_rmse", "true_drift_mean", "inflation"]
    print(R.sort_values("inflation", ascending=False).head(15)[cols].round(1).to_string())
    n_inflate = int((R["inflation"] > 3).sum())
    print(f"\n  final が rawcap より 3ft 以上悪い(=後処理が壊した)井: {n_inflate}/{len(R)}")
    print(f"  そのうち rawuk_rmse<10 (UKは正確だったのに壊された): "
          f"{int(((R.inflation>3)&(R.rmse_rawuk<10)).sum())}井")

    # nodamp の per-well 勝敗(壊す井がないか=安全性)
    R["d_nodamp"] = R["rmse_nodamp"] - R["rmse_final"]
    print(f"\n-- nodamp の per-well 影響: 改善 {int((R.d_nodamp<-0.5).sum())}井 / "
          f"悪化 {int((R.d_nodamp>0.5).sum())}井 / 中立 {int((R.d_nodamp.abs()<=0.5).sum())}井")
    print("  nodamp が悪化させる井 上位8(安全性チェック):")
    print(R.sort_values("d_nodamp", ascending=False).head(8)[
        ["rmse_final", "rmse_nodamp", "knerr_best", "flat_rmse", "d_nodamp"]].round(1).to_string())
    print("\n[done] wrote exp027_postproc.{pkl,csv}")


if __name__ == "__main__":
    main()

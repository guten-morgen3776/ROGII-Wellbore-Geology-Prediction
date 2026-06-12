"""
exp047 ゲート失敗解析: 「peer がゲートを通過するのに適用すると害になるのはどういう時か」

deploy設定(spatial擬似testバッチ, augment, geomatch, gate0.5)で各井を no-peer / peer 両方予測し、
予測器内部(best_kn→damp, ゲート閾値, 近傍距離, 外挿距離, per-well RMSE と SSE 寄与)を計装ダンプ。
プール −1.43 が隠す「少数大害井」を抽出し、害の条件を特定する。

出力: exp047_gate_diag.csv(per-well 全内部量) / 標準出力に層別サマリ。
使い方: python EXP/exp047/exp047_gate_diag.py --procs 9
"""
from __future__ import annotations
import sys, glob, os, argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp047_peer_aug as P   # 検証済みハーネスの関数を再利用

FORMS = P.FORMS
K = P.K; BLEND_L = P.BLEND_L; DRIFT_CAP = P.DRIFT_CAP; MIN_NB_PTS = P.MIN_NB_PTS


def predict_instrumented(df, w, ref, cloud, vgm, peer_set, gate_mult, use_peer):
    """predict_well の忠実コピー + 内部量を全返し。use_peer=False は no-peer(train K=4のみ)。"""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)

    info = {"w": w, "n_eval": int(ev.sum()), "n_known": int(kn.sum())}
    if use_peer and peer_set:
        isp = np.fromiter((ww in peer_set for ww in oth.index.values), bool, len(oth))
        idx_t = np.where(~isp)[0]; idx_p = np.where(isp)[0]
        ord_t = idx_t[np.argsort(d[idx_t])[:K]]
        nbw_t = set(oth.index.values[ord_t])
        d_gate = (d[ord_t].max() * gate_mult) if len(ord_t) else 0.0
        ord_p = idx_p[np.argsort(d[idx_p])[:K]]
        ord_p = ord_p[d[ord_p] <= d_gate]
        nbw_p = set(oth.index.values[ord_p])
        mask_t = np.fromiter((ww in nbw_t for ww in cloud["W"]), bool, len(cloud["W"]))
        sel_t = P._cap_idx(np.where(mask_t)[0])
        if nbw_p:
            mask_p = np.fromiter((ww in nbw_p for ww in cloud["W"]), bool, len(cloud["W"]))
            sel = np.concatenate([sel_t, P._cap_idx(np.where(mask_p)[0])])
        else:
            sel = sel_t
        info.update(d_nn_train=float(d[idx_t].min()) if len(idx_t) else np.nan,
                    d_kth_train=float(d[ord_t].max()) if len(ord_t) else np.nan,
                    d_gate=float(d_gate),
                    d_nn_peer=float(d[idx_p].min()) if len(idx_p) else np.nan,
                    n_peer_gated=len(nbw_p),
                    peer_dom=int(len(nbw_p) > 0 and len(idx_p) and d[idx_p].min() < d[ord_t].max() * 0.5))
    else:
        # ★真の no-peer = exp029(=clean C0): 近傍探索から peer を除外(train のみ K=4)
        isp = np.fromiter((ww in peer_set for ww in oth.index.values), bool, len(oth))
        idx_t = np.where(~isp)[0]
        ord_t = idx_t[np.argsort(d[idx_t])[:K]]
        nbw = set(oth.index.values[ord_t])
        mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
        sel = P._cap_idx(np.where(mask)[0])
        info.update(d_nn_train=float(d[idx_t].min()) if len(idx_t) else np.nan,
                    d_kth_train=float(d[ord_t].max()) if len(ord_t) else np.nan,
                    d_gate=np.nan, d_nn_peer=np.nan, n_peer_gated=0, peer_dom=0)

    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        pred = np.full(len(df), anchor)
        return pred, ev, TVTin, dict(info, best_kn=np.nan, damp=np.nan, n_pts=len(nX), degenerate=1)

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = P.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(P.rmse(p[kn], TVTin[kn]))
    if not preds:
        pred = np.full(len(df), anchor)
        return pred, ev, TVTin, dict(info, best_kn=np.nan, damp=np.nan, n_pts=len(nX), degenerate=1)

    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = float(knerr.min())
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / BLEND_L)
    pred_f = wgt * pred + (1.0 - wgt) * anchor
    # eval ゾーンの平均外挿距離(アンカーから)/ damp の eval 平均実効重み
    info.update(best_kn=best_kn, damp=damp, n_pts=len(nX), degenerate=0,
                eval_dist_mean=float(dist[ev].mean()), eval_wgt_mean=float(wgt[ev].mean()),
                drift_abs_mean=float(np.abs(drift[ev]).mean()))
    return pred_f, ev, TVTin, info


_G = {}
def _init(ref, cloud, vgm, peer_set, gate_mult):
    _G.update(ref=ref, cloud=cloud, vgm=vgm, peers=peer_set, gate=gate_mult)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out_np = predict_instrumented(df, w, _G["ref"], _G["cloud"], _G["vgm"], _G["peers"], _G["gate"], False)
    out_pk = predict_instrumented(df, w, _G["ref"], _G["cloud"], _G["vgm"], _G["peers"], _G["gate"], True)
    if out_np is None or out_pk is None:
        return None
    pred_np, ev, true, info_np = out_np
    pred_pk, _, _, info_pk = out_pk
    tv = df.TVT.values
    rmse_np = P.rmse(pred_np[ev], tv[ev]); rmse_pk = P.rmse(pred_pk[ev], tv[ev])
    sse_np = float(np.sum((pred_np[ev] - tv[ev]) ** 2)); sse_pk = float(np.sum((pred_pk[ev] - tv[ev]) ** 2))
    anchor = df.TVT_input.values[np.where(ev == False)[0][-1]]   # 最後の既知 = flat persistence
    rmse_flat = P.rmse(np.full(int(ev.sum()), anchor), tv[ev])
    rec = dict(info_pk)  # peer 側の内部量(ゲート/damp)
    rec.update(rmse_np=rmse_np, rmse_pk=rmse_pk, d_rmse=rmse_pk - rmse_np,
               sse_np=sse_np, sse_pk=sse_pk, d_sse=sse_pk - sse_np,
               best_kn_np=info_np["best_kn"], damp_np=info_np["damp"],
               best_kn_pk=info_pk["best_kn"], damp_pk=info_pk["damp"],
               d_damp=info_pk["damp"] - info_np["damp"], rmse_flat=rmse_flat)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--gate-mult", type=float, default=0.5)
    ap.add_argument("--n-batches", type=int, default=16)
    args = ap.parse_args()
    gate = args.gate_mult

    files = sorted(glob.glob(str(P.INPUT / "train" / "*__horizontal_well.csv")))
    ref_full, cloud_full = P.build_reference(files)
    vgm = P.load_variograms()
    assets = P.precompute_geomatch_assets(files)
    f_by_w = {os.path.basename(f).split("__")[0]: f for f in files}
    b_of = P.assign_batches(ref_full, "spatial", args.n_batches, seed=0)

    recs = []
    for b in range(args.n_batches):
        bw = [w for w, l in b_of.items() if l == b]
        if not bw:
            continue
        bfiles = [f_by_w[w] for w in bw]
        ref_b, cloud_b = P.make_batch_structures(bfiles, bw, "geomatch", ref_full, cloud_full, vgm, assets=assets)
        peer_set = set(bw)
        print(f"[batch {b}] wells={len(bfiles)} peers_in_ref={len(peer_set & set(ref_b.index))}", flush=True)
        if args.procs > 1:
            from multiprocessing import Pool
            with Pool(args.procs, initializer=_init, initargs=(ref_b, cloud_b, vgm, peer_set, gate)) as pool:
                rs = [r for r in pool.imap_unordered(_work, bfiles, chunksize=2) if r]
        else:
            _init(ref_b, cloud_b, vgm, peer_set, gate)
            rs = [r for r in (_work(f) for f in bfiles) if r]
        for r in rs:
            r["batch"] = b
        recs.extend(rs)

    dg = pd.DataFrame(recs)
    dg.to_csv(HERE / "exp047_gate_diag.csv", index=False)

    # ---- 集計 ----
    pooled_np = np.sqrt(dg.sse_np.sum() / (dg.n_eval.sum()))
    pooled_pk = np.sqrt(dg.sse_pk.sum() / (dg.n_eval.sum()))
    print("\n" + "=" * 78)
    print(f"pooled  no-peer={pooled_np:.4f}  peer={pooled_pk:.4f}  Δ={pooled_pk-pooled_np:+.4f}")
    print(f"井数 peer採用(n_peer_gated>0) = {(dg.n_peer_gated>0).sum()}/{len(dg)}")
    used = dg[dg.n_peer_gated > 0]
    print(f"  peer採用井の per-well Δrmse: mean={used.d_rmse.mean():+.3f} median={used.d_rmse.median():+.3f}")
    print(f"  害井(Δrmse>+0.5) = {(used.d_rmse>0.5).sum()}  利得井(Δrmse<-0.5) = {(used.d_rmse<-0.5).sum()}")
    print(f"  ★SSE寄与: 害井合計Δsse={used.loc[used.d_rmse>0,'d_sse'].sum():+.0f}  "
          f"利得井合計Δsse={used.loc[used.d_rmse<0,'d_sse'].sum():+.0f}")
    # 害井 vs 利得井の特徴対比
    harm = used[used.d_rmse > 0.5]; gain = used[used.d_rmse < -0.5]
    print("\n[害井 vs 利得井 の特徴 median]")
    cols = ["d_nn_train", "d_kth_train", "d_gate", "d_nn_peer", "n_peer_gated",
            "best_kn_np", "best_kn_pk", "damp_np", "damp_pk", "eval_dist_mean",
            "drift_abs_mean", "rmse_np", "rmse_flat"]
    summ = pd.DataFrame({"harm(Δ>0.5)": harm[cols].median(), "gain(Δ<-0.5)": gain[cols].median()})
    print(summ.to_string())
    # damp逆転の定量: peerでdampが上がった(=外挿を信用)井ほど害か
    used2 = used.copy()
    used2["damp_up"] = used2.damp_pk - used2.damp_np
    print(f"\n[damp逆転] peerでdamp上昇した井 n={(used2.damp_up>0.01).sum()}  "
          f"そのΔrmse mean={used2.loc[used2.damp_up>0.01,'d_rmse'].mean():+.3f}")
    print(f"          damp不変/低下 n={(used2.damp_up<=0.01).sum()}  "
          f"Δrmse mean={used2.loc[used2.damp_up<=0.01,'d_rmse'].mean():+.3f}")
    print(f"  corr(damp_up, d_rmse)={used2.damp_up.corr(used2.d_rmse):+.3f}  "
          f"corr(d_gate, d_rmse)={used2.d_gate.corr(used2.d_rmse):+.3f}  "
          f"corr(d_nn_train, d_rmse)={used2.d_nn_train.corr(used2.d_rmse):+.3f}")
    print("=" * 78)
    print(f"[saved] {HERE/'exp047_gate_diag.csv'}")


if __name__ == "__main__":
    main()

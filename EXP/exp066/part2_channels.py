"""
exp066 / Part2 — 「WHICH(=評価ゾーン絶対 TVT レベル)」を近傍井で説明する各チャネルの分解。

★Part0 で確立した恒等式(corr=1.0000):
    h = Z − Rsurf (Rsurf=subsea 合成構造面, datum-free),  ΔTVT(q)=TVT(q)−last_ti = ΔRsurf − Δz。
    ⇒ WHICH = 構造面の相対起伏 ΔRsurf を当てる問題(Δz は評価ゾーンで既知)。

★3 つの井固有オフセットの整理(Part2 で判明):
    (1) TVT datum b … 井ごと数百ft → 絶対 S 内挿は破綻。Rsurf(subsea)は datum-free で共有=幾何に使える。
    (2) 目標深度    … 井ごとに掘る層が違う → 近傍 h の絶対値は使えない(各近傍の中央値で de-mean)。
    (3) いずれも PS アンカーで相殺。

チャネル(honest leave-one-well-out, 自井除外):
  (0)  persistence       ΔTVT=0                                            … 公式 15.91
  (Fb) follow-bit        ΔRsurf=0 と仮定 = last_ti − Δz                     … 素朴対照(面が水平)
  (A)  geometry(damped)  近傍井 Rsurf を空間内挿し相対起伏 ΔRsurf, 近傍が
                         遠いほど persistence へ減衰(exp004 damp/flat)      … 近傍井『幾何』
  (B)  typewell GR       割当 typewell GR↔TVT に GR 整合(persistence 近傍に拘束)… 近傍なし GR-only
  (C)  neighbor GR-strat  近傍井の (GR, 相対層序高 η=h−median_h) 合成曲線で
                         GR から層序ドリフトを読む                          … ★ユーザー仮説『近傍 GR-TVT 関係』
  (D)  geometry+GR        A の幾何ドリフトと C の GR ドリフトを逆分散ブレンド  … GR は幾何に上乗せできるか

判定: A vs persistence=幾何の説明力 / C vs persistence=近傍GRの説明力 / C vs B=近傍関係は割当typewellより良いか /
      D vs A=GR は幾何に足せるか。
"""
import os, sys, time, argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_cached

HERE = os.path.dirname(os.path.abspath(__file__))


def build_cloud(wells, stride=3):
    Xs, Ys, Rs, Gs, Es, Wd = [], [], [], [], [], []
    for wi, w in enumerate(wells):
        ok = (np.isfinite(w["X"]) & np.isfinite(w["Y"]) & np.isfinite(w["Rsurf"]) & np.isfinite(w["gr"]))
        idx = np.where(ok)[0][::stride]
        hmed = np.nanmedian(w["h"])
        Xs.append(w["X"][idx]); Ys.append(w["Y"][idx]); Rs.append(w["Rsurf"][idx])
        Gs.append(w["gr"][idx]); Es.append(w["h"][idx] - hmed)   # η: 各近傍の目標深度を除いた相対層序高
        Wd.append(np.full(len(idx), wi, np.int32))
    return dict(X=np.concatenate(Xs), Y=np.concatenate(Ys), R=np.concatenate(Rs),
                G=np.concatenate(Gs), E=np.concatenate(Es), W=np.concatenate(Wd))


def tw_gr_at(w, tvt):
    return np.interp(tvt, w["tw_grid"], w["tw_gr"], left=np.nan, right=np.nan)


def channel_B_typewell(w, off_grid, prior_lambda=0.02):
    """follow-bit パス + 一様 level Δ。typewell GR(path+Δ) と観測 GR の相関 − λΔ² を最大化
       (λ で persistence 近傍に弱く拘束=アンカー)。"""
    ev = w["eval_mask"]
    gr_obs = w["gr"][ev]; pres = w["grpresent"][ev]
    path = w["last_ti"] + w["ps_Z"] - w["Z"][ev]
    m = pres & np.isfinite(gr_obs) & np.isfinite(path)
    if m.sum() < 30:
        return np.full(ev.sum(), w["last_ti"])
    go = gr_obs[m] - gr_obs[m].mean(); pa = path[m]
    best_off, best_s = 0.0, -1e9
    for off in off_grid:
        pred = tw_gr_at(w, pa + off); ok = np.isfinite(pred)
        if ok.sum() < 30:
            continue
        pc = pred[ok] - pred[ok].mean()
        c = np.mean(go[ok] * pc) / (np.std(go[ok]) * np.std(pc) + 1e-9)
        s = c - prior_lambda * (off / 10.0) ** 2
        if s > best_s:
            best_s, best_off = s, off
    return np.full(ev.sum(), w["last_ti"] + best_off)


def gr_strat_curve(ng, ne, nbins=24):
    """近傍合成: GR → η(相対層序高)の単調化しない条件付き中央値曲線を作る。"""
    ok = np.isfinite(ng) & np.isfinite(ne)
    ng, ne = ng[ok], ne[ok]
    if len(ng) < 100:
        return None
    edges = np.quantile(ng, np.linspace(0, 1, nbins + 1))
    edges = np.unique(edges)
    if len(edges) < 5:
        return None
    cen = 0.5 * (edges[:-1] + edges[1:])
    val = np.full(len(cen), np.nan)
    for i in range(len(cen)):
        s = (ng >= edges[i]) & (ng < edges[i + 1] if i < len(cen) - 1 else ng <= edges[i + 1])
        if s.sum() >= 20:
            val[i] = np.median(ne[s])
    good = np.isfinite(val)
    if good.sum() < 4:
        return None
    return cen[good], val[good]


def run(wells, KW=24, RAD=4000.0, M=60, gr_bw=8.0, sp_bw=600.0, damp_scale=1200.0,
        cap=60.0, exclude_group=False):
    cloud = build_cloud(wells, stride=3)
    cent = np.array([[w["evX"], w["evY"]] for w in wells])
    cent_tree = cKDTree(cent)
    off_grid = np.arange(-50, 50.1, 2.0)

    keys = ["true", "pers", "Fb", "A", "B", "C", "D", "wid", "between_w",
            "nbr_d", "dz", "drift_g", "drift_c", "conf"]
    out = {k: [] for k in keys}
    t0 = time.time()
    for wi, w in enumerate(wells):
        ev = w["eval_mask"]; n = int(ev.sum())
        xp = w["X"][ev]; yp = w["Y"][ev]; zp = w["Z"][ev]; gp = w["gr"][ev]
        true = w["tvt"][ev]; pers = np.full(n, w["last_ti"])
        xps, yps, zps = w["ps_X"], w["ps_Y"], w["ps_Z"]
        grps = w["gr"][w["ps_mask"]][-1]
        if not np.isfinite(grps):
            grps = np.nanmean(gp)
        dz = zp - zps
        Fb = w["last_ti"] - dz

        _, ii = cent_tree.query(cent[wi], k=min(KW + 80, len(wells)))
        nbrs = []
        for j in np.atleast_1d(ii):
            if j == wi:
                continue
            if exclude_group and wells[j]["group"] == w["group"] and w["group"] >= 0:
                continue
            nbrs.append(j)
            if len(nbrs) >= KW:
                break
        sel = np.isin(cloud["W"], np.array(nbrs, np.int32))
        nx = cloud["X"][sel]; ny = cloud["Y"][sel]; nr = cloud["R"][sel]
        ng = cloud["G"][sel]; ne = cloud["E"][sel]
        din = np.hypot(nx - xps, ny - yps); rin = din <= RAD
        if rin.sum() >= 30:
            nx, ny, nr, ng, ne = nx[rin], ny[rin], nr[rin], ng[rin], ne[rin]
        have = len(nx) >= 30

        # ── (A) damped geometry: ΔRsurf 相対起伏 → 近傍距離で persistence へ減衰 ──
        if have:
            tloc = cKDTree(np.c_[nx, ny]); mm = min(M, len(nx))
            qd, qi = tloc.query(np.c_[xp, yp], k=mm); qd = np.atleast_2d(qd); qi = np.atleast_2d(qi)
            wsp = np.exp(-0.5 * (qd / sp_bw) ** 2)
            Rsp_q = np.sum(wsp * nr[qi], 1) / (np.sum(wsp, 1) + 1e-9)
            pd0, pi0 = tloc.query([xps, yps], k=mm); wsp0 = np.exp(-0.5 * (pd0 / sp_bw) ** 2)
            Rsp_ps = np.sum(wsp0 * nr[pi0]) / (np.sum(wsp0) + 1e-9)
            dRsurf = Rsp_q - Rsp_ps                       # 構造面の相対起伏(推定)
            conf = np.exp(-0.5 * (qd[:, 0] / damp_scale) ** 2)   # 近傍が近いほど信頼
            drift_g = np.clip(dRsurf - dz, -cap, cap)     # ΔTVT 幾何ドリフト = ΔRsurf − Δz
            A = w["last_ti"] + conf * drift_g
            nbr_d = qd[:, 0]
        else:
            A = pers.copy(); drift_g = np.zeros(n); conf = np.zeros(n); nbr_d = np.full(n, np.nan)

        # ── (C) neighbor GR-strat: 近傍合成 GR→η 曲線で層序ドリフトを読む(PS アンカー) ──
        crv = gr_strat_curve(ng, ne) if have else None
        if crv is not None:
            cg, cv = crv
            eta_q = np.interp(gp, cg, cv)
            eta_ps = np.interp(grps, cg, cv)
            drift_c = np.clip(-(eta_q - eta_ps), -cap, cap)   # ΔTVT = −Δη
            C = w["last_ti"] + drift_c
        else:
            drift_c = np.zeros(n); C = pers.copy()

        B = channel_B_typewell(w, off_grid)

        # ── (D) geometry + GR を逆分散風に等重みブレンド(両ドリフトの平均, conf でゲート) ──
        D = w["last_ti"] + 0.5 * (conf * drift_g + drift_c)

        out["true"].append(true); out["pers"].append(pers); out["Fb"].append(Fb)
        out["A"].append(A); out["B"].append(B); out["C"].append(C); out["D"].append(D)
        out["wid"].append(np.full(n, wi)); out["nbr_d"].append(nbr_d)
        out["between_w"].append(np.full(n, np.nanmean(true) - w["last_ti"]))
        out["dz"].append(dz); out["drift_g"].append(conf * drift_g); out["drift_c"].append(drift_c)
        out["conf"].append(conf if have else np.zeros(n))
        if (wi + 1) % 150 == 0:
            print(f"  {wi+1}/{len(wells)}  ({time.time()-t0:.0f}s)")
    for k in out:
        out[k] = np.concatenate(out[k])
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def summarize(out):
    true = out["true"]; base = rmse(out["pers"], true); res = {}
    names = dict(pers="persistence (flat)", Fb="Fb: follow-bit (ΔRsurf=0)",
                 A="A: geometry damped (neighbor surface)", B="B: typewell GR matching (GR-only)",
                 C="C: neighbor GR-strat curve (USER hyp)", D="D: geometry + neighbor-GR")
    for ch in ["pers", "Fb", "A", "B", "C", "D"]:
        r = rmse(out[ch], true)
        res[ch] = dict(name=names[ch], rmse=r, dvs=r - base, var_explained=1 - (r ** 2) / (base ** 2))
    return res, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    ap.add_argument("--kw", type=int, default=24)
    ap.add_argument("--grbw", type=float, default=8.0)
    ap.add_argument("--exclude_group", action="store_true")
    args = ap.parse_args()

    wells = load_cached()
    if args.nwells:
        wells = wells[:args.nwells]
    tag = " [excl same typewell-group]" if args.exclude_group else ""
    print(f"=== exp066 Part2: WHICH channels (n={len(wells)}, KW={args.kw}){tag} ===")
    out = run(wells, KW=args.kw, gr_bw=args.grbw, exclude_group=args.exclude_group)
    res, base = summarize(out)
    print(f"\n{'channel':42} {'RMSE':>8} {'ΔvsPers':>9} {'WHICH説明率':>11}")
    for ch in ["pers", "Fb", "A", "B", "C", "D"]:
        d = res[ch]
        print(f"{d['name']:42} {d['rmse']:8.3f} {d['dvs']:+9.3f} {d['var_explained']*100:10.1f}%")
    pd.DataFrame([dict(channel=ch, **res[ch]) for ch in res]).to_csv(
        os.path.join(HERE, "metrics_channels.csv"), index=False)
    np.savez(os.path.join(HERE, "part2_out.npz"), **out)
    print("\nsaved metrics_channels.csv / part2_out.npz")


if __name__ == "__main__":
    main()

"""
exp189 — leak-free 井選択/重み付けバッテリー(候補=最近傍12井)

per-well に leak-free 信号(pre-PS knerr変種 / backtest)だけで候補12井から選択・重み付けし、
honest 773 pooled RMSE で oracle(exp188: 井選択6.75/単一7.60)にどこまで迫れるかを測る。

方法群:
  refs   : base(dist4)=10.6414検算 / pool12(=prefix_K12 10.8740検算) / arm_r0(最近傍単独=13.7599検算)
  s1_*   : 各スコア argmin の単一井 arm(kn_full/kn_lat/kn_w1000/kn_w2000/bt1000/bt2000/bt_mean/slope/rand)
  top*   : スコア top-m → pooled UK(kn_lat, bt_mean で m=2,3,4; kn_full/kn_w2000 で m=3) + swap + rand4
  greedy : leak-free greedy(目的= subset kn_lat / subset bt_mean, ≤4本)= exp188 greedy の鏡像
  het_*  : 共分散形UK + τ=α·(kn_lat−min) hetero-nugget 重み付け(α=0検算,0.5,1,2,4)
  cmb_*  : 12 arm final の重み結合(power/softmax/top-m等重/median/trimmed/逆分散)
  gate_* : backtest margin で rule vs base をスイッチ / mix_*: base と 50%混合
  o12    : 12候補内の単一井 oracle(参照, リーク)

出力: exp189_well.csv(per-well 全手法), exp189_arm_feats.csv(per-(well,cand) 特徴+label),
      exp189_arms.npz(arm final_ev + base + true_ev; 学習型 learned.py 用)
"""
from __future__ import annotations
import argparse, glob, os, sys, time, warnings, zlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import uklib as U  # noqa: E402

warnings.filterwarnings("ignore")

N_CAND = 12
GREEDY_MAX = 4
BT_FRACS = [0.25, 0.5]  # 既知lateral MDスパンに対する適応カット(絶対ftだと中央値~700ftの
                        # lateralでカット不能井が大量に出る=初回smokeで判明)
BT_MIN_CUT = 150.0
MIN_HELD = 30          # backtest held-out 最少行数
MIN_PRE = 200          # backtest 擬似PS前の最少既知行数
POW_G = [1, 2, 4, 8]
SOFT_T = [0.25, 0.5, 1.0, 2.0]
HET_A = [0.0, 0.5, 1.0, 2.0, 4.0]

_G = {}


def _init(ref, cloud, blocks, vgm):
    _G.update(ref=ref, cloud=cloud, blocks=blocks, vgm=vgm)


def _ols_slope(x, y):
    x = x - x.mean()
    den = (x ** 2).sum()
    return float((x * y).sum() / den) if den > 0 else 0.0


def cap_pair(idxs, aux):
    n = len(idxs)
    if n <= U.N_CAP:
        return idxs, aux
    st = int(np.ceil(n / U.N_CAP))
    return idxs[::st], aux[::st]


def process_well(fpath):
    try:
        return _process(fpath)
    except Exception as e:
        print(f"[ERR] {os.path.basename(fpath)}: {type(e).__name__}: {e}", flush=True)
        return None


def _process(fpath):
    ref = _G["ref"]; cloud = _G["cloud"]; blocks = _G["blocks"]; vgm = _G["vgm"]
    t0 = time.time()
    w = os.path.basename(fpath).split("__")[0]
    df = pd.read_csv(fpath).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    MD = df.MD.values
    TVTin = df.TVT_input.values; TVTtrue = df.TVT.values
    aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
    ax, ay = Xe[aidx], Ye[aidx]
    n_ev = int(ev.sum()); true_ev = TVTtrue[ev]
    dw_full = np.exp(-np.hypot(Xe - ax, Ye - ay) / U.BLEND_L)
    flat_r = U.rmse(np.full(n_ev, anchor), true_ev)
    md_ps = MD[aidx]

    incl = U.incl_deg(df).values
    hor = incl >= U.HOR_THRESH
    lat_kn = kn & hor
    if lat_kn.sum() < 50:
        lat_kn = kn.copy()
    w1000 = lat_kn & (MD >= md_ps - 1000.0)
    w2000 = lat_kn & (MD >= md_ps - 2000.0)
    idx_all = np.arange(len(df))

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    cands = list(names[order[:N_CAND]])
    dists = {nm: float(d[order[i]]) for i, nm in enumerate(cands)}
    tg = ref.at[w, "grp"]
    same_g = {nm: bool(oth.at[nm, "grp"] == tg) for nm in cands}

    # backtest 適応カット: 既知lateral MDスパンの 25%/50%(最低150ft)
    lat_rows = np.where(lat_kn)[0]
    lat_span = float(md_ps - MD[lat_rows[0]]) if len(lat_rows) else 0.0
    bt_cuts = [max(BT_MIN_CUT, f * lat_span) for f in BT_FRACS]

    # ---------------- 評価ヘルパ ----------------
    _cache = {}

    def eval_sel(nms):
        """γ形UK: 戻り dict(final, raw, ks, Bs) or None。
        final=ハーネス準拠(damp あり=デプロイ予測)、raw=damp 無し(スコアリング用)。"""
        key = frozenset(nms)
        if key in _cache:
            return _cache[key]
        res = _eval_sel_uncached(nms)
        _cache[key] = res
        return res

    def _eval_sel_uncached(nms):
        sel = U.wells_to_sel(nms, blocks)
        if len(sel) < U.MIN_NB_PTS:
            return None
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return None
        fs, Bs = fp
        final, ks, P = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw_full)
        raw = U.assemble_raw(P, ks, anchor)
        return dict(final=final, raw=raw, ks=ks, Bs=Bs)

    def ev_rmse(final):
        return U.rmse(final[ev], true_ev)

    def scores_of(res):
        """leak-free スコア群。damp 前 raw で計算(damp 後は遠方行が anchor に潰れ判別力が無い)。"""
        raw = res["raw"]
        r = raw - TVTin
        s = {}
        s["kn_full"] = U.rmse(raw[kn], TVTin[kn])
        s["kn_lat"] = U.rmse(raw[lat_kn], TVTin[lat_kn])
        s["kn_w1000"] = U.rmse(raw[w1000], TVTin[w1000]) if w1000.sum() >= 10 else np.nan
        s["kn_w2000"] = U.rmse(raw[w2000], TVTin[w2000]) if w2000.sum() >= 10 else np.nan
        s["res_std"] = float(np.std(r[lat_kn]))
        m2 = w2000 if w2000.sum() >= 10 else lat_kn
        s["slope"] = _ols_slope(MD[m2] / 1000.0, r[m2])
        s["slope_abs"] = abs(s["slope"])
        return s

    def backtest(res, cut):
        """既知lateral 末尾 cut ft を擬似PSで隠しハーネス完全再現(damp込み)で外挿検証。"""
        cand_rows = np.where(lat_kn & (MD <= md_ps - cut))[0]
        if len(cand_rows) == 0:
            return np.nan
        ps2 = int(cand_rows[-1])
        held = kn & (idx_all > ps2)
        pre = kn & (idx_all < ps2)
        if held.sum() < MIN_HELD or pre.sum() < MIN_PRE:
            return np.nan
        anc2 = float(TVTin[ps2])
        Bs = res["Bs"]
        P2 = anc2 + Bs - Bs[:, ps2][:, None]
        ks2 = np.array([U.rmse(P2[j][pre], TVTin[pre]) for j in range(len(P2))])
        dw2 = np.exp(-np.hypot(Xe - Xe[ps2], Ye - Ye[ps2]) / U.BLEND_L)
        fin2 = U.assemble(P2, ks2, dw2, anc2)
        return U.rmse(fin2[held], TVTin[held])

    # ---------------- refs ----------------
    row = dict(well=w, n_ev=n_ev, flat=flat_r)
    base_res = eval_sel(names[order[:4]])
    if base_res is None:
        return None
    row["base"] = ev_rmse(base_res["final"])
    base_bt = np.nanmean([backtest(base_res, c) for c in bt_cuts])
    p12 = eval_sel(cands)
    row["pool12"] = ev_rmse(p12["final"]) if p12 else row["base"]

    # ---------------- arms(単一井) ----------------
    arm_rows, S, arm_ev, arm_fin_ev = [], {}, {}, {}
    for i, nm in enumerate(cands):
        res = eval_sel([nm])
        if res is None:
            continue
        s = scores_of(res)
        bt_keys = []
        for j, cut in enumerate(bt_cuts):
            s[f"bt_c{j+1}"] = backtest(res, cut)
            bt_keys.append(f"bt_c{j+1}")
        s["bt_mean"] = np.nanmean([s[k] for k in bt_keys])
        lab = ev_rmse(res["final"])
        S[nm] = s; arm_ev[nm] = lab
        arm_fin_ev[nm] = res["final"][ev].astype(np.float32)
        bs, be = blocks[nm]
        arm_rows.append(dict(
            well=w, cand=nm, rank=i, dist=dists[nm], same_group=int(same_g[nm]),
            n_pts=be - bs, **{k: s.get(k, np.nan) for k in
                              ["kn_full", "kn_lat", "kn_w1000", "kn_w2000", "res_std",
                               "slope", "slope_abs", "bt_c1", "bt_c2", "bt_mean"]},
            arm_rmse=lab, n_ev=n_ev,
            d1=float(d[order[0]]), extrap_len=float(MD[ev].max() - md_ps),
            n_kn_lat=int(lat_kn.sum()),
        ))
    if not S:
        return None
    avail = list(S)
    row["arm_r0"] = arm_ev.get(cands[0], np.nan)
    labs = np.array([arm_ev[nm] for nm in avail])
    row["o12_single"] = float(labs.min())

    def score_vec(key):
        return np.array([S[nm].get(key, np.nan) for nm in avail])

    def argmin_nm(key):
        v = score_vec(key)
        if np.all(~np.isfinite(v)):
            return None
        return avail[int(np.nanargmin(v))]

    # ---------------- s1_*(free) ----------------
    for key in ["kn_full", "kn_lat", "kn_w1000", "kn_w2000",
                "bt_c1", "bt_c2", "bt_mean", "slope_abs"]:
        nm = argmin_nm(key)
        row[f"s1_{key}"] = arm_ev[nm] if nm else row["base"]
    rng = np.random.default_rng(zlib.crc32(w.encode()))
    row["s1_rand"] = arm_ev[avail[int(rng.integers(len(avail)))]]

    # 診断: leak-free スコアは真の arm 品質をどれだけランクできるか
    from scipy.stats import spearmanr
    for key in ["kn_lat", "bt_mean"]:
        v = score_vec(key); m = np.isfinite(v)
        row[f"rho_{key}"] = float(spearmanr(v[m], labs[m]).statistic) if m.sum() >= 4 else np.nan
        nm = argmin_nm(key)
        row[f"hit_{key}"] = int(nm == avail[int(labs.argmin())]) if nm else 0
    row["regret_kn_lat"] = row["s1_kn_lat"] - row["o12_single"]

    # ---------------- cmb_*(arm final の重み結合, free) ----------------
    Fe = np.array([arm_fin_ev[nm] for nm in avail], dtype=np.float64)

    def combo(wts):
        wts = np.asarray(wts, float)
        m = np.isfinite(wts) & (wts > 0)
        if m.sum() == 0:
            return row["base"]
        ww = wts[m] / wts[m].sum()
        return U.rmse(ww @ Fe[m], true_ev)

    kv = score_vec("kn_lat"); bv = score_vec("bt_mean")
    for g in POW_G:
        row[f"cmb_powkn_g{g}"] = combo((1.0 / (kv + 1.0)) ** g)
    for T in SOFT_T:
        row[f"cmb_softkn_T{T}"] = combo(np.exp(-(kv - np.nanmin(kv)) / T))
    for g in [2, 4]:
        row[f"cmb_powbt_g{g}"] = combo(np.where(np.isfinite(bv), (1.0 / (bv + 1.0)) ** g, np.nan))
    for T in [0.5, 1.0]:
        row[f"cmb_softbt_T{T}"] = combo(
            np.where(np.isfinite(bv), np.exp(-(bv - np.nanmin(bv)) / T), np.nan))
    ord_kn = np.argsort(np.where(np.isfinite(kv), kv, np.inf))
    for m in [2, 3, 4]:
        wts = np.zeros(len(avail)); wts[ord_kn[:m]] = 1.0
        row[f"cmb_topeq_kn_m{m}"] = combo(wts)
    row["cmb_med_all"] = U.rmse(np.median(Fe, axis=0), true_ev)
    row["cmb_med_top6"] = U.rmse(np.median(Fe[ord_kn[:min(6, len(avail))]], axis=0), true_ev)
    wts = np.zeros(len(avail)); wts[ord_kn[:min(8, len(avail))]] = 1.0
    row["cmb_trim8"] = combo(wts)
    rv = score_vec("res_std")
    row["cmb_invvar"] = combo(1.0 / (rv ** 2 + 1e-6))

    # ---------------- top-m スコア選択 → pooled UK ----------------
    def topm_by(key, m):
        v = score_vec(key)
        if np.all(~np.isfinite(v)):
            return None
        o = np.argsort(np.where(np.isfinite(v), v, np.inf))
        return [avail[j] for j in o[:m]]

    sub_results = {}

    def eval_named(tag, nms, want_bt=False):
        if nms is None:
            row[tag] = row["base"]; return None
        res = eval_sel(nms)
        if res is None:
            row[tag] = row["base"]; return None
        row[tag] = ev_rmse(res["final"])
        sub_results[tag] = (nms, res)
        if want_bt:
            row[tag + "_bt"] = np.nanmean([backtest(res, c) for c in bt_cuts])
        return res

    for m in [2, 3, 4]:
        eval_named(f"top{m}_kn_lat", topm_by("kn_lat", m), want_bt=(m in (2, 3)))
        eval_named(f"top{m}_bt_mean", topm_by("bt_mean", m))
    eval_named("top3_kn_full", topm_by("kn_full", 3))
    eval_named("top3_kn_w2000", topm_by("kn_w2000", 3))
    # swap: dist top4 の最悪knerrメンバー → 圏外最良knerr
    t4 = [nm for nm in cands[:4] if nm in S]
    outs = [nm for nm in avail if nm not in t4]
    if len(t4) == 4 and outs:
        worst = max(t4, key=lambda nm: S[nm]["kn_lat"])
        best_out = min(outs, key=lambda nm: S[nm]["kn_lat"])
        if S[best_out]["kn_lat"] < S[worst]["kn_lat"]:
            eval_named("swap_kn", [nm for nm in t4 if nm != worst] + [best_out])
        else:
            row["swap_kn"] = row["base"]
    else:
        row["swap_kn"] = row["base"]
    eval_named("rand4", list(rng.choice(avail, size=min(4, len(avail)), replace=False)))

    # ---------------- greedy leak-free(exp188 の鏡像) ----------------
    def greedy(objective):
        cur, cur_res, cur_s = [], None, np.inf
        for step in range(GREEDY_MAX):
            best = None
            for nm in avail:
                if nm in cur:
                    continue
                res = eval_sel(cur + [nm])
                if res is None:
                    continue
                sc = objective(res)
                if not np.isfinite(sc):
                    continue
                if best is None or sc < best[1]:
                    best = (nm, sc, res)
            if best is None:
                break
            if step == 0 or best[1] < cur_s:
                cur.append(best[0]); cur_s = best[1]; cur_res = best[2]
            else:
                break
        return cur, cur_res

    g_kn, g_kn_res = greedy(lambda r: U.rmse(r["raw"][lat_kn], TVTin[lat_kn]))
    row["greedy_kn"] = ev_rmse(g_kn_res["final"]) if g_kn_res else row["base"]
    row["greedy_kn_size"] = len(g_kn)
    gkn_bt = np.nanmean([backtest(g_kn_res, c) for c in bt_cuts]) if g_kn_res else np.nan
    g_bt, g_bt_res = greedy(lambda r: np.nanmean([backtest(r, c) for c in bt_cuts]))
    row["greedy_bt"] = ev_rmse(g_bt_res["final"]) if g_bt_res else row["base"]
    row["greedy_bt_size"] = len(g_bt)
    gbt_bt = np.nanmean([backtest(g_bt_res, c) for c in bt_cuts]) if g_bt_res else np.nan

    # ---------------- hetero-nugget(共分散形) ----------------
    nms_s = sorted(cands, key=lambda n: blocks[n][0])
    idxs = np.concatenate([np.arange(*blocks[nm]) for nm in nms_s])
    kmin = np.nanmin(kv)
    kmap = {nm: (S[nm]["kn_lat"] if nm in S else np.nan) for nm in cands}
    tau_full = np.concatenate([
        np.full(blocks[nm][1] - blocks[nm][0],
                (kmap[nm] - kmin) if np.isfinite(kmap[nm]) else 3.0 * kmin + 10.0)
        for nm in nms_s])
    sel_h, tau_h = cap_pair(idxs, tau_full)
    for a in HET_A:
        fp = U.cov_forms_predict_base(sel_h, Xe, Ye, Ze, cloud, vgm, a * tau_h)
        if fp is None:
            row[f"het_a{a}"] = row["base"]; continue
        fs, Bs = fp
        final, _, _ = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw_full)
        row[f"het_a{a}"] = ev_rmse(final)

    # ---------------- gates / mixes ----------------
    def gate(tag_rule, rule_bt):
        r = row[tag_rule]
        if np.isfinite(rule_bt) and np.isfinite(base_bt) and rule_bt < base_bt:
            return r
        return row["base"]

    nm1 = argmin_nm("kn_lat")
    row["gate_s1kn"] = gate("s1_kn_lat", S[nm1]["bt_mean"] if nm1 else np.nan)
    nm2 = argmin_nm("bt_mean")
    row["gate_s1bt"] = gate("s1_bt_mean", S[nm2]["bt_mean"] if nm2 else np.nan)
    row["gate_greedykn"] = gate("greedy_kn", gkn_bt)
    row["gate_greedybt"] = gate("greedy_bt", gbt_bt)
    row["gate_top2kn"] = gate("top2_kn_lat", row.get("top2_kn_lat_bt", np.nan))
    row["gate_top3kn"] = gate("top3_kn_lat", row.get("top3_kn_lat_bt", np.nan))
    base_fin_ev = base_res["final"][ev]
    med = np.median(Fe, axis=0)
    row["mix_base_med"] = U.rmse(0.5 * base_fin_ev + 0.5 * med, true_ev)
    nm1_fin = arm_fin_ev.get(nm1)
    row["mix_base_s1kn"] = (U.rmse(0.5 * base_fin_ev + 0.5 * nm1_fin, true_ev)
                            if nm1_fin is not None else row["base"])
    if g_kn_res is not None:
        row["mix_base_greedykn"] = U.rmse(0.5 * base_fin_ev + 0.5 * g_kn_res["final"][ev],
                                          true_ev)
    else:
        row["mix_base_greedykn"] = row["base"]

    row["base_bt"] = base_bt
    row["sec"] = round(time.time() - t0, 1)
    # npz payload: 12 arms(欠損は base で埋め) + base + true
    Pstack = np.stack([arm_fin_ev.get(nm, base_fin_ev.astype(np.float32)) for nm in cands]
                      + [base_fin_ev.astype(np.float32)])
    return row, arm_rows, (w, Pstack, true_ev.astype(np.float32))


def pooled(df, col):
    m = df[col].notna()
    return float(np.sqrt((df.loc[m, col] ** 2 * df.loc[m, "n_ev"]).sum()
                         / df.loc[m, "n_ev"].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-prefix", default=str(HERE / "exp189"))
    args = ap.parse_args()

    files = sorted(glob.glob(str(U.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[BUILD] reference from {len(files)} wells ...", flush=True)
    ref, cloud, blocks = U.build_reference(files)
    vgm = U.load_variograms()
    groups = U.load_groups()
    ref["grp"] = ref.index.map(lambda x: groups.get(x, -999))
    ev_files = files if args.limit is None else files[: args.limit]
    print(f"[RUN] wells={len(ev_files)} procs={args.procs}", flush=True)

    from multiprocessing import Pool
    rows, feats, npz = [], [], {}
    t0 = time.time()
    with Pool(args.procs, initializer=_init, initargs=(ref, cloud, blocks, vgm)) as pool:
        for i, out in enumerate(pool.imap_unordered(process_well, ev_files, chunksize=1)):
            if out is None:
                continue
            row, arm_rows, (wname, P, tr) = out
            rows.append(row); feats.extend(arm_rows)
            npz[f"{wname}_P"] = P; npz[f"{wname}_t"] = tr
            if (i + 1) % 25 == 0 or (i + 1) == len(ev_files):
                dfr = pd.DataFrame(rows)
                dfr.to_csv(args.out_prefix + "_well.csv", index=False)
                el = time.time() - t0
                print(f"  [{i+1}/{len(ev_files)}] {el/60:.1f}m sec/well={dfr.sec.mean():.1f} "
                      f"base={pooled(dfr,'base'):.4f} s1_kn_lat={pooled(dfr,'s1_kn_lat'):.4f} "
                      f"greedy_kn={pooled(dfr,'greedy_kn'):.4f}", flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(args.out_prefix + "_well.csv", index=False)
    pd.DataFrame(feats).to_csv(args.out_prefix + "_arm_feats.csv", index=False)
    np.savez_compressed(args.out_prefix + "_arms.npz", **npz)

    print("\n=== 検算 ===", flush=True)
    print(f"  base    : {pooled(dfr,'base'):.4f} (exp188/exp029=10.6414)", flush=True)
    print(f"  pool12  : {pooled(dfr,'pool12'):.4f} (exp188 prefix_K12=10.8740)", flush=True)
    print(f"  arm_r0  : {pooled(dfr,'arm_r0'):.4f} (exp188 prefix_K1=13.7599)", flush=True)
    print(f"  het_a0.0: {pooled(dfr,'het_a0.0'):.4f} (≈pool12 なら共分散形は等価)", flush=True)

    print("\n=== ladder(pooled, 全手法) ===", flush=True)
    skip = {"well", "n_ev", "sec", "greedy_kn_size", "greedy_bt_size", "base_bt",
            "rho_kn_lat", "rho_bt_mean", "hit_kn_lat", "hit_bt_mean", "regret_kn_lat",
            "top2_kn_lat_bt", "top3_kn_lat_bt"}
    cols = [c for c in dfr.columns if c not in skip and dfr[c].dtype != object]
    vals = sorted(((pooled(dfr, c), c) for c in cols))
    for v, c in vals:
        print(f"  {c:24s}: {v:.4f}", flush=True)
    print(f"\n[done] wells={len(dfr)} total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()

"""
exp051 — GRエイリアス「区間(zone)」の定義・検出可能性の調査。

問い(ユーザー):
  この PF(exp023) では GR にエイリアス性(GR値→TVT写像が多対一=同じGR値が
  複数のTVTに対応, 非単調 typewell GR(TVT))があるはず。
    (1) exp023 はそのエイリアスに対して何をしているのか?
    (2) そもそもエイリアス性って検出できるのか?
    (3) 「エイリアス区間」というものを定義できるか?

(1)はコード読解で確定(README参照): exp023 は区間を検出せず、全域でGR尤度を
弱く扱う(gs下限10 / d²cap600 / 慣性MOM0.998 / シード温度 / persistence hold)。
本スクリプトは (2)(3) を実装で詰める。

★過去(exp031)は alias_modes/alias_frac を **per-well スカラ**(eval帯GR中央値1個で
全typewellを照合)として定義し、rmse_pf と |rho|≤0.10 で「非分離(confound)」と結論。
本 exp051 の差別化 = **per-MD-step / 区間** としてエイリアスを定義し、その
*空間的集中*(per-well 平均が捨てる情報)が PF 誤差を seed_std 統制下で予測するか、
特に confident-but-wrong(seed_std が原理的に盲目な)区間を捉えられるかを測る。

── 定義(全て test-time 計算可能・leak-free。真TVTは採点のみ)──
入力 = typewell(TVT,GR) と horizontal(MD,X,Y,Z,GR, 既知 TVT_input=anchor)。

  Def A  alias_modes_pt(i) : 各 eval 点 i で、anchor±BAND の TVT 探索帯のうち
         |GR_tw(tvt) − GR_obs_smooth(i)| < gs を満たす **分離した帯(mode)の数**。
         = 「いま自分はどこに居てもおかしくないか」の多値度(exp037 n_alias を点別化)。
         alias_frac_pt(i) = 帯内の合致割合。
  Def B  sens(i)         : 点 i の尤度 L_i(tvt)∝exp(-½((GR_obs−GR_tw)/gs)²) で重み付けた
         局所 typewell 感度 Σ w·|GR_tw'(tvt)|。低い=居る可能性の高い所が平坦
         =移動しても GR が応えない=順写像の SNR が低い(exp050 連鎖律のゲート版)。
  Def C  spread(i)       : 64-seed PF を実走したときの点別 seed 予測ばらつき(尤度加重)。
         エイリアスを PF が *実際に経験する* 動的非識別性(分岐発散)。真値不要。
         (exp031 per_point_probe を 4井→サンプル全体へ拡張)
  Def D  danger(i)       : 合成 = alias_modes_pt × mismatch / (sens+ε)。
         mismatch(i)=|GR_obs(i)−GR_tw(anchor)|/gs。「GRは何か言っているが識別不能」
         =自信満々に誤分岐しやすいレジームの直接検出器(seed_std が逃す CBW 狙い)。

区間(zone) = alias_modes_pt(i) ≥ 2 が連続する MD 区間。

出力:
  zone_well.csv     : 773井の per-well 集約(検出器の per-well スカラ化)。
  perpoint.npz      : サンプル井の per-point 全量(構造 A/B/D + PF spread C + 誤差)。
  examples.npz      : 例示3井の尤度プロファイル L(tvt,i) 等(図の素材)。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp051/aliasing_zones.py [--nproc 9] [--sample 200] [--seeds 64]
"""
import os, sys, glob, time, argparse, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")
EXP031 = os.path.join(ROOT, "EXP", "exp031")

# ── パラメータ ──
TW_STEP = 0.5          # typewell 再標本化 TVT 刻み [ft]
BAND = 50.0            # anchor±BAND の TVT 探索帯 [ft](leak-free, anchor=last TVT_input)
GR_SMOOTH_WIN = 9      # 水平 GR の平滑窓 [≒ft]
SEP = 5.0             # mode 分離: ギャップ<SEP ft の合致帯は同一 mode に併合
LOWSENS = 0.5          # 低感度しきい [API/ft]
EX_WELLS = ["efe96181", "ed6436d6", "86454a6f"]  # 例示: CBW / easy / worst


# ════════════════════════════════════════════════════════════════════════
def load(wid):
    hw = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{wid}__typewell.csv"))
    return hw, tw


def _runs_count(match, step):
    """bool配列の連続Trueランを、ギャップ<SEP のものは併合して数える。"""
    if not match.any():
        return 0
    idx = np.flatnonzero(match)
    # 連続するインデックスをランに分割
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[splits + 1]])
    ends = np.concatenate([idx[splits], [idx[-1]]])
    # ギャップ(ft) < SEP のランを併合
    merged = 1
    for k in range(1, len(starts)):
        gap_ft = (starts[k] - ends[k - 1]) * step
        if gap_ft >= SEP:
            merged += 1
    return merged


def typewell_grid(tw):
    tw_s = tw.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    tvt = tw_s["TVT"].values.astype(float)
    gr = tw_s["GR"].values.astype(float)
    if len(tvt) < 30:
        return None
    grid = np.arange(tvt.min(), tvt.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt, gr)
    # 感度用に軽平滑(1.5ft)した勾配
    s = pd.Series(gr_grid).rolling(3, center=True, min_periods=1).mean().values
    slope = np.gradient(s, grid)
    return grid, gr_grid, np.abs(slope)


def structural_per_point(hw, tw, want_profile=False):
    """構造的エイリアス検出(A/B/D)を eval 各点で計算。leak-free。"""
    g = typewell_grid(tw)
    if g is None:
        return None
    grid, gr_grid, aslope = g
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) == 0:
        return None
    anchor = float(kn.iloc[-1]["TVT_input"])
    last_MD = float(kn.iloc[-1]["MD"])

    # gs(PF/exp031 と同一・leak-free)
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))

    # anchor±BAND の探索帯(typewell グリッドに制限)
    bm = (grid >= anchor - BAND) & (grid <= anchor + BAND)
    if bm.sum() < 5:
        return None
    grid_b = grid[bm]; gr_b = gr_grid[bm]; aslope_b = aslope[bm]
    gr_at_anchor = float(np.interp(anchor, grid, gr_grid))

    # 水平 GR(PF と同じ補間)→ 平滑
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(np.nanmean(tw_gr))
    gr_ev = gr_interp.values.astype(float)[ev.index]
    gr_sm = pd.Series(gr_ev).rolling(GR_SMOOTH_WIN, center=True, min_periods=1).mean().values
    md_ev = ev["MD"].values.astype(float)
    dist = md_ev - last_MD

    n = len(ev)
    alias_modes = np.empty(n); alias_frac = np.empty(n)
    sens = np.empty(n); mismatch = np.empty(n)
    prof = None
    if want_profile:
        # 図用: eval を最大 600 点に間引いた尤度プロファイル
        sub = np.linspace(0, n - 1, min(n, 600)).astype(int)
        prof = {"grid_b": grid_b, "sub": sub, "dist": dist[sub],
                "L": np.empty((len(sub), len(grid_b)))}
        sub_set = {int(k): j for j, k in enumerate(sub)}

    for i in range(n):
        d = (gr_sm[i] - gr_b) / gs
        L = np.exp(-0.5 * np.minimum(d * d, 600.0))
        match = np.abs(gr_b - gr_sm[i]) < gs
        alias_modes[i] = _runs_count(match, TW_STEP)
        alias_frac[i] = float(match.mean())
        wsum = L.sum()
        w = L / wsum if wsum > 0 else np.ones_like(L) / len(L)
        sens[i] = float(np.dot(w, aslope_b))
        mismatch[i] = abs(gr_sm[i] - gr_at_anchor) / gs
        if want_profile and i in sub_set:
            prof["L"][sub_set[i]] = L

    # danger = 多値 × GR乖離 ÷ 局所感度。感度は per-well 相対(平坦さ)で評価する
    # (生の |GR_tw'| は API/ft で井ごとスケールが違うため絶対しきいは無意味)。
    sens_med = float(np.median(sens)) if np.median(sens) > 1e-6 else 1.0
    sens_rel = sens / sens_med
    danger = alias_modes * mismatch / (sens_rel + 0.3)
    out = dict(wid=None, dist=dist, alias_modes=alias_modes, alias_frac=alias_frac,
               sens=sens, sens_rel=sens_rel, mismatch=mismatch, danger=danger,
               gs=gs, anchor=anchor, n=n)
    if want_profile:
        out["prof"] = prof
    return out


def aggregate(pp):
    """per-point 構造量 → per-well スカラ集約。"""
    am, af, se, mm, da = pp["alias_modes"], pp["alias_frac"], pp["sens"], pp["mismatch"], pp["danger"]
    inzone = am >= 2
    # 最長エイリアス区間(連続 inzone の MD 長 ≒ ft)
    longest = 0; cur = 0
    for z in inzone:
        cur = cur + 1 if z else 0
        longest = max(longest, cur)
    return dict(
        wid=pp["wid"], n=pp["n"], gs=pp["gs"],
        alias_modes_mean=float(am.mean()), alias_modes_p90=float(np.percentile(am, 90)),
        alias_frac_mean=float(af.mean()),
        frac_in_zone=float(inzone.mean()), longest_zone_ft=float(longest * 1.0),
        sens_mean=float(se.mean()),
        frac_lowsens=float((se < 0.5 * (np.median(se) + 1e-9)).mean()),
        mismatch_mean=float(mm.mean()), mismatch_p90=float(np.percentile(mm, 90)),
        danger_mean=float(da.mean()), danger_p90=float(np.percentile(da, 90)),
    )


# ── Def C: 64-seed PF の点別 seed-spread(exp031 per_point_probe と数値同一)──
def pf_one(hw, tw, seed, n_particles=500):
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles; rng = np.random.default_rng(seed)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.0)), 1e-300)
        log_lik += np.log(max(float((w * lk).sum()), 1e-300))
        w = w * lk; ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w**2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N); w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]
    return res, log_lik


def pf_probe(wid, n_seeds=64, scale=5.0):
    hw, tw = load(wid)
    ev_mask = hw["TVT_input"].isna().values
    true = hw["TVT"].values.astype(float)[ev_mask]
    kn = hw[hw["TVT_input"].notna()]; last_val = float(kn.iloc[-1]["TVT_input"])
    preds = np.empty((n_seeds, int(ev_mask.sum()))); liks = np.empty(n_seeds)
    for s in range(n_seeds):
        p, ll = pf_one(hw, tw, s); preds[s] = p; liks[s] = ll
    wsd = np.exp((liks - liks.max()) / scale); wsd /= wsd.sum()
    mean = (wsd[:, None] * preds).sum(0)
    spread = np.sqrt((wsd[:, None] * (preds - mean) ** 2).sum(0))
    return dict(wid=wid, spread=spread, err=np.abs(mean - true),
                perr=np.abs(last_val - true), n=int(ev_mask.sum()))


# ════════════════════════════════════════════════════════════════════════
def _worker_struct(args):
    wid, keep_pp = args
    try:
        hw, tw = load(wid)
        pp = structural_per_point(hw, tw)
        if pp is None:
            return None
        pp["wid"] = wid
        agg = aggregate(pp)
        if keep_pp:
            return ("both", agg, {k: pp[k] for k in
                    ("alias_modes", "alias_frac", "sens", "sens_rel", "mismatch", "danger", "dist")} | {"wid": wid})
        return ("agg", agg, None)
    except Exception as e:
        return ("err", {"wid": wid, "error": str(e)}, None)


def _worker_pf(args):
    wid, seeds = args
    try:
        return pf_probe(wid, n_seeds=seeds)
    except Exception as e:
        return {"wid": wid, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=9)
    ap.add_argument("--sample", type=int, default=200, help="per-point PF を回すサンプル井数")
    ap.add_argument("--seeds", type=int, default=64)
    args = ap.parse_args()

    wids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    print(f"[cfg] wells={len(wids)} nproc={args.nproc} sample={args.sample} seeds={args.seeds}", flush=True)

    # サンプル選定: harm井(PFが persistence より≥3ft 悪い) + 例示3井 + ランダムで補充
    feat = pd.read_csv(os.path.join(EXP031, "well_features.csv"))
    harm = feat.loc[feat["rmse_pf"] - feat["rmse_pers"] > 3.0, "wid"].astype(str).tolist()
    rng = np.random.default_rng(0)
    pool = [w for w in wids if w not in set(harm + EX_WELLS)]
    n_extra = max(0, args.sample - len(harm) - len(EX_WELLS))
    extra = rng.choice(pool, size=min(n_extra, len(pool)), replace=False).tolist()
    sample = sorted(set(harm + EX_WELLS + extra))
    sample_set = set(sample)
    print(f"[sample] harm={len(harm)} +ex={len(EX_WELLS)} +rand={len(extra)} = {len(sample)} wells", flush=True)

    # ── 構造的検出(全 773)。サンプル井は per-point も保持 ──
    t0 = time.time()
    aggs, errs, pp_struct = [], [], {}
    tasks = [(w, w in sample_set) for w in wids]
    with ProcessPoolExecutor(max_workers=args.nproc) as ex:
        for i, r in enumerate(ex.map(_worker_struct, tasks), 1):
            if r is None:
                continue
            kind, agg, pp = r
            if kind == "err":
                errs.append(agg); continue
            aggs.append(agg)
            if pp is not None:
                pp_struct[pp["wid"]] = pp
            if i % 100 == 0:
                print(f"  struct {i}/{len(wids)} ({(time.time()-t0)/60:.1f}m)", flush=True)
    pd.DataFrame(aggs).to_csv(os.path.join(HERE, "zone_well.csv"), index=False)
    print(f"[struct] {len(aggs)} ok, {len(errs)} err -> zone_well.csv ({(time.time()-t0)/60:.1f}m)", flush=True)

    # ── Def C: PF seed-spread(サンプルのみ)──
    t1 = time.time()
    pf_rows = {}
    with ProcessPoolExecutor(max_workers=args.nproc) as ex:
        for i, r in enumerate(ex.map(_worker_pf, [(w, args.seeds) for w in sample]), 1):
            if "error" in r:
                continue
            pf_rows[r["wid"]] = r
            if i % 25 == 0:
                print(f"  pf {i}/{len(sample)} ({(time.time()-t1)/60:.1f}m)", flush=True)
    print(f"[pf] {len(pf_rows)} ok ({(time.time()-t1)/60:.1f}m)", flush=True)

    # ── サンプルの per-point 構造 + PF を結合 → perpoint.npz ──
    cols = ("alias_modes", "alias_frac", "sens", "sens_rel", "mismatch", "danger", "dist")
    acc = {c: [] for c in cols}
    for c in ("spread", "err", "perr"):
        acc[c] = []
    bounds = [0]; wlist = []
    for w in sample:
        if w not in pp_struct or w not in pf_rows:
            continue
        s = pp_struct[w]; p = pf_rows[w]
        nmin = min(len(s["alias_modes"]), len(p["spread"]))
        if nmin == 0:
            continue
        for c in cols:
            acc[c].append(s[c][:nmin])
        acc["spread"].append(p["spread"][:nmin])
        acc["err"].append(p["err"][:nmin])
        acc["perr"].append(p["perr"][:nmin])
        bounds.append(bounds[-1] + nmin); wlist.append(w)
    save = {c: np.concatenate(acc[c]) if acc[c] else np.array([]) for c in acc}
    save["bounds"] = np.array(bounds)
    save["wids"] = np.array(wlist)
    np.savez_compressed(os.path.join(HERE, "perpoint.npz"), **save)
    print(f"[perpoint] {len(wlist)} wells, {bounds[-1]} pts -> perpoint.npz", flush=True)

    # ── 例示3井: 尤度プロファイル等 → examples.npz ──
    exsave = {}
    for w in EX_WELLS:
        try:
            hw, tw = load(w)
            pp = structural_per_point(hw, tw, want_profile=True)
            if pp is None:
                continue
            ev_mask = hw["TVT_input"].isna().values
            true = hw["TVT"].values.astype(float)[ev_mask]
            pr = pp["prof"]
            exsave[f"{w}__grid_b"] = pr["grid_b"]
            exsave[f"{w}__L"] = pr["L"]
            exsave[f"{w}__sub_dist"] = pr["dist"]
            exsave[f"{w}__true_sub"] = true[pr["sub"]]
            exsave[f"{w}__dist"] = pp["dist"]
            exsave[f"{w}__alias_modes"] = pp["alias_modes"]
            exsave[f"{w}__true"] = true
            exsave[f"{w}__anchor"] = np.array([pp["anchor"]])
            exsave[f"{w}__gs"] = np.array([pp["gs"]])
            if w in pf_rows:
                exsave[f"{w}__spread"] = pf_rows[w]["spread"]
                exsave[f"{w}__err"] = pf_rows[w]["err"]
        except Exception as e:
            print(f"  example {w} FAILED: {e}", flush=True)
    np.savez_compressed(os.path.join(HERE, "examples.npz"), **exsave)
    print(f"[examples] {len(EX_WELLS)} wells -> examples.npz", flush=True)
    print(f"[done] total {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()

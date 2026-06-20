"""独立再確認 A: artifact補正帯域スイープの敵対的精査。
核心の疑い:
 (Q1) real_dom は err<=2 の井のみ、surr_dom は全井。母数が違う比較で net_dom が
      水増しされていないか? -> 同一(共通)井集合で real/surr dominance を測り直す。
 (Q2) surrogate は公正な null か? typewell側位相破壊で対応を壊しつつ同一bandを通す。
      real と surr を「全井」で比べた純改善は HP<32 で本当に最大か?
 (Q3) honest 主張: 予測時に計算できる dom は本当に良マッチを識別するか。
      盲(blind) global-max が正解か否か(err<=2)を dom で予測する AUC を、
      *全井*(err<=2選別なし)で測る。これは oracle非依存(domは真TVT無しで計算可)。
 (Q4) 精度トレードオフ: blind hit% は HP<32 が broadband に劣るか(94.2 vs 94.8)。
      surrogate hit%(偽nullの盲探索正解率=chance床)も併記。
 (Q5) 一意性gateの実利: dom>=1.5 で採用した井の blind hit%(=真の予測正解率)。
      これが honest に意味ある量。bandで比較。
"""
import sys, time
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match

SEED = 7
N_SURR = 3
MAX_SHIFT = 40
CORR = 2.0  # ±2ft 正解

BANDS = [
    ("broadband", None, None),
    ("HP<16", 16, None),
    ("HP<24", 24, None),
    ("HP<32", 32, None),
    ("HP<48", 48, None),
]


def auc(score, label):
    s = np.asarray(score, float); y = np.asarray(label, float)
    m = ~np.isnan(s) & ~np.isnan(y)
    s, y = s[m], y[m]
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    order = np.argsort(s, kind="mergesort"); sr = s[order]
    rnk = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j < len(s) and sr[j] == sr[i]:
            j += 1
        rnk[i:j] = (i + j - 1) / 2 + 1
        i = j
    ranks = np.empty(len(s)); ranks[order] = rnk
    P = y.sum(); Ng = len(y) - P
    return (ranks[y == 1].sum() - P * (P + 1) / 2) / (P * Ng)


def main():
    rng = np.random.default_rng(SEED)
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    print(f"matchable wells: {len(wells)}", flush=True)

    # 各bandで全井のreal err/dom と surrogate dom + surrogate blind-hit を蓄積
    store = {n: dict(err=[], dom=[], best=[], sdom=[], shit=[]) for n, _, _ in BANDS}
    t0 = time.time()
    for wi, d in enumerate(wells):
        for name, lo, hi in BANDS:
            hb = _match.bandpass(d["h"], lo, hi)
            tb = _match.bandpass(d["tw"], lo, hi)
            sh, c = _match.match_curve(hb, tb, max_shift=MAX_SHIFT)
            e, dom, best = _match.dominance(sh, c)
            store[name]["err"].append(e)
            store[name]["dom"].append(dom)
            store[name]["best"].append(best)
            sdoms, shits = [], []
            for _ in range(N_SURR):
                tsur = _match.phase_surrogate(d["tw"], rng)
                tsb = _match.bandpass(tsur, lo, hi)
                ssh, sc = _match.match_curve(hb, tsb, max_shift=MAX_SHIFT)
                se, sdom, _ = _match.dominance(ssh, sc)
                if np.isfinite(sdom):
                    sdoms.append(sdom)
                    shits.append(1.0 if se <= CORR else 0.0)
            store[name]["sdom"].append(np.mean(sdoms) if sdoms else np.nan)
            store[name]["shit"].append(np.mean(shits) if shits else np.nan)
        if (wi + 1) % 200 == 0:
            print(f"  {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)", flush=True)

    A = {n: {k: np.array(v, float) for k, v in store[n].items()} for n, _, _ in BANDS}

    print("\n========== Q1: real_dom (err<=2のみ) vs (全井) — 母数の影響 ==========")
    print(f"{'band':10s}{'realD(err<=2)':>15s}{'realD(全井)':>13s}{'surrD(全井)':>13s}"
          f"{'net(orig)':>11s}{'net(全井)':>11s}")
    for n, _, _ in BANDS:
        err = A[n]["err"]; dom = A[n]["dom"]; sdom = A[n]["sdom"]
        ok = err <= CORR
        rd_ok = np.nanmedian(dom[ok])
        rd_all = np.nanmedian(dom)
        sd_all = np.nanmedian(sdom)
        net_orig = rd_ok - sd_all       # 元論法(err<=2 real - 全井 surr)
        net_all = rd_all - sd_all       # 同一全井
        print(f"{n:10s}{rd_ok:>15.2f}{rd_all:>13.2f}{sd_all:>13.2f}{net_orig:>11.2f}{net_all:>11.2f}")

    print("\n========== Q3: honest AUC(blind dom -> 全井 err<=2) oracle非依存 ==========")
    print(f"{'band':10s}{'base(hit%)':>11s}{'AUC(real)':>11s}{'AUC(surr)':>11s}")
    for n, _, _ in BANDS:
        err = A[n]["err"]; dom = A[n]["dom"]; sdom = A[n]["sdom"]
        lab = (err <= CORR).astype(float)
        print(f"{n:10s}{np.nanmean(lab)*100:>10.1f}%{auc(dom, lab):>11.3f}{auc(sdom, lab):>11.3f}")

    print("\n========== Q4: blind hit% (盲探索global-max正解) real vs surrogate(chance床) ==========")
    print(f"{'band':10s}{'hit_real%':>11s}{'hit_surr%':>11s}{'lift':>8s}")
    for n, _, _ in BANDS:
        err = A[n]["err"]; shit = A[n]["shit"]
        hr = np.nanmean(err <= CORR) * 100; hs = np.nanmean(shit) * 100
        print(f"{n:10s}{hr:>10.1f}%{hs:>10.1f}%{hr-hs:>+7.1f}")

    print("\n========== Q5: dom>=1.5 gate 採用井の blind hit% (真の実利, oracle非依存の運用) ==========")
    print(f"{'band':10s}{'cov%':>8s}{'勝率(採用井hit%)':>16s}{'非採用hit%':>12s}{'全体hit%':>10s}")
    for n, _, _ in BANDS:
        err = A[n]["err"]; dom = A[n]["dom"]
        m = ~np.isnan(dom) & ~np.isnan(err)
        err, dom = err[m], dom[m]
        sel = dom >= 1.5
        cov = np.mean(sel) * 100
        h_sel = np.mean(err[sel] <= CORR) * 100 if sel.any() else np.nan
        h_non = np.mean(err[~sel] <= CORR) * 100 if (~sel).any() else np.nan
        print(f"{n:10s}{cov:>7.1f}%{h_sel:>15.1f}%{h_non:>11.1f}%{np.mean(err<=CORR)*100:>9.1f}%")

    # === Q6: CV — trainでnet_dom最大の帯域を選びtestで blind-hit-gate実利が再現するか ===
    print("\n========== Q6: 半分割CV x10seed — train net選択, test honest指標 ==========")
    N = len(wells)
    def net_all(sub, n):
        return np.nanmedian(A[n]["dom"][sub]) - np.nanmedian(A[n]["sdom"][sub])
    def auc_sub(sub, n):
        return auc(A[n]["dom"][sub], (A[n]["err"][sub] <= CORR).astype(float))
    picks = {}; te_auc_delta = []
    for seed in range(10):
        r2 = np.random.default_rng(100 + seed)
        idx = r2.permutation(N); tr, te = idx[:N//2], idx[N//2:]
        tr_net = {n: net_all(tr, n) for n, _, _ in BANDS}
        best = max(tr_net, key=lambda k: tr_net[k])
        picks[best] = picks.get(best, 0) + 1
        te_auc_delta.append(auc_sub(te, best) - auc_sub(te, "broadband"))
    print(f"train net最大の選択帯域(10seed): {picks}")
    td = np.array(te_auc_delta)
    print(f"test AUC(best)-AUC(broadband): mean={td.mean():+.3f} min={td.min():+.3f} 全seed>0={np.all(td>0)}")


if __name__ == "__main__":
    main()

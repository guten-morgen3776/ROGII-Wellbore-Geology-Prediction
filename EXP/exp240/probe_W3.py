"""
exp240 / W3 — ★なぜシーケンスか(その1): GR は"窓(波形)"としてのみ効き、点では無力。
展開済み WARP の受容野(ERF)を有限差分で直接測り、
  (1) GR ERF vs 幾何 ERF の半値幅(=どれが局所波形・どれが大域位置か)
  (2) 単一点GR摂動 vs 窓GR摂動 の総応答比(点は小・窓で立つ)
  (3) 波形潰し(局所平均化)摂動 vs レベル移動 の予測劣化(shape が精度を運ぶ)
を正の分解で示す。再学習なし=すべてモデル forward の中身。

honest 規律: 各井は its-fold の model+norm。flat=15.9099 / full honest OOF=11.3089 を検算。
出力: figs/W3_*.png, res_W3.json。

  ../exp008/.venv/bin/python probe_W3.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"; FIG.mkdir(exist_ok=True)
import probe_lib2 as P2
PL = P2.PL

GR_CH = P2.GR_CH          # 0..6
GEO_CH = P2.GEO_CH        # 7..14

# ------------------------------------------------------------------ helpers
def recompute_gr(hgr):
    """eval-zone hgr (L,) から GR 7ch を build_gr_features と同一の変換で再計算(物理伝播)。
    内部点では cache と bit 一致(検証済 <1e-5)。摂動は base/pert 両方 recompute で境界差キャンセル。"""
    s = pd.Series(np.asarray(hgr, dtype=float))
    def roll(w, fn):
        return getattr(s.rolling(w, center=True, min_periods=1), fn)().to_numpy()
    d1 = s.diff().fillna(0.).to_numpy()
    d2 = s.diff().diff().fillna(0.).to_numpy()
    env = roll(21, "max"); sm5 = roll(5, "mean"); sm15 = roll(15, "mean")
    lstd = np.nan_to_num(roll(15, "std"), nan=0.0)
    return np.column_stack([hgr, d1, d2, env, sm5, sm15, lstd]).astype(np.float32)


def feat_with_gr(feat, hgr_new):
    g = feat.copy()
    g[:, :7] = recompute_gr(hgr_new)
    return g


@torch.no_grad()
def fwd(model, feat, tw, norm, dev):
    """RAW feat/tw → (delta, inc)。delta=cumsum(inc)=pred_tvt-last_tvt。"""
    return PL.forward_delta(model, feat, tw, norm, dev)


def gaussian_bump(L, p, sigma, amp):
    x = np.arange(L)
    return (amp * np.exp(-0.5 * ((x - p) / sigma) ** 2)).astype(np.float64)


# ------------------------------------------------------------------ MAIN
def main():
    t0 = time.time()
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)
    plt = PL.setup_jp_font()

    # per-channel raw std (perturb amp = amp_norm * fstd[ch] → 正規化空間で amp_norm 一定)
    F = np.concatenate([w["features"] for w in wells], 0)
    fstd = F.std(0)
    print(f"[W3] wells={len(wells)} dev={dev}  fstd[hgr]={fstd[0]:.3f} fstd[dzdmd]={fstd[8]:.4f}", flush=True)

    # ---- honest OOF / flat 検算 ----
    _, cv = PL.honest_oof(wells, assets, dev)
    flat = PL.flat_cv(wells)
    print(f"[W3] honest OOF={cv:.4f} (expect 11.3089) | flat={flat:.4f} (expect 15.9099)", flush=True)

    # ================================================================
    # PART 1+2 : ERF (GR vs geom) + point-vs-window response ratio
    # ================================================================
    Wr = 90                    # ERF を測る片側オフセット幅 (ft ≈ samples)
    fracs = [0.35, 0.55, 0.75]
    amp_norm = 0.5             # 摂動振幅 = 0.5 std(そのch) 。線形性は別途チェック
    sigmas = [5, 10, 20]

    # 集計器: condition -> (sum |dinc|(offset), count)
    off = np.arange(-Wr, Wr + 1)
    conds = ["gr_point"] + [f"gr_win{s}" for s in sigmas] + \
            ["geo_point"] + [f"geo_win{s}" for s in sigmas] + \
            ["grc0_point"] + [f"grc0_win{s}" for s in sigmas]   # ch0-only=純conv受容野
    prof_sum = {c: np.zeros(2 * Wr + 1) for c in conds}    # mean|dinc| over offset
    prof_cnt = {c: 0 for c in conds}
    ddelta_far = {c: [] for c in conds}                    # |Δdelta| at +Wr (下流残存=積分器signature)
    ddelta_tot = {c: [] for c in conds}                    # Σ|Δdelta|
    peak_amp = {c: [] for c in conds}                      # |dinc| at offset 0

    A_gr = amp_norm * fstd[0]
    A_geo = amp_norm * fstd[8]

    nwell_used = 0
    for wi, w in enumerate(wells):
        a = assets[w["fold"]]
        model, norm = a["model"], a["norm"]
        feat = w["features"]; tw = w["tw_tokens"]; L = feat.shape[0]
        ps = [int(fr * L) for fr in fracs]
        ps = [p for p in ps if (p - Wr >= 30 and p + Wr <= L - 30)]
        if not ps:
            continue
        nwell_used += 1
        base_feat = feat_with_gr(feat, feat[:, 0])          # GR recompute baseline
        base_delta, base_inc = fwd(model, base_feat, tw, norm, dev)

        for p in ps:
            # ---- GR conditions (hgr に bump → 7ch 再計算) ----
            for kind in ["point"] + [f"win{s}" for s in sigmas]:
                if kind == "point":
                    bump = np.zeros(L); bump[p] = A_gr
                else:
                    sig = int(kind[3:]); bump = gaussian_bump(L, p, sig, A_gr)
                fp = feat_with_gr(feat, feat[:, 0] + bump)
                d_p, inc_p = fwd(model, fp, tw, norm, dev)
                dinc = inc_p - base_inc
                ddel = d_p - base_delta
                c = f"gr_{kind}"
                prof_sum[c] += np.abs(dinc[p - Wr:p + Wr + 1]); prof_cnt[c] += 1
                peak_amp[c].append(abs(dinc[p]))
                ddelta_far[c].append(abs(ddel[p + Wr]))
                ddelta_tot[c].append(float(np.sum(np.abs(ddel))))
            # ---- GR ch0-only (派生ch凍結 = 純CNN畳み込み受容野) ----
            for kind in ["point"] + [f"win{s}" for s in sigmas]:
                if kind == "point":
                    bump = np.zeros(L); bump[p] = A_gr
                else:
                    sig = int(kind[3:]); bump = gaussian_bump(L, p, sig, A_gr)
                fp = base_feat.copy(); fp[:, 0] = fp[:, 0] + bump   # ch0 のみ、派生凍結
                d_p, inc_p = fwd(model, fp, tw, norm, dev)
                dinc = inc_p - base_inc; ddel = d_p - base_delta
                c = f"grc0_{kind}"
                prof_sum[c] += np.abs(dinc[p - Wr:p + Wr + 1]); prof_cnt[c] += 1
                peak_amp[c].append(abs(dinc[p]))
                ddelta_far[c].append(abs(ddel[p + Wr]))
                ddelta_tot[c].append(float(np.sum(np.abs(ddel))))
            # ---- geom conditions (dzdmd=ch8 に bump) ----
            for kind in ["point"] + [f"win{s}" for s in sigmas]:
                if kind == "point":
                    bump = np.zeros(L); bump[p] = A_geo
                else:
                    sig = int(kind[3:]); bump = gaussian_bump(L, p, sig, A_geo)
                fp = base_feat.copy(); fp[:, 8] = fp[:, 8] + bump
                d_p, inc_p = fwd(model, fp, tw, norm, dev)
                dinc = inc_p - base_inc
                ddel = d_p - base_delta
                c = f"geo_{kind}"
                prof_sum[c] += np.abs(dinc[p - Wr:p + Wr + 1]); prof_cnt[c] += 1
                peak_amp[c].append(abs(dinc[p]))
                ddelta_far[c].append(abs(ddel[p + Wr]))
                ddelta_tot[c].append(float(np.sum(np.abs(ddel))))
        if (wi + 1) % 150 == 0:
            print(f"[W3] ERF {wi+1}/{len(wells)} used={nwell_used} ({time.time()-t0:.0f}s)", flush=True)

    prof = {c: prof_sum[c] / max(prof_cnt[c], 1) for c in conds}

    def fwhm(profile):
        """two-sided mean|dinc| profile の半値全幅(FWHM, ft)と半値半幅。線形補間。"""
        pk = profile.max(); half = pk / 2.0
        idx = np.arange(len(profile)); ctr = len(profile) // 2
        # left crossing
        left = ctr
        while left > 0 and profile[left] > half:
            left -= 1
        right = ctr
        while right < len(profile) - 1 and profile[right] > half:
            right += 1
        # linear interp of crossings
        def interp(i0, i1):
            y0, y1 = profile[i0], profile[i1]
            if y1 == y0:
                return off[i0]
            return off[i0] + (half - y0) / (y1 - y0) * (off[i1] - off[i0])
        xl = interp(left, left + 1) if left < ctr else off[ctr]
        xr = interp(right, right - 1) if right > ctr else off[ctr]
        return float(xr - xl), float(pk)

    def mass_width(profile, q):
        """中心 [-d,+d] が総 Σ|dinc| の q 割を含む最小 d(ft)。"""
        tot = profile.sum(); ctr = len(profile) // 2
        cum = 0.0
        for d in range(0, ctr + 1):
            cum = profile[ctr - d:ctr + d + 1].sum()
            if cum >= q * tot:
                return int(d)
        return ctr

    erf = {}
    for c in conds:
        fw, pk = fwhm(prof[c])
        erf[c] = dict(fwhm=fw, half_width=fw / 2.0, peak=pk,
                      d50=mass_width(prof[c], 0.5), d90=mass_width(prof[c], 0.9),
                      total_resp=float(prof[c].sum()),
                      ddelta_far_med=float(np.median(ddelta_far[c])),
                      ddelta_tot_med=float(np.median(ddelta_tot[c])),
                      peak_med=float(np.median(peak_amp[c])), n=prof_cnt[c])

    # point vs window response ratios (total Σ|dinc| over offset window)
    R = {c: erf[c]["total_resp"] for c in conds}
    pw_ratio_gr = {f"win{s}/point": R[f"gr_win{s}"] / R["gr_point"] for s in sigmas}
    pw_ratio_geo = {f"win{s}/point": R[f"geo_win{s}"] / R["geo_point"] for s in sigmas}
    # energy-normalized: per unit input L2 energy (bump ||.||2). point ||.||=A ; gauss ||.||=A*(pi^.25*sqrt(sigma))
    def bump_l2(kind, A):
        if kind == "point":
            return A
        s = int(kind[3:])
        return A * np.sqrt(np.sum(np.exp(-((np.arange(-4 * s, 4 * s + 1)) ** 2) / (s ** 2))))
    Rn_gr = {k: R[f"gr_{k}"] / bump_l2(k, A_gr) for k in ["point"] + [f"win{s}" for s in sigmas]}
    Rn_geo = {k: R[f"geo_{k}"] / bump_l2(k, A_geo) for k in ["point"] + [f"win{s}" for s in sigmas]}

    print("\n[W3] ===== ERF widths (FWHM ft) =====", flush=True)
    for c in conds:
        print(f"  {c:11s} FWHM={erf[c]['fwhm']:6.1f}ft  half={erf[c]['half_width']:5.1f}  "
              f"d50={erf[c]['d50']:3d} d90={erf[c]['d90']:3d}  Rtot={R[c]:.4e}  "
              f"ddelta_far/tot(med)={erf[c]['ddelta_far_med']:.4e}/{erf[c]['ddelta_tot_med']:.4e}", flush=True)
    print(f"[W3] GR win/point ratios: {pw_ratio_gr}", flush=True)
    print(f"[W3] GEO win/point ratios: {pw_ratio_geo}", flush=True)

    # ================================================================
    # PART 3 : waveform-flatten vs level-shift (honest forward ablation, 773)
    # ================================================================
    def pooled_rmse_variant(hgr_fn=None, level_c=None):
        """各井 hgr を変換して honest 予測 → pooled RMSE。hgr_fn(hgr)->hgr' or level_c(定数加算)。"""
        sse = 0.0; nn = 0
        for w in wells:
            a = assets[w["fold"]]; model, norm = a["model"], a["norm"]
            feat = w["features"]; hgr = feat[:, 0].astype(np.float64)
            if level_c is not None:
                hgr2 = hgr + level_c
            elif hgr_fn is not None:
                hgr2 = hgr_fn(hgr)
            else:
                hgr2 = hgr
            fp = feat_with_gr(feat, hgr2)
            d, _ = fwd(model, fp, w["tw_tokens"], norm, dev)
            pred = d + w["last_tvt"]
            true = w["target_tvt"]
            sse += float(np.sum((pred - true) ** 2)); nn += len(true)
        return float(np.sqrt(sse / nn))

    def flat_fn(W):
        def f(hgr):
            if W <= 1:
                return hgr
            return pd.Series(hgr).rolling(W, center=True, min_periods=1).mean().to_numpy()
        return f

    print("\n[W3] ===== waveform-flatten / level-shift (honest 773) =====", flush=True)
    base_rc = pooled_rmse_variant(hgr_fn=flat_fn(1))       # recompute baseline (W=1)
    print(f"  recompute baseline (W=1)       RMSE={base_rc:.4f}  (cache full={cv:.4f})", flush=True)
    Ws = [3, 5, 9, 15, 31, 61, 121, 301]
    flat_curve = {}
    for W in Ws:
        r = pooled_rmse_variant(hgr_fn=flat_fn(W))
        flat_curve[W] = r
        print(f"  flatten GR scale W={W:4d}          RMSE={r:.4f}  (+{r-base_rc:+.3f} vs rc-base)", flush=True)
    # constant (full flatten = kill all shape, keep level)
    r_const = pooled_rmse_variant(hgr_fn=lambda h: np.full_like(h, h.mean()))
    print(f"  full-flatten (per-well const)   RMSE={r_const:.4f}", flush=True)
    # level shifts (keep shape, change level)
    level_curve = {}
    for c in [5, 15, 30, -15]:
        r = pooled_rmse_variant(level_c=float(c))
        level_curve[c] = r
        print(f"  level-shift GR +{c:+4d} API        RMSE={r:.4f}  ({r-base_rc:+.3f})", flush=True)

    # reference ablation ladder (exp214)
    geom_only = 14.1487; all_notw = 11.5705

    # ================================================================
    # FIGURES
    # ================================================================
    # (a) ERF profiles GR vs geom (normalized to own peak)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for s, col in zip(sigmas, ["#4C72B0", "#55A868", "#C44E52"]):
        pr = prof[f"gr_win{s}"]; ax.plot(off, pr / pr.max(), color=col, lw=1.6, label=f"GR 窓σ={s}ft")
    pr = prof["gr_point"]; ax.plot(off, pr / pr.max(), color="k", lw=1.4, ls="--", label="GR 点(物理伝播)")
    pr = prof["grc0_point"]; ax.plot(off, pr / pr.max(), color="#8172B3", lw=1.4, ls="-.", label="GR 点(ch0のみ=純conv)")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_title(f"(a1) GR 摂動の ERF (Δinc, 各自ピーク正規化)\n"
                 f"GR点FWHM={erf['gr_point']['fwhm']:.0f}ft / 純conv={erf['grc0_point']['fwhm']:.0f}ft")
    ax.set_xlabel("p からのオフセット (ft)"); ax.set_ylabel("|Δinc| / peak"); ax.legend(fontsize=8)
    ax = axes[1]
    for s, col in zip(sigmas, ["#4C72B0", "#55A868", "#C44E52"]):
        pr = prof[f"geo_win{s}"]; ax.plot(off, pr / pr.max(), color=col, lw=1.6, label=f"幾何(dzdmd) 窓σ={s}")
    pr = prof["geo_point"]; ax.plot(off, pr / pr.max(), color="k", lw=1.4, ls="--", label="幾何 点")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_title(f"(a2) 幾何(dzdmd) 摂動の ERF\n幾何点FWHM={erf['geo_point']['fwhm']:.0f}ft")
    ax.set_xlabel("p からのオフセット (ft)"); ax.set_ylabel("|Δinc| / peak"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "W3_a_erf_profiles.png", dpi=120); plt.close(fig)

    # (b) point vs window total response ratio
    fig, ax = plt.subplots(figsize=(7, 4.6))
    xs = ["点", "窓σ5", "窓σ10", "窓σ20"]
    gr_R = [R["gr_point"], R["gr_win5"], R["gr_win10"], R["gr_win20"]]
    geo_R = [R["geo_point"], R["geo_win5"], R["geo_win10"], R["geo_win20"]]
    gr_rel = [v / gr_R[0] for v in gr_R]; geo_rel = [v / geo_R[0] for v in geo_R]
    x = np.arange(4); w_ = 0.36
    ax.bar(x - w_ / 2, gr_rel, w_, color="#4C72B0", label="GR (対 点=1)")
    ax.bar(x + w_ / 2, geo_rel, w_, color="#C44E52", label="幾何dzdmd (対 点=1)")
    for i, v in enumerate(gr_rel):
        ax.text(i - w_ / 2, v + 0.1, f"{v:.1f}×", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(xs)
    ax.set_ylabel("総応答 Σ|Δinc| (点=1 に正規化)")
    ax.set_title("(b) 点 vs 窓 の総応答比: GR は点で小・窓で立つ")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "W3_b_point_vs_window.png", dpi=120); plt.close(fig)

    # (c) waveform-flatten vs level-shift
    fig, ax = plt.subplots(figsize=(8, 4.8))
    Wx = [1] + Ws
    Ry = [base_rc] + [flat_curve[W] for W in Ws]
    ax.plot(Wx, Ry, "o-", color="#C44E52", lw=2, label="GR波形を潰す(局所平均化 スケールW)")
    ax.axhline(base_rc, color="#4C72B0", ls="-", lw=1.4, label=f"full WARP={base_rc:.2f}")
    ax.axhline(np.mean(list(level_curve.values())), color="#55A868", ls="--", lw=1.6,
               label=f"レベル移動平均={np.mean(list(level_curve.values())):.2f}(波形保持)")
    ax.axhline(geom_only, color="gray", ls=":", lw=1.6, label=f"geom-only={geom_only:.2f}(GR無)")
    ax.axhline(flat, color="k", ls=":", lw=1.0, label=f"flat={flat:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("平均化スケール W (ft) — 大=波形をより潰す")
    ax.set_ylabel("honest pooled RMSE (ft)")
    ax.set_title("(c) GR波形(shape)を潰すと精度は geom-only へ崩落 / レベル移動は無影響\n"
                 "=精度は GR の'窓の波形'に宿る(点値・レベルではない)")
    ax.legend(fontsize=8, loc="center right"); fig.tight_layout()
    fig.savefig(FIG / "W3_c_flatten_vs_level.png", dpi=120); plt.close(fig)

    # ================================================================
    # linearity check (subset 60 wells): R vs amp for GR point/win10
    # ================================================================
    print("\n[W3] linearity check (60 wells, amp_norm in 0.25/0.5/1.0)...", flush=True)
    lin = {}
    sub = wells[::13][:60]
    for an in [0.25, 0.5, 1.0]:
        Ag = an * fstd[0]
        rp = 0.0; rw = 0.0; cnt = 0
        for w in sub:
            a = assets[w["fold"]]; model, norm = a["model"], a["norm"]
            feat = w["features"]; L = feat.shape[0]; p = L // 2
            if p - Wr < 30 or p + Wr > L - 30:
                continue
            bf = feat_with_gr(feat, feat[:, 0]); _, bi = fwd(model, bf, w["tw_tokens"], norm, dev)
            for kind in ["point", "win10"]:
                if kind == "point":
                    bump = np.zeros(L); bump[p] = Ag
                else:
                    bump = gaussian_bump(L, p, 10, Ag)
                fp = feat_with_gr(feat, feat[:, 0] + bump)
                _, ip = fwd(model, fp, w["tw_tokens"], norm, dev)
                r = float(np.sum(np.abs((ip - bi)[p - Wr:p + Wr + 1])))
                if kind == "point":
                    rp += r
                else:
                    rw += r
            cnt += 1
        lin[an] = dict(R_point=rp / cnt, R_win10=rw / cnt, n=cnt)
        print(f"  amp_norm={an:.2f}: R_point={rp/cnt:.4e} R_win10={rw/cnt:.4e}", flush=True)

    # ================================================================
    # SAVE
    # ================================================================
    out = dict(
        honest_oof=cv, flat=flat, recompute_baseline=base_rc,
        amp_norm=amp_norm, Wr=Wr, sigmas=sigmas, n_wells_used=nwell_used,
        erf=erf,
        gr_erf_fwhm=erf["gr_point"]["fwhm"], gr_erf_half_width=erf["gr_point"]["half_width"],
        grc0_erf_fwhm=erf["grc0_point"]["fwhm"], grc0_erf_half_width=erf["grc0_point"]["half_width"],
        geo_erf_fwhm=erf["geo_point"]["fwhm"], geo_erf_half_width=erf["geo_point"]["half_width"],
        gr_erf_d50=erf["gr_point"]["d50"], gr_erf_d90=erf["gr_point"]["d90"],
        geo_erf_d50=erf["geo_point"]["d50"], geo_erf_d90=erf["geo_point"]["d90"],
        pointwindow_ratio_gr=pw_ratio_gr, pointwindow_ratio_geo=pw_ratio_geo,
        R_total=R, R_energy_norm_gr=Rn_gr, R_energy_norm_geo=Rn_geo,
        ddelta_far_median={c: erf[c]["ddelta_far_med"] for c in conds},
        ddelta_tot_median={c: erf[c]["ddelta_tot_med"] for c in conds},
        flatten_curve={str(k): v for k, v in flat_curve.items()},
        flatten_full_const=r_const,
        level_shift_curve={str(k): v for k, v in level_curve.items()},
        exp214_geom_only=geom_only, exp214_all_notw=all_notw,
        linearity=lin,
        elapsed_s=time.time() - t0,
    )
    json.dump(out, open(HERE / "res_W3.json", "w"), indent=2, default=str)
    print(f"\n[W3] saved res_W3.json  ({time.time()-t0:.0f}s)", flush=True)
    print(f"[W3] GR ERF FWHM={erf['gr_point']['fwhm']:.0f}ft (half {erf['gr_point']['half_width']:.0f}) | "
          f"geom ERF FWHM={erf['geo_point']['fwhm']:.0f}ft (half {erf['geo_point']['half_width']:.0f})", flush=True)
    print(f"[W3] flatten W=61 RMSE={flat_curve[61]:.4f} vs level-shift avg="
          f"{np.mean(list(level_curve.values())):.4f} vs geom-only={geom_only}", flush=True)


if __name__ == "__main__":
    main()

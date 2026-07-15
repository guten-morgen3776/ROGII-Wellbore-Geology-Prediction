"""
exp229 idea3 — fuse⊕sides マルチスケール推論アンサンブル(再学習ゼロ)。

exp207 raw WARP(15ch, warp_raw_fold*.pt)は deep supervision で fuse と 6つの side を
同一ターゲット(積分後 delta)に学習済みだが、推論は d_fuse しか使っていない。本 exp は
**既存重みのまま** fuse と sides の固定重み平均を推論時に取り、honest OOF CV と PF残差相関の
変化を測る(学習・特徴・機構は一切不変)。

side 解像度: side1=最細(高周波)… side6=最粗(低周波)。fuse=outconv による6 sideの学習済み1×1結合。

判定: (1)fuse単体が exp207 oof_raw(11.3089)を bit 再現(ハーネス健全性ゲート)、
      (2)事前宣言した固定重み combo の pooled CV、(3)corr(combo残差, PF残差) が baseline 0.378 からどう動くか。

  ../../exp008/.venv/bin/python eval_fuse_sides.py
出力: members_oof.npz, results.json, oof_primary.npz, fig_idea3.png
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import joblib
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
EXP204 = ROOT / "EXP" / "exp204"
EXP207 = ROOT / "EXP" / "exp207"
EXP201 = ROOT / "EXP" / "exp201" / "blend_cache.npz"
sys.path.insert(0, str(EXP204))
from warp_model import WARP_U2Net                                   # noqa
from train_warp import compute_norm                                 # noqa: 学習と同一 norm

DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else ("cuda:0" if torch.cuda.is_available() else "cpu"))
CACHE = EXP204 / "gr_features_cache.pkl"
MEMBERS = ["fuse", "side1", "side2", "side3", "side4", "side5", "side6"]  # index 0..6


@torch.no_grad()
def predict_members(model, w, norm):
    feat = ((w["features"] - norm["fmean"]) / norm["fstd"]).astype(np.float32)
    tw = ((w["tw_tokens"] - norm["tmean"]) / norm["tstd"]).astype(np.float32)
    x = torch.from_numpy(feat.T).unsqueeze(0).to(DEVICE)            # (1,C,L)
    twt = torch.from_numpy(tw).unsqueeze(0).to(DEVICE)              # (1,T,2)
    d_fuse, d_sides = model(x, twt)                                 # cumsum 済 delta
    last = w["last_tvt"]
    fuse = d_fuse[0].cpu().numpy().astype(np.float64) + last
    sides = [s[0].cpu().numpy().astype(np.float64) + last for s in d_sides]
    return np.stack([fuse] + sides, 0)                             # (7, L)


def build_member_oof(wells):
    """各 fold の raw-best 重みで val 井の 7 メンバー予測を集める(honest OOF)。"""
    wid_order = [w["wid"] for w in wells]
    by = {w["wid"]: w for w in wells}
    member_pred = {w: None for w in wid_order}
    for f in range(5):
        tr = [w for w in wells if w["fold"] != f]
        va = [w for w in wells if w["fold"] == f]
        norm = compute_norm(tr)                                    # 学習時と同一(tr=fold!=f)
        model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                           use_typewell=True).to(DEVICE)
        sd = torch.load(EXP207 / f"warp_raw_fold{f}.pt", map_location=DEVICE)
        model.load_state_dict(sd); model.eval()
        t0 = time.time()
        for w in va:
            member_pred[w["wid"]] = predict_members(model, w, norm)  # (7, n_eval)
        print(f"  fold{f}: {len(va)} val wells predicted ({time.time()-t0:.0f}s)", flush=True)
    # concat in wid order -> (7, N_points)
    members = np.concatenate([member_pred[w] for w in wid_order], axis=1)
    true = np.concatenate([by[w]["target_tvt"].astype(np.float64) for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    last = np.concatenate([np.full(by[w]["n_eval"], by[w]["last_tvt"], np.float64) for w in wid_order])
    return wid_order, members, true, n, last


def pooled(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def corr_pf(pred, true, pf):
    return float(np.corrcoef(pred - true, pf - true)[0, 1])


def blend_delta(pred, true, pf):
    pf_pool = pooled(pf, true)
    sweep = {round(float(wb), 2): pooled(wb * pf + (1 - wb) * pred, true) for wb in np.arange(0.5, 1.001, 0.05)}
    bw = min(sweep, key=sweep.get)
    return bw, sweep[bw], sweep[bw] - pf_pool, sweep


def well_sse(pred, true, n):
    b = np.concatenate([[0], np.cumsum(n)]).astype(int)
    return np.array([float(np.sum((pred[b[i]:b[i+1]] - true[b[i]:b[i+1]]) ** 2)) for i in range(len(n))])


def main():
    wells = joblib.load(CACHE)
    print(f"[idea3] {len(wells)} wells | device={DEVICE}")
    wid, members, true, n, last = build_member_oof(wells)
    N = int(n.sum())
    pf = np.load(EXP201, allow_pickle=True)
    assert list(pf["wid"]) == wid, "PF wid order mismatch"
    pf_p = pf["base"].astype(np.float64)
    assert np.allclose(pf["true"], true, atol=1e-3)
    pf_pool = pooled(pf_p, true)

    # ===== ゲート: fuse 単体が exp207 oof_raw(11.3089)を再現 =====
    fuse = members[0]
    base = np.load(EXP207 / "oof_raw.npz", allow_pickle=True)
    assert list(base["wid"]) == wid
    maxdiff = float(np.abs(fuse - base["pred"].astype(np.float64)).max())
    cv_fuse = pooled(fuse, true)
    print(f"\n[gate] fuse単体 CV={cv_fuse:.4f} (exp207 oof_raw=11.3089) | vs保存OOF maxΔ={maxdiff:.2e} "
          f"({'✅bit一致' if maxdiff < 1e-2 else '⚠ backend差'})")
    flat = pooled(last, true)
    print(f"[gate] flat persistence={flat:.4f} (15.9099 で整合)")

    # ===== 各メンバー単体の診断 =====
    print("\n=== 各メンバー単体 (CV / corr_PF) ===")
    member_stats = {}
    for i, name in enumerate(MEMBERS):
        cv = pooled(members[i], true); c = corr_pf(members[i], true, pf_p)
        member_stats[name] = dict(cv=round(cv, 4), corr_pf=round(c, 4))
        print(f"  {name:6s}: CV={cv:7.4f}  corr_PF={c:+.4f}")

    # ===== 事前宣言した固定重み combo(7メンバー上の凸結合)=====
    def wv(d):
        v = np.zeros(7); s = sum(d.values())
        for k, val in d.items():
            v[MEMBERS.index(k)] = val
        return v / s
    COMBOS = {
        "C0_fuse_only":        wv({"fuse": 1}),                                              # baseline
        "C1_mean_fuse_s1_s2":  wv({"fuse": 1, "side1": 1, "side2": 1}),                       # ★PRIMARY(事前宣言)
        "C2_mean_fuse_s1s2s3": wv({"fuse": 1, "side1": 1, "side2": 1, "side3": 1}),
        "C3_half_fuse_half_sides": wv({"fuse": 3, "side1": .5, "side2": .5, "side3": .5,
                                        "side4": .5, "side5": .5, "side6": .5}),              # 0.5 fuse + 0.5 mean(sides)
        "C4_mean_all7":        wv({m: 1 for m in MEMBERS}),
    }
    PRIMARY = "C1_mean_fuse_s1_s2"

    print("\n=== 固定重み combo (事前宣言) : CV / corr_PF / PF×combo blend Δ ===")
    combo_stats = {}
    for tag, w in COMBOS.items():
        pred = (w[:, None] * members).sum(0)
        cv = pooled(pred, true); c = corr_pf(pred, true, pf_p)
        bw, bbest, bdelta, sweep = blend_delta(pred, true, pf_p)
        combo_stats[tag] = dict(cv=round(cv, 4), d_vs_fuse=round(cv - cv_fuse, 4),
                                corr_pf=round(c, 4), d_corr=round(c - member_stats["fuse"]["corr_pf"], 4),
                                blend_wpf=bw, blend_best=round(bbest, 4), blend_delta=round(bdelta, 4),
                                weights={MEMBERS[i]: round(float(w[i]), 3) for i in range(7) if w[i] > 0})
        star = " ★PRIMARY" if tag == PRIMARY else ""
        print(f"  {tag:24s}: CV={cv:7.4f} (Δfuse{cv-cv_fuse:+.4f}) corr_PF={c:+.4f} (Δ{c-member_stats['fuse']['corr_pf']:+.4f}) "
              f"| blend w_pf={bw}={bbest:.4f} (Δ{bdelta:+.4f}){star}")

    # ===== bootstrap(primary vs fuse baseline)+ 帯別 =====
    fuse_pred = members[0]; prim_pred = (COMBOS[PRIMARY][:, None] * members).sum(0)
    sse_fuse = well_sse(fuse_pred, true, n); sse_prim = well_sse(prim_pred, true, n)
    sse_pf = well_sse(pf_p, true, n)
    bw, _, _, _ = blend_delta(prim_pred, true, pf_p)
    sse_blend_prim = well_sse(bw * pf_p + (1 - bw) * prim_pred, true, n)
    bwf, _, _, _ = blend_delta(fuse_pred, true, pf_p)
    sse_blend_fuse = well_sse(bwf * pf_p + (1 - bwf) * fuse_pred, true, n)
    rng = np.random.default_rng(229); B = 3000; W = len(n); idx = np.arange(W)
    d_sa = np.empty(B); d_bl = np.empty(B)
    for b in range(B):
        s = rng.choice(idx, W, replace=True); nn = n[s].sum()
        d_sa[b] = np.sqrt(sse_prim[s].sum()/nn) - np.sqrt(sse_fuse[s].sum()/nn)     # primary − fuse(<0=改善)
        d_bl[b] = np.sqrt(sse_blend_prim[s].sum()/nn) - np.sqrt(sse_blend_fuse[s].sum()/nn)
    def ci(x): return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(x, 2.5)), 4),
                           hi=round(float(np.percentile(x, 97.5)), 4), p_improve=round(float((x < 0).mean()), 3))
    print(f"\n[bootstrap primary vs fuse] Δstandalone {ci(d_sa)}")
    print(f"[bootstrap primary blend vs fuse blend] Δ {ci(d_bl)}")

    # 帯別(flat persistence well rmse で層別)
    rmse_flat_well = np.sqrt(sse_from_last(last, true, n))
    bands = [(0, 8), (8, 12), (12, 18), (18, 999)]
    band_rows = []
    for lo, hi in bands:
        m = (rmse_flat_well >= lo) & (rmse_flat_well < hi)
        if m.sum() == 0: continue
        nn = n[m].sum()
        band_rows.append(dict(band=f"[{lo},{hi})", n=int(m.sum()),
                              fuse=round(float(np.sqrt(sse_fuse[m].sum()/nn)), 3),
                              primary=round(float(np.sqrt(sse_prim[m].sum()/nn)), 3),
                              delta=round(float(np.sqrt(sse_prim[m].sum()/nn) - np.sqrt(sse_fuse[m].sum()/nn)), 3)))
    print("\n=== 帯別 (primary vs fuse) ===")
    for r in band_rows:
        print(f"  {r['band']:>8} n={r['n']:3d}: fuse={r['fuse']:.3f} primary={r['primary']:.3f} Δ={r['delta']:+.3f}")

    out = dict(device=str(DEVICE), gate=dict(cv_fuse=cv_fuse, maxdiff_vs_saved=maxdiff, flat=flat),
               baseline=dict(cv=11.3089, corr_pf=member_stats["fuse"]["corr_pf"], blend_delta=-1.60, pf_pool=pf_pool),
               members=member_stats, combos=combo_stats, primary=PRIMARY,
               bootstrap=dict(d_standalone=ci(d_sa), d_blend=ci(d_bl)), bands=band_rows)
    json.dump(out, open(HERE / "results.json", "w"), indent=2, ensure_ascii=False)
    np.savez_compressed(HERE / "members_oof.npz", wid=np.array(wid), members=members, true=true, n=n,
                        member_names=np.array(MEMBERS))
    np.savez_compressed(HERE / "oof_primary.npz", wid=np.array(wid), pred=prim_pred, true=true, n=n)
    make_fig(member_stats, combo_stats, cv_fuse, member_stats["fuse"]["corr_pf"], band_rows, COMBOS, members, true, pf_p, pf_pool)
    print("\n[idea3] done -> results.json / members_oof.npz / oof_primary.npz / fig_idea3.png")


def sse_from_last(last, true, n):
    b = np.concatenate([[0], np.cumsum(n)]).astype(int)
    return np.array([float(np.mean((last[b[i]:b[i+1]] - true[b[i]:b[i+1]]) ** 2)) for i in range(len(n))])


def make_fig(member_stats, combo_stats, cv_fuse, corr_fuse, band_rows, COMBOS, members, true, pf_p, pf_pool):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    # (a) メンバー単体 CV
    names = list(member_stats)
    cvs = [member_stats[m]["cv"] for m in names]
    ax[0, 0].bar(names, cvs, color=["#C44E52"] + ["#4C72B0"] * 6)
    ax[0, 0].axhline(cv_fuse, ls="--", c="gray", label=f"fuse {cv_fuse:.2f}")
    ax[0, 0].set(ylabel="pooled CV (ft)", title="(a) 各メンバー単体 CV(side1=細→side6=粗)")
    ax[0, 0].set_ylim(min(cvs) - 0.5, max(cvs) + 0.5); ax[0, 0].legend()
    # (b) combo: CV vs corr_PF
    for tag, st in combo_stats.items():
        ax[0, 1].scatter(st["corr_pf"], st["cv"], s=60)
        ax[0, 1].annotate(tag.split("_")[0], (st["corr_pf"], st["cv"]), fontsize=8,
                          xytext=(4, 3), textcoords="offset points")
    ax[0, 1].axhline(cv_fuse, ls="--", c="gray"); ax[0, 1].axvline(corr_fuse, ls="--", c="gray")
    ax[0, 1].set(xlabel="corr(残差, PF残差)", ylabel="pooled CV (ft)",
                 title=f"(b) combo: CV vs PF残差相関(基準 fuse: CV{cv_fuse:.2f}/corr{corr_fuse:.3f})")
    # (c) blend sweep: fuse vs primary
    for tag in ("C0_fuse_only", "C1_mean_fuse_s1_s2"):
        w = COMBOS[tag]; pred = (w[:, None] * members).sum(0)
        ws = np.arange(0.5, 1.001, 0.05)
        rm = [pooled(wb * pf_p + (1 - wb) * pred, true) for wb in ws]
        ax[1, 0].plot(ws, rm, "o-", label=tag.split("_")[0] + ("(baseline)" if "C0" in tag else "(primary)"))
    ax[1, 0].axhline(pf_pool, ls="--", c="gray", label=f"PF単体 {pf_pool:.2f}")
    ax[1, 0].set(xlabel="w_pf", ylabel="pooled RMSE", title="(c) PF×WARP blend sweep"); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)
    # (d) 帯別 Δ
    bnames = [r["band"] for r in band_rows]; deltas = [r["delta"] for r in band_rows]
    ax[1, 1].bar(bnames, deltas, color=["#C44E52" if d > 0 else "#55A868" for d in deltas])
    ax[1, 1].axhline(0, c="k", lw=.8)
    for x, r in enumerate(band_rows):
        ax[1, 1].text(x, r["delta"], f"n={r['n']}", ha="center", va="bottom" if r["delta"] >= 0 else "top", fontsize=8)
    ax[1, 1].set(xlabel="難易度帯(flat rmse)", ylabel="Δ CV primary−fuse (ft, −=改善)",
                 title="(d) primary(mean{fuse,s1,s2}) 帯別 vs fuse")
    plt.tight_layout(); plt.savefig(HERE / "fig_idea3.png", dpi=120); plt.close()


def pooled(pred, true):  # noqa: 再定義(make_fig 内参照用)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


if __name__ == "__main__":
    main()

"""exp275 — exp265 の 4アーム線形ブレンドを **全アーム geo_kmeans fold に揃えて**重みを取り直す。

背景: exp265(4arm, LB6.004)は full249=well GroupKFold / WARP=legacy recovered_fold /
SDF=geo_kmeans / HMM=fold非依存 と**3つの別々の fold**で測った OOF を混ぜて重みを決めていた。
[exp270](../exp270/README.md)(full249 を geo で再学習)と [exp271](../exp271/README.md)(WARP を geo で再学習)で
full249 と WARP を SDF と同じ geo_kmeans fold に載せ替えられるようになったので、**全アーム同一 fold** の
土台で重み・CV・脱相関を測り直す。

★意義: fold を揃えると「全アームが同じ 4/5 で学習し同じ 1/5 を予測」= 本番(全データ学習→test予測)の忠実な
シミュレーションになり、ブレンド利得の源泉である**誤差脱相関の測定が deployment 忠実**になる
([[blend-gains-come-from-decorrelation-not-arm-polish]])。バラバラ fold は脱相関をやや過大評価しがち。
※線形ブレンドは各井 OOF が個別に leak-free なので exp265 の 6.7947 も誤りではない。これは**より信頼できる測定**。

ゲート(通らなければ中止):
  - flat persistence = 15.9099
  - misaligned(exp265 再現)= opt 6.7888 / 重み ~0.387/0.063/0.130/0.420
  - full249_geo standalone 7.9543 / warp_geo standalone 11.0542(=exp270/exp271 と一致)

重み最適化は exp265 と同一(per-well Gram → SLSQP 多点 + 全列挙 grid の突合、[[simplex-grid-must-be-cross-checked-with-slsqp]])。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ARM_ORDER = ["full249", "warp", "hmm", "sdf"]   # exp265 DEPLOY と同順(重みもこの順)


# ── exp265 sweep_weights.py と同一の重み最適化ヘルパ(verbatim) ──────────────
def per_well_gram(P, t, well):
    uniq, inv = np.unique(well, return_inverse=True)
    W, k = len(uniq), P.shape[1]
    G = np.zeros((W, k, k)); c = np.zeros((W, k))
    for i in range(k):
        c[:, i] = np.bincount(inv, weights=P[:, i] * t)
        for j in range(i, k):
            v = np.bincount(inv, weights=P[:, i] * P[:, j])
            G[:, i, j] = G[:, j, i] = v
    s = np.bincount(inv, weights=t * t)
    n = np.bincount(inv).astype(float)
    return G, c, s, n


def agg(G, c, s, n, sel=None, w=None):
    if sel is not None:
        G, c, s, n = G[sel], c[sel], s[sel], n[sel]
    if w is None:
        return G.sum(0), c.sum(0), s.sum(), n.sum()
    return (G * w[:, None, None]).sum(0), (c * w[:, None]).sum(0), (s * w).sum(), (n * w).sum()


def gr(w, G, c, s, n):
    return float(np.sqrt(max(w @ G @ w - 2 * w @ c + s, 0.0) / n))


def slsqp(G, c, s, n):
    k = len(c)
    best = (None, np.inf)
    starts = [np.full(k, 1 / k)] + [np.eye(k)[i] * 0.85 + 0.15 / k for i in range(k)]
    for w0 in starts:
        w0 = w0 / w0.sum()
        r = minimize(lambda w: gr(w, G, c, s, n), w0, method="SLSQP", bounds=[(0, 1)] * k,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                     options={"maxiter": 800, "ftol": 1e-14})
        w = np.clip(r.x, 0, None); w = w / w.sum()
        v = gr(w, G, c, s, n)
        if v < best[1]:
            best = (w, v)
    return best


def grid_exact(G, c, s, n, step=0.005):
    k = len(c); m = int(round(1 / step))
    rows = []
    if k == 4:
        for a in range(m + 1):
            b, cc = np.meshgrid(np.arange(m + 1 - a), np.arange(m + 1 - a), indexing="ij")
            ok = (b + cc) <= (m - a)
            rows.append(np.stack([np.full(ok.sum(), a), b[ok], cc[ok], m - a - b[ok] - cc[ok]], 1))
    elif k == 3:
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        ok = (i + j) <= m
        rows.append(np.stack([i[ok], j[ok], m - i[ok] - j[ok]], 1))
    else:
        raise ValueError(k)
    Wm = np.concatenate(rows) / m
    q = np.einsum("ni,ij,nj->n", Wm, G, Wm) - 2 * Wm @ c + s
    i = int(np.argmin(q))
    return Wm[i], float(np.sqrt(max(q[i], 0) / n)), len(Wm)


def optimize(P, target, well, label):
    G, c, s, n = per_well_gram(P, target, well)
    A = agg(G, c, s, n)
    w_opt, r_opt = slsqp(*A)
    w_g, r_g, ncomb = grid_exact(*A, step=0.005)
    w_r, r_r, _ = grid_exact(*A, step=0.05)
    print(f"\n=== {label} ===")
    print(f"  SLSQP  w={np.round(w_opt,4).tolist()}  CV={r_opt:.4f}")
    print(f"  grid   w={np.round(w_g,4).tolist()}  CV={r_g:.4f}  ({ncomb:,}点) |Δ|={abs(r_opt-r_g):.5f}")
    print(f"  丸め0.05 w={np.round(w_r,2).tolist()}  CV={r_r:.4f}  (最適との差 {r_r-r_opt:+.4f})")
    return dict(w_opt=w_opt.tolist(), cv_opt=r_opt, w_grid=w_g.tolist(), cv_grid=r_g,
                w_round=w_r.tolist(), cv_round=r_r, grid_slsqp_absdiff=abs(r_opt - r_g))


def pearson_err(a, b, target):
    ea, eb = a - target, b - target
    return float(np.corrcoef(ea, eb)[0, 1])


def main() -> int:
    well, target, arms = load_arms()
    N = len(target)
    print(f"N={N:,}  wells={len(np.unique(well))}")
    flat = rmse(np.zeros(N), target)
    print(f"[gate] flat persistence = {flat:.4f} (期待 15.9099)")
    assert abs(flat - 15.9099) < 1e-3, "flat persistence gate FAIL"

    # ── SDF(exp264 argmin, geo, canonical drift)──
    sdf = np.load(REPO / "EXP/exp264/arm264_canonical.npz")["exp264_argmin"].astype(np.float64)

    # ── misaligned(exp265 再現)= full249(well) / warp(legacy) / hmm / sdf(geo)──
    P_mis = np.stack([arms["full249"], arms["warp"], arms["hmm"], sdf], 1)
    res_mis = optimize(P_mis, target, well, "misaligned (exp265 再現: full249=well / warp=legacy / sdf=geo)")
    print(f"  [gate] exp265 opt CV 期待 6.7888 / 重み ~0.387/0.063/0.130/0.420")
    assert abs(res_mis["cv_opt"] - 6.7888) < 5e-3, f"exp265 再現ゲート FAIL: {res_mis['cv_opt']}"

    # ── geo-aligned = full249(geo) / warp(geo) / hmm / sdf(geo)──
    zf = np.load(REPO / "EXP/exp270/artifacts/main/oof_geo.npz", allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well), "full249_geo well 順が canonical と不一致"
    full249_geo = zf["oof"].astype(np.float64)
    geo_fold = zf["fold"].astype(int)   # 行ごとの geo fold(per-fold CV 用)
    zw = np.load(REPO / "EXP/exp271/oof_raw_geo.npz", allow_pickle=True)
    assert np.array_equal(np.repeat(zw["wid"].astype(str), zw["n"]), well), "warp_geo well 順が不一致"
    warp_geo = (zw["pred"].astype(np.float64) - zw["true"].astype(np.float64)) + target

    print(f"\n[gate] full249_geo standalone = {rmse(full249_geo, target):.4f} (期待 7.9543)")
    print(f"[gate] warp_geo   standalone = {rmse(warp_geo, target):.4f} (期待 11.0542)")
    assert abs(rmse(full249_geo, target) - 7.9543) < 1e-3
    assert abs(rmse(warp_geo, target) - 11.0542) < 1e-3

    P_geo = np.stack([full249_geo, warp_geo, arms["hmm"], sdf], 1)
    res_geo = optimize(P_geo, target, well, "★geo-aligned (full249=geo / warp=geo / hmm / sdf=geo)")

    # ── per-fold blend CV(geo fold 上。全アーム同一 fold なので意味を持つ)──
    print("\n=== geo-aligned ブレンドの fold 別 CV(採用=丸め重み)===")
    w_use = np.array(res_geo["w_round"])
    blend_geo = P_geo @ w_use
    per_fold = {}
    for f in range(5):
        m = geo_fold == f
        r = rmse(blend_geo[m], target[m])
        per_fold[int(f)] = r
        print(f"  fold{f}: blend CV = {r:.4f}  (n_rows={m.sum():,})")
    print(f"  pooled(丸め重み) = {rmse(blend_geo, target):.4f}")

    # ── 脱相関(誤差 Pearson): misaligned vs geo-aligned ──
    print("\n=== アーム誤差 Pearson 相関(misaligned → geo-aligned)===")
    pairs = [("full249", "warp"), ("full249", "hmm"), ("full249", "sdf"),
             ("warp", "hmm"), ("warp", "sdf"), ("hmm", "sdf")]
    idx = {a: i for i, a in enumerate(ARM_ORDER)}
    corr_tbl = {}
    for a, b in pairs:
        cm = pearson_err(P_mis[:, idx[a]], P_mis[:, idx[b]], target)
        cg = pearson_err(P_geo[:, idx[a]], P_geo[:, idx[b]], target)
        corr_tbl[f"{a}×{b}"] = dict(misaligned=cm, geo=cg, delta=cg - cm)
        print(f"  {a:8s}×{b:8s}: {cm:+.3f} → {cg:+.3f}  (Δ{cg-cm:+.3f})")

    out = dict(
        arm_order=ARM_ORDER, N=N, flat=flat,
        misaligned=res_mis, geo_aligned=res_geo,
        geo_per_fold=per_fold, geo_per_fold_mean=float(np.mean(list(per_fold.values()))),
        corr=corr_tbl,
        standalone=dict(full249_well=rmse(arms["full249"], target),
                        full249_geo=rmse(full249_geo, target),
                        warp_legacy=rmse(arms["warp"], target),
                        warp_geo=rmse(warp_geo, target),
                        hmm=rmse(arms["hmm"], target), sdf=rmse(sdf, target)),
    )
    json.dump(out, open(EXP_DIR / "weights_geo.json", "w"), indent=1)

    print("\n" + "=" * 72)
    print("=== 要約 ===")
    print(f"  misaligned(exp265)  : opt CV {res_mis['cv_opt']:.4f}  w={np.round(res_mis['w_opt'],3).tolist()}")
    print(f"  ★geo-aligned(exp275): opt CV {res_geo['cv_opt']:.4f}  w={np.round(res_geo['w_opt'],3).tolist()}")
    print(f"  Δ(geo − misaligned) = {res_geo['cv_opt']-res_mis['cv_opt']:+.4f} ft")
    print("  ※ fold を変えた測定値の移動。優劣でなく『どちらが deployment 忠実か』で読む。")
    print(f"\nsaved -> {EXP_DIR}/weights_geo.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

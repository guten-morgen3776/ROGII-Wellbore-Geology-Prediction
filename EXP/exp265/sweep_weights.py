"""exp265 / STEP 1 — 4アーム線形ブレンド(full249 / WARP / HMM / SDF=exp264)の重みを CV で決める。

方針:
  - アームは「実際に提出でデプロイできる版」の OOF を使う(デプロイ版と OOF が別物だと
    重みが嘘になる)。full249 / WARP は変種が複数あるので**全部並べて**比べる。
  - 重みは per-well Gram に落として (a) SLSQP 多点スタート と (b) 全列挙 grid の
    突合せで決める([[simplex-grid-must-be-cross-checked-with-slsqp]])。
  - 井 out-of-bag bootstrap で重みの安定性と利得の下限を出す。
  - ★丸めた実用重み(0.05刻み)でも CV を測る。提出には丸めた方を使う。

ゲート: flat persistence = 15.9099 / 既知値 exp249 3arm 7.5171 の再現
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
from correlate import load_arms, rmse  # noqa: E402


def build_pool(well, target):
    """デプロイ候補になり得るアーム変種を全部そろえる(すべて drift 空間・canonical 行順)."""
    _, _, arms = load_arms()
    # ★命名規約: WARP は **すべて raw チェックポイント**。ema は候補にしない
    #   (exp207 raw CV11.3089/LB9.422 vs ema 11.4567/9.658、film_e6 も raw が上。デプロイ実績も全て raw)
    pool = {
        "f249_canon(249feat)": arms["full249"],       # exp242 canonical (yiyu 出荷 booster)
        "hmm(exp224)": arms["hmm"],                   # exp223/224
        "warp_e207_raw": arms["warp"],                # exp207 raw bundle (exp249/exp255 のデプロイ実体)
    }
    # full249 変種
    z = np.load(REPO / "EXP/exp250/artifacts/oof_e221_nouk.npz", allow_pickle=True)
    assert np.array_equal(z["well"].astype(str), well)
    pool["f249_nouk(259feat)"] = z["oof"].astype(np.float64)      # exp250: LB 7.048
    z = np.load(REPO / "EXP/exp254/results-10/exp254_oof.npz", allow_pickle=True)
    assert np.array_equal(z["well"].astype(str), well)
    pool["f249_gpuK259"] = z["oof_K259"].astype(np.float64)       # exp254: LB 7.053
    # WARP 変種
    z = np.load(REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz", allow_pickle=True)
    assert np.array_equal(np.repeat(z["wid"].astype(str), z["n"]), well)
    pool["warp_ms3seed_raw"] = (z["ensemble"].astype(np.float64) - z["true"].astype(np.float64)) + target
    for name, p in (("warp_film_s49_raw", "EXP/exp253/oof_film_e6_raw_best.npz"),
                    ("warp_film_s777_raw", "EXP/exp253/oof_film_e6_s777_raw_best.npz")):
        z = np.load(REPO / p, allow_pickle=True)
        assert np.array_equal(np.repeat(z["wid"].astype(str), z["n"]), well)
        pool[name] = (z["pred"].astype(np.float64) - z["true"].astype(np.float64)) + target
    pool["warp_film2seed_raw"] = 0.5 * (pool["warp_film_s49_raw"] + pool["warp_film_s777_raw"])
    # SDF (今回のアーム)
    z = np.load(REPO / "EXP/exp264/arm264_canonical.npz")
    pool["sdf(exp264,argmin)"] = z["exp264_argmin"].astype(np.float64)
    return pool


# ── per-well Gram ────────────────────────────────────────────────────────────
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


def main() -> int:
    well, target, _ = load_arms()
    pool = build_pool(well, target)
    print(f"N={len(target):,}  wells={len(np.unique(well))}")
    print(f"[gate] flat persistence = {rmse(np.zeros(len(target)), target):.4f} (期待 15.9099)")

    print("\n=== 候補アームの standalone 773 CV ===")
    for k in pool:
        print(f"  {k:16s} {rmse(pool[k], target):7.4f}")

    # ── 変種の組合せを総当たりして 4arm 最良を探す ──────────────────────────
    F = ["f249_canon(249feat)", "f249_nouk(259feat)", "f249_gpuK259"]
    Wp = ["warp_e207_raw", "warp_ms3seed_raw", "warp_film2seed_raw", "warp_film_s49_raw"]
    SDF = "sdf(exp264,argmin)"
    HMM = "hmm(exp224)"
    # ★詳細スイープ/図は「CV 最良」ではなく **実際にデプロイする構成** に固定する
    #   (clean A/B のため。理由は README §1.1)
    DEPLOY = ["f249_canon(249feat)", "warp_e207_raw", HMM, SDF]
    rows = []
    for f, wv in itertools.product(F, Wp):
        names = [f, wv, HMM, SDF]
        P = np.stack([pool[k] for k in names], 1)
        G, c, s, n = per_well_gram(P, target, well)
        A = agg(G, c, s, n)
        w4, r4 = slsqp(*A)
        # 3arm(SDF 抜き)も同条件で
        G3, c3, s3, n3 = per_well_gram(np.stack([pool[k] for k in names[:3]], 1), target, well)
        w3, r3 = slsqp(*agg(G3, c3, s3, n3))
        rows.append({"full249": f, "warp": wv, "cv_3arm": round(r3, 4), "cv_4arm": round(r4, 4),
                     "gain_sdf": round(r4 - r3, 4), "w": np.round(w4, 3).tolist()})
        print(f"  {f:13s} + {wv:15s} : 3arm {r3:.4f} → 4arm {r4:.4f} ({r4-r3:+.4f})  w={np.round(w4,3).tolist()}")
    df = pd.DataFrame(rows).sort_values("cv_4arm")
    df.to_csv(EXP_DIR / "variant_grid.csv", index=False)
    best = df.iloc[0]
    print(f"\n(参考) CV 最良の組合せ: full249={best.full249} / warp={best.warp}  CV={best.cv_4arm}")
    print(f"★ 採用(デプロイ一致)構成: {DEPLOY}  ← CV 最良ではない。理由は README §1.1")

    # ── 採用構成で詳細スイープ ──────────────────────────────────────────────
    names = list(DEPLOY)
    P = np.stack([pool[k] for k in names], 1)
    G, c, s, n = per_well_gram(P, target, well)
    A = agg(G, c, s, n)
    w_opt, r_opt = slsqp(*A)
    w_g, r_g, ncomb = grid_exact(*A, step=0.005)
    print(f"\n=== 採用(デプロイ一致) {names} ===")
    print(f"  SLSQP  w={np.round(w_opt,4).tolist()}  CV={r_opt:.4f}")
    print(f"  grid   w={np.round(w_g,4).tolist()}  CV={r_g:.4f}  ({ncomb:,}点) |Δ|={abs(r_opt-r_g):.5f}")

    # 実用重み(0.05 刻みで最良)
    w_r, r_r, _ = grid_exact(*A, step=0.05)
    print(f"  丸め(0.05刻み) w={np.round(w_r,2).tolist()}  CV={r_r:.4f}  (最適との差 {r_r-r_opt:+.4f})")

    # ── 井 out-of-bag bootstrap ────────────────────────────────────────────
    W = len(n)
    rng = np.random.default_rng(0)
    ws, gains = [], []
    for _ in range(400):
        pick = rng.integers(0, W, W)
        cnt = np.bincount(pick, minlength=W).astype(float)
        oob = np.flatnonzero(cnt == 0)
        if len(oob) < 30:
            continue
        wb, _ = slsqp(*agg(G, c, s, n, None, cnt))
        ws.append(wb)
        i3 = [0, 1, 2]
        G3 = G[:, i3][:, :, i3]; c3 = c[:, i3]
        w3b, _ = slsqp(*agg(G3, c3, s, n, None, cnt))
        gains.append(gr(wb, *agg(G, c, s, n, oob)) - gr(w3b, *agg(G3, c3, s, n, oob)))
    ws = np.array(ws); gains = np.array(gains)
    print("\n=== 井 out-of-bag bootstrap (400回, 各回で重み再最適化) ===")
    for i, k in enumerate(names):
        print(f"  w[{k:15s}] mean {ws[:,i].mean():.3f}  sd {ws[:,i].std():.3f}  "
              f"5-95% [{np.percentile(ws[:,i],5):.3f}, {np.percentile(ws[:,i],95):.3f}]")
    print(f"  SDF を足す利得: P(改善)={(gains<0).mean():.4f}  平均 {gains.mean():+.4f}  "
          f"最悪側5% {np.percentile(gains,95):+.4f}")

    # ── 重み感度: 各アームの重みを振る ─────────────────────────────────────
    print("\n=== 重み感度(他は最適比のまま正規化) ===")
    sens = {}
    for i, k in enumerate(names):
        xs = np.linspace(0, 0.8, 33); ys = []
        rest = np.delete(w_opt, i); rest = rest / rest.sum()
        for x in xs:
            w = np.insert(rest * (1 - x), i, x)
            ys.append(gr(w, *A))
        sens[k] = (xs.tolist(), ys)
        j = int(np.argmin(ys))
        print(f"  {k:15s} 最適 {xs[j]:.2f} (CV {ys[j]:.4f}) / "
              f"±0.05 での悪化 {max(ys[max(j-2,0)], ys[min(j+2,len(ys)-1)])-ys[j]:+.4f}")

    out = {"arms": names, "w_opt": w_opt.tolist(), "cv_opt": r_opt,
           "w_round": w_r.tolist(), "cv_round": r_r,
           "cv_3arm": float(best.cv_3arm), "gain_sdf": float(best.gain_sdf),
           "oob": {"P_better": float((gains < 0).mean()), "gain_mean": float(gains.mean()),
                   "gain_p95": float(np.percentile(gains, 95)),
                   "w_mean": ws.mean(0).tolist(), "w_sd": ws.std(0).tolist()},
           "standalone": {k: rmse(pool[k], target) for k in pool}}
    json.dump(out, open(EXP_DIR / "weights.json", "w"), indent=1)

    # ── 図 ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    for k in names:
        xs, ys = sens[k]
        ax[0].plot(xs, ys, label=k)
    ax[0].axhline(r_opt, color="k", ls=":", label=f"最適 {r_opt:.4f}")
    ax[0].set_xlabel("そのアームの重み"); ax[0].set_ylabel("773 CV [ft]")
    ax[0].set_title("重み感度(採用構成。他アームは最適比で正規化)"); ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

    for i, k in enumerate(names):
        ax[1].hist(ws[:, i], bins=30, alpha=0.55, label=k)
    ax[1].set_xlabel("bootstrap で再最適化した重み"); ax[1].set_ylabel("頻度")
    ax[1].set_title("重みの安定性(採用構成, 400 resample)"); ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

    d = df.copy()
    lbl = [f"{a}\n+ {b}" for a, b in zip(d.full249, d.warp)]
    adopt = [(a == DEPLOY[0] and b == DEPLOY[1]) for a, b in zip(d.full249, d.warp)]
    cols = ["#C0392B" if k else "#4C72B0" for k in adopt]
    ax[2].barh(range(len(d)), d.cv_4arm, color=cols)
    ax[2].barh(range(len(d)), d.cv_3arm, color="#999999", alpha=0.55, height=0.45)
    ax[2].set_yticks(range(len(d))); ax[2].set_yticklabels(lbl, fontsize=7)
    for i, k in enumerate(adopt):
        if k:
            ax[2].text(d.cv_4arm.iloc[i] + 0.01, i, "★採用(デプロイ一致)", va="center",
                       fontsize=8, color="#C0392B", fontweight="bold")
    ax[2].set_xlim(6.4, 7.7); ax[2].invert_yaxis()
    ax[2].set_xlabel("773 CV [ft]  (色付=4arm / 灰=SDF抜き3arm)")
    ax[2].set_title("full249/WARP 変種の総当たり\n※WARP は全候補とも raw(ema は不採用)")
    ax[2].grid(alpha=0.3, axis="x")
    plt.tight_layout(); plt.savefig(EXP_DIR / "exp265_weight_sweep.png", dpi=130); plt.close()
    print(f"\nsaved -> {EXP_DIR}/weights.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

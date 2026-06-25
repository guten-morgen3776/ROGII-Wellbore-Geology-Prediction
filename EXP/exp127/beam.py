"""
exp127 Part2 — 「常時ビーム探索」の核。seed-ensemble をビームと見なし(各seed=保持された候補経路)、
  retention(残す): best-of-K(真に最も近いseedのRMSE) vs K  → 真の経路が候補に在るか
  selection(選ぶ): leak-free 価値関数で真に近いseedを選べるか vs best-of-K(oracle上界) vs 現行(尤度加重)
を測る。pf_core.pf_ensemble_run と同式・同ハイパラ。ベクトル化(Sd,N)。

run_seeds(): per-seed 全長予測 pred_s(Sd,n)・総loglik ll(Sd) と、選択用 leak-free 特徴を返す。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
import pf_track as T  # noqa: E402

MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def run_seeds(S, n_seeds=32, n_part=200, seed0=0):
    tw_tvt, tw_gr, gs, ir = S["tw_tvt"], S["tw_gr"], S["gs"], S["ir"]
    last_tvt, last_Z, last_MD = S["last_tvt"], S["last_Z"], S["last_MD"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tvt_true = S["tvt_true"]
    n, Sd, N = S["n"], n_seeds, n_part
    lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
    rng = np.random.default_rng(seed0)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal((Sd, N))
    rate = ir + 0.01 * rng.standard_normal((Sd, N))
    w = np.ones((Sd, N)) / N
    ll = np.zeros(Sd)
    pred_s = np.empty((Sd, n))
    widthsum = np.zeros(Sd); resamps = np.zeros(Sd)
    prev = last_MD
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal((Sd, N))
        pos = pos + rate * dm + PN * rng.standard_normal((Sd, N))
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        avg = (w * lk).sum(1)
        ll += np.log(np.maximum(avg, 1e-300))
        w = w * lk
        ws = w.sum(1, keepdims=True)
        w = np.where(ws > 0, w / ws, 1.0 / N)
        tvt_now = pos - z_v[i]
        m = (w * tvt_now).sum(1)
        widthsum += np.sqrt(np.maximum((w * (tvt_now - m[:, None]) ** 2).sum(1), 0.0))
        for s in range(Sd):
            if 1.0 / (w[s] ** 2).sum() < RESAMP * N:
                cum = np.cumsum(w[s]); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos[s] = pos[s][idx] + RP * rng.standard_normal(N)
                rate[s] = rate[s][idx] + RR * rng.standard_normal(N)
                w[s] = 1.0 / N; resamps[s] += 1
        pred_s[:, i] = (w * (pos - z_v[i])).sum(1)
        prev = md_v[i]

    flat = np.full(n, last_tvt)
    # leak-free per-seed 特徴
    d2 = np.abs(np.diff(pred_s, 2, axis=1)).sum(1)          # 2次差分和(粗さ; 小さい=滑らか)
    excursion = np.abs(pred_s - last_tvt).max(1)            # PSからの最大逸脱
    persist_dev = np.sqrt(((pred_s - flat) ** 2).mean(1))   # persistenceからの距離
    feats = dict(ll=ll, smooth=-d2, excursion=excursion, persist_dev=persist_dev,
                 width=widthsum / n, resamps=resamps)
    return dict(n=n, pred_s=pred_s, ll=ll, tvt_true=tvt_true, md_v=md_v,
                flat=flat, feats=feats)


def run_beam(S, K=8, n_part=480, seed0=0, merge_eps=4.0, band=40.0, cover_every=12):
    """モードキープ・ビーム(K島)。各島=N/K粒子の独立PF(島内のみresample=モード保持)。
    cover_every step毎に: 近接(merge_eps以内)で重複/弱い島を、未カバーの強いGRモード
    (reachable band内のGR尤度ピーク)へ respawn = 競合GRモードを常時 候補として残す。
    返り値: means(K,n)=各島の候補経路, ll_avg(K)=平均log尤度(選択用)。"""
    tw_tvt, tw_gr, gs, ir = S["tw_tvt"], S["tw_gr"], S["gs"], S["ir"]
    last_tvt, last_Z, last_MD = S["last_tvt"], S["last_Z"], S["last_MD"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    n, Np = S["n"], n_part // K
    lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
    rng = np.random.default_rng(seed0)
    pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal((K, Np))
    rate = ir + 0.01 * rng.standard_normal((K, Np))
    w = np.ones((K, Np)) / Np
    llcum = np.zeros(K); alive = np.ones(K)
    means = np.empty((K, n))
    grid = None
    prev = last_MD
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal((K, Np))
        pos = pos + rate * dm + PN * rng.standard_normal((K, Np))
        tvt_p = np.clip(pos - z_v[i], lo, hi); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        avg = (w * lk).sum(1)
        llcum += np.log(np.maximum(avg, 1e-300)); alive += 1
        w = w * lk; ws = w.sum(1, keepdims=True)
        w = np.where(ws > 0, w / ws, 1.0 / Np)
        means[:, i] = (w * (pos - z_v[i])).sum(1)
        for s in range(K):
            if 1.0 / (w[s] ** 2).sum() < RESAMP * Np:
                cum = np.cumsum(w[s]); u0 = rng.uniform(0, 1.0 / Np)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(Np) / Np), 0, Np - 1)
                pos[s] = pos[s][idx] + RP * rng.standard_normal(Np)
                rate[s] = rate[s][idx] + RR * rng.standard_normal(Np)
                w[s] = 1.0 / Np
        # --- coverage: 競合GRモードを残す ---
        if i % cover_every == 0 and i > 0:
            mt = means[:, i]
            score = llcum / alive
            order = np.argsort(-score)
            kept, free = [], []
            for s in order:
                if all(abs(mt[s] - mt[k]) > merge_eps for k in kept):
                    kept.append(s)
                else:
                    free.append(s)
            if free:
                g = np.linspace(mt.min() - band, mt.max() + band, 500)
                egg = np.interp(g, tw_tvt, tw_gr)
                lik = np.exp(-0.5 * ((gr_v[i] - egg) / gs) ** 2)
                covered = list(mt[kept])
                for s in free:
                    masked = lik.copy()
                    for c in covered:
                        masked[np.abs(g - c) < merge_eps] = 0.0
                    if masked.max() <= 1e-6:
                        continue
                    tgt = g[np.argmax(masked)]
                    pos[s] = tgt + z_v[i] + 0.5 * rng.standard_normal(Np)
                    rate[s] = ir + 0.01 * rng.standard_normal(Np)
                    w[s] = 1.0 / Np; llcum[s] = score[order[0]] * 1.0 * 0  # reset
                    alive[s] = 1.0; covered.append(tgt)
        prev = md_v[i]
    return dict(n=n, means=means, ll_avg=llcum / np.maximum(alive, 1),
                tvt_true=S["tvt_true"], md_v=md_v, last_tvt=last_tvt)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def ens_weighted(pred_s, ll, scale=5.0):
    w = np.exp((ll - ll.max()) / scale); w /= w.sum()
    return (w[:, None] * pred_s).sum(0)


def selectors(R):
    """各 leak-free 選択器の per-well 予測(全長配列)を返す。"""
    P, ll, f = R["pred_s"], R["ll"], R["feats"]
    Sd = P.shape[0]
    out = {}
    out["ensemble_lw"] = ens_weighted(P, ll)                    # 現行: 尤度加重平均
    out["argmax_ll"] = P[np.argmax(ll)]                         # 最大尤度seed
    out["smoothest"] = P[np.argmax(f["smooth"])]                # 最滑らかseed
    out["min_excursion"] = P[np.argmin(f["excursion"])]         # 最小逸脱(persistence寄り)
    out["median_traj"] = np.median(P, axis=0)                   # seed間 per-step 中央値(consensus)
    # consensus seed: 中央値軌道に最も近いseed
    med = np.median(P, axis=0)
    out["consensus_seed"] = P[np.argmin(((P - med) ** 2).sum(1))]
    # 尤度上位50%の中で最滑らか
    top = np.argsort(ll)[Sd // 2:]
    out["topll_smoothest"] = P[top[np.argmax(f["smooth"][top])]]
    return out

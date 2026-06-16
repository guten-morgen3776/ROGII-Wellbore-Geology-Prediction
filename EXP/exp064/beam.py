"""
exp064 Step 2 — PF風ビームデコーダ（実軸版）

軸（infer.py の実装に合わせる, implementation_plan.md §1.1）:
  逐次次元 = MD bin h (H_H..H-1)
  状態      = (t, rate)   t=型井深度index(0..T-1, → t_seg_tvt[t]=TVT[ft]), rate=dt/dh(慣性)
  emission  = cost[t,h] = |SDF[t,h]| （小さいほど良 / ゼロ等高線=軌跡）

PF ロバスト機構の移植:
  - 慣性背骨   : center=t_prev+rate, rate'=MOM*rate+(1-MOM)*(t-t_prev)  （静止井で動かない=自壊抑制）
  - 多シード   : 開始 t は既知固定 → 初期 rate を dead-reckoning 周りに散らす（位置でなく傾きの多峰, §1.2-3）
  - 分布保持   : top-K を多様性枝刈りで維持（collapse 防止, §3.1）
  - 床         : cost を COST_CAP で上限（1点の悪尤度でビームを殺さない, gs床相当）
  - 出力       : K本パスのスコア加重平均（PF粒子加重平均, §3.2）/ best / median 切替

平滑ペナルティは単一項 KAPPA*(t-center)^2（κ1,κ2 は線形momentum下で縮退, §1.4）。慣性強度は MOM。

decode_fn 互換シグネチャ: beam_decode_future(cost, anchor_t, H_H, npz=..., **params) -> ("tvt", pred_tvt_H[H])
（score_all が ("tvt", ...) を受けて map_h_to_original へ渡す）
"""
import numpy as np


def _topk_diverse(score, tcand, K, div_bucket, div_max):
    """score 昇順に貪欲採択。同じ t バケット(round(t/div_bucket))は最大 div_max 本まで。
    足りなければ残りを score 順に diversity 無視で補充。選択 index 配列を返す。
    高速化: 全体を argsort せず、top (K*(div_max+2)) を argpartition で粗選別してから greedy。"""
    n = len(score)
    cap = min(n, K * (div_max + 2) + 4)
    if cap < n:
        part = np.argpartition(score, cap - 1)[:cap]
        order = part[np.argsort(score[part], kind="stable")]
    else:
        order = np.argsort(score, kind="stable")
    chosen = np.zeros(n, dtype=bool)
    bucket_count = {}
    sel = []
    for idx in order:
        b = int(np.round(tcand[idx] / div_bucket))
        c = bucket_count.get(b, 0)
        if c >= div_max:
            continue
        bucket_count[b] = c + 1
        chosen[idx] = True
        sel.append(idx)
        if len(sel) >= K:
            break
    if len(sel) < K:                      # 多様性で埋まらない → score 順で補充
        for idx in order:
            if not chosen[idx]:
                chosen[idx] = True
                sel.append(idx)
                if len(sel) >= K:
                    break
    return np.asarray(sel, dtype=np.int64)


def beam_decode_future(cost, anchor_t, H_H, npz=None,
                       K=32, K_seed=8, rate_spread=3.0, MOM=0.96,
                       KAPPA=0.05, ALPHA=1.0, win=16, COST_CAP=1.0,
                       temp=0.5, temp_rel=None, div_bucket=2.0, div_max=None, agg="wmean",
                       return_dist=False):
    # temp_rel: 指定時は実効 temp = temp_rel * std(final scores)。704ステップ累積スコア(O(10-100))に対し
    # 絶対 temp=0.5 は実質 one-hot(=best) になるため、分布保持を本当に効かせるには相対指定が必要。
    T, H = cost.shape
    t_seg_tvt = np.asarray(npz["t_seg_tvt"], dtype=np.float64)
    t_mask = np.asarray(npz["t_mask"]) > 0.5
    if t_mask.any():
        valid_lo = int(np.argmax(t_mask))
        valid_hi = T - 1 - int(np.argmax(t_mask[::-1]))
    else:
        valid_lo, valid_hi = 0, T - 1
    if div_max is None:
        div_max = max(1, K // 8)

    a = int(round(anchor_t))
    a = min(max(a, valid_lo), valid_hi)

    # --- 初期 rate（dead-reckoning, t-index/bin）---
    h_tvt_pred = np.asarray(npz["h_tvt_pred"], dtype=np.float64)
    tv = t_seg_tvt
    if tv[-1] >= tv[0]:                                   # 昇順
        t_of = lambda y: np.interp(y, tv, np.arange(T))
    else:
        t_of = lambda y: np.interp(y, tv[::-1], np.arange(T)[::-1])
    rate_dr = float(t_of(h_tvt_pred[H_H]) - t_of(h_tvt_pred[H_H - 1]))
    if not np.isfinite(rate_dr):
        rate_dr = 0.0

    # --- 初期ビーム（h = H_H-1）---
    seeds_rate = np.linspace(rate_dr - rate_spread, rate_dr + rate_spread, K_seed)
    c0 = float(min(COST_CAP, cost[a, H_H - 1]))
    pos = np.full(K_seed, float(a))           # 現在位置 t（float; 実体は整数の chosen t）
    rate = seeds_rate.astype(np.float64)
    score = np.full(K_seed, c0, dtype=np.float64)

    pos_hist = [np.full(K_seed, a, dtype=np.int64)]   # h=H_H-1 の chosen t（=anchor）
    parent_hist = [np.full(K_seed, -1, dtype=np.int64)]

    offsets = np.arange(-win, win + 1)

    # --- 前進 ---
    for h in range(H_H, H):
        colcost = cost[:, h]                              # (T,)
        center = pos + rate                               # (Kb,)
        Kb = len(center)
        cand_t = np.round(center)[:, None] + offsets[None, :]      # (Kb, W)
        cand_t = np.clip(cand_t, valid_lo, valid_hi).astype(np.int64)
        cost_e = np.minimum(colcost[cand_t], COST_CAP)            # (Kb, W) 床クランプ
        sm = KAPPA * (cand_t - center[:, None]) ** 2              # (Kb, W) 平滑
        new_score = score[:, None] + ALPHA * cost_e + sm          # (Kb, W)
        new_rate = MOM * rate[:, None] + (1.0 - MOM) * (cand_t - pos[:, None])  # (Kb, W)
        parent = np.repeat(np.arange(Kb), cand_t.shape[1])        # (Kb*W,)

        f_score = new_score.ravel()
        f_t = cand_t.ravel()
        f_rate = new_rate.ravel()

        sel = _topk_diverse(f_score, f_t, K, div_bucket, div_max)
        pos = f_t[sel].astype(np.float64)
        rate = f_rate[sel]
        score = f_score[sel]
        pos_hist.append(f_t[sel].astype(np.int64))
        parent_hist.append(parent[sel])

    # --- backtrack: 各最終ビームの完走パス（h: H_H-1..H-1）---
    Kf = len(score)
    nsteps = len(pos_hist)                                 # = H - (H_H-1)
    paths = np.zeros((Kf, H), dtype=np.int64)
    paths[:, :] = a                                        # [:H_H] は採点で上書きされる
    cur = np.arange(Kf)
    for s in range(nsteps - 1, -1, -1):
        h = (H_H - 1) + s
        paths[:, h] = pos_hist[s][cur]
        cur = parent_hist[s][cur]
        cur = np.where(cur < 0, 0, cur)                    # 初期(parent=-1)で停止

    # --- 集約 → pred_tvt_H ---
    tvt_paths = t_seg_tvt[paths]                           # (Kf, H) ft
    if agg == "best":
        j = int(np.argmin(score))
        pred = tvt_paths[j]
    elif agg == "median":
        pred = np.median(tvt_paths, axis=0)
    else:  # weighted-mean（本命）
        eff_temp = temp if temp_rel is None else max(temp_rel * float(np.std(score)), 1e-6)
        w = np.exp(-(score - score.min()) / max(eff_temp, 1e-6))
        w = w / (w.sum() + 1e-12)
        pred = (w[:, None] * tvt_paths).sum(axis=0)

    pred_tvt_H = pred.astype(np.float64)
    pred_tvt_H[:H_H] = t_seg_tvt[a]                         # 上書きされるが安全のため

    if return_dist:
        # 分布診断用: 評価ゾーン(H_H:)での K本パスの per-point spread + 重み
        ev = slice(H_H, H)
        return {
            "tvt_paths": tvt_paths[:, ev],                  # (Kf, H_F) ft
            "weights": (w if agg == "wmean" else np.full(Kf, 1.0 / Kf)),
            "scores": score,
            "beam_std_mean": float(np.mean(np.std(tvt_paths[:, ev], axis=0))),  # 点ごとのbeam分散の平均
            "n_distinct_final": int(len(np.unique(np.round(tvt_paths[:, -1], 3)))),  # 最終点で異なるパス数
        }
    return ("tvt", pred_tvt_H)

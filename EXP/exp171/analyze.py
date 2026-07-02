"""
exp171 — per-step トレースから「難易度帯 × 外し方(GR追従→逸脱→回復)」を解析。

入力 : traces_steps.parquet, wells_meta.csv
出力 :
  wells_analysis.csv   … 773 井 per-well(band / 支配アーキタイプ / onset / 回復 / 機序割合)
  episodes.csv         … 全井の「逸脱エピソード(|err|>LOST の連続run)」1行/episode
                         onset位置・トリガ(fault/flat-GR/alias/seed発散)・回復可否
  band_stats.json      … 帯ごとの集計(井数・SSE寄与・機序割合・回復率・onset距離分布)
  narrative/           … 帯ごとの代表井 segment digest(人/エージェントが読む用)

判定の物理:
  err=pred-true。GR追従は eg=interp(tvt,tw) 尤度そのもの。
  - alias(GR選好誤マッチ): |gr_res_pred| < |gr_res_true| なのに |err| 大
      = PF の居場所が真より GR に合う(非一意アリアス, exp096/126)
  - flat/underdet(過少決定): grad_true 小(GR平坦)で局在情報無し → 漂流(exp151)
  - fault(断層): onset 近傍で真TVTがステップ的にジャンプ(exp: data-tvt-contains-fault-steps)
  - level-offset: 最初から一定オフセット(井固有level, exp105/141)。lock せず平行にズレ
  - dip-drift: |err| が dist_ps に比例増、seed_std 小(自信満々で外す)=運動モデルの dip 誤り
"""
import os
import sys
import json
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

# --- 閾値(実分布で較正: EXP/exp171 README §結果参照)---
E_LOCK = 2.0        # |err|<=2ft を "lock"
E_LOST = 5.0        # |err|>5ft を "lost"
FAULT_THR = 1.5     # |d_true|>1.5ft/step を断層ジャンプ(p99.9=0.13 → 稀=真の不連続)
GFLAT = 2.0         # grad_true(|dGR/dTVT|) < 2.0 API/ft を「GR局所平坦」(p10相当)
                    # ※ corr(grad_true,|err|)=0.019 で局所平坦は誤差を説明しない(記述のみ)
ALIAS_MARGIN = 2.0  # |res_pred|<|res_true|-2 → alias(GR共犯) / >+2 → drift(GR無力)
WIN = 5             # onset 近傍窓(steps)

# 難易度帯(per-well RMSE)
BANDS = [("A_locked", 0, 2), ("B_good", 2, 4), ("C_moderate", 4, 7),
         ("D_poor", 7, 12), ("E_bad", 12, 25), ("F_catastrophic", 25, 1e9)]


def band_of(rmse):
    for name, lo, hi in BANDS:
        if lo <= rmse < hi:
            return name
    return BANDS[-1][0]


def _runs(mask):
    """bool 配列の True 連続 run を [(start,end_inclusive)] で返す。"""
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def analyze_well(g, wid):
    """1 井(step 昇順 DataFrame)→ (well_row dict, [episode dict...])。"""
    err = g["err"].values.astype(np.float64)
    ae = np.abs(err)
    dist = g["dist_ps"].values
    seed_std = g["seed_std"].values
    seed_std_u = g["seed_std_u"].values
    grad_true = g["grad_true"].values
    d_true = g["d_true"].values
    grp = np.abs(g["gr_res_pred"].values)
    grt = np.abs(g["gr_res_true"].values)
    n = len(err)

    lost = ae > E_LOST
    locked = ae <= E_LOCK
    frac_lost = float(lost.mean())
    frac_lock = float(locked.mean())

    # --- 全体構造の記述量 ---
    # level-offset 度: err の平均が大きいのに変動(std)が小 → 平行ズレ
    err_mean = float(err.mean()); err_std = float(err.std())
    # dip-drift 度: |err| と dist_ps の相関(単調成長)
    if n > 10 and dist.std() > 0:
        drift_corr = float(np.corrcoef(ae, dist)[0, 1])
        # 線形傾き(ft per 1000ft MD)
        drift_slope = float(np.polyfit(dist, ae, 1)[0] * 1000)
    else:
        drift_corr = 0.0; drift_slope = 0.0
    med_seed_std = float(np.median(seed_std_u))
    # 最終誤差 / 初期誤差
    k = max(1, n // 20)
    err_head = float(np.mean(ae[:k])); err_tail = float(np.mean(ae[-k:]))

    med_ss = max(np.median(seed_std_u), 1e-6)

    # --- 逸脱エピソード ---
    episodes = []
    for (s, e) in _runs(lost):
        w0, w1 = max(0, s - WIN), min(n, e + 1 + WIN)
        pre = ae[max(0, s - WIN):s]
        pre_locked = bool(len(pre) > 0 and pre.min() <= E_LOCK)  # lock からの逸脱か
        # 回復: episode 末尾 e が well 末尾でなく、以降で lock に戻るか
        post = ae[e + 1: e + 1 + 50]
        recovered = bool(e < n - 1 and len(post) > 0 and post.min() <= E_LOCK)
        ran_to_end = bool(e >= n - 1)
        # onset/episode トリガ(alias=GR共犯 / drift=GR無力 の相補軸)
        gdiff = float(np.median(grp[s:e + 1] - grt[s:e + 1]))  # neg=予測が真よりGRに合う
        fault = bool(np.max(np.abs(d_true[w0:w1])) > FAULT_THR)
        flat = bool(np.mean(grad_true[s:e + 1]) < GFLAT)       # 記述のみ(誤差非説明)
        alias = bool(gdiff < -ALIAS_MARGIN)                    # GR が誤マッチへ引いた
        drift = bool(gdiff > ALIAS_MARGIN)                     # 予測は真より GR に合わない=運動で流された
        seed_spike = bool(np.mean(seed_std_u[max(0, s - 2):s + 3]) > 2.0 * med_ss)
        episodes.append(dict(
            wid=wid, i_start=int(s), i_end=int(e), length=int(e - s + 1),
            dist_start=float(dist[s]), dist_end=float(dist[e]),
            peak_abs_err=float(ae[s:e + 1].max()),
            mean_abs_err=float(ae[s:e + 1].mean()),
            err_sign=int(np.sign(err[s:e + 1].mean())),
            pre_locked=pre_locked, recovered=recovered, ran_to_end=ran_to_end,
            trig_fault=fault, trig_flat=flat, trig_alias=alias, trig_drift=drift,
            trig_seed=seed_spike,
            mean_grad_true=float(np.mean(grad_true[s:e + 1])),
            mean_seed_std=float(np.mean(seed_std_u[s:e + 1])),
            grp_minus_grt=gdiff,
        ))

    # --- per-well 集計 ---
    n_ep = len(episodes)
    n_rec = sum(ep["recovered"] for ep in episodes)
    n_endstuck = sum(ep["ran_to_end"] for ep in episodes)
    n_from_lock = sum(ep["pre_locked"] for ep in episodes)
    lost_steps = int(lost.sum())
    # 機序割合(lost step 加重): alias(GR共犯) vs drift(GR無力) の相補分割
    if lost_steps > 0:
        gd = (grp - grt)[lost]
        alias_steps = int((gd < -ALIAS_MARGIN).sum())
        drift_steps = int((gd > ALIAS_MARGIN).sum())
        flat_steps = int((grad_true < GFLAT)[lost].sum())
    else:
        alias_steps = drift_steps = flat_steps = 0
    first_onset = episodes[0]["i_start"] if episodes else -1
    first_onset_dist = episodes[0]["dist_start"] if episodes else -1.0
    fault_steps = int((np.abs(d_true) > FAULT_THR).sum())

    # --- 支配アーキタイプ ---
    rmse = float(np.sqrt(np.mean(err ** 2)))
    band = band_of(rmse)
    arche = classify_archetype(
        rmse=rmse, frac_lost=frac_lost, err_mean=err_mean, err_std=err_std,
        drift_corr=drift_corr, drift_slope=drift_slope, err_head=err_head, err_tail=err_tail,
        alias_steps=alias_steps, drift_steps=drift_steps, lost_steps=lost_steps,
        fault_steps=fault_steps, med_seed_std=med_seed_std, n=n)

    well = dict(
        wid=wid, n=n, rmse=rmse, band=band, archetype=arche,
        frac_lost=frac_lost, frac_lock=frac_lock, lost_steps=lost_steps,
        n_episodes=n_ep, n_recovered=n_rec, n_endstuck=n_endstuck, n_from_lock=n_from_lock,
        first_onset_i=first_onset, first_onset_dist=first_onset_dist,
        err_head=err_head, err_tail=err_tail, err_mean=err_mean, err_std=err_std,
        drift_corr=drift_corr, drift_slope=drift_slope,
        alias_frac=alias_steps / max(lost_steps, 1),
        drift_frac=drift_steps / max(lost_steps, 1),
        flat_frac=flat_steps / max(lost_steps, 1),
        fault_steps=fault_steps, med_seed_std=med_seed_std,
    )
    return well, episodes


def classify_archetype(rmse, frac_lost, err_mean, err_std, drift_corr, drift_slope,
                       err_head, err_tail, alias_steps, drift_steps, lost_steps,
                       fault_steps, med_seed_std, n):
    """支配的な外し方を1ラベルに。GR局所平坦は誤差非説明(corr~0)ゆえ軸に使わず、
    alias(GR共犯) vs drift(GR無力/運動漂流) の相補軸 + level-offset/seed発散/断層で分類。"""
    if rmse < 4.0 and frac_lost < 0.10:
        return "locked"  # 良好(帯 A/B)
    af = alias_steps / max(lost_steps, 1)
    dfr = drift_steps / max(lost_steps, 1)
    # level-offset: 平均|err|大きいが変動小さく、頭から外れて末尾も同程度(平行)
    if abs(err_mean) > 3.0 and err_std < 0.6 * abs(err_mean) and err_head > E_LOCK:
        return "level_offset"
    # seed発散: アンサンブルが割れて自信も無い(救済可能な発散)
    if med_seed_std > 12.0 and dfr < 0.5:
        return "seed_divergence"
    # dip-drift: |err| が距離に単調成長 & seed 自信あり(発散でない)= 運動モデルが dip を外す
    if drift_corr > 0.5 and err_tail > 1.8 * max(err_head, 0.5) and med_seed_std < 10.0:
        return "dip_drift"
    # GR共犯 vs GR無力(lost step の支配側)
    if lost_steps >= 10:
        if af >= 0.45 and af > dfr:
            return "gr_alias"     # 予測が真より GR に合う=GR が誤マッチへ引いた
        if dfr >= 0.45 and dfr > af:
            return "gr_impotent"  # 予測は真より GR に合わない=運動で流れ GR が戻せない
    if fault_steps >= 3:
        return "fault_step"
    return "mixed"


def main():
    pq_path = os.path.join(_HERE, "traces_steps.parquet")
    meta = pd.read_csv(os.path.join(_HERE, "wells_meta.csv"))
    wmap = dict(zip(meta["wix"], meta["wid"]))
    print("reading parquet ...", flush=True)
    df = pd.read_parquet(pq_path)
    print(f"  {len(df):,} rows, {df['wix'].nunique()} wells", flush=True)

    well_rows, ep_rows = [], []
    for wix, g in df.groupby("wix", sort=True):
        g = g.sort_values("i")
        wid = wmap[wix]
        w, eps = analyze_well(g, wid)
        w["wix"] = int(wix)
        well_rows.append(w)
        ep_rows.extend(eps)

    wa = pd.DataFrame(well_rows)
    ep = pd.DataFrame(ep_rows)
    wa.to_csv(os.path.join(_HERE, "wells_analysis.csv"), index=False)
    ep.to_csv(os.path.join(_HERE, "episodes.csv"), index=False)

    # --- 帯ごと集計 ---
    n_all = wa["n"].sum()
    sse_all = float((wa["rmse"] ** 2 * wa["n"]).sum())
    band_stats = {}
    for name, lo, hi in BANDS:
        b = wa[wa["band"] == name]
        if len(b) == 0:
            continue
        sse = float((b["rmse"] ** 2 * b["n"]).sum())
        band_stats[name] = dict(
            rmse_range=[lo, hi], n_wells=int(len(b)), eval_points=int(b["n"].sum()),
            sse_share=sse / sse_all, pooled_rmse=float(np.sqrt(sse / b["n"].sum())),
            mean_frac_lost=float(b["frac_lost"].mean()),
            mean_first_onset_dist=float(b.loc[b["first_onset_dist"] >= 0, "first_onset_dist"].mean()),
            archetype_counts=b["archetype"].value_counts().to_dict(),
        )
    # エピソード集計(帯別 回復率・トリガ)
    ep2 = ep.merge(wa[["wid", "band"]], on="wid", how="left")
    ep_band = {}
    for name, _, _ in BANDS:
        e = ep2[ep2["band"] == name]
        if len(e) == 0:
            continue
        ep_band[name] = dict(
            n_episodes=int(len(e)),
            recovered_rate=float(e["recovered"].mean()),
            ran_to_end_rate=float(e["ran_to_end"].mean()),
            from_lock_rate=float(e["pre_locked"].mean()),
            trig_fault=float(e["trig_fault"].mean()),
            trig_flat=float(e["trig_flat"].mean()),
            trig_alias=float(e["trig_alias"].mean()),
            trig_drift=float(e["trig_drift"].mean()),
            trig_seed=float(e["trig_seed"].mean()),
            median_length=float(e["length"].median()),
            median_peak_err=float(e["peak_abs_err"].median()),
        )
    out = dict(
        thresholds=dict(E_LOCK=E_LOCK, E_LOST=E_LOST, FAULT_THR=FAULT_THR,
                        GFLAT=GFLAT, ALIAS_MARGIN=ALIAS_MARGIN, WIN=WIN),
        pooled_rmse=float(np.sqrt(sse_all / n_all)),
        n_wells=int(len(wa)), eval_points=int(n_all),
        archetype_counts=wa["archetype"].value_counts().to_dict(),
        band_stats=band_stats, episode_stats_by_band=ep_band,
        recovered_overall=float(ep["recovered"].mean()) if len(ep) else None,
        ran_to_end_overall=float(ep["ran_to_end"].mean()) if len(ep) else None,
    )
    with open(os.path.join(_HERE, "band_stats.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("=== exp171 analyze ===")
    print(f"pooled RMSE {out['pooled_rmse']:.4f}  wells {out['n_wells']}  episodes {len(ep)}")
    print("archetypes:", out["archetype_counts"])
    for name, _, _ in BANDS:
        if name in band_stats:
            s = band_stats[name]
            print(f"  {name:16s} wells={s['n_wells']:3d} SSE={s['sse_share']*100:4.1f}% "
                  f"pooled={s['pooled_rmse']:5.2f} onset~{s['mean_first_onset_dist']:.0f}ft "
                  f"{s['archetype_counts']}")

    export_narrative(df, wmap, wa, ep)


def export_narrative(df, wmap, wa, ep, k_per_band=3):
    """帯ごとに代表井の segment digest を書き出す(workflow/README 用)。"""
    ndir = os.path.join(_HERE, "narrative")
    os.makedirs(ndir, exist_ok=True)
    exdir = os.path.join(ndir, "exemplars")
    os.makedirs(exdir, exist_ok=True)
    picks = {}
    for name, _, _ in BANDS:
        b = wa[wa["band"] == name].sort_values("rmse")
        if len(b) == 0:
            continue
        # 中央値 + 各アーキタイプ代表
        chosen = []
        if len(b):
            chosen.append(b.iloc[len(b) // 2]["wid"])          # 帯中央
        for arche in b["archetype"].unique():
            sub = b[b["archetype"] == arche]
            chosen.append(sub.iloc[len(sub) // 2]["wid"])
        chosen = list(dict.fromkeys(chosen))[:k_per_band + 2]
        picks[name] = chosen
        b.to_csv(os.path.join(ndir, f"band_{name}_wells.csv"), index=False)
    # exemplar の segment digest
    inv = {v: k for k, v in wmap.items()}
    for name, wids in picks.items():
        for wid in wids:
            g = df[df["wix"] == inv[wid]].sort_values("i")
            seg = segment_digest(g)
            seg.to_csv(os.path.join(exdir, f"{name}__{wid}.csv"), index=False)
    with open(os.path.join(ndir, "picks.json"), "w") as f:
        json.dump(picks, f, indent=2)
    print(f"narrative exemplars -> {exdir}")


def segment_digest(g, seg_lost=E_LOST, seg_lock=E_LOCK):
    """井の軌跡を LOCKED/DRIFT/LOST セグメントに畳み込んだ digest(人が読める粒度)。"""
    err = g["err"].values.astype(np.float64); ae = np.abs(err)
    dist = g["dist_ps"].values
    state = np.where(ae > seg_lost, 2, np.where(ae <= seg_lock, 0, 1))  # 0 lock,1 drift,2 lost
    rows = []
    i, n = 0, len(state)
    while i < n:
        j = i
        while j + 1 < n and state[j + 1] == state[i]:
            j += 1
        sl = g.iloc[i:j + 1]
        rows.append(dict(
            state=["LOCK", "DRIFT", "LOST"][state[i]],
            i0=int(i), i1=int(j), steps=int(j - i + 1),
            dist0=round(float(dist[i]), 0), dist1=round(float(dist[j]), 0),
            err_mean=round(float(err[i:j + 1].mean()), 2),
            err_peak=round(float(err[i:j + 1][np.argmax(np.abs(err[i:j + 1]))]), 2),
            seed_std=round(float(sl["seed_std_u"].mean()), 2),
            grad_true=round(float(sl["grad_true"].mean()), 3),
            gr_res_pred=round(float(sl["gr_res_pred"].abs().mean()), 2),
            gr_res_true=round(float(sl["gr_res_true"].abs().mean()), 2),
            d_true_max=round(float(sl["d_true"].abs().max()), 2),
        ))
        i = j + 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()

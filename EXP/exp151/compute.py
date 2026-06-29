"""
exp151 step1 — 無断層の PF発散の「機序」を onset局所で切り分けるための素データ生成。

動機: exp150 で「PF発散の~78%(196井)は評価ゾーン断層を持たない」と判明。では普通の地層で
なぜ PF が大きくズレるのか。exp096/097 は井全体の集計回帰で「wide prior支配・GR多峰は背景定数」と
結論したが、**発散が始まる onset の局所**で各井を機序にラベル付けはしていない。本expは onset窓で
GRマップ診断を計算し、各発散を支配機序に帰属する。

機序の分類軸(onset窓 [onset, onset+WIN] で測る、いずれも真TVT・型井GR・観測GRから data-only で計算):
  z_true       = |観測GR − 型井GR(真TVT)| / gs    … 真TVTでも型井が観測GRを説明できない=参照(map)失敗
  dist_best    = |argmax_tvt L(tvt) − 真TVT|       … GR最良一致TVTが真から遠い=GRが誤誘導
  sd_post      = GR尤度P(tvt)の標準偏差            … 大=局所で型井GRが非識別的=motion任せに漂流
  L_true/L_max = 真TVTの尤度 / 最尤                  … 1なら真はGR的に最良
  gr_nan_frac  = 観測GR欠損率                        … 高=GR新情報なし=motion任せ
  pred_follow_gr = PFが best(誤)TVT方向へ動いた割合  … GR誤誘導にPFが従ったか

PF側(pf_track, seed0, 800粒子, exp126/exp150と同一)= pred / gap / mindist / neff / rate_std。
井別の seed発散(frac_seed_div)・参照失敗(gr_match_oracle)等は exp097/merged.csv を後段で結合。

出力(EXP/exp151/):
  onset_diag.csv     … big-miss 各井1行: onset窓の診断 + pre窓 + PF指標 + is_fault
  onset_traces.parquet … big-miss 井の onset周辺 trace(md, gap, mindist, pred_rel, z_true, dist_best, sd_post, gr_nan)
  sanity.json
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp126"))
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf          # noqa: E402
import pf_track as T          # noqa: E402

OUT = Path(__file__).resolve().parent
NPART = 800
SEED = 0
WIN = 200.0          # onset窓 (ft) : 発散が進む区間
PREWIN = 200.0       # onset直前窓 (ft) : 追従できていた区間(対照)
GRID = 0.5           # 候補TVTグリッド (ft)


def gr_map_diag(S):
    """各eval step の GRマップ診断を data-only で計算。返り値は長さ n の配列群。"""
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    gr_v, gr_raw, tvt_true = S["gr_v"], S["gr_raw"], S["tvt_true"]
    n = S["n"]
    lo, hi = float(tw_tvt[0]), float(tw_tvt[-1])
    cand = np.arange(lo, hi + GRID, GRID)
    g_cand = np.interp(cand, tw_tvt, tw_gr)                    # (C,)
    g_true = np.interp(tvt_true, tw_tvt, tw_gr)               # (n,)
    z_true = np.abs(gr_v - g_true) / gs
    # 尤度行列 L[i, c] = exp(-0.5 ((gr_v[i]-g_cand[c])/gs)^2)。メモリのためstep毎でなくブロック化。
    dist_best = np.empty(n); sd_post = np.empty(n); l_true_over_max = np.empty(n)
    p_near = np.empty(n)                                       # 真TVT±10ftに尤度posteriorが乗る確率
    B = 512
    for s in range(0, n, B):
        e = min(s + B, n)
        d = (gr_v[s:e, None] - g_cand[None, :]) / gs          # (b, C)
        L = np.exp(-0.5 * np.minimum(d * d, 600.0))
        imax = L.argmax(1)
        dist_best[s:e] = np.abs(cand[imax] - tvt_true[s:e])
        P = L / np.clip(L.sum(1, keepdims=True), 1e-300, None)
        mean_post = (P * cand[None, :]).sum(1)
        sd_post[s:e] = np.sqrt(np.maximum((P * (cand[None, :] - mean_post[:, None]) ** 2).sum(1), 0.0))
        near = np.abs(cand[None, :] - tvt_true[s:e, None]) <= 10.0
        p_near[s:e] = (P * near).sum(1)
        lmax = L.max(1)
        ltrue = np.exp(-0.5 * np.minimum(((gr_v[s:e] - g_true[s:e]) / gs) ** 2, 600.0))
        l_true_over_max[s:e] = ltrue / np.clip(lmax, 1e-300, None)
    gr_nan = ~np.isfinite(gr_raw)
    tw_span = float(hi - lo)
    # GR最良一致TVTの符号(真に対して上/下)= PFが従ったか判定用
    best_tvt = np.empty(n)
    for s in range(0, n, B):
        e = min(s + B, n)
        d = (gr_v[s:e, None] - g_cand[None, :]) / gs
        L = np.exp(-0.5 * np.minimum(d * d, 600.0))
        best_tvt[s:e] = cand[L.argmax(1)]
    return dict(z_true=z_true, dist_best=dist_best, sd_post=sd_post,
                l_true_over_max=l_true_over_max, p_near=p_near, gr_nan=gr_nan,
                best_tvt=best_tvt, tw_span=tw_span)


def main():
    fa = pd.read_csv(ROOT / "EXP" / "exp122" / "faults" / "faults.csv")
    eval_fault_wells = set(fa[fa["in_eval"]]["well"].unique())

    wells = pf.list_train_wells()
    rows, frames = [], []
    persist_sse = 0.0; persist_cnt = 0
    nbig = 0
    for k, wid in enumerate(wells):
        S = T.setup(wid)
        if S is None:
            continue
        r = T.run_track(S, seed=SEED, n_part=NPART)
        d = T.detect(r)
        # persistence 検算
        hw, _ = pf.load_well(wid)
        per = pf.persistence_pred(hw); evm = hw["TVT_input"].isna().values
        tt = hw["TVT"].values.astype(float)
        persist_sse += float(np.sum((per[evm] - tt[evm]) ** 2)); persist_cnt += int(evm.sum())
        if d is None:
            continue
        nbig += 1
        onset = d["onset"]; n = r["n"]; md = r["md_v"]
        diag = gr_map_diag(S)
        pred = r["pred"]; tvt_true = r["tvt_true"]
        pred_rel = pred - tvt_true                                 # +=上振れ

        onset_md = md[onset]
        in_on = (md >= onset_md) & (md <= onset_md + WIN)
        in_pre = (md >= onset_md - PREWIN) & (md < onset_md)
        def wmean(arr, mask):
            v = arr[mask]
            return float(np.nanmean(v)) if v.size else np.nan
        # PFが GR最良(誤)方向に従ったか: window内で sign(pred_rel)==sign(best-true) かつ best遠い
        bt_rel = diag["best_tvt"] - tvt_true
        follow = ((np.sign(pred_rel) == np.sign(bt_rel)) & (np.abs(bt_rel) > 3.0)).astype(float)

        row = dict(
            wid=wid, n_eval=n, onset_idx=onset, onset_md=float(onset_md),
            rmse=d["rmse"], maxgap=d["maxgap"],
            is_fault=wid in eval_fault_wells,
            # onset窓 診断
            z_true_on=wmean(diag["z_true"], in_on),
            dist_best_on=wmean(diag["dist_best"], in_on),
            sd_post_on=wmean(diag["sd_post"], in_on),
            sd_post_rel_on=wmean(diag["sd_post"], in_on) / max(diag["tw_span"], 1.0),
            tw_span=diag["tw_span"],
            ltrue_max_on=wmean(diag["l_true_over_max"], in_on),
            p_near_on=wmean(diag["p_near"], in_on),
            gr_nan_on=wmean(diag["gr_nan"].astype(float), in_on),
            pred_follow_gr_on=wmean(follow, in_on),
            ratestd_on=wmean(r["rate_std"], in_on),
            neff_on=wmean(r["neff"], in_on),
            # pre窓(対照: 追従できていた区間)
            z_true_pre=wmean(diag["z_true"], in_pre),
            dist_best_pre=wmean(diag["dist_best"], in_pre),
            sd_post_pre=wmean(diag["sd_post"], in_pre),
            gr_nan_pre=wmean(diag["gr_nan"].astype(float), in_pre),
        )
        rows.append(row)

        # trace(onset±400ft)を保存
        win = (md >= onset_md - 400) & (md <= onset_md + 400)
        idx = np.flatnonzero(win)
        frames.append(pd.DataFrame(dict(
            wid=wid, rel_md=(md[idx] - onset_md).astype(np.float32),
            gap=r["gap"][idx].astype(np.float32), mindist=r["mindist"][idx].astype(np.float32),
            pred_rel=pred_rel[idx].astype(np.float32),
            z_true=diag["z_true"][idx].astype(np.float32),
            dist_best=diag["dist_best"][idx].astype(np.float32),
            sd_post=diag["sd_post"][idx].astype(np.float32),
            gr_nan=diag["gr_nan"][idx].astype(np.int8),
        )))
        if (k + 1) % 100 == 0:
            print(f"...{k+1}/{len(wells)} bigmiss={nbig}", file=sys.stderr)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "onset_diag.csv", index=False)
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "onset_traces.parquet", index=False)
    sanity = dict(n_bigmiss=int(len(df)),
                  n_nonfault_bigmiss=int((~df["is_fault"]).sum()),
                  persistence_pooled_rmse=round(float(np.sqrt(persist_sse / persist_cnt)), 4),
                  win=WIN, npart=NPART, seed=SEED)
    json.dump(sanity, open(OUT / "sanity.json", "w"), ensure_ascii=False, indent=2)
    print("[exp151 compute] sanity:", json.dumps(sanity, ensure_ascii=False))


if __name__ == "__main__":
    main()

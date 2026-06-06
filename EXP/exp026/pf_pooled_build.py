"""
exp026: 周辺(同群)typewell をプールした typewell を作り、PF入力が assigned と
「実際に変わる井(=効きうる候補)」を特定する。

ロジック:
  pooled typewell(w) = w自身 + 同 typewell_group の他井を datum整合して併合。
  - 同群は重なり区間 RMSE=0(検証済) なので、assigned が覆う範囲では完全同一。
  - assigned の端より外側だけ、群の他メンバーが覆っていれば実GRで延長される。
  PF が typewell を引く有効域は [tw_tvt[0], tw_tvt[-1]](外はクランプ=フラット)。
  粒子は eval ゾーン true TVT 付近に集中(eval は assigned範囲内=0/773)。
  → プールが効きうる候補 = 「eval TVT 範囲の端から assigned typewell の端までの余裕が小さく
     (margin<MARGIN_FT)、かつ プールがその端を延ばす(ext>EXT_FT)」井。

出力: pf_pooled_meta.csv (case, margin_lo/hi, ext_lo/hi, candidate)
      + 関数 build_pooled_tw を他スクリプトから import 可能に。
"""
from __future__ import annotations
import glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent
RES = 0.5
MARGIN_FT = 150.0   # eval端→typewell端 の余裕がこれ未満なら端が「近い」
EXT_FT = 25.0       # プールがその端を これ以上延ばすなら候補


def _grid(tvt, gr):
    """typewell を RES 倍数の絶対TVT格子に内挿。返り値 (tvt_grid, gr_on_grid)。"""
    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]
    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]
    lo = np.ceil(tvt.min() / RES) * RES; hi = np.floor(tvt.max() / RES) * RES
    g = np.arange(lo, hi + RES / 2, RES)
    return g, np.interp(g, tvt, gr)


def _best_lag(grA, tvtA, grB, tvtB, max_lag_ft=2000.0, min_ov=200):
    """grB(GR)を datumシフトして grA に合わせ (rmse, lag_ft)。tvtB に lag_ft 足すと grA に合う。"""
    off = int(round((tvtB[0] - tvtA[0]) / RES))
    nA, nB = len(grA), len(grB); ml = int(round(max_lag_ft / RES))
    best = (np.inf, 0)
    for lag in range(-ml, ml + 1):
        sh = off + lag; a0 = max(0, sh); a1 = min(nA, nB + sh)
        if a1 - a0 < min_ov:
            continue
        d = grA[a0:a1] - grB[a0 - sh:a1 - sh]
        r = float(np.sqrt(np.mean(d * d)))
        if r < best[0]:
            best = (r, lag * RES)
    return best


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case")
    return g.set_index("case")["typewell_group"].to_dict()


def load_coords():
    """各井の評価ゾーン平均 (cx,cy) を table.csv から。"""
    t = pd.read_csv(OUT / "table.csv")
    return {r.case: (r.cx, r.cy) for r in t.itertuples()}


def load_tw(w):
    tw = pd.read_csv(INPUT / "train" / f"{w}__typewell.csv")
    return tw["TVT"].to_numpy(float), tw["GR"].to_numpy(float)


def build_pooled_tw(w, grpmap, members_by_grp, coords,
                    k_spatial=8, align_rmse_tol=0.5, max_lag_keep=200.0):
    """『周辺坑道』の typewell をプール: 空間的に近い同群井のみ併合。
    同群でも遠方はdatumが大きくシフト(dedupの偽装機構)するので、
    近傍(=lag≈0で厳密整合できるもの)に限定する。assigned域は不変、端だけ実GRで延長。"""
    tvt0, gr0 = load_tw(w)
    tvtA, grA = _grid(tvt0, gr0)
    g = grpmap.get(w, -1)
    sib = [s for s in members_by_grp.get(g, []) if s != w]
    # 空間近傍順に並べ、近い同群井から k_spatial 本だけ使う
    if w in coords and sib:
        cx, cy = coords[w]
        sib = sorted(sib, key=lambda s: (coords[s][0] - cx) ** 2 + (coords[s][1] - cy) ** 2
                     if s in coords else 1e30)
    sib = sib[:k_spatial]
    pooled = {}
    for tt, gg in zip(tvtA, grA):
        pooled[round(tt / RES)] = gg
    used = 0
    for s in sib:
        ts, gs = load_tw(s)
        tvtB, grB = _grid(ts, gs)
        rmse, lag = _best_lag(grA, tvtA, grB, tvtB)
        # 近傍同群は lag≈0 で厳密一致するはず。datumシフトした遠ログは弾く
        if not np.isfinite(rmse) or rmse > align_rmse_tol or abs(lag) > max_lag_keep:
            continue
        for tt, gg in zip(tvtB + lag, grB):
            k = round(tt / RES)
            if k not in pooled:        # assigned が無い所だけ埋める=延長
                pooled[k] = gg
        used += 1
    keys = np.array(sorted(pooled))
    return pd.DataFrame({"TVT": keys * RES, "GR": [pooled[k] for k in keys]}), used


def main():
    grpmap = load_groups()
    coords = load_coords()
    members_by_grp = {}
    for w, g in grpmap.items():
        members_by_grp.setdefault(g, []).append(w)

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    rows = []
    for f in files:
        w = os.path.basename(f).split("__")[0]
        hw = pd.read_csv(f)
        tin = hw["TVT_input"].to_numpy(float); tvt = hw["TVT"].to_numpy(float)
        e = np.isnan(tin) & np.isfinite(tvt)
        if e.sum() < 10:
            continue
        elo, ehi = tvt[e].min(), tvt[e].max()
        tw_t, _ = load_tw(w)
        tw_lo, tw_hi = np.nanmin(tw_t), np.nanmax(tw_t)
        margin_lo = elo - tw_lo          # 浅側余裕
        margin_hi = tw_hi - ehi          # 深側余裕
        pooled, used = build_pooled_tw(w, grpmap, members_by_grp, coords)
        p_lo, p_hi = pooled["TVT"].min(), pooled["TVT"].max()
        ext_lo = tw_lo - p_lo            # プールが浅側に延ばした量
        ext_hi = p_hi - tw_hi            # プールが深側に延ばした量
        # 候補: 近い端をプールが延ばす
        cand = ((margin_lo < MARGIN_FT and ext_lo > EXT_FT) or
                (margin_hi < MARGIN_FT and ext_hi > EXT_FT))
        rows.append(dict(case=w, eval_lo=elo, eval_hi=ehi, tw_lo=tw_lo, tw_hi=tw_hi,
                         margin_lo=margin_lo, margin_hi=margin_hi,
                         ext_lo=ext_lo, ext_hi=ext_hi, candidate=int(cand),
                         n_sib_used=used, pooled_n=len(pooled)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pf_pooled_meta.csv", index=False)
    # プール型 typewell を保存(PF実行で使う): case -> 2 x N [TVT; GR]
    templates = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        if w not in set(df.case):
            continue
        pooled, _ = build_pooled_tw(w, grpmap, members_by_grp, coords)
        templates[w] = np.vstack([pooled["TVT"].to_numpy(), pooled["GR"].to_numpy()])
    np.savez_compressed(OUT / "pf_pooled_tw.npz", **templates)
    n = len(df)
    print(f"全 {n} 井")
    print(f"プールが少しでも延長した井(ext_lo>1 or ext_hi>1): "
          f"{int(((df.ext_lo>1)|(df.ext_hi>1)).sum())}")
    print(f"延長量 median: 浅側 {df.ext_lo.median():.0f}ft  深側 {df.ext_hi.median():.0f}ft  "
          f"max 浅 {df.ext_lo.max():.0f} 深 {df.ext_hi.max():.0f}")
    print(f"端が近い(margin<{MARGIN_FT:g}): 浅側 {int((df.margin_lo<MARGIN_FT).sum())} "
          f"深側 {int((df.margin_hi<MARGIN_FT).sum())}")
    print(f"★効きうる候補(端が近い&プールが延長): {int(df.candidate.sum())} 井")
    print("\n候補の延長プロファイル(上位10, ext大きい順):")
    cd = df[df.candidate == 1].copy()
    cd["ext_near"] = np.where(cd.margin_lo < cd.margin_hi, cd.ext_lo, cd.ext_hi)
    cd["margin_near"] = np.minimum(cd.margin_lo, cd.margin_hi)
    print(cd.sort_values("ext_near", ascending=False)
          [["case", "margin_near", "ext_near", "ext_lo", "ext_hi"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

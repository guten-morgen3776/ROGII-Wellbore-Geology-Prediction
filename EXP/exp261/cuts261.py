"""exp261: WARP 用 prefix-cut の生成 — ★ruleA(カット点は必ず水平区間)を強制する。

exp260 が使った exp174 `lateral_split_ks` には穴がある:
  `il = argmax(incl>=85)` で **最初に水平になった行**を lateral 開始とみなし、以降を全て水平と仮定する。
  しかし傾斜が後で 85° を下回る井があるため、**カット点自体が水平でない井が 2.9%(22/769)** 生じる。
  実測: 非水平カットの合成|Δ| = 16.29ft(水平カットは 12.94ft、実 eval は 11.10ft)。
  破滅的ではない(ビルド汚染は 546.7ft)が、ユーザ要件「aug をかける区間は必ず水平」の違反。

→ ruleA: `incl[cut_row] >= 85.0` を満たす井だけを採用する。実測コスト 22井(769→747)。
   (より厳しい版も測定済み: 尾の水平率>=0.95 で 671井 / 完全水平で 456井。
    合成|Δ| は 12.54→12.45→12.37→11.78 とほぼ動かないので ruleA を既定とした。
    ユーザ判断 2026-07-19「とりあえず A のみ」)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP260 = os.path.abspath(os.path.join(HERE, "..", "exp260"))
EXP160 = os.path.abspath(os.path.join(HERE, "..", "exp160"))
for p in (EXP260, EXP160):
    if p not in sys.path:
        sys.path.insert(0, p)

from prep_cuts import incl_deg, cal_indices, lateral_split_ks  # noqa: E402

HOR_DEG = 85.0
MIN_KNOWN = 20
N_SPLITS = 1


def make_cuts_multi(train_dir, wids, rule="A", n_splits=1, verbose=True):
    """★1井あたり n_splits 本のカットを作る。返り {wid: [dict(...), ...]}。

    `lateral_split_ks` は lo..hi を linspace で割るので、n_splits を増やすと
    **より遅い(=合成尾が短い)カット**が足される。lo が最長の合成尾、hi は元PS直前。
    → 多様性の軸は「どれだけ余分に隠すか」。井は1本も捨てない。

    ★ruleA はカットごとに独立に判定する(ある井の1本目は水平でも3本目は非水平でありうる)。
    ★id は f"{wid}#c{j}"、parent_wid は wid のまま。fold は親から継承する。
      (親と同じ wid を使わないと fold 参照が silently 落ちる — 敵対検証の指摘)
    """
    THRESH = {"B": 0.95, "C": 0.99, "D": 0.9999}
    out = {}
    n_drop_hor = 0
    for wid in wids:
        hw = pd.read_csv(os.path.join(train_dir, f"{wid}__horizontal_well.csv"))
        cal = cal_indices(hw)
        ks = lateral_split_ks(hw, cal, len(cal), n_splits, MIN_KNOWN)
        if not ks:
            continue
        incl = incl_deg(hw).values
        lst = []
        for j, k in enumerate(ks):
            r = int(cal[k])
            fr = float((incl[r:] >= HOR_DEG).mean())
            if rule in ("A", "B", "C", "D") and incl[r] < HOR_DEG:
                n_drop_hor += 1
                continue
            if rule in THRESH and fr < THRESH[rule]:
                continue
            lst.append(dict(cid=f"{wid}#c{j}", k=int(k), cut_row=r,
                            incl_cut=float(incl[r]), frac_lat_tail=fr))
        if lst:
            out[wid] = lst
    if verbose:
        tot = sum(len(v) for v in out.values())
        print(f"[cuts/{rule} n_splits={n_splits}] {len(out)} 井 / 計 {tot} カット "
              f"(1井あたり平均 {tot/max(len(out),1):.2f}、★非水平で落とした本数 {n_drop_hor})")
    return out


def make_cuts(train_dir, wids, rule="A", verbose=True):
    """各井のカット位置を決める。返り {wid: dict(k, cut_row, incl_cut, frac_lat_tail)}。

    rule="none": exp260 と同じ(検証・比較用)
    rule="A"   : カット点 incl>=85 を強制
    rule="B"   : A + 合成尾の水平率>=0.95
    rule="C"   : A + 合成尾の水平率>=0.99
    rule="D"   : A + 合成尾が完全に水平
    ★B/C/D は A の**部分集合**(カット位置は同一、井の採否だけが違う)。
    """
    THRESH = {"B": 0.95, "C": 0.99, "D": 0.9999}
    out, dropped = {}, {"no_ks": [], "not_horizontal": [], "tail": []}
    for wid in wids:
        hw = pd.read_csv(os.path.join(train_dir, f"{wid}__horizontal_well.csv"))
        cal = cal_indices(hw)
        ks = lateral_split_ks(hw, cal, len(cal), N_SPLITS, MIN_KNOWN)
        if not ks:
            dropped["no_ks"].append(wid)
            continue
        r = int(cal[ks[0]])
        incl = incl_deg(hw).values
        fr = float((incl[r:] >= HOR_DEG).mean())
        if rule in ("A", "B", "C", "D") and incl[r] < HOR_DEG:
            dropped["not_horizontal"].append((wid, round(float(incl[r]), 1)))
            continue
        if rule in THRESH and fr < THRESH[rule]:
            dropped["tail"].append(wid)
            continue
        out[wid] = dict(k=int(ks[0]), cut_row=r, incl_cut=float(incl[r]), frac_lat_tail=fr)
    if verbose:
        print(f"[cuts/{rule}] 採用 {len(out)}/{len(wids)} 井  "
              f"(lateral 不足 {len(dropped['no_ks'])} / "
              f"★カット点が非水平 {len(dropped['not_horizontal'])} / 尾条件 {len(dropped['tail'])})")
        if dropped["not_horizontal"]:
            print(f"  非水平で除外(先頭5): {dropped['not_horizontal'][:5]}")
    return out, dropped


def verify_cuts(train_dir, cuts, strict_tail_deg=80.0):
    """★ユーザ要件の独立検証。信頼せず、元CSVから incl を再計算して hard assert する。"""
    fails = []
    syn_all, real_all = [], []
    for wid, c in cuts.items():
        hw = pd.read_csv(os.path.join(train_dir, f"{wid}__horizontal_well.csv"))
        incl = incl_deg(hw).values
        r = c["cut_row"]
        tvt_in = hw["TVT_input"]
        first_nan = int(np.argmax(tvt_in.isna().values)) if tvt_in.isna().any() else len(hw)

        def chk(cond, msg):
            if not cond:
                fails.append((wid, msg))

        chk(incl[r] >= HOR_DEG, f"V1 カット点が非水平 incl={incl[r]:.1f}")
        chk(float(incl[r:].min()) >= strict_tail_deg, f"V2 合成尾に incl<{strict_tail_deg}° あり")
        il = int(np.argmax(incl >= HOR_DEG))
        chk(r > il, "V3 lateral 開始より前")
        chk(r < first_nan, "V5 カットが元PSより後(合成でなく実eval)")
        chk(bool(tvt_in.iloc[:r].notna().all()), "V6 既知ゾーンが不連続")

        kn = tvt_in.iloc[:r].dropna()
        if len(kn):
            last = float(kn.iloc[-1])
            syn_all.append(np.abs(hw["TVT"].to_numpy(float)[r:] - last))
        ev = tvt_in.isna().to_numpy()
        kn_all = tvt_in.dropna()
        if len(kn_all) and ev.any():
            real_all.append(np.abs(hw["TVT"].to_numpy(float)[ev] - float(kn_all.iloc[-1])))

    syn = np.concatenate(syn_all)
    real = np.concatenate(real_all)
    print(f"[verify] {len(cuts)} 井, 違反 {len(fails)} 件 {'✅' if not fails else fails[:5]}")
    print(f"[verify] 合成|Δ| mean={syn.mean():.2f}ft  実eval|Δ| mean={real.mean():.2f}ft  "
          f"ratio={syn.mean()/real.mean():.2f}")
    # ★分布ゲート: 傾斜角だけでは不十分。exp174 の破滅は |Δ| で検出された(546.7ft)
    assert not fails, f"ruleA 違反 {len(fails)} 件"
    assert syn.mean() < 30.0 and syn.mean() / real.mean() < 3.0, "合成ターゲットが分布外"
    print("[verify] ✅ 全ゲート通過(カット点水平 / 尾の傾斜 / 分布同レジーム)")
    return syn, real


def main():
    import argparse
    import pf_common
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="A", choices=["none", "A", "B", "C", "D"])
    ap.add_argument("--n-splits", dest="n_splits", type=int, default=1)
    a = ap.parse_args()
    base = pf_common.train_dir()
    wids = pf_common.list_train_wells()

    if a.n_splits > 1:
        multi = make_cuts_multi(base, wids, rule=a.rule, n_splits=a.n_splits)
        flat = {}
        for wid, lst in multi.items():
            for c in lst:
                flat[c["cid"]] = dict(c, _wid=wid)
        # ★全カットを一括検証(井ごとに CSV を1回だけ読む)
        fails, syn_all, real_all = [], [], []
        for wid, lst in multi.items():
            hw = pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv"))
            incl = incl_deg(hw).values
            tvt_in = hw["TVT_input"]
            first_nan = int(np.argmax(tvt_in.isna().values)) if tvt_in.isna().any() else len(hw)
            il = int(np.argmax(incl >= HOR_DEG))
            ev = tvt_in.isna().to_numpy()
            kn_all = tvt_in.dropna()
            if len(kn_all) and ev.any():
                real_all.append(np.abs(hw["TVT"].to_numpy(float)[ev] - float(kn_all.iloc[-1])))
            for c in lst:
                r = c["cut_row"]
                if incl[r] < HOR_DEG:
                    fails.append((c["cid"], f"V1 非水平 {incl[r]:.1f}"))
                if float(incl[r:].min()) < 80.0:
                    fails.append((c["cid"], "V2 尾に incl<80"))
                if not (r > il):
                    fails.append((c["cid"], "V3 lateral 前"))
                if not (r < first_nan):
                    fails.append((c["cid"], "V5 元PSより後"))
                if not bool(tvt_in.iloc[:r].notna().all()):
                    fails.append((c["cid"], "V6 既知不連続"))
                kn = tvt_in.iloc[:r].dropna()
                if len(kn):
                    syn_all.append(np.abs(hw["TVT"].to_numpy(float)[r:] - float(kn.iloc[-1])))
        syn = np.concatenate(syn_all); real = np.concatenate(real_all)
        tot = len(flat)
        print(f"[verify] {tot} カット / {len(multi)} 井, 違反 {len(fails)} 件 "
              f"{'✅' if not fails else fails[:5]}")
        print(f"[verify] 合成|Δ| mean={syn.mean():.2f}ft  実eval|Δ| mean={real.mean():.2f}ft  "
              f"ratio={syn.mean()/real.mean():.2f}")
        assert not fails, f"違反 {len(fails)} 件"
        assert syn.mean() < 30.0 and syn.mean() / real.mean() < 3.0, "合成ターゲットが分布外"
        print("[verify] ✅ 全ゲート通過")
        np.savez_compressed(os.path.join(HERE, f"cuts_{a.rule}_n{a.n_splits}.npz"),
                            cid=np.array([c["cid"] for c in flat.values()]),
                            wids=np.array([c["_wid"] for c in flat.values()]),
                            k=np.array([c["k"] for c in flat.values()]),
                            cut_row=np.array([c["cut_row"] for c in flat.values()]),
                            incl_cut=np.array([c["incl_cut"] for c in flat.values()]),
                            frac_lat=np.array([c["frac_lat_tail"] for c in flat.values()]),
                            rule=a.rule, n_splits=a.n_splits)
        print(f"wrote cuts_{a.rule}_n{a.n_splits}.npz ({tot} カット)")
        return

    cuts, dropped = make_cuts(base, wids, rule=a.rule)
    verify_cuts(base, cuts)
    np.savez_compressed(os.path.join(HERE, f"cuts_{a.rule}.npz"),
                        wids=np.array(list(cuts)),
                        k=np.array([cuts[w]["k"] for w in cuts]),
                        cut_row=np.array([cuts[w]["cut_row"] for w in cuts]),
                        incl_cut=np.array([cuts[w]["incl_cut"] for w in cuts]),
                        frac_lat=np.array([cuts[w]["frac_lat_tail"] for w in cuts]),
                        rule=a.rule)
    print(f"wrote cuts_{a.rule}.npz ({len(cuts)} 井)")


if __name__ == "__main__":
    main()

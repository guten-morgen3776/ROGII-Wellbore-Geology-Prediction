"""
exp161 verify — 「両レバーが同時適用される坑井」と「合体がどう悪化させるか」を実測で検証。

設計(deployment-faithful):
  - 実 test は train とは別の少数(~52)クラスタ井で、train 773 が常に参照に残る=健全レジーム。
  - これを再現するため spatial KMeans を **小クラスタ(n_batches 大)** に切る。各クラスタ(~12-16井)を
    「test pad」として hold out → 残り ~760 井をフル参照に残す(=健全, 大KMeans が作る人工破綻井を避ける)。
    クラスタ内の他井を geomatch peer にする(近接=ゲート通過, 実 pad を模す)。
  - 各 hold-out 井を 4条件で予測し**予測配列ごと保存**: base / +group / +peer / +both。
    4条件は同一の「760 フル参照」上で測るので interaction(both−peer−group+base)を厳密分離。
  - 「両発火井(group fired AND peer gated)」を特定し、健全井(base RMSE 小)が合体で崩れるかを実測。
    overshoot 機序は eval ゾーンの drift=max|pred−anchor| で定量(UK 面が anchor から離れる量)。

出力: verify_perwell.csv(全井4条件 RMSE+drift+発火フラグ), verify_profiles.npz(両発火井の予測配列),
      fig_interaction.png(両発火 健全崩壊井のプロファイル + 散布図)。
"""
from __future__ import annotations
import glob, os, json
from pathlib import Path
import numpy as np
import pandas as pd

import exp161_combined as X   # 検証済みハーネスを再利用(bit-parity 済)

HERE = Path(__file__).resolve().parent
INPUT = X.INPUT
NB = 48          # 小クラスタ(~16井/cluster)→ hold-out 井は健全(~757 井フル参照)
SEED = 0


def drift_max(pred, anchor, kn):
    """eval ゾーンで予測が anchor(persistence)からどれだけ離れるか = UK 面の効き/overshoot 量。"""
    ev = ~kn
    if ev.sum() == 0:
        return 0.0
    return float(np.max(np.abs(pred[ev] - anchor)))


def main():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    f_by_w = {os.path.basename(f).split("__")[0]: f for f in files}
    grp_map = X.load_groups()
    ref_full, cloud_full = X.build_reference(files, grp_map=grp_map)
    vgm = X.load_variograms()
    assets = X.precompute_geomatch_assets(files)
    print(f"[build] {len(files)} wells, {ref_full.grp.nunique()} groups", flush=True)

    b_of = X.assign_batches(ref_full, "spatial", NB, seed=SEED)
    clusters = {}
    for w, l in b_of.items():
        clusters.setdefault(l, []).append(w)
    sizes = [len(v) for v in clusters.values()]
    print(f"[cluster] {len(clusters)} clusters, size median={int(np.median(sizes))} "
          f"min={min(sizes)} max={max(sizes)}", flush=True)

    rows = []
    profiles = {}
    for b, bwells in clusters.items():
        bfiles = [f_by_w[w] for w in bwells]
        # no-peer 構造(base/group 用): batch を参照から除く
        ref_nb, cloud_nb = X.make_batch_structures(bfiles, bwells, "none", ref_full, cloud_full)
        # peer 構造(peer/both 用): 上記 + batch peers(geomatch)
        ref_pe, cloud_pe = X.make_batch_structures(bfiles, bwells, "geomatch", ref_full,
                                                   cloud_full, assets=assets)
        peer_set = frozenset(bwells)
        for w in bwells:
            df = pd.read_csv(f_by_w[w]).dropna(subset=["TVT", "Z", "X", "Y"])
            if df.TVT_input.notna().sum() == 0 or df.TVT_input.isna().sum() == 0:
                continue
            tg = grp_map.get(w, -1)
            truth = df.TVT.values
            outs = {}
            # base / group は no-peer 構造、peer / both は peer 構造(同一 760-full 基底)
            outs["base"] = X.predict_well(df, w, ref_nb, cloud_nb, vgm,
                                          peer_set=frozenset(), use_group=False, tg=tg)
            outs["grp"] = X.predict_well(df, w, ref_nb, cloud_nb, vgm,
                                         peer_set=frozenset(), use_group=True, tg=tg)
            outs["peer"] = X.predict_well(df, w, ref_pe, cloud_pe, vgm,
                                          peer_set=peer_set, use_group=False, tg=tg)
            outs["both"] = X.predict_well(df, w, ref_pe, cloud_pe, vgm,
                                          peer_set=peer_set, use_group=True, tg=tg)
            if any(o is None for o in outs.values()):
                continue
            kn = outs["base"][2]; ev = ~kn
            anchor = outs["base"][1]
            rec = {"w": w, "batch": b, "n_eval": int(ev.sum()), "anchor": anchor}
            for name, o in outs.items():
                pred, anc, knn, diag = o
                rec[f"rmse_{name}"] = X.rmse(pred[ev], truth[ev])
                rec[f"drift_{name}"] = drift_max(pred, anc, knn)
            # 発火フラグ(both 条件の diag)
            both_diag = outs["both"][3]
            grp_diag = outs["grp"][3]
            rec["n_grp"] = int(both_diag.get("n_grp_added", 0))
            rec["n_peer"] = int(both_diag.get("n_peer_gated", 0))
            rec["n_grp_solo"] = int(grp_diag.get("n_grp_added", 0))
            rows.append(rec)
            # 両発火井はプロファイルも保存(plot 用)
            if rec["n_grp"] > 0 and rec["n_peer"] > 0:
                profiles[w] = {
                    "md": df.MD.values, "truth": truth, "kn": kn, "anchor": anchor,
                    **{f"pred_{n}": outs[n][0] for n in outs},
                }
        print(f"  [cluster {b}] {len(bwells)} wells done", flush=True)

    pw = pd.DataFrame(rows)
    pw.to_csv(HERE / "verify_perwell.csv", index=False)
    np.savez(HERE / "verify_profiles.npz",
             **{f"{w}__{k}": v for w, d in profiles.items() for k, v in d.items()})

    # ---- 集計 ----
    N = pw.n_eval.sum()
    def pooled(col): return float(np.sqrt((pw.n_eval * pw[col] ** 2).sum() / N))
    print("\n" + "=" * 72)
    print("DEPLOYMENT-FAITHFUL POOLED (small-cluster holdout, healthy regime)")
    print("=" * 72)
    for nm in ["base", "grp", "peer", "both"]:
        print(f"  {nm:5s} pooled RMSE = {pooled('rmse_'+nm):.4f}")
    bm, gm, pm, om = (pooled('rmse_'+n)**2 for n in ["base", "grp", "peer", "both"])
    print(f"\n  MSE: base={bm:.3f} grp={gm:.3f}(dz{gm-bm:+.3f}) peer={pm:.3f}(dz{pm-bm:+.3f}) both={om:.3f}(dz{om-bm:+.3f})")
    print(f"  disjoint-additive MSE = {bm+(gm-bm)+(pm-bm):.3f}  -> actual both {om:.3f}  interaction {om-(bm+(gm-bm)+(pm-bm)):+.3f}")

    # interaction 集中度(SSE)— fired を作る前に I_sse を付与
    pw["I_sse"] = pw.n_eval * (pw.rmse_both**2 - pw.rmse_peer**2 - pw.rmse_grp**2 + pw.rmse_base**2)
    fired = pw[(pw.n_grp > 0) & (pw.n_peer > 0)]
    print(f"\n  両発火井(group fired AND peer gated) = {len(fired)}/{len(pw)}")
    print(f"  group発火のみ={int(((pw.n_grp>0)&(pw.n_peer==0)).sum())}  peer発火のみ={int(((pw.n_grp==0)&(pw.n_peer>0)).sum())}")

    # 健全度で層別した peer/both 効果(LB=健全レジーム; CV全体は破綻井支配)
    print("\n  peer/both 効果を base 健全度で層別:")
    for lo, hi, nm in [(0, 7, '0-7'), (7, 10, '7-10'), (10, 15, '10-15'), (15, 1e30, '15+')]:
        d = pw[(pw.rmse_base >= lo) & (pw.rmse_base < hi)]
        if len(d) == 0:
            continue
        b, g, p, o = (np.sqrt((d.n_eval * d['rmse_' + c] ** 2).sum() / d.n_eval.sum())
                      for c in ['base', 'grp', 'peer', 'both'])
        print(f"     base {nm:<6} n={len(d):>3}  base={b:6.2f}  group={g-b:+.2f}  peer={p-b:+.2f}  both={o-b:+.2f}")

    tot = pw.I_sse.sum()
    print(f"\n  SSE interaction total = {tot:,.0f}")
    print(f"     両発火井: {fired.I_sse.sum():,.0f} ({100*fired.I_sse.sum()/tot:.0f}%)  非両発火: {pw[~pw.index.isin(fired.index)].I_sse.sum():,.0f}")

    # 健全井(base<flat)の崩壊
    flat = pooled('rmse_base')  # ざっくり基準
    healthy = fired[fired.rmse_base < 10.0]
    print(f"\n  両発火 かつ 健全(base RMSE<10)井 = {len(healthy)}:")
    if len(healthy):
        print(f"     mean RMSE: base={healthy.rmse_base.mean():.2f} grp={healthy.rmse_grp.mean():.2f} "
              f"peer={healthy.rmse_peer.mean():.2f} both={healthy.rmse_both.mean():.2f}")
        print(f"     mean drift(eval max|pred-anchor|): base={healthy.drift_base.mean():.1f} grp={healthy.drift_grp.mean():.1f} "
              f"peer={healthy.drift_peer.mean():.1f} both={healthy.drift_both.mean():.1f}")
        print(f"     both が base より +5ft 以上悪化した健全井: {int((healthy.rmse_both - healthy.rmse_base > 5).sum())}")

    print("\n  両発火井 worst10(rmse_both 降順):")
    show = fired.sort_values("rmse_both", ascending=False).head(10)
    for _, r in show.iterrows():
        print(f"     {r.w}  n={int(r.n_eval):5d}  base={r.rmse_base:5.1f} grp={r.rmse_grp:5.1f} "
              f"peer={r.rmse_peer:5.1f} both={r.rmse_both:5.1f}  | drift base={r.drift_base:5.1f}->both={r.drift_both:6.1f}  "
              f"ngrp={int(r.n_grp)} npeer={int(r.n_peer)}")
    print(f"\n[saved] verify_perwell.csv ({len(pw)} wells), verify_profiles.npz ({len(profiles)} 両発火井)")


if __name__ == "__main__":
    main()

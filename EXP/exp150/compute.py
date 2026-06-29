"""
exp150 step1 — 断層位置(exp122)と PF発散onset(exp126)を同一MD軸で結合するための素データ生成。

やること(再現性のため exp126/div_scan.py と同式・同seed・同粒子数の単一seed計装PFを再走):
  - 全773井で seed=0, n_part=800 の PF を走らせ、各stepの gap=|pred-true| / mindist(真に最も近い粒子) /
    md を保持。
  - pf_track.detect() で big-miss と onset/PONR(index)を判定し、onset を **MD** に変換(md_v[onset])。
  - 断層は exp122/faults/faults.csv(地層トップ一斉変位で検出済, throw/in_eval/MD付き)を後段で結合する。

出力(EXP/exp150/):
  pf_well_summary.csv  … 1井1行: pf_rmse, is_bigmiss, onset_idx/md, ponr_idx/md, eval帯のMD範囲 ほか
  pf_traces.parquet    … long形式 (wid, idx, md, gap, mindist)。断層保有 or big-miss の井のみ(イベントスタディ用)
  sanity.json          … flat persistence pooled (=15.9099 期待) と PF pooled の検算

注意: これは「断層がPFのどこで効くか」を測る土台であり、改善策の提出物ではない(分析exp)。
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


def main():
    # 断層保有井(faults.csv)を先に把握(traces 保存対象の決定に使う)
    fa = pd.read_csv(ROOT / "EXP" / "exp122" / "faults" / "faults.csv")
    fault_wells = set(fa["well"].unique())

    wells = pf.list_train_wells()
    rows = []
    trace_frames = []
    # pooled 検算用
    pf_sse = 0.0; pf_cnt = 0
    per_sse = 0.0; per_cnt = 0

    for k, wid in enumerate(wells):
        S = T.setup(wid)
        if S is None:
            continue
        r = T.run_track(S, seed=SEED, n_part=NPART)
        gap = r["gap"]; md_v = r["md_v"]; mindist = r["mindist"]
        n = r["n"]
        rm = float(np.sqrt(np.mean(r["err"] ** 2)))
        pf_sse += float(np.sum(r["err"] ** 2)); pf_cnt += n

        # persistence pooled(検算)— PS点の既知TVTを横引き
        hw, _ = pf.load_well(wid)
        per = pf.persistence_pred(hw)
        ev_mask = hw["TVT_input"].isna().values
        true_full = hw["TVT"].values.astype(float)
        pe = per[ev_mask] - true_full[ev_mask]
        per_sse += float(np.sum(pe ** 2)); per_cnt += int(ev_mask.sum())

        d = T.detect(r)
        is_big = d is not None
        row = dict(
            wid=wid, n_eval=n, pf_rmse=rm, maxgap=float(gap.max()),
            ev_md_lo=float(md_v[0]), ev_md_hi=float(md_v[-1]),
            is_bigmiss=is_big,
            onset_idx=-1, onset_md=np.nan, ponr_idx=-1, ponr_md=np.nan,
            leave_idx=-1, leave_md=np.nan,
            mindist_onset=np.nan, frac_near_onset=np.nan,
        )
        if is_big:
            oi, pi, li = d["onset"], d["ponr"], d["leave"]
            row.update(
                onset_idx=oi, onset_md=float(md_v[oi]),
                ponr_idx=pi, ponr_md=float(md_v[pi]),
                leave_idx=li, leave_md=float(md_v[li]),
                mindist_onset=d["mindist_onset"], frac_near_onset=d["frac_near_onset"],
            )
        rows.append(row)

        # traces を保存(イベントスタディに使う井のみ: 断層保有 or big-miss)
        if (wid in fault_wells) or is_big:
            trace_frames.append(pd.DataFrame(dict(
                wid=wid, idx=np.arange(n, dtype=np.int32),
                md=md_v.astype(np.float32), gap=gap.astype(np.float32),
                mindist=mindist.astype(np.float32),
            )))

        if (k + 1) % 100 == 0:
            nb = sum(rr["is_bigmiss"] for rr in rows)
            print(f"...{k+1}/{len(wells)}  ran={len(rows)} bigmiss={nb}", file=sys.stderr)

    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "pf_well_summary.csv", index=False)
    traces = pd.concat(trace_frames, ignore_index=True)
    traces.to_parquet(OUT / "pf_traces.parquet", index=False)

    sanity = dict(
        n_wells_ran=len(summ), n_bigmiss=int(summ["is_bigmiss"].sum()),
        pf_pooled_rmse=round(float(np.sqrt(pf_sse / pf_cnt)), 4),
        persistence_pooled_rmse=round(float(np.sqrt(per_sse / per_cnt)), 4),
        pf_mean_per_well=round(float(summ["pf_rmse"].mean()), 4),
        pf_median_per_well=round(float(summ["pf_rmse"].median()), 4),
        n_trace_wells=int(traces["wid"].nunique()),
        npart=NPART, seed=SEED,
    )
    with open(OUT / "sanity.json", "w") as fh:
        json.dump(sanity, fh, ensure_ascii=False, indent=2)
    print("[exp150 compute] sanity:", json.dumps(sanity, ensure_ascii=False))
    print("  -> persistence pooled は 15.9099(exp001) と一致すべし(ハーネス検算)")


if __name__ == "__main__":
    main()

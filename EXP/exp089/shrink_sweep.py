#!/usr/bin/env python
"""exp089 — shrink(velocity L2 = `vl2`)を弱める sweep。「CNN 自身がどれだけ捉えるか」を測る。

動機(ユーザ):向きは滑らかに追えている(dir/level corr 正)が、`vl2`(=persistence への
amplitude shrink)が強いと予測振幅が潰れて RMSE は persistence 床に張り付く。
shrink を弱めて **CNN が振幅を出したときに何をどれだけ捉えるか** を見たい。

shrink を弱めると素の RMSE は(振幅オーバーシュート/ノイズ過学習で)悪化しがちなので、
amplitude と「捉え度」を分離する診断を出す:

  amp_ratio   : median_well std(pred future wander) / std(true future wander)
                = shrink がどれだけ振幅を解放したか(1.0 で真の振幅、<<1 で潰れ)。
  dir_corr    : 各井 corr(予測ΔTVT軌道, 真ΔTVT軌道) の中央値(振幅に不変=形の捉え度)。
  level_corr  : 井ごと平均ΔTVT の向き一致(level の捉え度)。
  alpha*      : pooled eval 上で persistence+α·(pred wander) の RMSE を最小化する単一ゲイン。
  rmse_at_a*  : その α* での RMSE(= 形が正しければ最適振幅で届く RMSE の oracle 床)。
                α*≈0 → CNN の形は使えない。α*>0 で rmse_at_a* が persistence を割る → 形は本物。
                ※α* は OOF 全体の 1自由度 oracle(振幅 shrink の交絡を除く診断。実戦値ではない)。

使い方:
  PY=EXP/exp042/.venv/bin/python
  $PY EXP/exp089/shrink_sweep.py --n-wells 200 --stride 6 --epochs 15 --folds 4 \
      --features base geom gr --vl2-list 5e-3,2e-3,5e-4,1e-4,0
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

import seq_data as SD
import run_tcn as R

OUT = Path(__file__).resolve().parent


# ----------------------------------------------------------- 診断付き採点
def score_full(seqs, oof_pred):
    """run_tcn.score を拡張: amp_ratio / alpha* / rmse_at_alpha* を追加。

    返り値の corr 系・rmse・delta は run_tcn.score と整合(同じ pooled eval)。
    amp_ratio は future 粗位置での予測 wander 振幅 / 真 wander 振幅(井中央値)。
    alpha* は pooled eval 上で persistence + α·(pred_eval−pers) の RMSE 最小ゲイン。
    """
    pe, te, ppers = [], [], []
    well_dir, well_level_p, well_level_t, well_amp = [], [], [], []
    for i, s in enumerate(seqs):
        if i not in oof_pred:
            continue
        rel = oof_pred[i]
        tvt_pred_c = s["tvt_ps"] + rel * SD.TVT_SCALE
        pred_eval = np.interp(s["eval_md"], s["md_c"], tvt_pred_c)
        pe.append(pred_eval); te.append(s["eval_true"])
        ppers.append(np.full_like(s["eval_true"], s["tvt_ps"]))
        fm = s["future_mask"] > 0
        pr = rel[fm] * SD.TVT_SCALE
        tr = s["tvt_rel_c"][fm] * SD.TVT_SCALE
        if len(pr) > 5 and np.std(pr) > 1e-6 and np.std(tr) > 1e-6:
            well_dir.append(np.corrcoef(pr, tr)[0, 1])
            well_amp.append(np.std(pr) / (np.std(tr) + 1e-9))
        well_level_p.append(float(np.mean(pr))); well_level_t.append(float(np.mean(tr)))
    pe = np.concatenate(pe); te = np.concatenate(te); ppers = np.concatenate(ppers)
    rmse = float(np.sqrt(np.mean((pe - te) ** 2)))
    pers = float(np.sqrt(np.mean((ppers - te) ** 2)))

    # 単一ゲイン α*: pers + α·w で eval RMSE 最小化 (w = pred wander, g = true wander)
    w = pe - ppers
    g = te - ppers
    denom = float(np.sum(w * w))
    alpha = float(np.sum(w * g) / denom) if denom > 1e-9 else 0.0
    rmse_a = float(np.sqrt(np.mean((ppers + alpha * w - te) ** 2)))

    lc = float(np.corrcoef(well_level_p, well_level_t)[0, 1]) if len(well_level_p) > 3 else np.nan
    return dict(
        rmse=rmse, pers=pers, delta=rmse - pers,
        dir_corr=float(np.nanmedian(well_dir)) if well_dir else np.nan,
        level_corr=lc,
        amp_ratio=float(np.nanmedian(well_amp)) if well_amp else np.nan,
        alpha=alpha, rmse_at_alpha=rmse_a, delta_at_alpha=rmse_a - pers,
        n_eval=int(len(te)), n_wells=int(len(well_level_p)),
    )


def run_vl2(seqs, groups, fg, args):
    folds = R.group_kfold(groups, args.folds)
    scale = 0.001 * args.stride
    oof = {}
    t0 = time.time()
    for f in range(args.folds):
        tr = np.where(folds != f)[0]; va = np.where(folds == f)[0]
        if len(va) == 0 or len(tr) == 0:
            continue
        model = R.train_fold(seqs, tr, fg, args, scale, args.seed + f)
        oof.update(R.predict(model, seqs, va, fg, scale))
    res = score_full(seqs, oof)
    res["secs"] = round(time.time() - t0, 1)
    res["oof"] = oof
    return res


# ----------------------------------------------------------- 図
def fig_sweep(rows, fg_name, args):
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    vl2 = np.array([r["vl2"] for r in rows], float)
    x = np.where(vl2 <= 0, vl2.max() * 1e-2 if vl2.max() > 0 else 1e-5, vl2)  # 0 を log に乗せる
    order = np.argsort(-x)                                   # 左=強shrink → 右=弱shrink
    x, rows_s = x[order], [rows[i] for i in order]
    g = lambda k: np.array([r[k] for r in rows_s], float)
    pers = rows_s[0]["pers"]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    a = ax[0, 0]
    a.plot(x, g("amp_ratio"), "o-", color="C0")
    a.axhline(1.0, color="0.5", ls=":", label="真の振幅 (=1.0)")
    a.set_xscale("log"); a.invert_xaxis()
    a.set_title("① amp_ratio = std(予測wander)/std(真wander)\n→ shrink を弱める(右)ほど振幅が解放")
    a.set_xlabel("vl2 (← 強 shrink / 弱 →)"); a.set_ylabel("amplitude ratio"); a.legend(fontsize=8)

    a = ax[0, 1]
    a.plot(x, g("dir_corr"), "o-", color="C0", label="dir_corr(形)")
    a.plot(x, g("level_corr"), "s-", color="C1", label="level_corr(level向き)")
    a.axhline(0.2, color="C3", ls="--", lw=1, label="0.2(当てている目安)")
    a.axhline(0.43, color="C2", ls=":", lw=1, label="exp088手作り=0.43")
    a.set_xscale("log"); a.invert_xaxis()
    a.set_title("② 捉え度(振幅に不変)\n→ 振幅を解放しても corr が保たれるか")
    a.set_xlabel("vl2 (← 強 / 弱 →)"); a.set_ylabel("corr"); a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(x, g("rmse"), "o-", color="C3", label="素の RMSE")
    a.plot(x, g("rmse_at_alpha"), "^-", color="C2", label="RMSE@α*(最適ゲイン oracle)")
    a.axhline(pers, color="0.5", ls=":", lw=1.5, label=f"persistence={pers:.2f}")
    a.set_xscale("log"); a.invert_xaxis()
    a.set_title("③ RMSE: 素 vs 最適振幅 oracle\n→ rmse@α* が pers を割れば『形は本物・shrink が振幅を潰してた』")
    a.set_xlabel("vl2 (← 強 / 弱 →)"); a.set_ylabel("pooled RMSE (ft)"); a.legend(fontsize=8)

    a = ax[1, 1]
    a.plot(x, g("alpha"), "o-", color="C4")
    a.axhline(0, color="0.5", lw=1)
    a.set_xscale("log"); a.invert_xaxis()
    a.set_title("④ α*(最適ゲイン)\n→ >0 で形が正の寄与。1 近傍なら振幅も妥当、>1 なら shrink で潰れていた")
    a.set_xlabel("vl2 (← 強 / 弱 →)"); a.set_ylabel("alpha*");

    fig.suptitle(f"exp089 shrink(vl2)sweep — {fg_name} / {args.n_wells}井 stride{args.stride} "
                 f"{args.epochs}ep {args.folds}fold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = OUT / f"fig_shrink_sweep_{fg_name}.png"
    fig.savefig(p, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tv-lambda", type=float, default=1e-3)
    ap.add_argument("--head-init", type=float, default=1e-3,
                    help="head 初期 std。大(例0.3)=初期から振幅を持つ(init/shrink が cap か切り分け)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", nargs="+", default=["base", "geom", "gr"])
    ap.add_argument("--vl2-list", type=str, default="5e-3,2e-3,5e-4,1e-4,0")
    args = ap.parse_args()
    args.vl2 = 0.0  # train_fold が参照(各 run で上書き)

    vl2s = [float(v) for v in args.vl2_list.split(",")]
    fg = args.features
    fg_name = "+".join(fg)

    print(f"[env] device={R.DEV} loading {args.n_wells} wells stride={args.stride}")
    seqs, groups = R.build_dataset(args.n_wells, args.stride)
    print(f"[data] {len(seqs)} wells, {len(set(groups))} groups, features={fg_name}")
    print(f"[sweep] vl2 = {vl2s}  (tv_lambda={args.tv_lambda} fixed)")

    rows = []
    best_oof = None
    for v in vl2s:
        args.vl2 = v
        r = run_vl2(seqs, groups, fg, args)
        r["vl2"] = v
        print(f"  vl2={v:<7g} RMSE={r['rmse']:.3f}(Δ{r['delta']:+.3f}) "
              f"amp={r['amp_ratio']:.3f} dir={r['dir_corr']:.3f} lvl={r['level_corr']:.3f} "
              f"| α*={r['alpha']:.2f} RMSE@α*={r['rmse_at_alpha']:.3f}(Δ{r['delta_at_alpha']:+.3f}) "
              f"({r['secs']}s)")
        if best_oof is None or v == min(vl2s):       # 最弱 shrink の oof で例示図
            best_oof = (v, r["oof"])
        log = {k: r[k] for k in ("vl2", "rmse", "pers", "delta", "amp_ratio", "dir_corr",
                                 "level_corr", "alpha", "rmse_at_alpha", "delta_at_alpha",
                                 "n_eval", "n_wells", "secs")}
        log.update(features=fg_name, n_wells_arg=args.n_wells, stride=args.stride,
                   epochs=args.epochs, folds=args.folds, tv_lambda=args.tv_lambda)
        with open(OUT / "shrink_sweep.jsonl", "a") as fh:
            fh.write(json.dumps(log) + "\n")
        rows.append(r)

    fig_sweep(rows, fg_name, args)
    # 最弱 shrink での予測軌道(振幅を解放したとき何を描くか)
    v0, oof0 = best_oof
    R.fig_examples(seqs, oof0, f"vl2_{v0:g}_{fg_name}")
    print(f"[fig] fig_pred_vl2_{v0:g}_{fg_name}.png (最弱 shrink の予測軌道)")


if __name__ == "__main__":
    main()

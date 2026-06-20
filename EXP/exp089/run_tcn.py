#!/usr/bin/env python
"""exp089 — MD軸 1D-TCN(velocity積分)honest GroupKFold ハーネス。

使い方:
  PY=EXP/exp042/.venv/bin/python
  # スモーク(配管確認)
  $PY EXP/exp089/run_tcn.py --n-wells 40 --epochs 3 --stride 8 --features base geom gr
  # ★主測定: marginal_GR の ablation(base / +geom / +gr / +gr+geom)を一括
  $PY EXP/exp089/run_tcn.py --n-wells 200 --epochs 12 --stride 4 --ablate --fig
  # 773 フル(確定値・CV鉄則)
  $PY EXP/exp089/run_tcn.py --n-wells -1 --epochs 20 --stride 4 --ablate --fig

物差し(CV鉄則): persistence pooled が full で 15.9099 に一致するか検算。採否は 773フル。
同一 held-out の Δ(model−persistence)で相対比較。出力は feature_sweep.jsonl に追記。
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

import seq_data as SD
from tcn import DilatedTCN, integrate

OUT = Path(__file__).resolve().parent
TRAIN = SD.ROOT / "input" / "train"
DEV = torch.device("mps" if torch.backends.mps.is_available()
                   else ("cuda" if torch.cuda.is_available() else "cpu"))


# ---------------------------------------------------------------- データ
def build_dataset(n_wells, stride):
    case2grp = SD.load_groups_csv()
    cases = sorted(p.name.replace("__horizontal_well.csv", "")
                   for p in TRAIN.glob("*__horizontal_well.csv"))
    cases = [c for c in cases if c in case2grp]
    if n_wells > 0:                                  # 決定論サブセット(等間隔)
        step = max(1, len(cases) // n_wells)
        cases = cases[::step][:n_wells]
    seqs, groups = [], []
    for c in cases:
        s = SD.load_seq(c, TRAIN, stride)
        if s is None:
            continue
        seqs.append(s); groups.append(case2grp[c])
    return seqs, np.array(groups)


def group_kfold(groups, n_folds):
    uniq = np.array(sorted(set(groups.tolist())))
    fold_of_group = {g: i % n_folds for i, g in enumerate(uniq)}
    return np.array([fold_of_group[g] for g in groups])


# ---------------------------------------------------------------- バッチ
def make_batch(seqs, idx, feature_groups):
    Lmax = max(seqs[i]["Lc"] for i in idx)
    B = len(idx)
    C = stack_dim(seqs[idx[0]], feature_groups)
    X = np.zeros((B, C, Lmax), np.float32)
    Y = np.zeros((B, Lmax), np.float32)
    FM = np.zeros((B, Lmax), np.float32)             # future loss mask
    VM = np.zeros((B, Lmax), np.float32)             # valid(実長)mask
    ps = np.zeros(B, np.int64)
    for b, i in enumerate(idx):
        s = seqs[i]; L = s["Lc"]
        arr, _ = SD.stack_channels(s, feature_groups)
        X[b, :, :L] = arr
        Y[b, :L] = s["tvt_rel_c"]
        FM[b, :L] = s["future_mask"]
        VM[b, :L] = 1.0
        ps[b] = s["ps_c"]
    return (torch.from_numpy(X).to(DEV), torch.from_numpy(Y).to(DEV),
            torch.from_numpy(FM).to(DEV), torch.from_numpy(VM).to(DEV),
            torch.from_numpy(ps).to(DEV))


def stack_dim(seq, feature_groups):
    arr, _ = SD.stack_channels(seq, feature_groups)
    return arr.shape[0]


# ---------------------------------------------------------------- 学習/推論
def train_fold(seqs, tr_idx, feature_groups, args, scale, seed):
    torch.manual_seed(seed)
    in_ch = stack_dim(seqs[tr_idx[0]], feature_groups)
    model = DilatedTCN(in_ch, hidden=args.hidden, n_blocks=args.blocks,
                       dropout=args.dropout,
                       head_init=getattr(args, "head_init", 1e-3)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    model.train()
    for ep in range(args.epochs):
        order = np.random.RandomState(seed + ep).permutation(tr_idx)
        for k in range(0, len(order), args.bs):
            idx = order[k:k + args.bs]
            X, Y, FM, VM, ps = make_batch(seqs, idx, feature_groups)
            vel = model(X)
            pred = integrate(vel, ps, VM, scale)
            diff2 = (pred - Y) ** 2 * FM
            loss = diff2.sum() / (FM.sum() + 1e-6)
            if args.tv_lambda > 0:                   # velocity の滑らかさ(TV)
                dv = (vel[:, 1:] - vel[:, :-1]) * VM[:, 1:]
                loss = loss + args.tv_lambda * (dv ** 2).sum() / (VM[:, 1:].sum() + 1e-6)
            if args.vl2 > 0:                          # velocity 振幅(persistenceへ shrink)
                loss = loss + args.vl2 * (vel ** 2 * VM).sum() / (VM.sum() + 1e-6)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict(model, seqs, idx, feature_groups, scale, bs=16):
    model.eval()
    out = {}
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]
        X, Y, FM, VM, ps = make_batch(seqs, sub, feature_groups)
        vel = model(X)
        pred = integrate(vel, ps, VM, scale).cpu().numpy()  # 相対TVT/40 (B,L)
        for b, i in enumerate(sub):
            out[i] = pred[b, :seqs[i]["Lc"]]
    return out


# ---------------------------------------------------------------- 採点
def score(seqs, oof_pred):
    """OOF coarse 予測 -> 1ft 評価行へ補間 -> pooled RMSE / 診断。"""
    pe, te, ppers = [], [], []
    well_dir, well_level_p, well_level_t = [], [], []
    for i, s in enumerate(seqs):
        if i not in oof_pred:
            continue
        rel = oof_pred[i]                                    # (L,) 相対/40
        tvt_pred_c = s["tvt_ps"] + rel * SD.TVT_SCALE
        pred_eval = np.interp(s["eval_md"], s["md_c"], tvt_pred_c)
        pe.append(pred_eval); te.append(s["eval_true"])
        ppers.append(np.full_like(s["eval_true"], s["tvt_ps"]))
        # 診断: future 粗位置での 予測ΔTVT vs 真ΔTVT
        fm = s["future_mask"] > 0
        pr = rel[fm] * SD.TVT_SCALE
        tr = s["tvt_rel_c"][fm] * SD.TVT_SCALE
        if len(pr) > 5 and np.std(pr) > 1e-6 and np.std(tr) > 1e-6:
            well_dir.append(np.corrcoef(pr, tr)[0, 1])
        well_level_p.append(float(np.mean(pr))); well_level_t.append(float(np.mean(tr)))
    pe = np.concatenate(pe); te = np.concatenate(te); ppers = np.concatenate(ppers)
    rmse = float(np.sqrt(np.mean((pe - te) ** 2)))
    pers = float(np.sqrt(np.mean((ppers - te) ** 2)))
    level_corr = float(np.corrcoef(well_level_p, well_level_t)[0, 1]) if len(well_level_p) > 3 else np.nan
    return dict(rmse=rmse, pers=pers, delta=rmse - pers,
                dir_corr_median=float(np.nanmedian(well_dir)) if well_dir else np.nan,
                level_corr=level_corr, n_eval=int(len(te)), n_wells=int(len(well_level_p)))


def run_one(seqs, groups, feature_groups, args):
    folds = group_kfold(groups, args.folds)
    scale = 0.001 * args.stride               # per-step velocity 単位(net 出力 O(1) 化)
    oof = {}
    t0 = time.time()
    for f in range(args.folds):
        tr = np.where(folds != f)[0]; va = np.where(folds == f)[0]
        if len(va) == 0 or len(tr) == 0:
            continue
        model = train_fold(seqs, tr, feature_groups, args, scale, args.seed + f)
        oof.update(predict(model, seqs, va, feature_groups, scale))
    res = score(seqs, oof)
    res["secs"] = round(time.time() - t0, 1)
    res["features"] = "+".join(feature_groups)
    res["oof"] = oof                                          # 図用
    return res


# ---------------------------------------------------------------- 図
def fig_examples(seqs, oof, tag):
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    idx = [i for i in oof][:6]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, i in zip(axes.ravel(), idx):
        s = seqs[i]
        rel = oof[i]; tvt_pred_c = s["tvt_ps"] + rel * SD.TVT_SCALE
        ax.plot(s["eval_md"], s["eval_true"], color="C3", lw=1.8, label="真TVT")
        ax.axhline(s["tvt_ps"], color="0.5", ls=":", lw=1.2, label="persistence")
        ax.plot(s["md_c"], tvt_pred_c, color="C0", lw=1.4, label="TCN予測")
        m = (s["md_c"] >= s["eval_md"].min())
        ax.set_xlim(s["eval_md"].min(), s["eval_md"].max())
        ev = s["eval_true"]
        ax.set_ylim(ev.max() + 5, ev.min() - 5)
        ax.set_title(s["case"][:8], fontsize=10); ax.set_xlabel("MD"); ax.set_ylabel("TVT")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"exp089 held-out 予測軌道 ({tag}) — 赤=真, 灰点=persistence, 青=TCN(velocity積分)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / f"fig_pred_{tag}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(results):
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    labels = [r["features"] for r in results]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    deltas = [r["delta"] for r in results]
    ax[0].bar(labels, deltas, color=["C7", "C0", "C2", "C3"][:len(labels)])
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set_ylabel("Δ pooled RMSE (model − persistence) [ft]")
    ax[0].set_title("Δ vs persistence(負=改善)")
    for i, d in enumerate(deltas):
        ax[0].text(i, d, f"{d:+.2f}", ha="center", va="bottom" if d < 0 else "top", fontsize=9)
    dcs = [r["dir_corr_median"] for r in results]
    lcs = [r["level_corr"] for r in results]
    xx = np.arange(len(labels))
    ax[1].bar(xx - 0.2, dcs, 0.4, label="dir_corr(中央値)", color="C0")
    ax[1].bar(xx + 0.2, lcs, 0.4, label="level_corr", color="C1")
    ax[1].axhline(0.2, color="C3", ls="--", lw=1, label="0.2(GRが当てている目安)")
    ax[1].set_xticks(xx); ax[1].set_xticklabels(labels); ax[1].legend(fontsize=8)
    ax[1].set_title("識別性(向き / level corr)")
    fig.suptitle("exp089 ablation — marginal_GR = RMSE(base+geom) − RMSE(base+geom+gr)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_ablation.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)       # dilation 1..128 -> RF~1000 step
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tv-lambda", type=float, default=1e-3)
    ap.add_argument("--vl2", type=float, default=3e-3, help="velocity振幅L2(persistenceへshrink)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", nargs="+", default=["base", "geom", "gr"])
    ap.add_argument("--ablate", action="store_true",
                    help="base / base+geom / base+gr / base+geom+gr を一括")
    ap.add_argument("--fig", action="store_true")
    args = ap.parse_args()

    print(f"[env] device={DEV}  loading {args.n_wells} wells (stride={args.stride}) ...")
    seqs, groups = build_dataset(args.n_wells, args.stride)
    rf = DilatedTCN(1, hidden=8, n_blocks=args.blocks).receptive_field
    print(f"[data] {len(seqs)} wells, {len(set(groups))} groups, RF≈{rf} steps "
          f"(~{rf*args.stride}ft). Lc median={int(np.median([s['Lc'] for s in seqs]))}")

    if args.ablate:
        plans = [["base"], ["base", "geom"], ["base", "gr"], ["base", "geom", "gr"]]
    else:
        plans = [args.features]

    results = []
    for fg in plans:
        r = run_one(seqs, groups, fg, args)
        print(f"[run] {r['features']:18s} RMSE={r['rmse']:.4f} pers={r['pers']:.4f} "
              f"Δ={r['delta']:+.4f}  dir_corr={r['dir_corr_median']:.3f} "
              f"level_corr={r['level_corr']:.3f}  ({r['secs']}s, n_eval={r['n_eval']})")
        log = {k: r[k] for k in ("features", "rmse", "pers", "delta",
                                 "dir_corr_median", "level_corr", "n_eval", "n_wells", "secs")}
        log.update(n_wells_arg=args.n_wells, stride=args.stride, epochs=args.epochs,
                   folds=args.folds, hidden=args.hidden, blocks=args.blocks)
        with open(OUT / "feature_sweep.jsonl", "a") as fh:
            fh.write(json.dumps(log) + "\n")
        results.append(r)

    # marginal GR
    by = {r["features"]: r for r in results}
    if "base+geom" in by and "base+geom+gr" in by:
        mg = by["base+geom"]["rmse"] - by["base+geom+gr"]["rmse"]
        print(f"[marginal_GR] RMSE(base+geom) − RMSE(base+geom+gr) = {mg:+.4f} ft "
              f"(正=GRが幾何に上乗せ)")

    if args.fig:
        fig_examples(seqs, results[-1]["oof"], results[-1]["features"])
        if args.ablate:
            fig_ablation(results)
        print("[fig] written to", OUT)


if __name__ == "__main__":
    main()

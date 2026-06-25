#!/usr/bin/env python
"""exp123 — pos(=Z+TVT)追従 + 運動モデル外挿 × 1D-TCN(velocity残差) honest GroupKFold。

4-mode ablation(同一fold/同一井, exp089 の TCN+積分ヘッドを流用):
  tvt_const  : pred_TVT = tvt_ps + I                         (exp089 再現, velocity→0=定数TVT)
  tvt_motion : pred_TVT = tvt_ps + s_tvt·Δmd + I             (線形TVTドリフト外挿 + 残差)
  pos_const  : pred_pos = pos_ps + I ; TVT = pos − Z         (素のpos回帰, →0=定数pos)
  pos_motion : pred_pos = pos_ps + s_pos·Δmd + I ; TVT=pos−Z (★dip運動モデル + わずか補正)

I = integrate(velocity)。loss は MSE(I − residual_target) を future 列のみ。
vl2/tv 正則化は velocity(=残差)にかかる → 「運動モデルからわずかに補正」を構造化。

物差し(CV鉄則): persistence pooled が subset~15 / 773フル 15.9099 一致を検算。採否は773フル。

使い方:
  PY=EXP/exp042/.venv/bin/python
  $PY EXP/exp123/run_pos.py --n-wells 40  --epochs 3  --stride 8 --modes tvt_const pos_motion   # smoke
  $PY EXP/exp123/run_pos.py --n-wells 200 --epochs 15 --stride 4 --ablate --fig                 # subset
  $PY EXP/exp123/run_pos.py --n-wells -1  --epochs 20 --stride 4 --ablate --fig                 # 773フル
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

import seq_data as SD
from tcn import DilatedTCN, integrate

OUT = Path(__file__).resolve().parent
TRAIN = SD.ROOT / "input" / "train"
DEV = torch.device("mps" if torch.backends.mps.is_available()
                   else ("cuda" if torch.cuda.is_available() else "cpu"))
MODES = ["tvt_const", "tvt_motion", "pos_const", "pos_motion"]
MOTION_CAP = [60.0]   # 運動モデル外挿の最大ドリフト[ft](--motion-cap で上書き)


# ---------------------------------------------------------------- データ
def build_dataset(n_wells, stride, dip_window):
    case2grp = SD.load_groups_csv()
    cases = sorted(p.name.replace("__horizontal_well.csv", "")
                   for p in TRAIN.glob("*__horizontal_well.csv"))
    cases = [c for c in cases if c in case2grp]
    if n_wells > 0:
        step = max(1, len(cases) // n_wells)
        cases = cases[::step][:n_wells]
    seqs, groups = [], []
    for c in cases:
        s = SD.load_seq(c, TRAIN, stride)
        if s is None:
            continue
        s["s_tvt"], s["s_pos"] = SD.motion_slopes(s, dip_window)
        # 運動モデルの線形外挿は長い評価ゾーンで暴走する → 物理wanderスケールでcap。
        md_rel = s["md_c"] - s["md_c"][s["ps_c"]]
        s["base_tvt"] = np.clip(s["s_tvt"] * md_rel, -MOTION_CAP[0], MOTION_CAP[0]).astype(np.float32)
        s["base_pos"] = np.clip(s["s_pos"] * md_rel, -MOTION_CAP[0], MOTION_CAP[0]).astype(np.float32)
        seqs.append(s); groups.append(case2grp[c])
    return seqs, np.array(groups)


def group_kfold(groups, n_folds):
    uniq = np.array(sorted(set(groups.tolist())))
    fold_of_group = {g: i % n_folds for i, g in enumerate(uniq)}
    return np.array([fold_of_group[g] for g in groups])


# ---------------------------------------------------------------- residual target / 再構成
def residual_target_coarse(seq, mode):
    """I が向かうべき残差(coarse, /40)。loss = MSE(I − これ)。運動モデルは cap 済 base を使用。"""
    z_rel40 = (seq["z_c"] - seq["z_c"][seq["ps_c"]]) / SD.TVT_SCALE
    tvt40 = seq["tvt_rel_c"]                                  # 真 ΔTVT/40
    if mode == "tvt_const":
        r = tvt40
    elif mode == "tvt_motion":
        r = tvt40 - seq["base_tvt"] / SD.TVT_SCALE
    elif mode == "pos_const":
        r = tvt40 + z_rel40
    elif mode == "pos_motion":
        r = tvt40 + z_rel40 - seq["base_pos"] / SD.TVT_SCALE
    else:
        raise ValueError(mode)
    return r.astype(np.float32)


def reconstruct_tvt(seq, mode, I):
    """OOF I(coarse, /40) -> (pred_TVT_c[coarse,ft], pred_TVT_eval[1ft行,ft])。"""
    md_c = seq["md_c"]
    pos_ps_abs = seq["pos_ps"]                               # tvt_ps + 真Z(PS)
    if mode in ("tvt_const", "tvt_motion"):
        base = seq["base_tvt"] if mode == "tvt_motion" else 0.0
        tvt_c = seq["tvt_ps"] + base + I * SD.TVT_SCALE
        tvt_eval = np.interp(seq["eval_md"], md_c, tvt_c)
    else:
        base = seq["base_pos"] if mode == "pos_motion" else 0.0
        pos_c = pos_ps_abs + base + I * SD.TVT_SCALE
        tvt_c = pos_c - seq["z_c"]                           # coarse TVT(診断用)
        pos_eval = np.interp(seq["eval_md"], md_c, pos_c)
        tvt_eval = pos_eval - seq["eval_z"]                  # 真1ft Z を引く
    return tvt_c.astype(np.float64), tvt_eval.astype(np.float64)


# ---------------------------------------------------------------- バッチ
def make_batch(seqs, idx, feature_groups, mode):
    Lmax = max(seqs[i]["Lc"] for i in idx)
    B = len(idx)
    C = SD.stack_channels(seqs[idx[0]], feature_groups)[0].shape[0]
    X = np.zeros((B, C, Lmax), np.float32)
    R = np.zeros((B, Lmax), np.float32)              # residual target
    FM = np.zeros((B, Lmax), np.float32)
    VM = np.zeros((B, Lmax), np.float32)
    ps = np.zeros(B, np.int64)
    for b, i in enumerate(idx):
        s = seqs[i]; L = s["Lc"]
        X[b, :, :L] = SD.stack_channels(s, feature_groups)[0]
        R[b, :L] = residual_target_coarse(s, mode)
        FM[b, :L] = s["future_mask"]
        VM[b, :L] = 1.0
        ps[b] = s["ps_c"]
    t = lambda a: torch.from_numpy(a).to(DEV)
    return t(X), t(R), t(FM), t(VM), t(ps)


def stack_dim(seq, fg):
    return SD.stack_channels(seq, fg)[0].shape[0]


# ---------------------------------------------------------------- 学習/推論
def train_fold(seqs, tr_idx, fg, mode, args, scale, seed):
    torch.manual_seed(seed)
    model = DilatedTCN(stack_dim(seqs[tr_idx[0]], fg), hidden=args.hidden,
                       n_blocks=args.blocks, dropout=args.dropout,
                       head_init=args.head_init).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    model.train()
    for ep in range(args.epochs):
        order = np.random.RandomState(seed + ep).permutation(tr_idx)
        for k in range(0, len(order), args.bs):
            idx = order[k:k + args.bs]
            X, R, FM, VM, ps = make_batch(seqs, idx, fg, mode)
            vel = model(X)
            I = integrate(vel, ps, VM, scale)
            loss = ((I - R) ** 2 * FM).sum() / (FM.sum() + 1e-6)
            if args.tv_lambda > 0:
                dv = (vel[:, 1:] - vel[:, :-1]) * VM[:, 1:]
                loss = loss + args.tv_lambda * (dv ** 2).sum() / (VM[:, 1:].sum() + 1e-6)
            if args.vl2 > 0:
                loss = loss + args.vl2 * (vel ** 2 * VM).sum() / (VM.sum() + 1e-6)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict(model, seqs, idx, fg, mode, scale, bs=16):
    model.eval()
    out = {}
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]
        X, R, FM, VM, ps = make_batch(seqs, sub, fg, mode)
        I = integrate(model(X), ps, VM, scale).cpu().numpy()
        for b, i in enumerate(sub):
            out[i] = I[b, :seqs[i]["Lc"]]
    return out


# ---------------------------------------------------------------- 採点
def score(seqs, oof, mode):
    pe, te, ppers = [], [], []
    wdir, wlp, wlt = [], [], []
    for i, s in enumerate(seqs):
        if i not in oof:
            continue
        tvt_c, tvt_eval = reconstruct_tvt(s, mode, oof[i])
        pe.append(tvt_eval); te.append(s["eval_true"])
        ppers.append(np.full_like(s["eval_true"], s["tvt_ps"]))
        fm = s["future_mask"] > 0
        pr = (tvt_c - s["tvt_ps"])[fm]
        tr = s["tvt_rel_c"][fm] * SD.TVT_SCALE
        if len(pr) > 5 and np.std(pr) > 1e-6 and np.std(tr) > 1e-6:
            wdir.append(np.corrcoef(pr, tr)[0, 1])
        wlp.append(float(np.mean(pr))); wlt.append(float(np.mean(tr)))
    pe = np.concatenate(pe); te = np.concatenate(te); ppers = np.concatenate(ppers)
    rmse = float(np.sqrt(np.mean((pe - te) ** 2)))
    pers = float(np.sqrt(np.mean((ppers - te) ** 2)))
    lc = float(np.corrcoef(wlp, wlt)[0, 1]) if len(wlp) > 3 else np.nan
    return dict(mode=mode, rmse=rmse, pers=pers, delta=rmse - pers,
                dir_corr_median=float(np.nanmedian(wdir)) if wdir else np.nan,
                level_corr=lc, n_eval=int(len(te)))


def run_one(seqs, groups, fg, mode, args):
    folds = group_kfold(groups, args.folds)
    scale = 0.001 * args.stride
    oof = {}; t0 = time.time()
    for f in range(args.folds):
        tr = np.where(folds != f)[0]; va = np.where(folds == f)[0]
        if len(va) == 0 or len(tr) == 0:
            continue
        m = train_fold(seqs, tr, fg, mode, args, scale, args.seed + f)
        oof.update(predict(m, seqs, va, fg, mode, scale))
    r = score(seqs, oof, mode)
    r["secs"] = round(time.time() - t0, 1); r["oof"] = oof
    return r


# ---------------------------------------------------------------- 図
def fig_ablation(results):
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    labels = [r["mode"] for r in results]
    xx = np.arange(len(labels))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    deltas = [r["delta"] for r in results]
    colors = ["C7", "C0", "C3", "C2"][:len(labels)]
    ax[0].bar(labels, deltas, color=colors)
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set_ylabel("Δ pooled RMSE (model − persistence) [ft]")
    ax[0].set_title(f"Δ vs persistence={results[0]['pers']:.3f}(負=改善)")
    for i, d in enumerate(deltas):
        ax[0].text(i, d, f"{d:+.2f}", ha="center",
                   va="bottom" if d < 0 else "top", fontsize=9)
    ax[0].tick_params(axis="x", rotation=20)
    dcs = [r["dir_corr_median"] for r in results]
    lcs = [r["level_corr"] for r in results]
    ax[1].bar(xx - 0.2, dcs, 0.4, label="dir_corr(中央値)", color="C0")
    ax[1].bar(xx + 0.2, lcs, 0.4, label="level_corr", color="C1")
    ax[1].axhline(0.2, color="C3", ls="--", lw=1, label="0.2(当てている目安)")
    ax[1].set_xticks(xx); ax[1].set_xticklabels(labels, rotation=20)
    ax[1].legend(fontsize=8); ax[1].set_title("識別性(向き / level corr)")
    fig.suptitle("exp123 — pos追従+運動モデル外挿 × 1D-TCN(velocity残差)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_ablation_pos.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tv-lambda", type=float, default=1e-3)
    ap.add_argument("--vl2", type=float, default=3e-3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--head-init", type=float, default=1e-3)
    ap.add_argument("--dip-window", type=float, default=600.0, help="運動モデル傾きfitのPS手前窓[ft]")
    ap.add_argument("--motion-cap", type=float, default=60.0, help="運動モデル外挿の最大ドリフト[ft]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", nargs="+", default=["base", "geom", "gr"])
    ap.add_argument("--modes", nargs="+", default=None)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--fig", action="store_true")
    args = ap.parse_args()

    MOTION_CAP[0] = args.motion_cap
    print(f"[env] device={DEV}  loading {args.n_wells} wells (stride={args.stride}) ...")
    seqs, groups = build_dataset(args.n_wells, args.stride, args.dip_window)
    rf = DilatedTCN(1, hidden=8, n_blocks=args.blocks).receptive_field
    sp = np.array([s["s_pos"] for s in seqs]); st = np.array([s["s_tvt"] for s in seqs])
    print(f"[data] {len(seqs)} wells, {len(set(groups))} groups, RF≈{rf} steps (~{rf*args.stride}ft)")
    print(f"[motion] s_pos med={np.median(sp):+.4f} ft/ft | s_tvt med={np.median(st):+.4f} ft/ft "
          f"(dip_window={args.dip_window}ft)")

    modes = args.modes if args.modes else (MODES if args.ablate else ["pos_motion"])
    results = []
    for mode in modes:
        r = run_one(seqs, groups, args.features, mode, args)
        print(f"[run] {mode:11s} RMSE={r['rmse']:.4f} pers={r['pers']:.4f} Δ={r['delta']:+.4f}  "
              f"dir={r['dir_corr_median']:.3f} level={r['level_corr']:.3f}  ({r['secs']}s)")
        log = {k: r[k] for k in ("mode", "rmse", "pers", "delta",
                                 "dir_corr_median", "level_corr", "n_eval", "secs")}
        log.update(n_wells=args.n_wells, stride=args.stride, epochs=args.epochs,
                   vl2=args.vl2, dip_window=args.dip_window)
        with open(OUT / "pos_sweep.jsonl", "a") as fh:
            fh.write(json.dumps(log) + "\n")
        results.append(r)

    by = {r["mode"]: r["rmse"] for r in results}
    if "tvt_const" in by and "pos_motion" in by:
        print(f"[★] pos_motion − tvt_const(exp089) = {by['pos_motion'] - by['tvt_const']:+.4f} ft "
              f"(負=pos運動モデルが勝つ)")
    if args.fig and len(results) >= 2:
        fig_ablation(results); print("[fig] ->", OUT / "fig_ablation_pos.png")


if __name__ == "__main__":
    main()

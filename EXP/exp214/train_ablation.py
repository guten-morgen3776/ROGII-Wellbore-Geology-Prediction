"""
exp214 — 「なぜ純GR WARP(exp204/207)は そこそこ効くのか」を特徴チャネル ablation で分解。

ユーザの問い: WARP は今まで単体で無力だった GR 系統しか使っていないように見えるのに ~11.3ft
出る。何が良かったのか(モデル/特徴の観点)。

本スクリプトは exp204/exp207 と完全同一枠組み(dTVT cumsum 積分アンカー + 6段 WARP_U2Net +
同一 recovered_fold honest OOF + MPS + 100ep 収束[[exp207]])で、**入力チャネルだけ**を差し替えて
「そこそこの精度」を geometry / raw GR / typewell ruler に帰属分解する。

チャネル(exp204 build_gr_features.py の順): idx0-6 = GR系7ch, idx7-14 = 幾何8ch。
  --channels all  : 15ch 全部(= exp204/207 と同じ入力)
  --channels geom : 幾何8ch のみ(GR を一切与えない) → typewell は自動 OFF(rulerはGR基準なので無意味)
  --channels gr   : GR7ch のみ(幾何を与えない)      → typewell は ON(GRのdip変換にrulerが必要 [[exp101]])
  --no-typewell   : typewell ruler を強制 OFF(all で raw GR channel の寄与を測る用)

exp207 の train_fold(raw/EMA両best・同一seed・同一loop)をそのまま流用。features を事前スライス
すれば compute_norm/WARPDataset/predict_well は自動追従する。

  ../exp008/.venv/bin/python train_ablation.py --channels geom --tag geom --all-folds --epochs 100
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp207"))
sys.path.insert(0, str(HERE.parent / "exp204"))
import train_ema                           # noqa: E402
from train_ema import train_fold          # noqa: E402  exp207 の raw/EMA 両best・EMA・同一seed loop
from train_warp import pooled_rmse, DEVICE  # noqa: E402

# ★ train_fold は module-global HERE(=exp207)へ warp_{ema,raw}_fold*.pt を保存する。
#   そのまま呼ぶと exp207 のデプロイ済み fold 重みを破壊するため、保存先を exp214 に付け替える。
#   (fold重み .pt は本分析では未使用=OOF は train_fold の返り値から取得。configごとに上書きされて可)
train_ema.HERE = HERE

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"

GR_IDX = list(range(0, 7))     # hgr,gr_d1,gr_d2,gr_env,gr_sm5,gr_sm15,gr_lstd
GEOM_IDX = list(range(7, 15))  # z_rel,dzdmd,dxdmd,dydmd,md_since,frac,dxy,azimuth


def slice_channels(wells, which):
    if which == "all":
        idx = list(range(15))
    elif which == "geom":
        idx = GEOM_IDX
    elif which == "gr":
        idx = GR_IDX
    else:
        raise ValueError(which)
    out = []
    for w in wells:
        w2 = dict(w)
        w2["features"] = np.ascontiguousarray(w["features"][:, idx])
        out.append(w2)
    return out, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", choices=["all", "geom", "gr"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--direct", action="store_true",
                    help="cumsum積分を外し delta を直接回帰(sequence文脈のみ・積分連続性なし)")
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=100)  # 早期終了を実質無効化(100ep収束を見る[[exp210]])
    ap.add_argument("--decay", type=float, default=0.999)
    args = ap.parse_args()

    # geom は ruler(GR基準)が無意味 → 強制 OFF。gr は ruler ON 既定(--no-typewell で切れる)。
    if args.channels == "geom":
        args.no_typewell = True

    # --direct: train_fold(exp207) が使う module-global の WARP_U2Net を積分なし変種に差し替え
    #   (同一 backbone/init/loss、cumsum のみ除去)。predict_well の +last_tvt はそのまま TVT を返す。
    if args.direct:
        from warp_direct import WARP_U2Net_Direct
        train_ema.WARP_U2Net = WARP_U2Net_Direct
        print("[exp214] DIRECT mode: cumsum積分なし(delta直接回帰) with SCA_U2Net_Reg backbone", flush=True)

    wells0 = joblib.load(CACHE)
    wells, idx = slice_channels(wells0, args.channels)
    print(f"[exp214 {args.tag}] channels={args.channels} idx={idx} in_ch={len(idx)} "
          f"typewell={'OFF' if args.no_typewell else 'ON'} epochs={args.epochs} device={DEVICE}", flush=True)

    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e = {}; oof_r = {}; info = {}
    t0 = time.time()
    for f in folds:
        oe, orw, best, best_raw, flat = train_fold(f, wells, args)
        oof_e.update(oe); oof_r.update(orw); info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[{args.tag} fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
              f"Δflat={best-flat:+.4f} ({(time.time()-t0):.0f}s cum)", flush=True)

    if not args.all_folds:
        json.dump(dict(tag=args.tag, fold=args.fold, info=info),
                  open(HERE / f"{args.tag}_fold{args.fold}.json", "w"), indent=2)
        print(f"[exp214 {args.tag}] fold{args.fold} done in {time.time()-t0:.0f}s"); return

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})

    pf = pf_true = None
    if EXP201.exists():
        d = np.load(EXP201, allow_pickle=True)
        if list(d["wid"]) == wid_order:
            pf = d["base"]; pf_true = d["true"]

    def report(tag, oof):
        pred = np.concatenate([oof[w] for w in wid_order])
        cv = float(np.sqrt(np.mean((pred - true) ** 2)))
        rec = dict(cv=cv)
        line = f"[{tag}] standalone OOF = {cv:.4f}"
        if pf is not None:
            err = pred - true; perr = pf - pf_true
            corr = float(np.corrcoef(err, perr)[0, 1])
            pf_pool = float(np.sqrt(np.mean(perr ** 2)))
            sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                     for wb in np.arange(0.5, 1.001, 0.05)}
            bw = min(sweep, key=sweep.get)
            rec.update(corr=corr, blend_best_w=bw, blend_best=sweep[bw], blend_delta=sweep[bw] - pf_pool)
            line += f" | PF corr={corr:.4f} | PF×arm w_pf={bw}={sweep[bw]:.4f} (Δ={sweep[bw]-pf_pool:+.4f})"
        print(line, flush=True)
        np.savez_compressed(HERE / f"oof_{args.tag}_{tag}.npz",
                            wid=np.array(wid_order), pred=pred, true=true, n=n)
        return rec

    print(f"\n=== exp214 [{args.tag}] 5-fold honest OOF | flat={flat_all:.4f} (15.9099 で整合) ===", flush=True)
    out = dict(tag=args.tag, channels=args.channels, no_typewell=args.no_typewell,
               flat=flat_all, info=info, time_s=time.time() - t0,
               ema=report("ema", oof_e), raw=report("raw", oof_r))
    json.dump(out, open(HERE / f"res_{args.tag}.json", "w"), indent=2)
    print(f"[exp214 {args.tag}] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

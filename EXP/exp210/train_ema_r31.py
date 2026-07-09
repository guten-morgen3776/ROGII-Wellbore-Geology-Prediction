"""
exp210 — exp176(refined31 / 5段 / exp160-likpf)に EMA を導入。

モデル構造・特徴量は exp176 deployed(r31_pf160)から完全不変。追加は EMA(重み指数移動平均)のみ。
学習軌道は EMA で変わらない(shadow のみ操作)ため raw arm は exp176(CV9.2589)を MPS run-noise 内で再現。
単一 run から raw(min val_raw)/ ema(min val_ema)両 checkpoint を抽出するクリーン A/B。

診断意図: val の epoch 不安定 / undertraining を見るため early stop を切って full epochs を回し、
val_raw vs val_ema の per-epoch 履歴を出力(analyze.py で収束図)。

Run:
  EXP/exp008/.venv/bin/python EXP/exp210/train_ema_r31.py                 # decay0.999 / 50ep / no-earlystop
  EXP210_DECAY=0.9995 EXP210_EPOCHS=60 EXP/exp008/.venv/bin/python EXP/exp210/train_ema_r31.py
"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137"))
sys.path.insert(0, str(ROOT / "EXP" / "exp147"))
import u2net_core as U               # noqa: E402
from model5 import SCA_U2Net_Reg_5   # noqa: E402
U.SCA_U2Net_Reg = SCA_U2Net_Reg_5    # exp176 と同一(5段に差し替え)

SEED   = int(os.environ.get("EXP210_SEED", "49"))
DECAY  = float(os.environ.get("EXP210_DECAY", "0.999"))       # exp207 と同値
EPOCHS = int(os.environ.get("EXP210_EPOCHS", "50"))           # exp176 の epochs=50 を踏襲
# early stop 既定 OFF(full epochs を回して収束曲線を見る)。EXP210_PATIENCE で有効化可。
PATIENCE = int(os.environ.get("EXP210_PATIENCE", str(EPOCHS + 1)))
SUF = "" if SEED == 49 else f"_s{SEED}"
CACHE = ROOT / "EXP" / "exp176" / "features_cache_r31_pf160.pkl"  # exp176 deployed(不変)
DEV = U.DEVICE
N_SPLITS = 5
EXP176_PF160 = 9.2589   # exp176 r31_pf160 honest CV(参照, LB9.107)


class EMA:
    """重み指数移動平均(exp207 と同クラス)。shadow を保持し eval 時に model へ swap-in/out。"""
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                s.copy_(v)   # BN num_batches_tracked 等は非平均でコピー

    def swap_in(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def swap_out(self, model):
        model.load_state_dict(self._backup); self._backup = None


def _val_oof(model, val_data, mean, std, cfg_t):
    preds = {}
    for d in val_data:
        preds[d["wid"]] = U.predict_well_oof(model, d, mean, std, DEV, cfg_t.window_size, cfg_t.stride)
    tt = np.concatenate([d["target"] for d in val_data])
    pp = np.concatenate([preds[d["wid"]] for d in val_data])
    return preds, float(np.sqrt(np.mean((tt - pp) ** 2)))


def train_fold_ema(fold, train_data, val_data, mean, std, cfg_t, cfg_u):
    """exp137/train_one_fold を EMA 付きで再現。raw/ema の best checkpoint と per-epoch 履歴を返す。
    EMA 更新は shadow のみ→学習軌道は exp176 と bit 等価(MPS 非決定性を除く)。"""
    fold_seed = cfg_t.seed + fold * 1000
    torch.manual_seed(fold_seed); np.random.seed(fold_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fold_seed)

    train_ds = U.WellSeqDataset(train_data, cfg_t.window_size, cfg_t.stride, mean, std)
    g = torch.Generator(); g.manual_seed(fold_seed)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=cfg_t.batch_size, shuffle=True,
                                           num_workers=0, pin_memory=True, drop_last=True, generator=g)
    model = U.SCA_U2Net_Reg(cfg_u).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg_t.lr, weight_decay=cfg_t.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg_t.epochs, eta_min=1e-6)
    ema = EMA(model, DECAY)

    best_raw = float("inf"); best_raw_state = None
    best_ema = float("inf"); best_ema_state = None
    patience = 0; hist = []
    for epoch in range(cfg_t.epochs):
        model.train(); t0 = time.time(); ls = 0.0; nseen = 0
        for batch in train_dl:
            feat_b, tgt_b, mask_b, pos_b = [t.to(DEV) for t in batch]
            opt.zero_grad()
            fuse, sides = model(feat_b.transpose(1, 2))
            loss = U.deep_supervision_rmse(fuse, sides, tgt_b, mask_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ema.update(model)                          # ★shadow のみ更新(軌道不変)
            ls += loss.item() * mask_b.sum().item(); nseen += mask_b.sum().item()
        sch.step()
        train_rmse = ls / max(nseen, 1)

        # raw val(exp176 と同一指標)
        model.eval()
        _, vr_raw = _val_oof(model, val_data, mean, std, cfg_t)
        # ema val
        ema.swap_in(model); model.eval()
        _, vr_ema = _val_oof(model, val_data, mean, std, cfg_t)
        ema.swap_out(model)

        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr_ema < best_ema:
            best_ema = vr_ema; best_ema_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
            patience = 0
        else:
            patience += 1
        hist.append(dict(fold=fold, epoch=epoch + 1, train_rmse=train_rmse,
                         val_raw=vr_raw, val_ema=vr_ema, best_raw=best_raw, best_ema=best_ema,
                         lr=float(sch.get_last_lr()[0])))
        if epoch == 0 or (epoch + 1) % 5 == 0 or patience == 0:
            print(f"    [EMA{DECAY}] fold{fold} ep{epoch+1:02d} train={train_rmse:.4f} "
                  f"val_raw={vr_raw:.4f} val_ema={vr_ema:.4f} bR={best_raw:.4f} bE={best_ema:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if patience >= PATIENCE:
            print(f"    [EMA{DECAY}] fold{fold} early stop ep{epoch+1}", flush=True); break

    # OOF: raw / ema それぞれの best checkpoint で
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw, _ = _val_oof(model, val_data, mean, std, cfg_t)
    model.load_state_dict(best_ema_state); model.eval()
    oof_ema, _ = _val_oof(model, val_data, mean, std, cfg_t)
    return oof_raw, oof_ema, best_raw_state, best_ema_state, best_raw, best_ema, hist


def main():
    t0 = time.time()
    tag = f"r31_ema{DECAY:g}{SUF}"
    OUT = HERE / "retrain" / tag; OUT.mkdir(parents=True, exist_ok=True)
    wd = joblib.load(CACHE); in_ch = wd[0]["features"].shape[1]
    assert in_ch == 31, f"in_ch={in_ch}!=31"
    wids = np.array([d["wid"] for d in wd]); n = len(wd)
    cfg_t = U.TrainConfig(); cfg_t.seed = SEED; cfg_t.epochs = EPOCHS; cfg_t.patience = PATIENCE
    cfg_u = U.UNetRegConfig(in_ch=in_ch)
    print(f"===== [exp210 {tag}] EMA on exp176 r31_pf160  in_ch={in_ch} seed={SEED} "
          f"decay={DECAY} epochs={EPOCHS} patience={PATIENCE} dev={DEV} =====", flush=True)

    cat = np.concatenate([d["features"] for d in wd], 0)
    mean = cat.mean(0).astype(np.float32); std = np.maximum(cat.std(0), 1e-6).astype(np.float32); del cat
    joblib.dump({"mean": mean, "std": std, "in_ch": in_ch, "seed": SEED, "decay": DECAY}, OUT / "norm.pkl")

    gkf = GroupKFold(n_splits=N_SPLITS)
    oof_raw_all, oof_ema_all = {}, {}
    fold_raw, fold_ema, hist_all = [], [], []
    for fold, (tr, va) in enumerate(gkf.split(np.arange(n), groups=wids)):
        train_data = [wd[i] for i in tr]; val_data = [wd[i] for i in va]
        ckpt_r = OUT / f"fold{fold}_raw.pt"; ckpt_e = OUT / f"fold{fold}_ema.pt"
        if ckpt_r.exists() and ckpt_e.exists():
            mdl = SCA_U2Net_Reg_5(cfg_u).to(DEV)
            mdl.load_state_dict(torch.load(ckpt_r, map_location=DEV, weights_only=True)); mdl.eval()
            orw, br = _val_oof(mdl, val_data, mean, std, cfg_t)
            mdl.load_state_dict(torch.load(ckpt_e, map_location=DEV, weights_only=True)); mdl.eval()
            oem, be = _val_oof(mdl, val_data, mean, std, cfg_t)
            print(f"[{tag}] fold{fold} RESUME raw={br:.4f} ema={be:.4f}", flush=True)
            mdl.cpu(); del mdl
        else:
            tf = time.time()
            orw, oem, sr, se, br, be, hist = train_fold_ema(fold, train_data, val_data, mean, std, cfg_t, cfg_u)
            torch.save(sr, ckpt_r); torch.save(se, ckpt_e)
            hist_all.extend(hist)
            print(f"[{tag}] fold{fold} raw={br:.4f} ema={be:.4f} ({time.time()-tf:.0f}s)", flush=True)
        oof_raw_all.update(orw); oof_ema_all.update(oem); fold_raw.append(br); fold_ema.append(be)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # pooled honest CV + persistence 検算(flat=15.9099)
    def pooled(oof):
        tt, pp = [], []
        for d in wd:
            tt.append(d["target"] + d["last_tvt"]); pp.append(oof[d["wid"]] + d["last_tvt"])
        return float(np.sqrt(np.mean((np.concatenate(tt) - np.concatenate(pp)) ** 2)))
    persist = float(np.sqrt(np.mean((np.concatenate([d["target"] + d["last_tvt"] for d in wd])
                                     - np.concatenate([np.full_like(d["target"], d["last_tvt"]) for d in wd])) ** 2)))
    cv_raw = pooled(oof_raw_all); cv_ema = pooled(oof_ema_all)

    # OOF csv(delta 空間) + 履歴
    rows = []
    for d in wd:
        last = d["last_tvt"]; truth = d["target"] + last
        pr = oof_raw_all[d["wid"]] + last; pe = oof_ema_all[d["wid"]] + last
        for i in range(len(truth)):
            rows.append({"wid": d["wid"], "idx": i, "true_tvt": float(truth[i]),
                         "pred_raw": float(pr[i]), "pred_ema": float(pe[i]), "last_tvt": float(last)})
    pd.DataFrame(rows).to_csv(OUT / "oof.csv", index=False)
    if hist_all:
        pd.DataFrame(hist_all).to_csv(OUT / "history.csv", index=False)
    json.dump({"tag": tag, "seed": SEED, "decay": DECAY, "epochs": EPOCHS, "patience": PATIENCE,
               "in_ch": in_ch, "cv_raw": cv_raw, "cv_ema": cv_ema, "persistence": persist,
               "fold_raw": fold_raw, "fold_ema": fold_ema, "exp176_pf160_ref": EXP176_PF160},
              open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False)

    print(f"\n{'='*72}")
    print(f"[exp210 {tag}] EMA A/B on exp176 r31_pf160 (features/model 不変)")
    print(f"  raw  (=exp176 相当) = {cv_raw:.4f}   folds={[round(x,3) for x in fold_raw]}")
    print(f"  ema  (decay={DECAY}) = {cv_ema:.4f}   folds={[round(x,3) for x in fold_ema]}   Δ(ema-raw)={cv_ema-cv_raw:+.4f}")
    print(f"  persistence = {persist:.4f} (15.9099 で集計検算)")
    print(f"  参照 exp176 r31_pf160 = {EXP176_PF160:.4f} (LB9.107)")
    print(f"  wall={time.time()-t0:.0f}s\n{'='*72}", flush=True)


if __name__ == "__main__":
    main()

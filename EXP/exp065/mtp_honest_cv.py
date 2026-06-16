"""
exp065 — MTP (GeoStirringNet) を honest CV で実力測定
=====================================================
公開NB pub_nb/rogii-cnn-mtp-train.ipynb の MTP (K本軌道 + winner-take-all +
softmax加重平均) を、EXP系列と比較可能な **honest CV** で測る。

honest 化のために公開NBから変えた点（モデル本体・損失・2ch入力は不変）:
  (1) CV分割 = 型井グループ (EDA/typewell_groups.csv, ~54群) で GroupKFold
      → 公開NBの groups=all_ids(=実質ただのKFold, 型井リーク) を是正。
  (2) 評価指標 = 競技指標そのもの。パネル予測を元の1ft index に逆写像し、
      評価ゾーン(TVT_input が NaN の行) だけで ft RMSE を pooled 集計。
      → 公開NBの row_rmse(行index単位・履歴列込み) を是正。
  (3) 773井フル。flat persistence の pooled が 15.9099 になることを検算。
  (4) ベストckpt/早期終了は honest ft-CV(soft) で選択。

2つのカバレッジモード（ユーザ指示で両方測る）:
  - "asis"     : S=32, HB=8, HA=16, TH=32  → PS後512ft / 縦±16ft  (=公開NBそのまま)
                 評価ゾーン中央値4786ftの大半は末尾persistence外挿になる。
  - "extended" : S=32, HB=8, HA=224, TH=128 → PS後~7168ft / 縦±64ft
                 MTPアーキ本体の実力を公平に測る(exp043相当の射程)。

公開NBから必要に迫られた小改修:
  - build_sample は範囲外を edge-pad + 列マスク化（raise しない）。HAを伸ばすと
    多くの井で未来パネルが坑井長を超えるため。asis(HA=16)では実質ほぼ全列valid。
  - mtp_loss は列マスク付き(padした未来列を損失から除外)。asisでは挙動不変。
  - デコードは softmax加重平均(soft, =公開NB) と argmaxモード(hard) の両方を出す。

ローカルは python3.11 (torch CPU) でスモーク可。実走は Kaggle GPU。
"""
import os, sys, glob, argparse, math, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# paths
# ─────────────────────────────────────────────────────────────────────────────
def find_data_root():
    for c in [Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction"),
              Path("/kaggle/input/rogii-wellbore-geology-prediction"),
              Path(__file__).resolve().parents[2],   # repo root (local: has input/)
              Path.cwd()]:
        if (c / "train").is_dir():
            return c
        if (c / "input" / "train").is_dir():
            return c / "input"
    raise FileNotFoundError("competition data (train/) not found")


def find_groups_csv():
    cands = sorted(glob.glob("/kaggle/input/**/typewell_groups.csv", recursive=True))
    cands += [str(Path(__file__).resolve().parents[2] / "EDA" / "typewell_groups.csv"),
              "EDA/typewell_groups.csv", "../EDA/typewell_groups.csv"]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
# config
# ─────────────────────────────────────────────────────────────────────────────
GEOM = {
    "asis":     dict(S=32, HB=8,  HA=16,  TH=32),    # == public notebook
    "extended": dict(S=32, HB=8,  HA=224, TH=128),   # fair coverage
}


class CFG:
    K = 10
    ALPHA = 1.0
    DROPOUT = 0.1
    TRAIN_OFFSETS = [-4, -2, 0, 2, 4]
    SAVGOL = 101            # public NB horizontal-GR savgol window
    N_FOLDS = 5
    EPOCHS = 30
    PATIENCE = 8
    LR = 2e-3
    WD = 1e-4
    GRAD_CLIP = 1.0
    SEED = 42
    USE_AMP = True
    BATCH = {"asis": 16, "extended": 8}
    NUM_WORKERS = 2


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ─────────────────────────────────────────────────────────────────────────────
# data loading / sample construction
# ─────────────────────────────────────────────────────────────────────────────
def load_well_data(root, well_id):
    base = f"{root}/train/{well_id}"
    h = pd.read_csv(f"{base}__horizontal_well.csv")
    t = pd.read_csv(f"{base}__typewell.csv")
    gr_raw = h["GR"].interpolate("linear").bfill().ffill().values.astype(np.float64)
    if len(gr_raw) > CFG.SAVGOL:
        gr_s = savgol_filter(gr_raw, CFG.SAVGOL, 2)
    else:
        gr_s = gr_raw.copy()
    ti = h["TVT_input"].values.astype(np.float64)
    tv = h["TVT"].values.astype(np.float64) if "TVT" in h.columns else np.full(len(h), np.nan)
    known = ~np.isnan(ti)
    ps = int(np.flatnonzero(known)[-1]) if known.any() else 0
    return dict(well_id=well_id,
                h_gr=gr_s.astype(np.float32),
                h_tvt_true=tv.astype(np.float32),
                h_tvt_input=ti.astype(np.float32),
                ps_idx=ps,
                t_gr=t["GR"].values.astype(np.float32),
                t_tvt=t["TVT"].values.astype(np.float32))


def _draw_line(img, c0, r0, c1, r1, val=1.0):
    """numpy polyline (cv2-free). img[row, col]. anti-alias not needed for a thin guide line."""
    n = int(max(abs(c1 - c0), abs(r1 - r0)) + 1)
    cs = np.linspace(c0, c1, n); rs = np.linspace(r0, r1, n)
    T, H = img.shape
    ri = np.clip(np.round(rs).astype(int), 0, T - 1)
    ci = np.clip(np.round(cs).astype(int), 0, H - 1)
    img[ri, ci] = val


def build_sample(wd, offset, geom, is_train):
    """Returns numpy dict. Leak-free at eval (offset=0): inputs use GR + pre-PS only."""
    S, HB, HA, TH = geom["S"], geom["HB"], geom["HA"], geom["TH"]
    H_TOTAL = HB + HA
    T_TOTAL = 2 * TH
    h_gr, h_tvt = wd["h_gr"], wd["h_tvt_true"]
    t_gr, t_tvt = wd["t_gr"], wd["t_tvt"]
    n = len(h_gr); nt = len(t_gr)

    ps = wd["ps_idx"] + offset * S
    ps = int(np.clip(ps, 0, n - 1))
    ps_tvt = float(h_tvt[ps])

    # typewell crop centered at PS-TVT row, edge-pad + mask if OOB
    t_ps = int(np.abs(t_tvt - ps_tvt).argmin())
    jr = np.arange(t_ps - TH, t_ps + TH)
    t_valid = ((jr >= 0) & (jr < nt))
    jc = np.clip(jr, 0, nt - 1)
    t_seg_gr = t_gr[jc].astype(np.float32)
    t_seg_tvt = t_tvt[jc].astype(np.float32)
    t_mask = t_valid.astype(np.float32)

    # lateral columns: average S samples/col, edge-pad + mask
    i0 = ps - HB * S
    starts = i0 + np.arange(H_TOTAL) * S
    cols = starts[:, None] + np.arange(S)[None, :]            # (H_TOTAL, S)
    col_valid = ((cols >= 0) & (cols < n)).all(axis=1).astype(np.float32)
    colc = np.clip(cols, 0, n - 1)
    h_seg_gr = h_gr[colc].mean(axis=1).astype(np.float32)
    h_seg_tvt = h_tvt[colc].mean(axis=1).astype(np.float32)
    centers = (starts + (S - 1) / 2.0).astype(np.float64)     # original-index center per col

    heatmap = (t_seg_gr[:, None] - h_seg_gr[None, :]).astype(np.float32)   # (T,H)
    matched = np.abs(t_seg_tvt[:, None] - h_seg_tvt[None, :]).argmin(0).astype(np.float32)  # (H,)

    # history image: boundary line drawn ONLY over pre-PS (known) columns -> leak-free
    history = np.zeros((T_TOTAL, H_TOTAL), dtype=np.float32)
    for c in range(HB - 1):
        _draw_line(history, c, matched[c], c + 1, matched[c + 1], 1.0)

    return dict(heatmap=heatmap, history=history, matched=matched,
                h_mask=col_valid, t_mask=t_mask,
                t_seg_tvt=t_seg_tvt, centers=centers, ps=ps, ps_tvt=ps_tvt,
                H_TOTAL=H_TOTAL, T_TOTAL=T_TOTAL, HB=HB)


class WellDataset(torch.utils.data.Dataset):
    def __init__(self, root, well_ids, geom, offsets):
        self.root, self.geom = root, geom
        self.cache = {}
        self.pairs = []
        for wid in well_ids:
            try:
                wd = load_well_data(root, wid)
            except Exception:
                continue
            self.cache[wid] = wd
            for off in offsets:
                ps = wd["ps_idx"] + off * geom["S"]
                if 0 <= ps < len(wd["h_gr"]):
                    self.pairs.append((wid, off))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        wid, off = self.pairs[i]
        s = build_sample(self.cache[wid], off, self.geom, is_train=True)
        return {
            "heatmap": torch.from_numpy(s["heatmap"]).unsqueeze(0),
            "history": torch.from_numpy(s["history"]).unsqueeze(0),
            "matched": torch.from_numpy(s["matched"]),
            "h_mask": torch.from_numpy(s["h_mask"]),
        }


# ─────────────────────────────────────────────────────────────────────────────
# model (faithful GeoStirringNet) + masked WTA loss
# ─────────────────────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(co), nn.GELU())
        self.short = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.short(x)


class GeoStirringNet(nn.Module):
    def __init__(self, T_TOTAL, H_TOTAL, K=10, dropout=0.1):
        super().__init__()
        self.K, self.L = K, H_TOTAL
        self.cnn = nn.Sequential(
            ConvBlock(2, 8), ConvBlock(8, 8), nn.AvgPool2d(2),
            ConvBlock(8, 16), ConvBlock(16, 16), nn.AvgPool2d(2),
            ConvBlock(16, 32), ConvBlock(32, 32), nn.AvgPool2d(2),
            ConvBlock(32, 96), ConvBlock(96, 96))
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, 2, T_TOTAL, H_TOTAL)).view(1, -1).shape[1]
        self.flat = flat
        self.head = nn.Sequential(
            nn.Linear(flat, 512, bias=False), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 1024, bias=False), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(1024, 4096, bias=False), nn.BatchNorm1d(4096), nn.GELU())
        self.path_head = nn.Linear(4096, K * self.L)
        self.logit_head = nn.Linear(4096, K)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch):
        x = torch.cat([batch["heatmap"], batch["history"]], dim=1)
        x = self.cnn(x).reshape(x.size(0), -1)
        h = self.head(x)
        path = self.path_head(h).view(-1, self.K, self.L)        # (B,K,H)
        logit = self.logit_head(h)                               # (B,K)
        prob = F.softmax(logit, dim=1)
        pred_rows = (path * prob.unsqueeze(-1)).sum(dim=1)       # (B,H) soft-avg (== public NB)
        out = {"path": path, "logit": logit, "pred_rows": pred_rows}
        if "matched" in batch:
            out["loss"] = mtp_loss(path, logit, batch["matched"], batch.get("h_mask"), self.K)
        return out


def mtp_loss(path, logit, target, h_mask, K, alpha=1.0):
    B = path.shape[0]
    gt = target[:, None, :]                                      # (B,1,H)
    err = (path - gt) ** 2                                       # (B,K,H)
    if h_mask is not None:
        m = h_mask[:, None, :]
        error = (err * m).sum(-1) / (m.sum(-1).clamp_min(1.0))   # (B,K) masked col-mean
    else:
        error = err.mean(-1)
    best_k = error.argmin(dim=1)                                 # (B,)
    reg = error[torch.arange(B, device=path.device), best_k].mean()
    cls = F.cross_entropy(logit, best_k)
    return reg + alpha * cls


# ─────────────────────────────────────────────────────────────────────────────
# decode panel -> original 1ft index -> eval-zone ft RMSE
# ─────────────────────────────────────────────────────────────────────────────
def _map_rows_to_ft(rows, wd, s):
    """rows: (H,) predicted typewell-row per panel column. Returns (se, n, final_full)."""
    T_TOTAL, HB, H_TOTAL = s["T_TOTAL"], s["HB"], s["H_TOTAL"]
    ti, tv = wd["h_tvt_input"], wd["h_tvt_true"]
    orig_len = len(ti)
    ps, ps_tvt = s["ps"], s["ps_tvt"]
    rows = np.clip(rows, 0, T_TOTAL - 1)
    coltvt = np.interp(rows, np.arange(T_TOTAL), s["t_seg_tvt"])  # per-col predicted TVT
    xs = [float(ps)]; ys = [float(ps_tvt)]                        # anchor at known PS
    centers = s["centers"]
    for c in range(HB, H_TOTAL):
        ctr = centers[c]
        if ctr > ps and ctr <= orig_len - 1:                     # future & within well
            xs.append(float(ctr)); ys.append(float(coltvt[c]))
    xs = np.asarray(xs); ys = np.asarray(ys)
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    mapped = np.interp(np.arange(orig_len), xs, ys)              # tail clamp = persistence
    final = np.where(np.isnan(ti), mapped, ti)
    nan = np.isnan(ti) & ~np.isnan(tv)
    se = float(np.sum((final[nan] - tv[nan]) ** 2)); nn_ = int(nan.sum())
    return se, nn_, final


@torch.no_grad()
def evaluate_fold(model, root, val_ids, geom, device):
    """Per-well decode. Returns pooled ft RMSE for soft & hard readouts + per-well preds."""
    model.eval()
    tot = {"soft": [0.0, 0], "hard": [0.0, 0]}
    per_well = {}
    for wid in val_ids:
        try:
            wd = load_well_data(root, wid)
        except Exception:
            continue
        s = build_sample(wd, 0, geom, is_train=False)
        batch = {"heatmap": torch.from_numpy(s["heatmap"])[None, None].to(device),
                 "history": torch.from_numpy(s["history"])[None, None].to(device)}
        out = model(batch)
        path = out["path"][0].cpu().numpy()       # (K,H)
        logit = out["logit"][0].cpu().numpy()     # (K,)
        soft = out["pred_rows"][0].cpu().numpy()  # (H,)
        hard = path[int(logit.argmax())]          # (H,) winner mode
        se_s, n_s, final_s = _map_rows_to_ft(soft, wd, s)
        se_h, n_h, _ = _map_rows_to_ft(hard, wd, s)
        tot["soft"][0] += se_s; tot["soft"][1] += n_s
        tot["hard"][0] += se_h; tot["hard"][1] += n_h
        # OOF preds (soft) for the eval rows
        ti, tv = wd["h_tvt_input"], wd["h_tvt_true"]
        nan = np.isnan(ti) & ~np.isnan(tv)
        idx = np.flatnonzero(nan)
        per_well[wid] = (idx, final_s[idx], tv[idx])
    rmse = {k: (math.sqrt(v[0] / v[1]) if v[1] else float("nan")) for k, v in tot.items()}
    return rmse, per_well


# ─────────────────────────────────────────────────────────────────────────────
# train one fold
# ─────────────────────────────────────────────────────────────────────────────
def train_fold(root, train_ids, val_ids, geom, mode, device, epochs, patience, verbose=True):
    set_seed(CFG.SEED)
    ds = WellDataset(root, train_ids, geom, CFG.TRAIN_OFFSETS)
    bs = CFG.BATCH[mode]
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True,
                                     num_workers=CFG.NUM_WORKERS, drop_last=True,
                                     pin_memory=(device.type == "cuda"))
    model = GeoStirringNet(2 * geom["TH"], geom["HB"] + geom["HA"],
                           K=CFG.K, dropout=CFG.DROPOUT).to(device)
    if verbose:
        npar = sum(p.numel() for p in model.parameters())
        print(f"    model: {npar:,} params  flat={model.flat}  train_samples={len(ds)}  bs={bs}")
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=15, eta_min=1e-5)
    amp = CFG.USE_AMP and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    best = {"rmse": float("inf"), "state": None, "epoch": -1, "all": None}
    no_imp = 0
    for ep in range(1, epochs + 1):
        model.train()
        run = 0.0; nb = 0
        for i, batch in enumerate(dl):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = model(batch)["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
            scaler.step(opt); scaler.update()
            sched.step(ep - 1 + i / max(1, len(dl)))
            run += loss.item(); nb += 1
        rmse, per_well = evaluate_fold(model, root, val_ids, geom, device)
        if verbose:
            print(f"    ep{ep:02d} train={run/max(1,nb):.4f}  ft-CV soft={rmse['soft']:.3f} "
                  f"hard={rmse['hard']:.3f}  lr={opt.param_groups[0]['lr']:.2e}"
                  + ("  <best" if rmse["soft"] < best["rmse"] else ""))
        if rmse["soft"] < best["rmse"]:
            best = {"rmse": rmse["soft"], "state": None, "epoch": ep,
                    "all": rmse, "per_well": per_well}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                if verbose:
                    print(f"    early stop @ ep{ep} (best soft {best['rmse']:.3f} @ ep{best['epoch']})")
                break
    return best


# ─────────────────────────────────────────────────────────────────────────────
# persistence harness check (must == 15.9099 over full 773)
# ─────────────────────────────────────────────────────────────────────────────
def persistence_check(root, well_ids):
    se = 0.0; nn_ = 0
    for wid in well_ids:
        try:
            h = pd.read_csv(f"{root}/train/{wid}__horizontal_well.csv",
                            usecols=lambda c: c in ("TVT", "TVT_input"))
        except Exception:
            continue
        ti = h["TVT_input"].values.astype(float); tv = h["TVT"].values.astype(float)
        known = ~np.isnan(ti); nan = np.isnan(ti) & ~np.isnan(tv)
        if known.sum() == 0 or nan.sum() == 0:
            continue
        last = ti[known][-1]
        se += np.sum((last - tv[nan]) ** 2); nn_ += int(nan.sum())
    return math.sqrt(se / nn_), nn_


# ─────────────────────────────────────────────────────────────────────────────
# run one coverage mode (full honest OOF CV)
# ─────────────────────────────────────────────────────────────────────────────
def run_mode(root, mode, well_ids, groups, n_folds, epochs, patience, device, out_dir):
    geom = GEOM[mode]
    print(f"\n{'='*64}\n[exp065] MODE={mode}  geom={geom}  "
          f"future~{geom['HA']*geom['S']}ft  vert+/-{geom['TH']*0.5:.0f}ft\n{'='*64}")
    gkf = GroupKFold(n_splits=n_folds)
    pool = {"soft": [0.0, 0], "hard": [0.0, 0]}
    fold_soft = []
    oof_rows = []
    for fold, (tr, va) in enumerate(gkf.split(well_ids, groups=groups)):
        tr_ids = [well_ids[i] for i in tr]; va_ids = [well_ids[i] for i in va]
        print(f"  -- fold {fold}: train {len(tr_ids)} / val {len(va_ids)} wells")
        best = train_fold(root, tr_ids, va_ids, geom, mode, device, epochs, patience)
        fold_soft.append(best["rmse"])
        print(f"     fold{fold} best ft-CV: soft={best['all']['soft']:.3f} "
              f"hard={best['all']['hard']:.3f} (ep{best['epoch']})")
        # accumulate OOF pooled
        for wid, (idx, pred, true) in best["per_well"].items():
            for j in range(len(idx)):
                oof_rows.append((wid, int(idx[j]), float(pred[j]), float(true[j])))
    oof = pd.DataFrame(oof_rows, columns=["well", "row", "tvt_pred", "tvt_true"])
    pooled = math.sqrt(np.mean((oof["tvt_pred"] - oof["tvt_true"]) ** 2))
    os.makedirs(out_dir, exist_ok=True)
    try:
        oof.to_parquet(f"{out_dir}/oof_{mode}.parquet")
    except Exception as e:
        oof.to_csv(f"{out_dir}/oof_{mode}.csv", index=False)
        print(f"     (parquet unavailable: {e.__class__.__name__}; wrote oof_{mode}.csv)")
    print(f"\n  [{mode}] pooled OOF ft-CV (soft) = {pooled:.4f} ft over {len(oof)} pts "
          f"| per-fold soft mean {np.mean(fold_soft):.3f} | persistence 15.9099")
    return pooled, fold_soft, oof


# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["asis", "extended"])
    ap.add_argument("--folds", type=int, default=CFG.N_FOLDS)
    ap.add_argument("--epochs", type=int, default=CFG.EPOCHS)
    ap.add_argument("--patience", type=int, default=CFG.PATIENCE)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    root = str(find_data_root())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[exp065] data_root={root}  device={device}")

    all_ids = sorted(set(os.path.basename(f).replace("__horizontal_well.csv", "")
                         for f in glob.glob(f"{root}/train/*__horizontal_well.csv")))
    gcsv = find_groups_csv()
    if gcsv:
        gmap = pd.read_csv(gcsv).set_index("case")["typewell_group"].to_dict()
        print(f"[exp065] typewell groups: {gcsv} -> {len(set(gmap.values()))} groups")
    else:
        gmap = {w: w for w in all_ids}
        print("[exp065][WARN] no typewell_groups.csv -> each well own group (NOT honest)")

    if args.debug:
        # tiny fast smoke: few wells, small geoms, cpu-friendly
        GEOM["extended"] = dict(S=32, HB=8, HA=48, TH=48)
        all_ids = all_ids[:24]
        args.folds = 2; args.epochs = 2; args.patience = 2
        CFG.NUM_WORKERS = 0
    if args.max_wells:
        all_ids = all_ids[:args.max_wells]

    well_ids = [w for w in all_ids if w in gmap]
    groups = [gmap[w] for w in well_ids]
    print(f"[exp065] wells={len(well_ids)}  groups={len(set(groups))}")

    pr, npts = persistence_check(root, well_ids)
    print(f"[exp065] HARNESS CHECK: flat-persistence pooled RMSE={pr:.4f} ft "
          f"over {npts} pts {'(OK=15.9099)' if abs(pr-15.9099)<0.02 or args.debug else '(MISMATCH!)'}")

    results = {}
    for mode in args.modes:
        pooled, folds, _ = run_mode(root, mode, well_ids, groups, args.folds,
                                    args.epochs, args.patience, device, args.out)
        results[mode] = pooled

    print(f"\n{'='*64}\n[exp065] SUMMARY (honest pooled OOF ft-CV, soft-avg readout)")
    print(f"  persistence baseline : 15.9099")
    for m, v in results.items():
        print(f"  MTP {m:9s}      : {v:.4f}  (Δ vs persistence {v-15.9099:+.3f})")
    print("=" * 64)


if __name__ == "__main__":
    main()

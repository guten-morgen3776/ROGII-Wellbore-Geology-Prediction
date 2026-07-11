"""
exp220 Stage 1 — fold0 collapse ゲート。armR(readout) / armC(channel) を FREE WARP 対照で A/B。

  ../exp008/.venv/bin/python train_probe.py --arm C --fold 0            # channel probe (bilinear)
  ../exp008/.venv/bin/python train_probe.py --arm C --fold 0 --no-bilinear  # 対照(純WARP再現)
  ../exp008/.venv/bin/python train_probe.py --arm R --fold 0            # readout probe (dist head)

判定は **rho のみ**(exp012鉄則: fold0 の絶対RMSEは heavy-tail脆弱で采否に使わない)。出力:
  standalone fold0 CV / rho_resid(arm, WARP) / rho_resid(arm, PF) / PF×arm 凸ブレンド改善。
KILL: rho(armR,warp)≥0.97 & |CV−11.309|<0.2 (再パラメータ化) or rho(arm,pf)≥0.97 (PF冗長)。
両arm KILL → NO-GO。rho∈[0.90,0.97] は曖昧 → Stage2(full 5-fold)へ escalate。
必ず ~100ep 収束(exp207: 40ep undertraining で偽値)。device=MPS。
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp204"))
# armC は WARP 訓練部品をそのまま流用(bit 比較可能)
from train_warp import compute_norm, WARPDataset, collate, predict_well as warp_predict, pooled_rmse  # noqa
from warp_segn_model import WARP_SEGN, segn_ds_loss  # noqa
from warp_costmap_head import WARP_CostMap, soft_bin_ce_loss  # noqa

DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else ("cuda:0" if torch.cuda.is_available() else "cpu"))
CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"


# ---------- armR: offset ターゲット + CE ----------
class OffsetDataset(Dataset):
    def __init__(self, wells, norm, L_max=2560, train=True):
        self.wells, self.norm, self.L_max, self.train = wells, norm, L_max, train

    def __len__(self):
        return len(self.wells)

    def __getitem__(self, i):
        w = self.wells[i]
        feat = (w["features"] - self.norm["fmean"]) / self.norm["fstd"]
        tw = (w["tw_tokens"] - self.norm["tmean"]) / self.norm["tstd"]
        true = w["target_tvt"]; last = w["last_tvt"]; nh = len(true)
        if self.train and nh > self.L_max:
            s = np.random.randint(0, nh - self.L_max + 1); e = s + self.L_max
        else:
            s, e = 0, nh
        off = (true[s:e] - last).astype(np.float32)          # 固定 PS アンカー相対 offset
        return (torch.from_numpy(feat[s:e].astype(np.float32)),
                torch.from_numpy(tw.astype(np.float32)),
                torch.from_numpy(off))


@torch.no_grad()
def costmap_predict(model, w, norm, device):
    feat = ((w["features"] - norm["fmean"]) / norm["fstd"]).astype(np.float32)
    tw = ((w["tw_tokens"] - norm["tmean"]) / norm["tstd"]).astype(np.float32)
    x = torch.from_numpy(feat.T).unsqueeze(0).to(device)
    twt = torch.from_numpy(tw).unsqueeze(0).to(device)
    pred, _ = model(x, twt)
    return pred[0].cpu().numpy() + w["last_tvt"]             # TVT


def train_probe(arm, fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    in_ch = tr[0]["features"].shape[1]; tw_T = tr[0]["tw_tokens"].shape[0]

    if arm == "C":
        ds = WARPDataset(tr, norm, L_max=args.lmax, train=True)
        model = WARP_SEGN(in_ch=in_ch, tw_T=tw_T, use_bilinear=not args.no_bilinear,
                          use_gate=args.gate).to(DEVICE)
        predict = warp_predict
    else:  # arm R
        ds = OffsetDataset(tr, norm, L_max=args.lmax, train=True)
        model = WARP_CostMap(in_ch=in_ch, tw_T=tw_T, K=args.K, half_width=args.half_width).to(DEVICE)
        predict = costmap_predict

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})

    best = float("inf"); best_state = None; patience = 0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); ls = 0.0; nb = 0
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE)
            tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad()
            if arm == "C":
                d_fuse, d_sides = model(feat, tw)
                loss = segn_ds_loss(d_fuse, d_sides, tgt, mask)
            else:
                pred, logits = model(feat, tw)
                loss, _, _ = soft_bin_ce_loss(logits, tgt, mask, model.centers,
                                              sigma_bins=args.sigma_bins, pred=pred, aux_lambda=args.aux_lambda)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ls += loss.item(); nb += 1
        sch.step(); model.eval()
        preds = {w["wid"]: predict(model, w, norm, DEVICE) for w in va}
        vr = pooled_rmse(va, preds)
        if vr < best:
            best = vr; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 5 == 0 or patience == 0:
            print(f"  arm{arm} ep{ep+1:03d} loss={ls/max(nb,1):.4f} val_tvt={vr:.4f} best={best:.4f} "
                  f"flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  arm{arm} early stop ep{ep+1}"); break

    model.load_state_dict(best_state); model.eval()
    preds = {w["wid"]: predict(model, w, norm, DEVICE) for w in va}
    return best, preds, va, flat


def _resid_rho_and_blend(preds, va, arm_name):
    """fold0 の held-out 井で rho_resid(arm, WARP) / rho_resid(arm, PF) と PF×arm 凸ブレンド改善。"""
    wids = [w["wid"] for w in va]
    last = {w["wid"]: w["last_tvt"] for w in va}
    true = {w["wid"]: w["target_tvt"] for w in va}
    arm_res = np.concatenate([preds[w] - last[w] for w in wids])
    tru_cat = np.concatenate([true[w] for w in wids])

    out = {"n_eval": int(len(arm_res)), "standalone_cv": None, "rho": {}, "blend": {}}
    # WARP 対照(exp207 oof_raw.npz)
    warp_npz = HERE.parent / "exp207" / "oof_raw.npz"
    pf_npz = HERE.parent / "exp201" / "blend_cache.npz"
    refs = {}
    if warp_npz.exists():
        d = np.load(warp_npz, allow_pickle=True)
        w_wid = d["wid"].astype(str); w_n = d["n"]; b = np.concatenate([[0], np.cumsum(w_n)])
        wp = {wd: d["pred"][b[i]:b[i + 1]] for i, wd in enumerate(w_wid)}
        refs["warp"] = np.concatenate([wp[w] - last[w] for w in wids if w in wp])
    if pf_npz.exists():
        d = np.load(pf_npz)
        p_wid = d["wid"].astype(str); p_n = d["n"]; b = np.concatenate([[0], np.cumsum(p_n)])
        pp = {wd: d["base"][b[i]:b[i + 1]] for i, wd in enumerate(p_wid)}
        refs["pf"] = {w: pp[w] for w in wids if w in pp}
        pf_res = np.concatenate([pp[w] - last[w] for w in wids if w in pp])
    for nm, rr in [("warp", refs.get("warp")), ("pf", pf_res if "pf" in refs else None)]:
        if rr is not None and rr.std() > 1e-9 and arm_res.std() > 1e-9:
            out["rho"][nm] = float(np.corrcoef(arm_res, rr)[0, 1])

    # PF×arm 凸ブレンド改善(WARP がこの経路で枠を得た; exp207 report と同精神)
    if "pf" in refs:
        common = [w for w in wids if w in refs["pf"]]
        a = np.concatenate([preds[w] for w in common])
        pf = np.concatenate([refs["pf"][w] for w in common])
        t = np.concatenate([true[w] for w in common])
        rmse = lambda p: float(np.sqrt(np.mean((t - p) ** 2)))
        pf_only = rmse(pf)
        grid = {w: rmse((1 - w) * pf + w * a) for w in np.round(np.arange(0, 1.01, 0.05), 2)}
        wbest = min(grid, key=grid.get)
        out["blend"] = {"pf_only": round(pf_only, 4), "best_w_arm": float(wbest),
                        "blend_rmse": round(grid[wbest], 4), "delta": round(grid[wbest] - pf_only, 4)}
    out["standalone_cv"] = round(pooled_rmse(va, preds), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C", "R"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-bilinear", action="store_true")     # armC 対照
    ap.add_argument("--gate", action="store_true")            # armC soft gate
    ap.add_argument("--K", type=int, default=161)             # armR ビン数
    ap.add_argument("--half-width", type=float, default=80.0)
    ap.add_argument("--sigma-bins", type=float, default=1.5)
    ap.add_argument("--aux-lambda", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=100)        # ★~100ep 収束必須
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    tag = f"arm{args.arm}" + ("_nobilinear" if (args.arm == "C" and args.no_bilinear) else "") \
        + ("_gate" if (args.arm == "C" and args.gate) else "")
    print("=" * 74)
    print(f" exp220 Stage1 probe {tag} fold{args.fold} | {len(wells)} wells | {DEVICE} | "
          f"epochs={args.epochs} (aux_lambda={args.aux_lambda if args.arm=='R' else 'n/a'})")
    print("=" * 74)
    t0 = time.time()
    best, preds, va, flat = train_probe(args.arm, args.fold, wells, args)
    verdict = _resid_rho_and_blend(preds, va, tag)
    verdict.update(dict(tag=tag, fold=args.fold, best_val=round(best, 4), flat=round(flat, 4),
                        epochs=args.epochs, time_s=round(time.time() - t0)))
    print("\n" + "-" * 74)
    print(f"  {tag} fold{args.fold}: standalone CV={verdict['standalone_cv']}  (flat={verdict['flat']}, "
          f"WARP対照=11.309)")
    print(f"  rho_resid(arm, WARP) = {verdict['rho'].get('warp')}   "
          f"rho_resid(arm, PF) = {verdict['rho'].get('pf')}")
    print(f"  PF×arm 凸ブレンド: pf_only={verdict['blend'].get('pf_only')} → "
          f"blend={verdict['blend'].get('blend_rmse')} (w_arm={verdict['blend'].get('best_w_arm')}, "
          f"Δ={verdict['blend'].get('delta')})")
    print("-" * 74)
    # 目安判定(fold0=rho で方向のみ; 采否は Stage2 full 5-fold)
    rw = verdict["rho"].get("warp"); rp = verdict["rho"].get("pf")
    if rw is not None:
        if rw >= 0.97:
            print("  → rho(arm,WARP)≥0.97: 再パラメータ化の疑い(KILL候補)。aux_lambda/収束を確認。")
        elif rw <= 0.80:
            print("  → rho(arm,WARP)≤0.80: 脱相関の芽あり。Stage2(full 5-fold + exp213 blend)へ。")
        else:
            print("  → rho(arm,WARP)∈(0.80,0.97): 曖昧。Stage2 で確定(fold0 RMSEで采否しない)。")
    json.dump(verdict, open(HERE / f"probe_{tag}_fold{args.fold}.json", "w"), indent=2)
    print(f"[save] probe_{tag}_fold{args.fold}.json  ({verdict['time_s']}s)")


if __name__ == "__main__":
    main()

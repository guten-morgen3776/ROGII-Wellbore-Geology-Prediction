"""
exp061 — investigate val_loss / RMSE instability.
=================================================
Loads a few real wells, builds the STAGE="B" model (random init = the early-training / near-flat
regime where instability shows), and measures:
  (1) per-component loss magnitudes (hybrid SDF / aux CE / chain) and their across-well variance,
  (2) the chain loss GRADIENT w.r.t. the SDF field vs the SDF-MSE gradient, as the trajectory goes
      from flat -> sharp (this is where the chain self-normalization can explode),
  (3) the chain per-well scale denominator distribution + how often it hits the 1e-3 floor.

    cd EXP/exp061
    ../exp042/.venv/bin/python diagnose_instability.py
"""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_build"))
import config as C
C.Config.STAGE = "B"; C.apply_stage(C.Config); C.Config.DEVICE = "cpu"
import dataset as D
import model as M
import cost_volume_sdf as CV
import importlib
for m in (D, M, CV):
    importlib.reload(m)

TRAIN = HERE.parent.parent / "input" / "train"
wells = sorted(TRAIN.glob("*__horizontal_well.csv"))[:6]
print(f"wells: {[w.name.split('__')[0] for w in wells]}")
ds = D.WellboreSDFDataset(well_files=wells, is_train=False)
from torch.utils.data import DataLoader
loader = DataLoader(ds, batch_size=6, shuffle=False)
batch = next(iter(loader))

torch.manual_seed(0)
net = M.GeoSteerNet().eval()

# ---------- (1) per-component loss magnitudes ----------
print("\n" + "=" * 70)
print("(1) loss component magnitudes on 6 real wells (random-init model)")
with torch.no_grad():
    out = net(batch)
for k in ["sdf_loss", "cv_aux_loss", "chain_loss"]:
    if k in out:
        print(f"  {k:14s} = {out[k].item():.4f}")
print(f"  -> reported val 'loss' = sdf_loss includes  hybrid + {C.Config.CV_AUX_W}*aux + {C.Config.CHAIN_W}*chain")
print(f"     weighted: aux contributes ~{C.Config.CV_AUX_W*out['cv_aux_loss'].item():.3f}, "
      f"chain ~{C.Config.CHAIN_W*out['chain_loss'].item():.3f}")

# per-well variance of each component (batch of 1 each)
comp = {"hybrid": [], "aux": [], "chain": []}
for i in range(len(wells)):
    b1 = {k: (v[i:i+1] if torch.is_tensor(v) else [v[i]]) for k, v in batch.items()}
    with torch.no_grad():
        o = net(b1)
    # recompute hybrid alone = sdf_loss - weighted aux - weighted chain
    h = o["sdf_loss"].item() - C.Config.CV_AUX_W * o.get("cv_aux_loss", torch.tensor(0.)).item() \
        - C.Config.CHAIN_W * o.get("chain_loss", torch.tensor(0.)).item()
    comp["hybrid"].append(h)
    comp["aux"].append(o.get("cv_aux_loss", torch.tensor(0.)).item())
    comp["chain"].append(o.get("chain_loss", torch.tensor(0.)).item())
print("\n  per-well mean +- std (raw, unweighted) — high std = volatile across wells/batches:")
for k, v in comp.items():
    v = np.array(v)
    print(f"    {k:7s}: {v.mean():7.3f} +- {v.std():6.3f}   (cv={v.std()/(abs(v.mean())+1e-9):.2f})  range[{v.min():.3f},{v.max():.3f}]")

# ---------- (2) chain gradient vs sdf-MSE gradient, flat -> sharp ----------
print("\n" + "=" * 70)
print("(2) GRADIENT to the SDF field: chain term vs SDF-MSE term, as trajectory goes flat -> sharp")
print("    (k scales the SDF field; small k = near-flat trajectory = early training)")
b = batch
dev = "cpu"
t_tvt = b["t_seg_tvt"]; t_mask = b["t_mask"]
t_gr_chain = b["t_gr_chain"]; h_gr_chain = b["h_gr_chain"]; eval_mask = b["eval_mask"]
target_sdf = b["sdf"]; t_m = t_mask[:, None, :, None]; h_m = b["h_mask"][:, None, None, :]
with torch.no_grad():
    base_sdf = net(b)["sdf"]                      # a realistic field shape
print(f"   {'k(sharpness)':>12} {'|grad chain|':>14} {'|grad SDF-MSE|':>16} {'ratio chain/mse':>16} {'mean|ΔGRpred|':>14}")
for k in [0.01, 0.05, 0.2, 1.0, 3.0]:
    sdf = (base_sdf.detach() * k).requires_grad_(True)
    ch = CV.chain_rule_consistency(sdf, t_tvt, t_mask, t_gr_chain, h_gr_chain, eval_mask, C.Config)
    gchain = torch.autograd.grad(ch, sdf, retain_graph=False)[0].abs().mean().item()
    sdf2 = (base_sdf.detach() * k).requires_grad_(True)
    mse = M.do_masked_hybrid_loss(sdf2, target_sdf, t_m * h_m, eval_mask)
    gmse = torch.autograd.grad(mse, sdf2, retain_graph=False)[0].abs().mean().item()
    # mean|ΔGR_pred| diagnostic (the chain scale denominator driver)
    with torch.no_grad():
        s = sdf[:, 0].float(); rv = (t_mask > 0.5).view(s.shape[0], s.shape[1], 1)
        p = torch.softmax(torch.where(rv, -s.abs() / C.Config.CHAIN_TAU, s.new_full((), -1e4)), dim=1)
        tvt_soft = (p * t_tvt.float().view(s.shape[0], -1, 1)).sum(1)
        gp = CV._batched_interp(t_tvt.float(), t_gr_chain.float(), tvt_soft)
        dgr = (gp[:, 1:] - gp[:, :-1]).abs().mean().item()
    print(f"   {k:>12} {gchain:>14.5f} {gmse:>16.5f} {gchain/(gmse+1e-12):>16.1f} {dgr:>14.4f}")

# ---------- (3) chain scale denominator / 1e-3 clamp ----------
print("\n" + "=" * 70)
print("(3) chain per-well scale denominator (mean|ΔGR_pred|) + 1e-3-floor hit rate")
for k in [0.01, 0.2, 1.0]:
    sdf = base_sdf.detach() * k
    s = sdf[:, 0].float(); B, T, W = s.shape
    rv = (t_mask > 0.5).view(B, T, 1)
    p = torch.softmax(torch.where(rv, -s.abs() / C.Config.CHAIN_TAU, s.new_full((), -1e4)), dim=1)
    tvt_soft = (p * t_tvt.float().view(B, T, 1)).sum(1)
    gp = CV._batched_interp(t_tvt.float(), t_gr_chain.float(), tvt_soft)
    em = eval_mask
    scales = []
    for d in C.Config.CHAIN_DELTAS:
        dpred = gp[:, d:] - gp[:, :-d]; mm = em[:, d:] * em[:, :-d]
        sc = ((dpred.abs() * mm).sum(1) / mm.sum(1).clamp_min(1.0))
        scales.append(sc)
    sc = torch.stack(scales).flatten()
    hit = (sc < 1e-3).float().mean().item()
    print(f"   k={k:<5}: scale(mean|ΔGRpred|) min={sc.min():.4g} median={sc.median():.4g} max={sc.max():.4g}  "
          f"|  <1e-3 floor hit = {100*hit:.0f}%  | amplification 1/scale up to {1.0/max(sc.min().item(),1e-3):.0f}x")

print("\n" + "=" * 70)
print("READ: if chain/MSE grad ratio is huge at small k (flat trajectory), the chain self-normalization")
print("explodes the gradient early in training -> val_loss & RMSE thrash. See diagnosis in chat.")

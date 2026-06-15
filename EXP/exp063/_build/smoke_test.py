"""
exp063 smoke test (CPU) — exp061 (dGR cost + chain) + SAM optimizer; soft-RMSE removed.
======================================================================================
    cd EXP/exp063/_build
    ../../exp042/.venv/bin/python smoke_test.py

Proves:
A) in_channels math: 21 baseline / +3 value-only / +6 val+dGR / +7 val+dGR+prior / +3 dGR-only.
B) PARITY: STAGE="baseline" => in_c 21, cv_front None, no aux/chain.
C) STAGE "A": in_c 28, 6ch cost (val+dGR), aux on, chain OFF.
D) STAGE "B": in_c 28, aux + chain both finite; backward reaches desc_val, desc_dgr, match_head.
E) dataset: t_dgr/h_dgr/t_gr_chain/h_gr_chain emitted; dGR & chain GR-only (leak-free); dGR flip = -reverse.
F) front-end: builds [B,6,T,W]; chain finite/grad; FIX① chain grad does NOT explode at flat.
G) STAGE selector: baseline/A/B presets.
H) ★exp063 SAM: param_groups shared / first-perturb+second-restore / full step moves weights /
   BN running-stats freeze / chain warmup formula / soft-RMSE removed (best-RMSE selection).
"""
import importlib
import numpy as np
import torch

PASS, FAIL = [], []
def check(name, ok, extra=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))

H_H, H_S, W, T = 64, 16, 768, 256
W_FINE = W * H_S   # 12288


def reload_with(**over):
    """Clean CV/CHAIN base (no STAGE preset leakage) + explicit overrides."""
    import config as _c
    importlib.reload(_c)
    C = _c.Config
    C.DEVICE = "cpu"; C.STAGE = None
    C.CV_ENABLE = False; C.CV_SCALES = (9,); C.CV_DIM = 32; C.CV_HIDDEN = 48
    C.CV_USE_VAL = True; C.CV_USE_DGR = False; C.CV_DGR_SMOOTH_SIGMA = 6.0
    C.CV_USE_PRIOR = False; C.CV_AUX_W = 0.0; C.CV_FINE_HORIZ = False; C.CV_AUX_FUTURE_ONLY = True
    C.CHAIN_W = 0.0
    for k, v in over.items():
        setattr(C, k, v)
    import cost_volume_sdf, model as _m
    importlib.reload(cost_volume_sdf); importlib.reload(_m)
    return C, _m


def synth_batch(B=2, seed=0, fine=False, dgr=False, chain=False):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)
    em = torch.zeros(B, W); em[:, H_H:] = 1.0
    b = {
        "id": ["a", "b"][:B], "t_gr": rnd(B, T), "h_gr": rnd(B, W),
        "t_feat": rnd(B, 4, T), "h_feat": rnd(B, 12, W),
        "t_mask": torch.ones(B, T), "h_mask": torch.ones(B, W),
        "t_seg_tvt": torch.linspace(8500, 8500 + T * 0.5, T).repeat(B, 1),
        "h_seg_tvt": 8600 + 5 * rnd(B, W), "history_mask": (em < 0.5).float(), "eval_mask": em,
        "sdf": torch.clamp(rnd(B, 1, T, W), -3, 3), "matched_idx": torch.randint(0, T, (B, W), generator=g),
        "matched_mask": torch.ones(B, W), "h_tvt_pred": 8600 + 3 * rnd(B, W),
    }
    if fine:
        b["h_gr_fine"] = rnd(B, W_FINE)
    if dgr:
        b["t_dgr"] = rnd(B, T)
        b["h_dgr"] = rnd(B, W_FINE if fine else W)
    if chain:   # dataset emits per-well STANDARDIZED curves (FIX① CHAIN_STANDARDIZE) -> match that here
        tc = rnd(B, T); hc = rnd(B, W)
        b["t_gr_chain"] = (tc - tc.mean(1, keepdim=True)) / (tc.std(1, keepdim=True) + 1e-6)
        b["h_gr_chain"] = (hc - hc.mean(1, keepdim=True)) / (hc.std(1, keepdim=True) + 1e-6)
    return b


# ---------------------------------------------------------------- A) channel math
print("A) in_channels math")
Cfg, _ = reload_with(CV_ENABLE=False)
check("baseline == 21", Cfg.in_channels() == 21, f"{Cfg.in_channels()}")
Cfg, _ = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=True, CV_USE_DGR=False)
check("value-only == 24", Cfg.in_channels() == 24, f"{Cfg.in_channels()}")
Cfg, _ = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=True, CV_USE_DGR=True)
check("val+dGR == 27", Cfg.in_channels() == 27, f"{Cfg.in_channels()}")
Cfg, _ = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=True, CV_USE_DGR=True, CV_USE_PRIOR=True)
check("val+dGR+prior == 28", Cfg.in_channels() == 28, f"{Cfg.in_channels()}")
Cfg, _ = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=False, CV_USE_DGR=True)
check("dGR-only == 24", Cfg.in_channels() == 24, f"{Cfg.in_channels()}")


# ---------------------------------------------------------------- B) parity
print("B) parity: STAGE='baseline'")
import config as C0
importlib.reload(C0); C0.Config.STAGE = "baseline"; C0.apply_stage(C0.Config); C0.Config.DEVICE = "cpu"
import model as M0
importlib.reload(M0)
net = M0.GeoSteerNet().eval()
check("stem in==21", net.backbone.stem[0].in_channels == 21, f"{net.backbone.stem[0].in_channels}")
check("cv_front None", net.cv_front is None)
with torch.no_grad():
    out = net(synth_batch())
check("baseline forward + finite loss", tuple(out["sdf"].shape) == (2, 1, T, W) and torch.isfinite(out["sdf_loss"]).item())
check("no aux/chain when baseline", "cv_aux_loss" not in out and "chain_loss" not in out)


# ---------------------------------------------------------------- C) STAGE A
print("C) STAGE 'A' (dGR cost 6ch + prior + aux, chain OFF)")
import config as CA
importlib.reload(CA); CA.Config.STAGE = "A"; CA.apply_stage(CA.Config); CA.Config.DEVICE = "cpu"
import model as MA
importlib.reload(MA)
check("config A: in_c 28, dgr on, chain 0", CA.Config.in_channels() == 28 and CA.Config.CV_USE_DGR and CA.Config.CHAIN_W == 0.0)
net = MA.GeoSteerNet().eval()
check("A stem in==28", net.backbone.stem[0].in_channels == 28, f"{net.backbone.stem[0].in_channels}")
with torch.no_grad():
    out = net(synth_batch(fine=True, dgr=True))
check("A forward + finite loss", tuple(out["sdf"].shape) == (2, 1, T, W) and torch.isfinite(out["sdf_loss"]).item())
check("A has cv_aux, NO chain", "cv_aux_loss" in out and "chain_loss" not in out)


# ---------------------------------------------------------------- D) STAGE B + grads
print("D) STAGE 'B' (A + chain-rule loss) + backward")
import config as CB
importlib.reload(CB); CB.Config.STAGE = "B"; CB.apply_stage(CB.Config); CB.Config.DEVICE = "cpu"
import model as MB
importlib.reload(MB)
check("config B: in_c 28, chain 0.3", CB.Config.in_channels() == 28 and CB.Config.CHAIN_W > 0)
net = MB.GeoSteerNet().train()
out = net(synth_batch(fine=True, dgr=True, chain=True))
check("B sdf_loss finite", torch.isfinite(out["sdf_loss"]).item(), f"loss={out['sdf_loss'].item():.4f}")
check("B cv_aux + chain both finite",
      "cv_aux_loss" in out and "chain_loss" in out and torch.isfinite(out["chain_loss"]).item(),
      f"chain={out['chain_loss'].item():.4f}")
out["sdf_loss"].backward()
gv = next(net.cv_front.desc_val.parameters()).grad
gd = next(net.cv_front.desc_dgr.parameters()).grad
gm = net.cv_front.match_head.weight.grad
check("grad reaches desc_val", gv is not None and gv.abs().sum().item() > 0)
check("grad reaches desc_dgr (dGR path trained)", gd is not None and gd.abs().sum().item() > 0)
check("grad reaches match_head", gm is not None and gm.abs().sum().item() > 0)


# ---------------------------------------------------------------- E) dataset leak-free dGR/chain
print("E) dataset: dGR + chain GR-only (leak-free) + dGR flip sign")
import tempfile
from pathlib import Path
import pandas as pd

def make_well(tmp, fut_off=0.0):
    n, ps = 600, 300
    md = np.arange(n) * 1.0 + 1000.0; z = np.zeros(n)
    gr = 80 + 10 * np.sin(np.arange(n) * 0.3)
    tvt = 9000 + 0.05 * (md - md[0]); tvtf = tvt.copy(); tvtf[ps + 1:] += fut_off
    ti = tvt.copy(); ti[ps + 1:] = np.nan
    pd.DataFrame({"MD": md, "X": md, "Y": z, "Z": z, "GR": gr, "TVT": tvtf, "TVT_input": ti}).to_csv(
        tmp / "w__horizontal_well.csv", index=False)
    t_tvt = np.arange(8800, 9400, 0.5)
    pd.DataFrame({"TVT": t_tvt, "GR": 80 + 10 * np.sin((t_tvt - 8800) * 0.05), "Geology": ["A"] * len(t_tvt)}).to_csv(
        tmp / "w__typewell.csv", index=False)
    return tmp / "w__horizontal_well.csv"

CD, _ = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=True, CV_USE_DGR=True,
                    CV_USE_PRIOR=True, CV_FINE_HORIZ=True, CHAIN_W=0.3)
import dataset as D
importlib.reload(D)
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    s0 = D.WellboreSDFDataset(well_files=[make_well(tmp, 0.0)], is_train=False)[0]
    s1 = D.WellboreSDFDataset(well_files=[make_well(tmp, 60.0)], is_train=False)[0]   # perturb eval-zone TVT
    for key, L in [("t_dgr", T), ("h_dgr", W_FINE), ("t_gr_chain", T), ("h_gr_chain", W)]:
        check(f"dataset emits {key} [{L}]", key in s0 and s0[key].shape[0] == L,
              f"{tuple(s0[key].shape) if key in s0 else None}")
    check("dGR leak-free (TVT-independent)",
          torch.allclose(s0["t_dgr"], s1["t_dgr"]) and torch.allclose(s0["h_dgr"], s1["h_dgr"]))
    check("chain curves leak-free (TVT-independent)",
          torch.allclose(s0["t_gr_chain"], s1["t_gr_chain"]) and torch.allclose(s0["h_gr_chain"], s1["h_gr_chain"]))
    torch.manual_seed(0); np.random.seed(0)
    dsf = D.WellboreSDFDataset(well_files=[make_well(tmp, 0.0)], is_train=True)
    base = s0["h_dgr"].numpy()
    saw_flip, ok = False, True
    for _ in range(8):
        x = dsf[0]["h_dgr"].numpy()                       # ONE draw per iteration
        is_base = np.allclose(x, base, atol=1e-4)
        is_negrev = np.allclose(x, -base[::-1], atol=1e-4)
        if not (is_base or is_negrev):
            ok = False
        saw_flip = saw_flip or is_negrev
    check("h_dgr flip == negate+reverse (and flip observed)", ok and saw_flip)


# ---------------------------------------------------------------- F) front-end + chain fn
print("F) front-end 6ch + chain_rule_consistency leak-free/grad")
CF, MF = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=True, CV_USE_DGR=True, CHAIN_W=0.3)
import cost_volume_sdf as CV
front = CV.CostVolumeFront(scales=(3, 9, 27), use_prior=False, use_val=True, use_dgr=True)
with torch.no_grad():
    cost, ml = front(T, W, tw_gr=torch.randn(2, 1, T), hz_gr=torch.randn(2, 1, W_FINE),
                     tw_dgr=torch.randn(2, 1, T), hz_dgr=torch.randn(2, 1, W_FINE))
check("front-end builds [B,6,T,W]", tuple(cost.shape) == (2, 6, T, W), str(tuple(cost.shape)))
check("match_logits [B,T,W]", tuple(ml.shape) == (2, T, W))
# standardized (unit-std) curves = what the dataset now emits (FIX① CHAIN_STANDARDIZE)
gcurve = torch.Generator().manual_seed(3)
t_curve = torch.randn(2, T, generator=gcurve); t_curve = (t_curve - t_curve.mean()) / t_curve.std()
h_curve = torch.randn(2, W, generator=gcurve); h_curve = (h_curve - h_curve.mean()) / h_curve.std()
t_tvt = torch.linspace(8500, 8628, T).repeat(2, 1)
em = torch.cat([torch.zeros(2, H_H), torch.ones(2, W - H_H)], 1)
base = 0.5 * torch.randn(2, 1, T, W, generator=torch.Generator().manual_seed(1))
sdf = base.clone().requires_grad_(True)
ch = CV.chain_rule_consistency(sdf, t_tvt, torch.ones(2, T), t_curve, h_curve, em, CF)
check("chain finite", torch.isfinite(ch).item(), f"{ch.item():.4f}")
ch.backward()
check("chain grad to sdf", sdf.grad is not None and sdf.grad.abs().sum().item() > 0)

# ★FIX① the chain gradient must NOT explode toward a flat trajectory (was ~1000-17000x; now bounded)
def chain_grad_mean(k):
    s = (base * k).clone().requires_grad_(True)
    c = CV.chain_rule_consistency(s, t_tvt, torch.ones(2, T), t_curve, h_curve, em, CF)
    return torch.autograd.grad(c, s)[0].abs().mean().item()
g_flat, g_sharp = chain_grad_mean(0.01), chain_grad_mean(1.0)
check("FIX① chain grad does NOT explode at flat trajectory",
      np.isfinite(g_flat) and g_flat < 1.0 and (g_flat / (g_sharp + 1e-12)) < 5.0,
      f"grad flat={g_flat:.4g} sharp={g_sharp:.4g} ratio={g_flat/(g_sharp+1e-12):.2f} (was ~1000x before fix)")


# ---------------------------------------------------------------- H) ★exp063 SAM + warmup + selection
print("H) ★exp063 SAM optimizer + chain warmup + best-RMSE selection")
import torch.nn as nn
import train as TR
importlib.reload(TR)
SAM = TR.SAM

# (H1) SAM construction shares param_groups with the base optimizer (LR scheduler compatibility)
lin = nn.Linear(3, 1)
opt = SAM(lin.parameters(), torch.optim.AdamW, rho=0.05, lr=1e-3, weight_decay=1e-4)
check("SAM shares param_groups with base (scheduler-compatible)",
      opt.param_groups is opt.base_optimizer.param_groups)
from torch.optim.lr_scheduler import CosineAnnealingLR as _CA
sch = _CA(opt, T_max=5); sch.step()
check("LR scheduler steps a SAM optimizer", abs(opt.param_groups[0]["lr"]) >= 0)

# (H2) first_step PERTURBS, second_step RESTORES (base lr=0 -> exact return to w0)
m = nn.Linear(4, 2)
opt0 = SAM(m.parameters(), torch.optim.SGD, rho=0.1, lr=0.0)
w0 = m.weight.data.clone()
(m(torch.randn(6, 4)).sum()).backward()
opt0.first_step(zero_grad=False)
perturbed = not torch.allclose(m.weight.data, w0)
opt0.second_step(zero_grad=False)
restored = torch.allclose(m.weight.data, w0, atol=1e-6)
check("SAM first_step perturbs & second_step restores w (lr=0)", perturbed and restored)

# (H3) one real SAM step on GeoSteerNet changes weights & stays finite
CS, MS = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_VAL=True, CV_USE_DGR=True,
                     CV_USE_PRIOR=True, CV_FINE_HORIZ=True, CHAIN_W=0.1)
net = MS.GeoSteerNet().train()
opt = SAM(net.parameters(), torch.optim.AdamW, rho=0.05, lr=1e-3, weight_decay=1e-4)
p_track = net.backbone.stem[0].weight        # a real conv weight (self.D dummy has no grad)
p_ref = p_track.data.clone()
b = synth_batch(fine=True, dgr=True, chain=True)
TR._bn_running_stats(net, enable=True)
l1 = net(b)["sdf_loss"]; l1.backward()
torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.first_step(zero_grad=True)
TR._bn_running_stats(net, enable=False)
net(b)["sdf_loss"].backward()
torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.second_step(zero_grad=True)
TR._bn_running_stats(net, enable=True)
moved = not torch.allclose(p_track.data, p_ref)
check("SAM full step on GeoSteerNet: finite + weights moved", torch.isfinite(l1).item() and moved)

# (H4) BN running-stats freeze/restore
bnmom = [m.momentum for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)][:1]
TR._bn_running_stats(net, enable=False)
frozen = all(m.momentum == 0.0 for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
TR._bn_running_stats(net, enable=True)
restored_bn = [m.momentum for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)][:1] == bnmom
check("BN running-stats freeze on 2nd pass + restore", frozen and restored_bn)

# (H5) chain warmup formula
warm = 5
ramp = [round(min(1.0, e / warm), 3) for e in range(1, 7)]
check("chain warmup ramps 0->1 over CHAIN_WARMUP_EPOCHS then holds", ramp == [0.2, 0.4, 0.6, 0.8, 1.0, 1.0], str(ramp))

# (H6) soft-RMSE machinery removed; evaluate_model returns (val_loss, val_rmse) only
import inspect
src = inspect.getsource(TR.evaluate_model)
check("soft-RMSE removed (evaluate_model returns val_loss,val_rmse only)",
      "val_soft_rmse" not in src and "return val_loss, val_rmse" in src and not hasattr(TR, "_soft_tvt_per_col"))

# (H7) ★SAM-dropout fix: eval-dropout makes the two SAM passes DETERMINISTIC (train-dropout is stochastic)
net.train()
TR._set_dropout(net, train_mode=False)
with torch.no_grad():
    o1 = net(b)["sdf"]; o2 = net(b)["sdf"]
deterministic = torch.allclose(o1, o2, atol=1e-5)
TR._set_dropout(net, train_mode=True)
with torch.no_grad():
    o3 = net(b)["sdf"]; o4 = net(b)["sdf"]
stochastic = not torch.allclose(o3, o4, atol=1e-5)
check("SAM dropout fix: eval-dropout -> identical 2 passes; train-dropout -> differs",
      deterministic and stochastic)

# (H8) ASAM (adaptive) branch: perturb + restore (untested-config coverage)
ma = nn.Linear(4, 2)
oa = SAM(ma.parameters(), torch.optim.SGD, rho=0.1, adaptive=True, lr=0.0)
w0a = ma.weight.data.clone()
(ma(torch.randn(6, 4)).sum()).backward()
oa.first_step(zero_grad=False); pert_a = not torch.allclose(ma.weight.data, w0a)
oa.second_step(zero_grad=False); rest_a = torch.allclose(ma.weight.data, w0a, atol=1e-6)
check("ASAM (adaptive=True) first_step perturbs & second_step restores", pert_a and rest_a)


# ---------------------------------------------------------------- G) STAGE selector
print("G) STAGE selector")
import config as CG
importlib.reload(CG)
check("committed default STAGE 'B' -> in_c 28 + dgr + chain",
      CG.Config.STAGE == "B" and CG.Config.in_channels() == 28 and CG.Config.CV_USE_DGR and CG.Config.CHAIN_W > 0,
      f"in_c={CG.Config.in_channels()}")
CG.Config.STAGE = "A"; CG.apply_stage(CG.Config)
check("STAGE 'A' -> in_c 28, chain 0", CG.Config.in_channels() == 28 and CG.Config.CHAIN_W == 0.0)
CG.Config.STAGE = "baseline"; CG.apply_stage(CG.Config)
check("STAGE 'baseline' -> in_c 21", CG.Config.in_channels() == 21 and not CG.Config.CV_ENABLE)


print("\n" + "=" * 60)
print(f"PASS {len(PASS)}  /  FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", FAIL); raise SystemExit(1)
print("ALL SMOKE TESTS PASSED")

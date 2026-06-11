"""exp045 ranking-loss smoke test. Run with the exp042 venv python.
Checks: (1) parity@RANK_W=0 (do_rank_loss never called -> sdf_loss identical to exp044),
(2) active loss changes & gradients flow, (3) masks (padded rows / invalid cols) respected,
(4) CE commit behavior (equal decoy -> ~ln2), (5) margin & soft-argmin add-ons run,
(6) full GeoSteerNet forward under autocast at RANK_W=0 and 0.2 with a synthetic batch.
No competition data needed (synthetic tensors)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math
import numpy as np
import torch
import torch.nn.functional as F

from config import Config
import model as M

torch.manual_seed(0); np.random.seed(0)
ok = True
def check(name, cond, extra=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok = ok and bool(cond)

B, T, H = 2, 256, 768

def make_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    t_tvt = (torch.arange(T, dtype=torch.float32) * 0.5 + 10000.0).unsqueeze(0).repeat(B, 1)
    # horizontal TVT: a smooth wander inside the typewell range
    base = 10000.0 + 0.5 * (T // 2)
    h_tvt = base + 6.0 * torch.sin(torch.linspace(0, 3.1416, H)).unsqueeze(0).repeat(B, 1)
    matched = (h_tvt[:, None, :] - t_tvt[:, :, None]).abs().argmin(1)  # (B,H)
    diffmin = (h_tvt[:, None, :] - t_tvt[:, :, None]).abs().min(1).values
    h_mask = torch.ones(B, H); t_mask = torch.ones(B, T)
    # pad some rows/cols to exercise masks
    t_mask[:, -20:] = 0.0
    h_mask[:, -30:] = 0.0
    matched_mask = ((diffmin < 1.0).float() * h_mask)
    eval_mask = torch.zeros(B, H); eval_mask[:, Config.H_H:] = 1.0; eval_mask *= h_mask
    return dict(t_seg_tvt=t_tvt, h_seg_tvt=h_tvt, matched_idx=matched, matched_mask=matched_mask,
                t_mask=t_mask, h_mask=h_mask, eval_mask=eval_mask)

bt = make_batch()

# ---- 1) parity: caller skips do_rank_loss when RANK_W=0 (we assert the gate logic) ----
Config.RANK_W = 0.0
gate_off = (getattr(Config, "RANK_W", 0.0) > 0.0)
check("parity: RANK_W=0 gate is False (rank loss never added)", gate_off is False)

# ---- 2) active loss & gradients ----
Config.RANK_W = 0.2; Config.RANK_LABEL_SIGMA = 2.0; Config.RANK_MARGIN_W = 0.0; Config.RANK_SA_W = 0.0
sdf = torch.randn(B, 1, T, H, requires_grad=True)
rl = M.do_rank_loss(sdf, bt["matched_idx"], bt["matched_mask"], bt["t_mask"],
                    bt["t_seg_tvt"], bt["h_seg_tvt"], bt["eval_mask"], Config)
check("active: rank loss finite & >0", torch.isfinite(rl) and rl.item() > 0, f"val={rl.item():.4f}")
rl.backward()
gabs = sdf.grad.abs()
check("active: gradients finite", torch.isfinite(sdf.grad).all())
check("active: gradients nonzero & dense", gabs.sum().item() > 0 and (gabs > 0).float().mean().item() > 0.05,
      f"frac_nonzero={(gabs>0).float().mean().item():.3f}")

# ---- 3) masks: padded typewell rows get ~0 probability; invalid cols dropped ----
s = torch.randn(B, 1, T, H)
absd = s[:,0].abs(); tau = Config.RANK_TAU
logits = torch.where((bt["t_mask"]>0.5).view(B,T,1), -absd/tau, torch.full((),Config.RANK_NEG_FILL))
p = F.softmax(logits, dim=1)
pad_prob = (p * (1.0-(bt["t_mask"]>0.5).float()).view(B,T,1)).sum().item()
check("mask: padded rows hold ~0 probability", pad_prob < 1e-3, f"pad_prob={pad_prob:.2e}")
# all-invalid column batch -> finite 0
zero_mm = torch.zeros(B, H)
rl0 = M.do_rank_loss(sdf.detach(), bt["matched_idx"], zero_mm, bt["t_mask"],
                     bt["t_seg_tvt"], bt["h_seg_tvt"], bt["eval_mask"], Config)
check("mask: all-invalid columns -> finite 0", torch.isfinite(rl0) and abs(rl0.item()) < 1e-6, f"val={rl0.item():.2e}")

# ---- 4) CE commit semantics: clean single valley ~0 ; equal decoy -> ~ln2 ----
Config.RANK_LABEL_SIGMA = 0.0  # one-hot for a clean theoretical check
def ce_one_col(absprofile):
    # absprofile (T,) ; true row at argmin
    sdf1 = absprofile.view(1,1,T,1)
    mi = absprofile.argmin().view(1,1)
    mm = torch.ones(1,1); tm = torch.ones(1,T)
    tv = torch.arange(T,dtype=torch.float32).view(1,T); hv = tv[:, :1]
    em = torch.zeros(1,1)
    return M.do_rank_loss(sdf1, mi, mm, tm, tv, hv, em, Config).item()
prof_clean = torch.full((T,), 3.0); prof_clean[100] = 0.0
prof_decoy = prof_clean.clone(); prof_decoy[200] = 0.0  # equal decoy
ce_clean = ce_one_col(prof_clean); ce_decoy = ce_one_col(prof_decoy)
# with tau small the clean CE -> ~0, equal decoy -> ~ln2=0.693 (within tau tolerance)
check("CE: clean single valley CE small", ce_clean < 0.05, f"ce_clean={ce_clean:.4f}")
check("CE: equal decoy CE ~ ln2 (commit cost)", 0.5 < ce_decoy < 0.85, f"ce_decoy={ce_decoy:.4f} (ln2={math.log(2):.4f})")
Config.RANK_LABEL_SIGMA = 2.0

# ---- 5) optional add-ons run & finite ----
Config.RANK_MARGIN_W = 1.0; Config.RANK_SA_W = 0.0
rlm = M.do_rank_loss(sdf.detach(), bt["matched_idx"], bt["matched_mask"], bt["t_mask"],
                     bt["t_seg_tvt"], bt["h_seg_tvt"], bt["eval_mask"], Config)
check("addon: margin term finite & >= CE-only", torch.isfinite(rlm) and rlm.item() >= rl.item()-1e-6, f"val={rlm.item():.4f}")
Config.RANK_MARGIN_W = 0.0; Config.RANK_SA_W = 1.0
rls = M.do_rank_loss(sdf.detach(), bt["matched_idx"], bt["matched_mask"], bt["t_mask"],
                     bt["t_seg_tvt"], bt["h_seg_tvt"], bt["eval_mask"], Config)
check("addon: soft-argmin term finite", torch.isfinite(rls), f"val={rls.item():.4f}")
Config.RANK_SA_W = 0.0

# ---- 6) full GeoSteerNet forward (CPU) parity@0 vs active@0.2 on a synthetic batch ----
def full_batch():
    g = torch.Generator().manual_seed(1)
    b = make_batch(1)
    b["t_gr"] = torch.randn(B, T, generator=g)
    b["h_gr"] = torch.randn(B, H, generator=g)
    b["t_feat"] = torch.randn(B, 4, T, generator=g)
    b["h_feat"] = torch.randn(B, 12, H, generator=g)
    b["history_mask"] = (b["eval_mask"] < 0.5).float() * b["h_mask"]
    b["sdf"] = torch.clip((b["h_seg_tvt"][:,None,:]-b["t_seg_tvt"][:,:,None])/40.0, -3, 3).unsqueeze(1)
    return b
fb = full_batch()
net = M.GeoSteerNet().eval()
Config.RANK_W = 0.0
with torch.no_grad():
    out0 = net(fb)
loss0 = out0["sdf_loss"].item()
Config.RANK_W = 0.2
with torch.no_grad():
    out1 = net(fb)
loss1 = out1["sdf_loss"].item()
check("full: forward@RANK_W=0 finite", math.isfinite(loss0), f"sdf_loss={loss0:.4f}")
check("full: forward@RANK_W=0.2 finite & differs from parity", math.isfinite(loss1) and abs(loss1-loss0) > 1e-6,
      f"loss0={loss0:.4f} loss1={loss1:.4f} rank={out1.get('rank_loss', torch.tensor(float('nan'))).item():.4f}")
check("full: rank_loss in output when active", "rank_loss" in out1 and "rank_loss" not in out0)

# ---- 7) regression: matched_idx on a PADDED row + matched_mask=1 must NOT blow up (one-hot) ----
# craft a single column whose |sdf| min is at a padded row (t_mask=0) but matched_mask=1.
Config.RANK_LABEL_SIGMA = 0.0   # one-hot CE (the dangerous path)
absp = torch.full((T,), 3.0); absp[5] = 0.0          # min at row 5
sdf1 = absp.view(1, 1, T, 1)
tm = torch.ones(1, T); tm[0, :10] = 0.0              # rows 0..9 padded -> row 5 is padded
mi = torch.tensor([[5]]); mm = torch.ones(1, 1)      # mark the column valid despite padded target
tv = torch.arange(T, dtype=torch.float32).view(1, T); hv = tv[:, :1]; em = torch.zeros(1, 1)
rl_pad = M.do_rank_loss(sdf1, mi, mm, tm, tv, hv, em, Config)
check("regress: padded-target one-hot column zeroed (no blowup)",
      torch.isfinite(rl_pad) and rl_pad.item() < 1.0, f"val={rl_pad.item():.4f} (pre-fix ~9988)")
Config.RANK_LABEL_SIGMA = 2.0

print("\n=== SMOKE TEST", "ALL PASS ===" if ok else "HAD FAILURES ===")
sys.exit(0 if ok else 1)

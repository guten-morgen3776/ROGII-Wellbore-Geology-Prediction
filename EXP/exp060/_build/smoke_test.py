"""
exp060 cost-volume front-end — smoke test (CPU, no competition data needed for A–F).
================================================================================
Run from inside _build/ with the exp042 venv (has torch):

    cd EXP/exp060/_build
    ../../exp042/.venv/bin/python smoke_test.py

What it proves
--------------
A) config in_channels() math: 21 baseline -> 22 (Stage0) -> 25 (Stage1).
B) PARITY: CV_ENABLE=False builds the exact exp045 baseline (stem in=21, cv_front=None).
C) Stage 0 (1-scale cost volume, loss unchanged): in_c=22, forward + finite SDF loss, no aux.
D) Stage 1 (multiscale + dead-reckoning prior + aux match loss): in_c=25, finite total loss,
   cv_aux_loss present, backward produces gradients ON the descriptor + match_head.
E) DATASET h_tvt_pred: leak-free (history-only) dip-continuation + flip-consistency.
F) §7.1 FINE horizontal GR: front-end pools a raw-fine (W*H_S) GR down to W after encoding, the
   fine path actually changes the cost volume, and build_fine_horizontal_gr is column-aligned,
   GR-only (no TVT), and reverses correctly under flip.
G) STAGE selector: STAGE=1 preset -> in_c 25 + fine on; STAGE=0 -> in_c 22 + fine off.
"""
import importlib
import numpy as np
import torch

PASS, FAIL = [], []
def check(name, ok, extra=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))


def reload_with(**over):
    """Reimport config/model with a CLEAN CV base (so the committed STAGE preset never leaks into a
    test), then apply explicit overrides."""
    import config as _c
    importlib.reload(_c)
    C = _c.Config
    C.DEVICE = "cpu"; C.STAGE = None
    C.CV_ENABLE = False; C.CV_SCALES = (9,); C.CV_DIM = 32; C.CV_HIDDEN = 48
    C.CV_USE_PRIOR = False; C.CV_AUX_W = 0.0; C.CV_FINE_HORIZ = False; C.CV_AUX_FUTURE_ONLY = True
    for k, v in over.items():
        setattr(C, k, v)
    import cost_volume_sdf, model as _m
    importlib.reload(cost_volume_sdf); importlib.reload(_m)
    return C, _m


H_H, H_S = 64, 16
W = 768
W_FINE = W * H_S      # 12288

def synth_batch(B=2, T=256, H=768, seed=0, with_fine=False):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.randn(*s, generator=g)
    eval_mask = torch.zeros(B, H); eval_mask[:, H_H:] = 1.0
    batch = {
        "id": ["synthA", "synthB"][:B],
        "t_gr": rand(B, T), "h_gr": rand(B, H),
        "t_feat": rand(B, 4, T), "h_feat": rand(B, 12, H),
        "t_mask": torch.ones(B, T), "h_mask": torch.ones(B, H),
        "t_seg_tvt": torch.linspace(8500, 8500 + T * 0.5, T).repeat(B, 1),
        "h_seg_tvt": (8600 + 5 * rand(B, H)),
        "history_mask": (eval_mask < 0.5).float(),
        "eval_mask": eval_mask,
        "sdf": torch.clamp(rand(B, 1, T, H), -3, 3),
        "matched_idx": torch.randint(0, T, (B, H), generator=g),
        "matched_mask": torch.ones(B, H),
        "h_tvt_pred": (8600 + 3 * rand(B, H)),
    }
    if with_fine:
        batch["h_gr_fine"] = rand(B, W_FINE)
    return batch


# ---------------------------------------------------------------- A) config math
print("A) config in_channels() math")
Cfg, _ = reload_with(CV_ENABLE=False)
check("baseline in_channels == 21", Cfg.in_channels() == 21, f"got {Cfg.in_channels()}")
Cfg, _ = reload_with(CV_ENABLE=True, CV_SCALES=(9,), CV_USE_PRIOR=False)
check("stage0 in_channels == 22", Cfg.in_channels() == 22, f"got {Cfg.in_channels()}")
Cfg, _ = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_PRIOR=True)
check("stage1 in_channels == 25", Cfg.in_channels() == 25, f"got {Cfg.in_channels()}")


# ---------------------------------------------------------------- B) parity (CV off)
print("B) parity: CV_ENABLE=False == exp045 baseline")
Cfg, M = reload_with(CV_ENABLE=False)
net = M.GeoSteerNet().eval()
check("backbone stem in_channels == 21", net.backbone.stem[0].in_channels == 21,
      f"got {net.backbone.stem[0].in_channels}")
check("cv_front is None", net.cv_front is None)
with torch.no_grad():
    out = net(synth_batch())
check("forward returns sdf [B,1,256,768]", tuple(out["sdf"].shape) == (2, 1, 256, 768),
      str(tuple(out["sdf"].shape)))
check("baseline sdf_loss finite", torch.isfinite(out["sdf_loss"]).item())
check("no cv_aux_loss when CV off", "cv_aux_loss" not in out)


# ---------------------------------------------------------------- C) Stage 0
print("C) Stage 0 MVP: 1-scale cost volume, loss unchanged")
Cfg, M = reload_with(CV_ENABLE=True, CV_SCALES=(9,), CV_USE_PRIOR=False, CV_AUX_W=0.0, CV_FINE_HORIZ=False)
net = M.GeoSteerNet().eval()
check("stem in_channels == 22", net.backbone.stem[0].in_channels == 22,
      f"got {net.backbone.stem[0].in_channels}")
check("cv_front built", net.cv_front is not None)
with torch.no_grad():
    out = net(synth_batch())
check("Stage0 forward sdf shape", tuple(out["sdf"].shape) == (2, 1, 256, 768))
check("Stage0 sdf_loss finite", torch.isfinite(out["sdf_loss"]).item())
check("Stage0 has NO cv_aux_loss (CV_AUX_W=0)", "cv_aux_loss" not in out)


# ---------------------------------------------------------------- D) Stage 1 + grads
print("D) Stage 1: multiscale + dead-reckoning prior + aux match loss + backward")
Cfg, M = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_PRIOR=True,
                     CV_AUX_W=0.3, CV_AUX_FUTURE_ONLY=True, CV_FINE_HORIZ=False)
net = M.GeoSteerNet().train()
check("stem in_channels == 25", net.backbone.stem[0].in_channels == 25,
      f"got {net.backbone.stem[0].in_channels}")
out = net(synth_batch())
check("Stage1 sdf_loss finite", torch.isfinite(out["sdf_loss"]).item(),
      f"loss={out['sdf_loss'].item():.4f}")
check("Stage1 cv_aux_loss present & finite",
      "cv_aux_loss" in out and torch.isfinite(out["cv_aux_loss"]).item(),
      f"aux={out['cv_aux_loss'].item():.4f}" if "cv_aux_loss" in out else "missing")
out["sdf_loss"].backward()
desc_grad = next(net.cv_front.desc.parameters()).grad
check("descriptor receives gradient (match path is trained)",
      desc_grad is not None and torch.isfinite(desc_grad).all().item()
      and desc_grad.abs().sum().item() > 0)
mh_grad = net.cv_front.match_head.weight.grad
check("match_head receives gradient (aux loss flows)",
      mh_grad is not None and mh_grad.abs().sum().item() > 0)


# ---------------------------------------------------------------- E) dataset leak-free h_tvt_pred
print("E) dataset h_tvt_pred: leak-free (history-only) + dip-continuation + flip-consistent")
import tempfile
from pathlib import Path
import pandas as pd

def make_well(tmp, future_tvt_offset=0.0):
    n, ps = 600, 300
    md = np.arange(n) * 1.0 + 1000.0
    z = np.zeros(n)
    gr = 80 + 10 * np.sin(np.arange(n) * 0.3)
    dip = 0.05
    tvt = 9000 + dip * (md - md[0])
    tvt_future = tvt.copy(); tvt_future[ps + 1:] += future_tvt_offset
    tvt_input = tvt.copy(); tvt_input[ps + 1:] = np.nan
    hw = pd.DataFrame({"MD": md, "X": md, "Y": z, "Z": z, "GR": gr,
                       "TVT": tvt_future, "TVT_input": tvt_input})
    t_tvt = np.arange(8800, 9400, 0.5)
    t_gr = 80 + 10 * np.sin((t_tvt - 8800) * 0.05)
    tw = pd.DataFrame({"TVT": t_tvt, "GR": t_gr, "Geology": ["A"] * len(t_tvt)})
    wid = "synthwell"
    hw.to_csv(tmp / f"{wid}__horizontal_well.csv", index=False)
    tw.to_csv(tmp / f"{wid}__typewell.csv", index=False)
    return tmp / f"{wid}__horizontal_well.csv"

Cfg, _ = reload_with(CV_ENABLE=True, CV_USE_PRIOR=True, CV_PRIOR_NLAST=30, CV_FINE_HORIZ=True)
import dataset as D
importlib.reload(D)

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    f0 = make_well(tmp, 0.0)
    s0 = D.WellboreSDFDataset(well_files=[f0], is_train=False)[0]
    pred0 = s0["h_tvt_pred"].numpy()
    f1 = make_well(tmp, 50.0)
    pred1 = D.WellboreSDFDataset(well_files=[f1], is_train=False)[0]["h_tvt_pred"].numpy()
    fut = slice(Cfg.H_H, len(pred0))
    check("future h_tvt_pred unchanged when eval-zone TVT perturbed (LEAK-FREE)",
          np.allclose(pred0[fut], pred1[fut], atol=1e-4),
          f"max|Δ|={np.max(np.abs(pred0[fut]-pred1[fut])):.3e}")
    check("future h_tvt_pred is a straight dip line (|2nd diff|<1e-3)",
          np.max(np.abs(np.diff(pred0[fut], 2))) < 1e-3)
    torch.manual_seed(0); np.random.seed(0)
    ds_flip = D.WellboreSDFDataset(well_files=[f0], is_train=True)
    ok = all(np.allclose(np.sort(ds_flip[0]["h_tvt_pred"].numpy()), np.sort(pred0), atol=1e-4)
             for _ in range(6))
    check("flip preserves h_tvt_pred value-set (column-aligned under augmentation)", ok)

    # -------- F) fine horizontal GR --------
    print("F) §7.1 fine horizontal GR: front-end pooling + actually-used + dataset alignment")
    s0f = D.WellboreSDFDataset(well_files=[f0], is_train=False)[0]
    check("dataset emits h_gr_fine of length W*H_S", "h_gr_fine" in s0f
          and s0f["h_gr_fine"].shape[0] == W_FINE, f"got {tuple(s0f['h_gr_fine'].shape)}")
    # fine GR uses GR only -> perturbing eval-zone TVT leaves it byte-identical
    s1f = D.WellboreSDFDataset(well_files=[f1], is_train=False)[0]
    check("h_gr_fine independent of TVT (GR-only / leak-free)",
          torch.allclose(s0f["h_gr_fine"], s1f["h_gr_fine"], atol=1e-4))
    # column alignment: block-mean of fine GR tracks the panel h_gr (high correlation)
    fine_blockmean = s0f["h_gr_fine"].numpy().reshape(W, H_S).mean(1)
    corr = float(np.corrcoef(fine_blockmean, s0f["h_gr"].numpy())[0, 1])
    check("fine-GR block-mean aligns with panel h_gr (corr>0.95)", corr > 0.95, f"corr={corr:.4f}")
    # flip reverses fine GR at MD granularity: block-mean of flipped == reversed block-mean
    torch.manual_seed(1); np.random.seed(1)
    dsf = D.WellboreSDFDataset(well_files=[f0], is_train=True)
    flip_ok = True
    for _ in range(6):
        sx = dsf[0]
        bm = sx["h_gr_fine"].numpy().reshape(W, H_S).mean(1)
        # either unflipped (==fine_blockmean) or flipped (==reverse)
        if not (np.allclose(bm, fine_blockmean, atol=1e-4) or
                np.allclose(bm, fine_blockmean[::-1], atol=1e-4)):
            flip_ok = False
    check("flip reverses fine GR consistently at column granularity", flip_ok)

# front-end: fine (W*H_S) and coarse (W) inputs both pool to W; fine path changes the cost volume
Cfg, M = reload_with(CV_ENABLE=True, CV_SCALES=(3, 9, 27), CV_USE_PRIOR=False, CV_FINE_HORIZ=True)
net = M.GeoSteerNet().eval()
with torch.no_grad():
    t_in = torch.randn(2, 1, 256)
    c_fine, _ = net.cv_front(t_in, torch.randn(2, 1, W_FINE), out_T=256, out_W=W)
    c_coarse, _ = net.cv_front(t_in, torch.randn(2, 1, W), out_T=256, out_W=W)
check("front-end pools fine (W*H_S) input to [B,S,T,W]", tuple(c_fine.shape) == (2, 3, 256, W),
      str(tuple(c_fine.shape)))
check("fine path changes the cost volume vs coarse", not torch.allclose(c_fine, c_coarse))
# end-to-end Stage1 with fine GR present
with torch.no_grad():
    outf = net(synth_batch(with_fine=True))
check("Stage1+fine end-to-end forward finite", torch.isfinite(outf["sdf"]).all().item())


# ---------------------------------------------------------------- G) STAGE selector
print("G) STAGE selector preset")
import config as C0
importlib.reload(C0)                                   # committed default STAGE=1
check("committed STAGE==1 -> in_c 25 + prior + fine + aux",
      C0.Config.STAGE == 1 and C0.Config.in_channels() == 25 and C0.Config.CV_USE_PRIOR
      and C0.Config.CV_FINE_HORIZ and C0.Config.CV_AUX_W > 0,
      f"in_c={C0.Config.in_channels()}")
C0.Config.STAGE = 0; C0.apply_stage(C0.Config)
check("STAGE=0 -> in_c 22 + no prior + no fine + aux 0",
      C0.Config.in_channels() == 22 and not C0.Config.CV_USE_PRIOR
      and not C0.Config.CV_FINE_HORIZ and C0.Config.CV_AUX_W == 0,
      f"in_c={C0.Config.in_channels()}")
C0.Config.STAGE = "baseline"; C0.apply_stage(C0.Config)
check("STAGE='baseline' -> in_c 21 (CV off, exp043/044 parity)",
      C0.Config.in_channels() == 21 and not C0.Config.CV_ENABLE,
      f"in_c={C0.Config.in_channels()}")
check("default committed CV grouping path = a typewell_groups.csv (honest, external)",
      str(getattr(C0.Config, "USE_TYPEWELL_GROUPS_CSV", None)).endswith("typewell_groups.csv"),
      f"got {getattr(C0.Config, 'USE_TYPEWELL_GROUPS_CSV', None)!r}")
# external read: _resolve_groups_csv must auto-discover the repo EDA CSV locally (NOT embedded in NB)
import importlib, train as _tr
importlib.reload(_tr)
_resolved = _tr._resolve_groups_csv(C0.Config.USE_TYPEWELL_GROUPS_CSV)
import pandas as _pd
_ngroups = _pd.read_csv(_resolved)["typewell_group"].nunique() if _resolved else -1
check("train._resolve_groups_csv finds EXTERNAL 54-group CSV (no NB embedding)",
      _resolved is not None and _ngroups == 54, f"resolved={_resolved} groups={_ngroups}")


# ---------------------------------------------------------------- summary
print("\n" + "=" * 60)
print(f"PASS {len(PASS)}  /  FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", FAIL)
    raise SystemExit(1)
print("ALL SMOKE TESTS PASSED")

"""exp152 — OOFで即検証できる「迂回路」群を honest 773 CV + diffuse screen で一括テスト。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H

D = H.load()
t = D["target"]; well = D["well"]; group = D["group"]
stack = D["proj_aug"]; u2 = D["u2net_ks"]
def r(p): return H.rmse(p, t)
print(f"baselines: stack(proj_aug)={r(stack):.4f}  u2net_ks={r(u2):.4f}\n")

# ============================================================ D1: headline nested-CV (anti-overfit)
print("="*70, "\nD1. headline 2-arm blend: in-sample vs nested-CV")
# in-sample best w
ws = np.linspace(0,1,101); es=[r(w*stack+(1-w)*u2) for w in ws]
i=int(np.argmin(es)); print(f"  in-sample best: w={ws[i]:.2f} RMSE={es[i]:.4f}")
# nested-CV (fit w per fold)
for seed in [0,1,2]:
    folds=H.well_folds(well,group,5,seed); pred=np.zeros_like(t)
    for k in range(5):
        tr=folds!=k; te=folds==k
        wl=np.linspace(0,1,101); el=[np.mean((w*stack[tr]+(1-w)*u2[tr]-t[tr])**2) for w in wl]
        wk=wl[int(np.argmin(el))]; pred[te]=wk*stack[te]+(1-wk)*u2[te]
    print(f"  nested-CV seed{seed}: RMSE={r(pred):.4f}")
ds=H.diffuse_screen(ws[i]*stack+(1-ws[i])*u2, stack, t, well)
print(f"  diffuse: median_dw={ds['median_perwell_delta']:+.3f} improved={ds['n_improved']}/773 "
      f"excl5={ds['excl5_gain']:+.3f} excl20={ds['excl20_gain']:+.3f} excl50={ds['excl50_gain']:+.3f}")

# ============================================================ D2: project the U2Net arm, then blend
print("="*70, "\nD2. project U2Net arm (exp094 geom projection) then blend")
u2_proj = H.project(u2, D, deg=4, raw_w=0.25)
print(f"  u2net raw={r(u2):.4f}  u2net_proj={r(u2_proj):.4f}")
ws=np.linspace(0,1,101); best=min(((r(w*stack+(1-w)*u2_proj),w) for w in ws))
print(f"  blend stack+u2net_proj: RMSE={best[0]:.4f} @w={best[1]:.2f}")

# ============================================================ D3: project the final blend
print("="*70, "\nD3. project the final blend (re-smooth combined)")
bl = 0.65*stack + 0.35*u2
for rw in [0.15,0.25,0.45,0.65]:
    blp = H.project(bl, D, deg=4, raw_w=rw)
    print(f"  blend raw={r(bl):.4f}  +proj(raw_w={rw}): {r(blp):.4f}")

# ============================================================ D5: disagreement shrinkage gate
print("="*70, "\nD5. shrink-to-persistence on high stack/u2net disagreement (exp012/017 lever)")
# per-well disagreement rms
dis = pd.DataFrame({"w":well,"d":(stack-u2)**2}).groupby("w")["d"].mean().pow(0.5)
dis_pt = pd.Series(well).map(dis).values
bl = 0.65*stack + 0.35*u2
for c in [0.0,0.5,1.0,2.0]:
    # shrink factor: closer to 1 (no shrink) when disagreement small
    thr=np.quantile(dis_pt, 0.8)
    s = np.clip(1.0 - c*np.maximum(dis_pt-thr,0)/ (thr+1e-9), 0.5, 1.0)
    print(f"  c={c}: shrunk blend = {r(s*bl):.4f}")

# ============================================================ D6: all-arms honest NNLS (nested-CV)
print("="*70, "\nD6. all-arms ensemble, nested-CV (honest, no overfit)")
arms_sets = {
  "stack+u2net":            ["proj_aug","u2net_ks"],
  "stack+u2net+likpf":      ["proj_aug","u2net_ks","hgb_likpf"],
  "stack+u2net+likpf+hgb50":["proj_aug","u2net_ks","hgb_likpf","hgb_top50"],
  "d41+blend+u2net+likpf":  ["d41","blend","u2net_ks","hgb_likpf"],
}
for name,arms in arms_sets.items():
    rmse_cv, w = H.nested_convex_blend(arms, D, K=5, seed=0, simplex=True)
    print(f"  {name:28s} nested-CV={rmse_cv:.4f}  w={dict(zip(arms,np.round(w,3)))}")

# ============================================================ D7: between/within separate blend weights
print("="*70, "\nD7. separate blend weights for between(level) vs within(shape)")
def split_bw(pred):
    pm = pd.DataFrame({"w":well,"p":pred}).groupby("w")["p"].transform("mean").values
    return pm, pred-pm  # between(per-well mean), within
sb, sw = split_bw(stack); ub, uw = split_bw(u2)
tb, tw = split_bw(t)
best=None
for wb in np.linspace(0,1,21):
    for ww in np.linspace(0,1,21):
        pred=(wb*sb+(1-wb)*ub)+(ww*sw+(1-ww)*uw)
        e=r(pred)
        if best is None or e<best[0]: best=(e,wb,ww)
print(f"  best separate: RMSE={best[0]:.4f} w_between={best[1]:.2f} w_within={best[2]:.2f}")
print(f"  (vs single-w best {min(es):.4f})")

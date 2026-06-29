"""exp152 — 訂正: full64(LB11.673失敗)でなく転移する U2Net arm(refined31/full56)でブレンド再評価。
   diffuse_screenが見落とした『同一分割dSSEテール』=ブレンドが新たに壊す井 を正しく screen する。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H

D = H.load(); t = D["target"]; well = D["well"]
stack = D["proj_aug"]                       # OOF 8.151 (leaked gate) / clean ~8.229
full64 = D["u2net_ks"]                       # 8.579  -> LB 11.673 (FAILED)
def r(p): return H.rmse(p, t)

def load_u2(path):
    u = pd.read_csv(path)
    assert np.all(well == u["wid"].values.astype("U8")), f"align fail {path}"
    return (u["pred_tvt"].values - u["true_tvt"].values) + t   # predicted delta

ref31 = load_u2("EXP/exp137/retrain/keep_pos/oof.csv")   # 9.304 -> LB 9.158 (transfers)
full56 = load_u2("EXP/exp137/retrain/full56/oof.csv")    # 9.469 -> LB 9.313 (transfers)

print("arm sanity:", f"stack={r(stack):.4f} ref31={r(ref31):.4f} full56={r(full56):.4f} full64={r(full64):.4f}\n")

def dsse_tail_screen(blend, base, name):
    """同一分割 dSSE テール: ブレンドが base より悪化させた井のうち、worst が pooled をどれだけ押し上げるか。
       full64の失敗(新破滅井)を捕捉する正しい screen。"""
    rb = H.perwell_rmse(blend, t, well); rs = H.perwell_rmse(base, t, well)
    npt = pd.Series(well).value_counts()
    # SSE per well
    sse_b = (rb**2)*npt.reindex(rb.index).values
    sse_s = (rs**2)*npt.reindex(rs.index).values
    dsse = pd.Series(sse_b - sse_s, index=rb.index)   # >0 = blend worse on this well
    worsened = dsse[dsse>0].sort_values(ascending=False)
    # how concentrated is the harm? top-K worsened wells' share of total positive dSSE
    tot_harm = worsened.sum()
    print(f"  [{name}] pooled blend={r(blend):.4f} base={r(base):.4f} | "
          f"wells_worsened={len(worsened)} top5_harm_share={worsened.head(5).sum()/max(tot_harm,1e-9):.2%}")
    # max single-well RMSE created by blend that base didn't have
    new_bad = (rb - rs).sort_values(ascending=False)
    print(f"        worst NEW per-well RMSE jumps (blend-base): {new_bad.head(5).round(1).to_dict()}")
    print(f"        max blend per-well RMSE={rb.max():.1f} (base max={rs.max():.1f})  "
          f"n wells blend>20ft={int((rb>20).sum())} (base={int((rs>20).sum())})")

print("="*70,"\nFAILED arm (full64) — does the correct screen flag it?")
b64 = 0.65*stack + 0.35*full64
dsse_tail_screen(b64, stack, "stack+full64 w0.65")

print("="*70,"\nTRANSFERABLE arms — blend sweeps")
for name, arm in [("ref31", ref31), ("full56", full56)]:
    ws = np.linspace(0,1,101); es=[r(w*stack+(1-w)*arm) for w in ws]
    i=int(np.argmin(es))
    # projected arm
    arm_p = H.project(arm, D, deg=4, raw_w=0.35)
    esp=[r(w*stack+(1-w)*arm_p) for w in ws]; ip=int(np.argmin(esp))
    print(f"\n[{name}] corr_resid(stack,arm)={np.corrcoef(stack-t,arm-t)[0,1]:.3f}")
    print(f"  raw   : best w_stack={ws[i]:.2f} -> {es[i]:.4f}   (arm {r(arm):.3f})")
    print(f"  proj  : arm_proj {r(arm_p):.3f}, best w_stack={ws[ip]:.2f} -> {esp[ip]:.4f}")
    bl = ws[ip]*stack + (1-ws[ip])*arm_p
    ds=H.diffuse_screen(bl, stack, t, well)
    print(f"  diffuse: median_dw={ds['median_perwell_delta']:+.3f} improved={ds['n_improved']}/773 "
          f"excl50={ds['excl50_gain']:+.3f}")
    dsse_tail_screen(bl, stack, f"stack+{name}_proj w{ws[ip]:.2f}")

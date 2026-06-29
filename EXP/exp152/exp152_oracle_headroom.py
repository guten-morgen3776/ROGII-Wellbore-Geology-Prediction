"""
exp152 NEW-ARM detour — Oracle headroom from adding a 3rd arm.

Question: the current best blend (proj_aug ⊕ u2net_ks, honest 7.977) is dominated by
stack(GBDT/PF/UK) + U2Net(CNN), residual corr 0.838 (NOT orthogonal). How much would a
hypothetical 3rd arm of pooled RMSE R and residual-corr rho (with the current blend's residual)
reduce the pooled CV?

We derive the 2-arm convex-blend oracle floor analytically in residual space, then sweep (R, rho).
This bounds the EV of training any new model class before we spend GPU on it.
"""
import numpy as np, sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H

D = H.load()
t = D["target"]
N = len(t)

# ---- current best blend (proj_aug ⊕ u2net_ks), honest nested-CV ~7.977; build the in-sample
#      optimal 2-arm convex blend as the "current blend" residual reference.
def best_convex2(a, b, t):
    # min_w ||w a + (1-w) b - t||; closed form
    d = a - b
    w = np.dot(t - b, d) / np.dot(d, d)
    w = min(max(w, 0.0), 1.0)
    p = w * a + (1 - w) * b
    return p, w

cur, wblend = best_convex2(D["proj_aug"], D["u2net_ks"], t)
r_cur = H.rmse(cur, t)
res_cur = cur - t                      # current blend residual
sd_cur = res_cur.std()
print(f"current blend (proj_aug⊕u2net_ks) in-sample RMSE={r_cur:.4f}  w(proj_aug)={wblend:.3f}")
print(f"   residual sd={sd_cur:.4f}  (RMSE if mean~0: {np.sqrt((res_cur**2).mean()):.4f})")

# verify residual corr between the two arms vs target (the 0.838 figure)
res_a = D["proj_aug"] - t
res_b = D["u2net_ks"] - t
print(f"   residual corr proj_aug vs u2net_ks = {np.corrcoef(res_a,res_b)[0,1]:.3f}")

# ---- Oracle: blend current(C) with a hypothetical arm X of residual rmse R, residual-corr rho.
# In residual space: e_C (known), e_X unknown with E[e_X^2]=R^2, corr(e_C,e_X)=rho.
# Optimal convex 2-arm blend (unconstrained, then we report convex too) variance:
#   min over w of Var(w e_X + (1-w) e_C)  [zero-mean approx; metric is sqrt(mean sq)]
# Using mean-square (not centered) is the true metric. We approximate with second moments:
#   m_CC = mean(e_C^2)=r_cur^2 ; m_XX = R^2 ; m_CX = rho * sqrt(m_CC*m_XX)  (defining rho on raw products)
# blended mean-sq(w) = w^2 m_XX + (1-w)^2 m_CC + 2 w(1-w) m_CX
# optimal w* = (m_CC - m_CX)/(m_CC + m_XX - 2 m_CX); floor mse = m_CC - (m_CC-m_CX)^2/(m_CC+m_XX-2m_CX)
def oracle_floor(r_cur, R, rho, convex=True):
    mCC = r_cur**2; mXX = R**2; mCX = rho*np.sqrt(mCC*mXX)
    denom = mCC + mXX - 2*mCX
    if denom <= 1e-9:
        return r_cur, 0.0
    w = (mCC - mCX)/denom
    if convex:
        w = min(max(w,0.0),1.0)
    mse = w*w*mXX + (1-w)*(1-w)*mCC + 2*w*(1-w)*mCX
    return np.sqrt(max(mse,0.0)), w

print("\n=== ORACLE HEADROOM: pooled RMSE after blending current(7.98) with arm(R,rho) ===")
print("(convex weights; rho = raw second-moment corr of residuals)")
Rs = [7.0, 8.0, 8.6, 9.0, 9.5, 10.0, 10.4, 11.0]
rhos = [0.5, 0.6, 0.7, 0.8, 0.838, 0.9]
hdr = "  R\\rho |" + "".join(f"{r:>8.2f}" for r in rhos)
print(hdr); print("  "+"-"*len(hdr))
for R in Rs:
    row=f"  {R:5.1f} |"
    for rho in rhos:
        f,w = oracle_floor(r_cur, R, rho)
        row += f"{f:>8.3f}"
    print(row)

# also show optimal weight on X for a few cells
print("\n  optimal weight w(X) for selected cells:")
for R in [8.6,10.4]:
    for rho in [0.6,0.7,0.838]:
        f,w=oracle_floor(r_cur,R,rho)
        print(f"    R={R} rho={rho}: floor={f:.3f}  w(X)={w:.3f}")

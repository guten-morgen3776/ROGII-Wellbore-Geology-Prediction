import numpy as np, pandas as pd, os
HERE=os.path.dirname(os.path.abspath('adv_mech.py'))
exec(open('adv_verify.py').read().split('# ================= headline')[0])  # reuse setup + loaders
# gate firing under global standardization (deploy-approx) alpha=1,tau=1
def fire(sig,alpha=1.0,tau=1.0):
    z=(sig-sig.mean())/(sig.std()+1e-9); g=np.clip(alpha*(z-tau),0,1); return g
br=np.sqrt(G[:,0,0]/np.maximum(n,1)); easy=br<8; collapse=br>18
for nm,sig in [('dis_base_combined',sig_bc),('dis_decorr_combined',sig_dc)]:
    g=fire(sig); f=g>1e-9
    print(f'{nm:22s} #fire={int(f.sum()):3d} easy_fire={int((f&easy).sum()):3d} collapse(base>18)_fire={int((f&collapse).sum()):3d}')
print(f'total: easy(base<8)={int(easy.sum())}  collapse(base>18)={int(collapse.sum())}')
# easy-well pooled after rescue (tw OOF) for BlendC and Winner
folds=make_folds('tw',0)
_,bc_sse,_=oof_rescue(sig_bc,vec(selector=1.0),vec(uk=1.0),1.0,folds)
_,win_sse,_=oof_rescue(sig_dc,vec(selector_decorr=1.0),vec(uk=1.0),1.0,folds)
ep_bc=np.sqrt(bc_sse[easy].sum()/n[easy].sum()); ep_win=np.sqrt(win_sse[easy].sum()/n[easy].sum())
print(f'easy-well pooled: BlendC={ep_bc:.4f}  Winner={ep_win:.4f}  (base easy={np.sqrt(G[easy,0,0].sum()/n[easy].sum()):.4f})')
# cross-check my OOF vs lib on one config to prove no divergence in method
import blend_lib8 as L
D=L.load(); f2=L.make_folds(D,'tw')
p_lib,_,_=L.rescue_oof(D,L.dis_w(D['G'],D['n'],L.decorr_vec(0.35),L.onehot('combined')),L.onehot('selector_decorr'),L.onehot('uk'),1.0,f2)
p_mine,_,_=oof_rescue(sig_dc,vec(selector_decorr=1.0),vec(uk=1.0),1.0,folds)
print(f'cross-check winner: mine={p_mine:.6f}  lib={p_lib:.6f}  identical folds? {np.array_equal(folds,f2)}')

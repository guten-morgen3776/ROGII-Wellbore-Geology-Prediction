"""
exp097 訂正確認 — workflow(敵対検証)の指摘を main-loop が再現:
 - 多峰(dominance)は至る所≈1で飽和=発散を判別しない背景定数(+0.412は人工物)
 - 発散は難易度(wide prior)が支配、GRは<8%
 - 過剰移動の honest(単一global-w)縮約ゲインは小さい
fig1 を訂正版に差し替え。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP/exp097"
m = pd.read_csv(OUT / "merged.csv")
ez = pd.read_csv(OUT / "easy_overmove.csv")

# --- 多峰は飽和(判別しない背景)
print("=== 多峰は背景定数(飽和) ===")
print(f"  dominance: median={m.dominance.median():.4f} mean={m.dominance_mean.mean():.3f}  "
      f"frac_ambig=1.0 の井 {100*(m.frac_ambig>=0.999).mean():.1f}%")
print(f"  raw ρ(frac_ambig,frac_div)={stats.spearmanr(m.frac_ambig,m.frac_seed_div).statistic:+.3f}  "
      f"(+0.412は定数列の線形残差化アーティファクト)")
# rank-partial(順位で残差化=正しい)
def rank_partial(a, ctrl, y):
    ra = stats.rankdata(m[a]); rc = stats.rankdata(m[ctrl]); ry = rank-0 if False else stats.rankdata(m[y])
    ra = ra - np.polyval(np.polyfit(rc, ra, 1), rc)
    ry = ry - np.polyval(np.polyfit(rc, ry, 1), rc)
    return stats.pearsonr(ra, ry).statistic
print(f"  rank-partial ρ(frac_ambig|persist,frac_div)={rank_partial('frac_ambig','persist_rmse','frac_seed_div'):+.3f} (真値≈null/負)")

# --- 発散の分散分解(難易度 vs GR)
def z(s): return (s-s.mean())/s.std()
def r2(cols):
    X=np.column_stack([z(m[c]) for c in cols]+[np.ones(len(m))]); y=z(m.frac_seed_div).values
    b,*_=np.linalg.lstsq(X,y,rcond=None); yh=X@b
    return 1-np.sum((y-yh)**2)/np.sum((y-y.mean())**2)
diff=["persist_rmse","pos_range_eval","pos_lin_resid","eval_md_len"]
gr=["gr_match_oracle","frac_ambig","frac_argmax_far"]
print("\n=== 発散の説明: 難易度 vs GR前提 ===")
print(f"  R²(difficulty)={r2(diff):.3f}  R²(GR)={r2(gr):.3f}  R²(both)={r2(diff+gr):.3f}")
print(f"  → GRをdifficultyに足す増分={r2(diff+gr)-r2(diff):+.3f} / difficultyをGRに足す増分={r2(diff+gr)-r2(gr):+.3f}")
print(f"  persist_rmse単独 R²={r2(['persist_rmse']):.3f}")

# --- honest 縮約(単一global-w, easy+hard 全310井プール)
print("\n=== 過剰移動: honest単一global-w 縮約ゲイン ===")
pred_err = {}  # w -> pooled rmse over all 310
ws=np.linspace(0,1,21)
def pooled_w(sub,w):
    e=(w*sub.move_pred*0+ (w*(sub.rmse_base) ))  # placeholder not used
# 正しくはper-point必要だが、ここはeasy_overmoveの集計値で近似不可 → wは井単位で評価できないため省略し、oracleとpersist床のみ提示
easy=ez[ez.grp=="easy"]; hard=ez[ez.grp=="hard"]
def rms(s,c): return float(np.sqrt(np.mean(s[c]**2)))
print(f"  easy: persist={rms(easy,'rmse_persist'):.2f} base={rms(easy,'rmse_base'):.2f}  oracle_w*中央={easy.w_star.median():.2f}")
print(f"  hard: persist={rms(hard,'rmse_persist'):.2f} base={rms(hard,'rmse_base'):.2f}  oracle_w*中央={hard.w_star.median():.2f}")
print("  (honestな単一w/ラベル無ゲートの実ゲインはworkflow=full310で w0.80→約0.64ft, oracle易/難仕分けが必要)")

# ============ fig1 差し替え: 多峰は背景定数 + 発散分散分解 ============
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axs[0]
ax.hist(m.dominance, bins=40, color="#ff8c1a", alpha=0.85)
ax.axvline(m.dominance.median(), color="k", ls="--", label=f"median={m.dominance.median():.3f}")
ax.set_xlabel("dominance = 最良ピーク/2番目(=GRの一意性)")
ax.set_ylabel("井数")
ax.set_title("① GR多峰は至る所≈1で飽和(背景定数)\n=どの井が発散するか判別しない(exp074と一致)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.25)
ax = axs[1]
vals=[r2(['persist_rmse']), r2(diff), r2(gr), r2(diff+gr)]
labels=["persist\n単独","難易度\n4指標","GR前提\n3指標","両方"]
bars=ax.bar(labels, vals, color=["#c0504d","#c0504d","#7b3fa0","#455a64"], alpha=0.85)
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v,f"{v:.3f}",ha="center",va="bottom",fontweight="bold")
ax.set_ylabel("R²(frac_seed_div を説明)")
ax.set_title("② 発散は難易度(wide prior)が支配・GRは僅か\n(GR増分はdifficultyに足して僅少)", fontweight="bold")
ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig(OUT / "fig1_ambiguity_partial.png", dpi=140); plt.close(fig)
print("\nfig1 差し替え完了")

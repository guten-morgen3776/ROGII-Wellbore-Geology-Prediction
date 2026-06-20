import sys
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np, json
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt, japanize_matplotlib
fig,ax=plt.subplots(1,2,figsize=(13,5))
labs=["broadband","HP<48","HP<32","HP<16"]
# oracle vs true-blind RMSE
oracle_rmse=[1.87,1.89,2.54,3.19]
blind_rmse=[17.60,17.69,17.63,17.63]
x=np.arange(len(labs));w=0.38
ax[0].bar(x-w/2,oracle_rmse,w,color="C0",label="oracle整列(s*=0, 元E/Fの設定)")
ax[0].bar(x+w/2,blind_rmse,w,color="C3",label="真にblind(既知shift注入)")
ax[0].set_xticks(x);ax[0].set_xticklabels(labs)
ax[0].set_ylabel("blind shift 推定 RMSE [ft]")
ax[0].set_title("点推定: oracleでは1.9ft, 真にblindでは~17.6ft(全band同等)\n"
                "→『blind 1.87ft』はoracle整列の産物。bandpassは点推定を改善せず")
ax[0].legend()
for i,(o,b) in enumerate(zip(oracle_rmse,blind_rmse)):
    ax[0].text(i-w/2,o+0.3,f"{o:.1f}",ha="center",fontsize=8)
    ax[0].text(i+w/2,b+0.3,f"{b:.1f}",ha="center",fontsize=8)
# confidence AUC oracle vs blind
oracle_auc=[0.845,0.947,0.958,np.nan]
blind_auc=[0.513,0.543,0.516,0.478]
ax[1].bar(x-w/2,oracle_auc,w,color="C0",label="oracle整列 (元F主張)")
ax[1].bar(x+w/2,blind_auc,w,color="C3",label="真にblind")
ax[1].axhline(0.5,color="gray",ls=":",label="chance")
ax[1].set_xticks(x);ax[1].set_xticklabels(labs)
ax[1].set_ylim(0.4,1.0);ax[1].set_ylabel("AUC: dominance→マッチ成功 判別")
ax[1].set_title("confidence主張: oracleでは0.85→0.95に上昇\n"
                "真にblindでは全band ~0.5(chance) → 実用価値も崩壊")
ax[1].legend()
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/verify_E_prediction_value.png",dpi=110)
print("saved verify_E_prediction_value.png")

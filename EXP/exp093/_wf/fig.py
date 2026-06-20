import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

names = ['exp059\n(195 stack)', 'exp075\n(top50 1xHGB)', 'exp093\n(top50 stack)']
standalone = [10.6326, 10.4059, 10.1985]   # sub_1 pooled RMSE
corr_r41   = [0.71228, 0.69534, 0.71423]   # corr(r41, r_sub)
partial    = [0.1353, 0.1822, 0.1787]      # partial corr(sub, target | d41)
floor      = [8.2608, 8.1978, 8.2032]      # 2-var LS floor
blend1p    = [8.3041, 8.2576, 8.2573]      # 1-param best blend
colors = ['#888', '#1f77b4', '#d62728']

fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

ax = axes[0]
b = ax.bar(names, standalone, color=colors)
ax.set_title('standalone sub_1 pooled RMSE\n(より低い=単体で高精度)')
ax.set_ylabel('RMSE (ft)')
ax.set_ylim(9.8, 10.8)
for r, v in zip(b, standalone):
    ax.text(r.get_x()+r.get_width()/2, v+0.01, f'{v:.3f}', ha='center', va='bottom')
ax.annotate('exp093が単体最良\n(-0.21ft vs exp075)', xy=(2, 10.20), xytext=(0.3, 10.55),
            arrowprops=dict(arrowstyle='->'), fontsize=9)

ax = axes[1]
x = np.arange(3)
w = 0.38
b1 = ax.bar(x - w/2, corr_r41, w, color='#ff7f0e', label='corr(r41, r_sub) 誤差の重複')
ax2 = ax.twinx()
b2 = ax2.bar(x + w/2, partial, w, color='#2ca02c', label='partial corr(sub,target|d41) 直交寄与')
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel('corr(r41, r_sub)  (高い=誤差が exp041と重複)')
ax2.set_ylabel('partial corr (高い=blendへの新規寄与)')
ax.set_ylim(0.66, 0.73)
ax2.set_ylim(0.10, 0.20)
ax.set_title('exp093は誤差が exp041とより重複\nかつ直交寄与は exp075より小')
for r, v in zip(b1, corr_r41):
    ax.text(r.get_x()+r.get_width()/2, v+0.0005, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
for r, v in zip(b2, partial):
    ax2.text(r.get_x()+r.get_width()/2, v+0.001, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, loc='upper center', fontsize=8)

ax = axes[2]
b = ax.bar(names, floor, color=colors)
ax.set_title('2-var LS floor  target~a*d41+b*sub\n(blendの天井: 直交性で決まる)')
ax.set_ylabel('floor RMSE (ft)')
ax.set_ylim(8.15, 8.28)
for r, v in zip(b, floor):
    ax.text(r.get_x()+r.get_width()/2, v+0.002, f'{v:.4f}', ha='center', va='bottom')
ax.axhline(8.1978, color='#1f77b4', ls='--', lw=0.8)
ax.annotate('exp075 < exp093 ! (差 +0.0054ft)\n単体劣る方がblend天井は低い',
            xy=(2, 8.2032), xytext=(0.0, 8.255),
            arrowprops=dict(arrowstyle='->'), fontsize=9)

fig.suptitle('orthogonality ceiling: 単体0.21ft改善(exp075→exp093)がblendを動かさない理由\n'
             '改善分は exp041 が既にカバーする部分空間に乗り、直交成分はむしろ減少',
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig('EXP/exp093/fig_orthogonality.png', dpi=130)
print('saved EXP/exp093/fig_orthogonality.png')

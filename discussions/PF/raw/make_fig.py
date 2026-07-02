#!/usr/bin/env python3
"""PF亜種抽出の要約図: (左)hengck23のトピック別投稿数, (右)亜種アイデアの報告RMSE。"""
import json, glob, os, re, html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    # japanize_matplotlib 不可時は macOS の Hiragino Sans を直接指定して文字化けを防ぐ
    from matplotlib import rcParams
    rcParams['font.family'] = 'Hiragino Sans'
    rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, 'raw')

# --- hengck23 topic-wise post counts ---
titles = {}
counts = {}
for jp in glob.glob(os.path.join(RAW, 'json', '*.json')):
    if os.path.getsize(jp) < 50:
        continue
    d = json.load(open(jp))
    tid = d['topic']['id']; titles[tid] = d['topic']['title']
    n = 1 if 'hengck' in (d['topic'].get('authorName') or '').lower() else 0
    for c in d.get('comments', []):
        if 'hengck' in (c.get('authorName') or '').lower() and (c.get('content') or '').strip():
            n += 1
    if n:
        counts[tid] = n
top = sorted(counts.items(), key=lambda x: x[1])[-10:]
labels = [f"{titles[t][:34]}" for t, _ in top]
vals = [v for _, v in top]

# --- reported RMSE of PF-variant ideas (from discussion) ---
ideas = [
    ("linear-plane oracle (hengck23)", 4.82, "G/oracle"),
    ("cumsum(-dz-offset) leak (Tom)", 7.7, "H"),
    ("offset-grid oracle (sleep3r)", 7.64, "H/oracle"),
    ("(max+min)/2 template (hengck23)", 8.5, "H"),
    ("public PF baseline (LB)", 8.86, "A"),
    ("traceback bands oracle (sleep3r)", 8.76, "I/oracle"),
    ("kriging geo-plane PF (hengck23)", 11.09, "J"),
    ("DP/Viterbi ensemble (Niccoli, LB)", 14.08, "E"),
    ("naive TVT=-Z+C flat", 55.0, "baseline"),
]
ideas = sorted(ideas, key=lambda x: x[1])
inames = [f"{n}" for n, _, _ in ideas]
ivals = [v for _, v, _ in ideas]

fig, ax = plt.subplots(1, 2, figsize=(16, 7))
ax[0].barh(range(len(labels)), vals, color='#3b76af')
ax[0].set_yticks(range(len(labels)))
ax[0].set_yticklabels(labels, fontsize=9)
ax[0].set_xlabel('hengck23 の投稿数（OP+コメント）')
ax[0].set_title('hengck23: PF/inversion 議論のトピック別投稿数（上位10）', fontsize=11)
for i, v in enumerate(vals):
    ax[0].text(v + 0.3, i, str(v), va='center', fontsize=9)

colors = ['#6aa84f' if 'oracle' in c else ('#cc4125' if v > 15 else '#e69138')
          for (_, v, c) in ideas]
ax[1].barh(range(len(inames)), ivals, color=colors)
ax[1].set_yticks(range(len(inames)))
ax[1].set_yticklabels(inames, fontsize=9)
ax[1].set_xlabel('報告 RMSE (ft)  ※oracle=緑, 実測=橙, 高RMSE=赤')
ax[1].set_title('PF亜種アイデアの報告RMSE（discussion 内の数値）', fontsize=11)
ax[1].set_xscale('log')
for i, v in enumerate(ivals):
    ax[1].text(v * 1.03, i, f"{v:g}", va='center', fontsize=9)

plt.tight_layout()
out = os.path.join(BASE, 'fig_pf_variants.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print('wrote', out)

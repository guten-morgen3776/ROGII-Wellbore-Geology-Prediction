#!/usr/bin/env python3
"""全 json スレッドから hengck23 の投稿(OP+コメント)を横断抽出し
   トピック別にまとめた Markdown を出力する。"""
import json, re, html, glob, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, 'raw')

def clean(t):
    t = t or ''
    t = t.replace('<br>', '\n').replace('<br/>', '\n').replace('</p>', '\n')
    t = re.sub(r'<[^>]+>', ' ', t)
    t = html.unescape(t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()

rows = []  # (topic_id, title, is_op, date, votes, body)
for jp in sorted(glob.glob(os.path.join(RAW, 'json', '*.json'))):
    if os.path.getsize(jp) < 50:
        continue
    d = json.load(open(jp))
    topic = d.get('topic', {})
    tid = topic.get('id')
    title = topic.get('title', '')
    if 'hengck' in (topic.get('authorName') or '').lower():
        rows.append((tid, title, True, topic.get('postDate', '')[:16], topic.get('votes', ''), '(OP本文は threads/ を参照)'))
    for c in d.get('comments', []):
        if 'hengck' in (c.get('authorName') or '').lower():
            body = clean(c.get('content', ''))
            if not body:
                continue
            rows.append((tid, title, False, c.get('postDate', '')[:16], c.get('votes', 0), body))

# group by topic
from collections import OrderedDict
bytopic = OrderedDict()
for r in rows:
    bytopic.setdefault((r[0], r[1]), []).append(r)

# order topics by number of hengck comments desc
order = sorted(bytopic.items(), key=lambda kv: -len(kv[1]))

out = ['# hengck23 の PF / inversion 関連投稿 全抽出\n',
       f'全 {sum(len(v) for v in bytopic.values())} 投稿 / {len(bytopic)} トピック。各コメントを投稿順に列挙。\n']
for (tid, title), items in order:
    out.append(f'\n## [{tid}] {title}  — hengck23 {len(items)}件\n')
    for _, _, is_op, dt, v, body in sorted(items, key=lambda x: x[3]):
        tag = 'OP' if is_op else 'C'
        out.append(f'**[{tag}] {dt} · v{v}**\n\n{body}\n')

open(os.path.join(BASE, 'hengck23_posts.md'), 'w').write('\n'.join(out))
print(f'wrote hengck23_posts.md: {sum(len(v) for v in bytopic.values())} posts, {len(bytopic)} topics')
for (tid, title), items in order:
    print(f'  {tid} x{len(items):<3} {title[:60]}')

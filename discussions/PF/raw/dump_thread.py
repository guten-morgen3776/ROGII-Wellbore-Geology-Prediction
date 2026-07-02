#!/usr/bin/env python3
"""Kaggle discussion スレッドを人間可読な Markdown にクリーン整形するヘルパ。
usage: python dump_thread.py <topic_id> [<topic_id> ...]
出力: discussions/PF/threads/<id>_<slug>.md
OP 本文は table から, コメント全文は json から取る(両取り必須)。
"""
import json, re, html, sys, os, glob

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # discussions/PF
RAW = os.path.join(BASE, 'raw')
OUT = os.path.join(BASE, 'threads')
os.makedirs(OUT, exist_ok=True)

def clean(t):
    t = t or ''
    t = t.replace('<br>', '\n').replace('<br/>', '\n').replace('</p>', '\n')
    t = re.sub(r'<[^>]+>', ' ', t)
    t = html.unescape(t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()

def slug(title):
    s = re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')
    return s[:50]

def op_body(tid):
    """table ファイルから OP 本文 (Comments: 行の手前まで) を抜く。"""
    p = os.path.join(RAW, 'table', f'{tid}.txt')
    if not os.path.exists(p):
        return ''
    lines = open(p).read().splitlines()
    body = []
    started = False
    for ln in lines:
        if not started:
            # ヘッダ行 (Topic/Author/Posted/Votes/空行) をスキップ, 本文開始を検出
            if ln.strip() == '' and not body:
                started = True
            continue
        if ln.strip() == 'Comments:':
            break
        body.append(ln)
    return '\n'.join(body).strip()

def dump(tid):
    jp = os.path.join(RAW, 'json', f'{tid}.json')
    if not os.path.exists(jp) or os.path.getsize(jp) < 50:
        print(f'  skip {tid}: no json'); return None
    d = json.load(open(jp))
    topic = d.get('topic', {})
    title = topic.get('title', '')
    author = topic.get('authorName', '') or '(unknown)'
    votes = topic.get('votes', '')
    cc = topic.get('commentCount', len(d.get('comments', [])))
    date = topic.get('postDate', '')[:16]
    out = []
    out.append(f'# [{tid}] {title}\n')
    out.append(f'- **OP**: {author} | votes {votes} | comments {cc} | {date}')
    out.append(f'- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/{tid}')
    out.append('\n## OP 本文\n')
    out.append(op_body(tid) or '(本文取得できず)')
    out.append('\n## コメント（全文・投稿順）\n')
    comments = d.get('comments', [])
    for i, c in enumerate(comments, 1):
        au = c.get('authorName') or '(deleted)'
        v = c.get('votes', 0)
        dt = c.get('postDate', '')[:16]
        body = clean(c.get('content', ''))
        if not body:
            body = '(空 / 削除)'
        out.append(f'### C{i:02d} — {au} · v{v} · {dt}\n')
        out.append(body + '\n')
    fn = os.path.join(OUT, f'{tid}_{slug(title)}.md')
    open(fn, 'w').write('\n'.join(out))
    hk = sum(1 for c in comments if 'hengck' in (c.get('authorName') or '').lower())
    print(f'  wrote {os.path.basename(fn)}  ({len(comments)} comments, hengck23={hk})')
    return fn

if __name__ == '__main__':
    ids = sys.argv[1:]
    if not ids:
        ids = [os.path.basename(f)[:-5] for f in glob.glob(os.path.join(RAW, 'json', '*.json'))
               if os.path.getsize(f) >= 50]
    for tid in ids:
        dump(tid)

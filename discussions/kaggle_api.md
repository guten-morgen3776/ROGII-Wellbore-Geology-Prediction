Kaggle CLI Update: Forums, Competition Topics, Benchmarks, and OAuth! (v2.2.0)
We’ve released a major update to the Kaggle CLI (version 2.2.0)! This release brings several highly requested features and improvements to make interacting with Kaggle from your terminal even more powerful and seamless.

Here are the highlights of what’s new since our last update (v2.0.2):

1. Browse Forums from the CLI (New in v2.2.0) 💬

You can now browse Kaggle discussions directly from your terminal! We've added a new set of forums commands:

kaggle forums list: List all public forums.
kaggle forums topics list: List discussion topics within a specific forum.
kaggle forums topics show <topic-id>: View a specific discussion topic and its comments.
2. Competition Discussion Topics (New in v2.2.0) 🏆

In addition to general forums, you can now access discussion topics for specific competitions:

kaggle competitions topics list <competition-slug>: List discussion topics for a competition.
kaggle competitions topics show <competition-slug> <topic-id>: View a competition topic and its comments.
(Note: This fixes the previous 403 Forbidden errors when trying to access competition forums via general forum commands!)
3. OAuth Authentication Flow (New in v2.1.1) 🔐

We’ve enabled and documented a modern OAuth authentication flow! You can now log in securely using:

kaggle auth login
This will open a browser to authenticate your account, eliminating the need to manually download and manage kaggle.json API keys for many workflows.

4. Benchmarks CLI (New in v2.1.0 - v2.1.2) 📊

For users participating in benchmark tasks, we've introduced a comprehensive Benchmarks CLI to initialize, push, run, and manage benchmark tasks directly:

kaggle benchmarks init: Initialize a new benchmark task.
kaggle benchmarks tasks push: Push a benchmark task.
kaggle benchmarks tasks run: Run a benchmark task.
…and more!
Other Notable Improvements:

JSON Output for Dataset Status: Added a --format json flag to kaggle datasets status (e.g., kaggle d status <dataset> --format json) to make it easier to parse status and version number in scripts.
Improved Submissions Output: Added the submission reference (ref) to the output of kaggle competitions submissions for easier tracking.
Bug Fixes: Various bug fixes for Benchmarks CLI, discussions CLI, and improved rate-limit handling (respecting Retry-After headers on HTTP 429 responses).
How to Update

To get the latest version, simply upgrade via pip:

pip install --upgrade kaggle
As always, let us know if you have any feedback or encounter any issues on our GitHub repository.

Happy Kaggling!

---

## このコンペでの実動作メモ (2026-06-30 確認, CLI 2.2.3)

competition slug = `rogii-wellbore-geology-prediction`。すべて public、ネット不要のローカル実行で取得可。

### 1. トピック一覧 `topics list`
```
kaggle competitions topics list rogii-wellbore-geology-prediction -p <PAGE> -s new
```
- ページサイズ**固定20**(`--page-size` は list には無い)。`-s` は hot/top/new/recent/active/relevance。本コンペ全 ~105 件 = 6 ページ。
- json 各要素のフィールド = `id, title, commentCount, votes, postDate`(+`authorName`)。
- ⚠️ **list では `authorName` が常に空文字**(投稿者名は取れない)。title は全文取れる。

### 2. トピック本文+コメント `topics show` ★ table と json で取れる中身が違う(相補的)
```
kaggle competitions topics show rogii-wellbore-geology-prediction <TOPIC_ID>                       # table: 本文+ツリー
kaggle competitions topics show rogii-wellbore-geology-prediction <TOPIC_ID> --format json --page-size 200   # json: コメント全文
```

| | OP本文 | コメント全文 | 投稿者名 | 返信ネスト構造 |
|---|---|---|---|---|
| **table(既定)** | ✅ 全文・無切り捨て(実測12,767字を完全取得) | ❌ `...` で打ち切り | ✅ あり | ✅ `├─` で可視化 |
| **`--format json`** | ❌ **含まれない**(topic オブジェクトに body 無し) | ✅ 全文(HTML+`\uXXXX`) | ✅ あり(一部空=退会者) | ❌ flat 化・parentId 無し |

- json の構造: `{"topic": {id,title,authorName,commentCount,votes,postDate}, "comments": [{id,authorName,votes,postDate,content}, ...]}`。
  topic に本文フィールドが無いため **OP本文は json では取れない → table 表示で取る**。
- **1スレッドを完全に保存するには table と json の両取りが必要**(table=本文+ツリー, json=コメント全文)。
- content は HTML(`<p>` 等)+ `\uXXXX` エスケープ。

### 3. コメント件数とページング
- ⚠️ **必ず `--page-size 200`**(最大200)。既定20だと**ページごとに別JSONドキュメントが連結出力され `json.load` が "Extra data" で壊れる**。
- 200 で1ドキュメントに全件返る(実測 93 コメントスレッドOK)。本コンペ最大コメント数は ~93 なので 200 で全網羅。200超のスレッドは `--page-token` でページ送りが要る。

### 4. 一般フォーラム
- `kaggle forums list` / `kaggle forums topics list <forum>` / `kaggle forums topics show <topic-id>` で General・Q&A 等の全体フォーラムも取得可。

### まとめ(取れる/取れない)
- 取れる: 本文(table のみ)、全コメント本文(json+`--page-size 200`)、投稿者名(show)、votes/日付。
- 取れない: list の投稿者名、json の OP本文、返信の親子関係(parentId)。

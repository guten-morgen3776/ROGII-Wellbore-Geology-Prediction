# [703335] Notebook libraries

- **OP**: Alchemist | votes 2 | comments 1 | 2026-05-29T23:49
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703335

## OP 本文

Hi,

how can we know the list of libraries and their versions installed in the env in which the submission will run ? 
I've found this link: https://github.com/Kaggle/docker-python/blob/main/README.md

but there is no pandas or polars for example, although I see them when I launch a notebook.

## コメント（全文・投稿順）

### C01 — PatrickAIForFun · v1 · 2026-05-30T07:35

The environment during submission is the same as in the kaggle notebook session. Thus, if it works there, it will also work in the submission. If wamt a list of these, just run !pip freeze in a notebook.
If you need additional libraries, there is button/menu where you can add dependencies in the notebook editor (right side, near he submission button). This will then create dependencies which are also installed duri g submission.

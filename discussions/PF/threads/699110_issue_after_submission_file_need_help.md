# [699110] Issue after submission file !! Need Help !

- **OP**: Yash Kumar Saini | votes 2 | comments 1 | 2026-05-12T19:02
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/699110

## OP 本文

Hello, 
Why it's failed after this, can anyone help me on this ?

`

77.5s    40                id           tvt
77.5s    41  0  000d7d20_0000  11244.527899
77.5s    42  1  000d7d20_0001  11244.527899
77.5s    43  2  000d7d20_0002  11244.510133
77.5s    44  3  000d7d20_0003  11244.638217
77.5s    45  4  000d7d20_0004  11244.621056
77.5s    46  submission.csv created successfully!
80.5s    47  /usr/local/lib/python3.12/dist-packages/mistune.py:435: SyntaxWarning: invalid escape sequence '|'
80.5s    48    cells[i][c] = re.sub('\\|', '|', cell)
80.6s    49  /usr/local/lib/python3.12/dist-packages/nbconvert/filters/filter_links.py:36: SyntaxWarning: invalid escape sequence '_'
80.6s    50    text = re.sub(r'_', '_', text) # Escape underscores in display text

`

## コメント（全文・投稿順）

### C01 — Aly Ayman · v-1 · 2026-06-08T20:25

Hi! Good news first: based on what you've pasted, your code actually ran fine. The lines you're seeing are not the cause of the failure:

 
 submission.csv created successfully! confirms your file was written correctly, with the right id/tvt format. 
 The SyntaxWarning: invalid escape sequence messages from mistune.py and nbconvert are just harmless warnings from Kaggle's internal notebook-rendering tools (they're unrelated to your code). They never cause a submission to fail. 
 
 So whatever made it "fail" is happening after these lines.

 What I'd do: scroll to the end of the full commit log and check My Submissions for the exact status. The actual error message will be further down.

 If you paste the last few lines of the log (or the status under My Submissions), I can pinpoint it for you. Good luck!

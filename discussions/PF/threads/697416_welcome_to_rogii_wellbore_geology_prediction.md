# [697416] Welcome to ROGII - Wellbore Geology Prediction!

- **OP**: Igor Kuvaev | votes 32 | comments 14 | 2026-05-06T00:04
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697416

## OP 本文

We (ROGII) are excited to welcome you to this challenge.

The presented dataset is a very typical example of modern horizontal drilling data. It contains the well trajectory along with Gamma Ray (GR) measurements collected along the wellbore. This dataset can be confidently interpreted by an experienced human interpreter.

We look forward to the results of this competition, as they may help enable automation during the well drilling process.

We strongly encourage you to review the PowerPoint presentation attached to the competition data, as it contains key information on horizontal well interpretation.

Additionally, feel free to watch how the manual geosteering process works:
https://youtu.be/VgzFt7xknGo?si=LfqTlmjsZpNmtbJH&amp;t=1034

Most importantly, make sure you enjoy the competition. You are solving a real-world problem, and successful solutions will be greatly appreciated by the industry by making drilling safer, more efficient, and lower in emissions.

If you have any questions, we would be happy to address them.

— On behalf of all organizers,
ROGII

## コメント（全文・投稿順）

### C01 — Tiago Soares · v10 · 2026-06-04T23:54

Hi @igorakuvaev the youtube video is private, can't access it

### C02 — Igor Kuvaev · v1 · 2026-06-09T21:56

Appologies, the link in the original post has been updated.

### C03 — Sharmi Nisha · v1 · 2026-05-24T00:47

Hi @igorakuvaev , How should we use typewell GR to predict TVT after PS point? Is DTW the right approach or something else?"

### C04 — Igor Kuvaev · v0 · 2026-06-09T21:56

the answer to this question is the goal of the competition

### C05 — Tom · v2 · 2026-05-17T11:45

Hi @igorakuvaev , do we allow to access starsteer software?

### C06 — Igor Kuvaev · v0 · 2026-06-09T21:57

no, StarSteer will not help you much as it just manually projects GR onto TVT scale based on human interpretation. You can quickly code this by yourself with the training dataset.

### C07 — Surena · v1 · 2026-05-11T07:52

Hi @igorakuvaev and @macruzbar ,

 I have a question regarding the competition eligibility rules.

 If a team wins a prize, but one of the team members is not eligible to receive prizes (for example, due to being under 18 or residing in a restricted country), while the team leader and other members are eligible, how would the prize distribution and eligibility be handled in that case?

 Would the ineligible participant simply be excluded from receiving the prize, or could this affect the eligibility of the entire team?

 Thank you!

### C08 — María Cruz · v3 · 2026-05-26T23:41

Hi @surenasarvari -- it depends on why the participant may not be eligible. If it is a restricted country, the individual is excluded, and the prize is split among the remaining team members. If it is a rule-based ineligibility, for example, an employee of the competition entity, etc, the entire team is ineligible. If the participant is under 18 years old, they need to submit a form where their parents give consent to the participant joining the competition. 

 Let me know if you need more information for participants under 18 years old. Happy to help, and good luck!

 María

### C09 — Iambruce · v0 · 2026-06-09T04:49

Hello @igorakuvaev Youtube video is private, how can we get the video access?

### C10 — Igor Kuvaev · v1 · 2026-06-09T21:55

Appologies, the youtube link was corrupted. Updated the link in the original post.
Thank you

### C11 — (deleted) · v0 · 2026-05-27T06:28

(空 / 削除)

### C12 — PatrickAIForFun · v1 · 2026-05-27T06:33

Remember that the test data you download is just a partial copy of the training set to test your inference code. The true hidden test set is only provided to your code after submitting and does not have any overlap with the training et (except for the typewells -> which is known and to be expected)

### C13 — (deleted) · v0 · 2026-05-24T00:40

(空 / 削除)

### C14 — Aditi Chatterjee · v2 · 2026-06-07T04:00

Thanks for creating this challenge!

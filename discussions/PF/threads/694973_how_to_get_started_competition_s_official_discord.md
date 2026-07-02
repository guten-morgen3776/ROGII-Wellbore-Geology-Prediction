# [694973] How to get started + Competition's Official Discord

- **OP**: María Cruz | votes 13 | comments 18 | 2026-04-27T21:33
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/694973

## OP 本文

Information for newbies

New to machine learning and data science? No question is too basic or too simple. Feel free to start your own thread, or use this thread as a place to post any first-timer clarifying questions for the Kaggle community to help you with!

New to Kaggle? Take a look at a few videos to learn a bit more about site etiquette, Kaggle lingo, and how to enter a competition using Kaggle Notebooks. Publish and share your models on Kaggle Models!

Looking for a team? Express your interest in joining a team through our Team Up feature.

Remember: Kaggle is for everyone. Whether you're teaming up or sharing tips in the competition forum, we expect everyone to follow our Kaggle community guidelines.

Competition's Official Discord

In addition to this competition forum, you can continue the discussion in our official Kaggle Discord Server here:

discord.gg/kaggle

The Discord is a great place to ask getting started questions, chat about the nuances of this competition, and connect with potential team mates. Learn more about Discord at our announcement here. Here are a few things to keep in mind though:

1. Discord Competition Channels are 'Public' - Don't Share Private Information

Discord channels for specific competitions are considered 'public' spaces where you are allowed to talk about competition details. Please remember that private sharing of competition code or data outside of your team is, as always, not permitted. Code sharing must always be done publicly through the Kaggle forums/notebooks.

2. Discord Competition Channels are Not Monitored by Staff - Keep Important Information on the Kaggle Forums

Kaggle Staff and Hosts running competitions will not monitor Discord or be available to answer questions in Discord. This is intended to be a more casual space to discuss competitions and help each other. Please keep important questions, insights, writeups, and other valuable conversation on the Kaggle forums. 

Happy modeling!

## コメント（全文・投稿順）

### C01 — Luis Diambra · v1 · 2026-05-20T19:54

Hi Team. This is my first time participating in Kaggle. I've submitted file, but but I'm getting a "submission score error" message, even though the file has the correct format. When I check the log file, I don't see any reports of what's wrong. How can I find out what's wrong with the scoring?

### C02 — PC Jimmmy · v1 · 2026-05-20T23:27

The log files of no value for a submission error, assuming the the save and run worked ok.

 The best way to get help is to make your notebook public and than add a link here in the discussion post. It's pretty hard to trouble shoot without it.

### C03 — Luis Diambra · v0 · 2026-05-21T13:14

Thank you very much Jimmy, I made public my notebook:
 https://www.kaggle.com/code/luisdiambra/notebookb7f2cbd34e 
I am becoming crazy; now the systems says "This Competition requires a submission file named submission.csv and the selected Notebook Version does not output this file. …" I can see the correct file generated! In other opportunity the problem was a scoring error. I can not understand this environmemt. Please can you see what I am doing wrong in my code?

### C04 — PC Jimmmy · v1 · 2026-05-21T14:12

playing with it now - will hollar if I figure out anything

### C05 — PC Jimmmy · v0 · 2026-05-21T14:35

I agree the file exists. But you need to remember that the submission.csv file you see is generated using only a couple of wells. The real submission works on a larger count of files. Pretty common that you have a shape error somewhere that results in no submission file being created
. Still looking……

### C06 — PC Jimmmy · v0 · 2026-05-21T14:37

Found this issue - trying to revise the code - the error output when we do a submission is always pretty NOT useful :) Past practice from years ago - skilled folks could use error messages to "cheat".

 If a hidden test well fails for any reason during the loop in Cell 2, its _predicted.csv file is never written. When Cell 3 tries to merge everything, it hits a FileNotFoundError and the entire notebook crashes, resulting in no submission.csv being written.

### C07 — PC Jimmmy · v0 · 2026-05-21T14:41

The first submission I made with no changes - this is the error output that you should share when seeking help rather than just submission score error.

 *Your notebook generated a submission file with incorrect format. Some examples causing this are: wrong number of rows or columns, empty values, an incorrect data type for a value, or invalid submission values from what is expected. *

### C08 — PC Jimmmy · v0 · 2026-05-21T14:50

My attempt to fix the first issue did not work - I got the exact same full error message.

 I have run out of submissions for the day - will look again later when a new kaggle day starts. Found a second issue before I did the submit.

 When you sort the DataFrame df_h by 'MD', the indices are shuffled. Calling idxmax() returns the label of the index, not the integer position. If you use start_idx - 5 to slice, pandas can misinterpret this as a positional slice on a shuffled index, pulling the wrong rows entirely (or negative slicing, which grabs from the bottom of the data frame instead of the top.

 This is the changed notebook I tried in cell 2 that fixed two issues I ended up finding - but they are not the killers of the submission.csv :) They might have just resulted in poor predictions

### C09 — PC Jimmmy · v1 · 2026-05-21T14:57

I made a mistake in cell 3 attempting to fix the index issue. The link above should take you to a "better fix" :) Will do the submission in around 12 hours.

### C10 — (deleted) · v0 · 2026-05-21T15:48

(空 / 削除)

### C11 — Luis Diambra · v0 · 2026-05-21T16:01

This comment is valuable; I've never seen it before. I don't know how you got it or how to access it. Even so, it wasn't helpful in determining the problem because the submission files I sent have 2 columns and 14,151 rows (not counting the header row). There are no missing values ​​either. It should be OK.

### C12 — Luis Diambra · v0 · 2026-05-21T16:03

Many thanks for the comments. That is my first doubt. There are 3 wells in the test set. Should the submission file only contain the prediction for these 3 wells, as indicated in the sample_submission.csv file? Or are there more wells to predict ?

### C13 — PC Jimmmy · v0 · 2026-05-22T00:32

If you click on the words Submission Scoring Error just below the notebook name on the submissions tab it would take you to the additional comments.

 What you can only see are the 3 wells in the test set that kaggle provides to catch some of the errors that might be made. For the actual scoring a folder with larger number of test wells is used that we are never able to view.

### C14 — PC Jimmmy · v1 · 2026-05-22T00:39

My attempt has same error. Don't think I can figure it out. Sorry

### C15 — José Luiz Luna-Xavier · v0 · 2026-05-21T16:51

Hi Luis, I checked your notebook and logs. The notebook seems to run until the end: the logs do not show a fatal Python crash, only pandas warnings. The issue is most likely with the generated submission.csv file.

 Please make sure that submission.csv has exactly the required columns: id,tvt, the same number of rows as sample_submission.csv, the same ID order, no duplicated IDs, no missing NaN values, and no infinite values.

 In your code, some missing GR gaps may leave NaN values in TVT_predicted, which can then propagate into the final tvt column. I suggest adding a strict validation cell right after creating submission.csv, and filling/interpolating any missing predictions before exporting the final file.

 The priority is not improving the model yet; first make sure the submission file is 100% valid for Kaggle.

### C16 — Luis Diambra · v0 · 2026-05-21T17:54

Thank you so much for looking at my code. I've already addressed the NAN in GR, filling in the gaps. I've added a quality control check to the end of my notebook for my submission.csv file, checking for various potential issues (NAN, inf, incomplete, etc.), but I still haven't found the problem with the submission file.

### C17 — José Luiz Luna-Xavier · v0 · 2026-05-21T18:35

I checked the CSV file you shared. The file itself looks structurally valid: it has exactly the columns id,tvt, 14,151 rows, 14,151 unique IDs, no duplicates, no NaN values, no infinite values, and the three expected test wells with continuous row indices.

 So the issue is probably not the CSV content. Please make sure the notebook saves the file exactly as /kaggle/working/submission.csv, then run Save Version and confirm that submission.csv appears in the notebook outputs.

 Some TVT predictions have large jumps, especially in well 000d7d20, which may affect RMSE, but this should not cause a Kaggle submission-format error. Go to "Submit to competition" section and good luck, Luis!

### C18 — Luis Diambra · v0 · 2026-05-21T19:12

Thanks for your efforts in helping me. Unfortunately, it still gives the same problem. My output is generated in the /kaggle/working/ subdir as submission.csv. I tested again with this new public notebook: 
 https://www.kaggle.com/code/luisdiambra/notebook02efe0e09d 
It is a pity, but this is the second day with the same problem. I have no more submissions for today (5/5), very frustrating.

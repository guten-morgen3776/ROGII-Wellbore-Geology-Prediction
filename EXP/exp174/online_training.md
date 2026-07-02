With the current evaluation setup, participants can train the model offline and then fine-tune it using the test dataset at submission time by peeking at the actual test dataset. They can only extract the available TVT_input (calibration reference) and other features but can make a solid improvement through domain adaptation.

Specifically, at submission time in a Kaggle notebook:

1. Load the hidden test data (wellbores + GR, formation parameters, TVT_input)
2. Fine-tune the pre-trained model using test features as input (self-supervised learning using TVT_input as calibration targets)
3. Generate final predictions on the adapted model



Thank you for sharing your augmentation + online training technique. I consistently get about a 0.15 - 0.2 improvement from it.

Most recent training run:

5 fold LGB without -> 9.812

5 fold LGB, n_aug_splits = 1, online_training = True -> 9.649

5 fold CatBoost without -> 9.869

5 fold CatBoost, n_aug_splits = 1, online_training = True -> 9.713


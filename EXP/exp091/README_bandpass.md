# bandpass GRマッチング検証 (exp091)

仮説: horizontal↔typewell GRマッチで FFT bandpass(特定周波数帯抽出)してからマッチすると改善するか。

## 結論
**bandpass_helps(限定的・confidence改善のみ)。** 高域通過(HP<48ft, 長波長>48ftをカット)が最良。
- マッチ一意性(dominance): broadband 1.27 → HP<48ft **5.17**(771井中央)。artifact null(phase-surrogate)
  でも上がる(1.15→1.41)が、real-surrogate差 **+3.69**, 比 3.66 と本物分が圧倒的に大きい。
- **artifact差し引き後も改善は残る**。LP(低域通過)は real-surr ≈0/負 = 効果なし → 信号は短波長側。
- **CV**: train半でHP<48を選び test半で検証 → lift +3.58→+3.81(消えない,過学習なし)。
- **正確性は不変**: blind global-max の shift RMSE broadband 1.87 = HP<48 1.89ft, ±2ft率 95%=95%。
  → broadband が既に95%正解のため、点推定は改善しない(dominance改善=既に正しいピークが鋭くなるだけ)。

## 唯一の実用価値: honest confidence ゲート
blind失敗(shift誤差>4ft)を弾く判別AUC(dominanceを信頼度に):
broadband 0.845 → **HP<48ft 0.947 / HP<32ft 0.958**(test半でも 0.834→0.98で頑健)。
→ 点推定は不変だが「信頼できるマッチか」の判定が大幅改善 → honest blend で GR マッチ採用/棄却の
ゲートに使える。dom 成功5.25 vs 失敗1.36(broadbandは1.27 vs 1.06でほぼ識別不能)。

## 機序
h↔tw コヒーレンスは**低周波(波長>20ft, 0.68)が高く高周波(0.19)が低い**。HP<48が効くのは
「共有地質帯を抽出」ではなく、**緩い低周波ドリフト(相関プラトーを作り correspondence を非一意にする成分,
exp073/074の壁)を除去**してピークを鋭くするため。

## ファイル
- bandpass_A_sweep.py/.png/.json … 12帯域 real vs surrogate スイープ(771井)
- bandpass_B_cv_coh.py/.png/.json … CV分割band選択 + コヒーレンス機序
- bandpass_E_honest.py/.png/.json … honest blind offset 推定誤差(band不変)
- bandpass_F_confidence.py/.png/.json … confidence ゲート AUC(band改善)

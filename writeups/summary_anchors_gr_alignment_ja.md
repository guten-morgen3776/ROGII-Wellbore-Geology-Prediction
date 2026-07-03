# Writeup要約①: 「Anchors, GR Alignment, and Guarded Geosteering」

> **対象**: [rogii_anchors_gr_alignment.md](rogii_anchors_gr_alignment.md)（Project Writeup, 2026-07-02）
> **種別**: writeup の**忠実な日本語要約**（評価・照合は入れない）。私のEXP知見との照合・新知見調査は
> [investigation_anchors_gr_alignment_ja.md](investigation_anchors_gr_alignment_ja.md) を参照。

---

## この writeup は何か(1段落)

Kaggle「ROGII Wellbore Geology Prediction」における、あるチーム(2026-07-02公開)の解法writeup。水平坑井の隠し評価ゾーン(TVT_input欠損の連続末尾)のTVTを予測する問題に対し、「最終既知TVTアンカーを最も安全な事前とし、型井GRアラインメント・地層コンタクト・滑らかな軌道モデルを物理的証拠として使うが、証拠が強いときだけアンカーから動く」という保守的ジオステアリング哲学を採用。EDA・検証設計・採用手法・多数の否定実験(negative results)・不確実性推定をまとめている。中心的貢献は、GR等の物理信号は実在するが「いつ信頼してよいか(trust問題)」が本質的ボトルネックであり、静的メタデータでは解けないと実証した点。

## 検証設計

- public可視testはわずか3井(`000d7d20`, `00bbac68`, `00e12e8b`)で、いずれもtrainにも存在。可視testはTVTと地層面カラムを欠く。提出フォーマット確認には有用だがフル検証プロキシとしては不十分。
- 主開発はtrain-timeシミュレーション:各train井でTVT_input既知prefixを使い、欠損部を隠し末尾として連続予測し真TVTと比較。ランダム行分割は井内連続性をリークし過大評価するため不採用。

## 主要データ知見

- 隠し末尾は各井で**正確に1つの連続ブロック**。773井、平均井長6,587.65行、平均隠し末尾4,895.20行(中央4,840)、平均隠し割合73.3%。長い連続未来軌道の予測問題。
- testスキーマ制約:trainは`MD,X,Y,Z,ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA,TVT,GR,TVT_input`を持つが、可視testは`MD,X,Y,Z,GR,TVT_input`のみ。地層/コンタクト列はtestに直接存在しないため、面利用はtrain由来か同一井overlapのガード付き論理に限る。
- TVTは滑らかだが常に平坦ではない。全体域は約9,245〜12,894 ft。井内末尾movementは平均レンジ29.41 ft/中央26.37/95%点54.42/最大121.84 ft。多くは平坦だが少数の高ドリフト井が大誤差源。
- 水平GR欠損:全行平均29.4%(中央27.7、最大80.1)、prefix平均23.6%、隠し末尾平均31.5%。
- 型井GRアラインメントは物理的に実在:prefixのGR/型井相関 平均0.8005/中央0.8141、相関>0.5が98.97%、負相関0%。LB人工物でなく物理信号と確認。

## 肯定的に採用された手法

- **アンカーファースト**:最終既知TVT_input平坦保持がベースライン(平均RMSE12.81 ft、中央10.67、95%点29.01、最大70.64)。全解法の基準。
- **残差/軌道フレーミング**:絶対TVTでなくアンカーからの残差movementを予測。予測を安定・滑らかに保つ。一貫して有用で最終哲学に残存。
- **型井GRアラインメント**(ガード付き):中央prefix相関約0.81の実信号。
- **コンタクト/goldキャリブレーション**(ガード付き):prefix整合が成立するとき強力。prefixチェック合格時のみ高信頼overrideとして扱う。
- **ロバスト平滑/射影**(保守的):TVT+Z等の構造量への低次射影でjitter低減・層的一貫性向上。過平滑リスクのため控えめに使用。
- PF/beam軌道:滑らかtransition事前・型井GR尤度・複数stiffness/scale・PF/beam不一致を不確実性信号・アンカーへの保守的blend。ただしガード必須。

## 否定された実験(negative results)

- **素朴なslope外挿**:平均RMSE59.33 ft(平坦12.81)、slopeが平坦に勝つのは13.2%井のみ、一部は1000 ft超。pre-startトレンドは末尾へ継続しない。
- **cheap GRマッチング**:always-match平均32.88(always-flat12.81)。ただしoracle min(flat,match)は11.94で、約9.4%の高ドリフト井のみ採用で平均12.81→11.94改善。改善例:86454a6f(70.25→27.29,+42.96)、a959858c(65.36→26.26,+39.09)、5f4d2a52(56.90→23.25,+33.65)、1b1eba53(70.63→39.94,+30.69)。「信号はあるが多くの井を壊す」=trust問題の核。
- **単純メタデータゲート**:全て平坦に勝てず。最良gate(z>200 & corr>0.82 & nan<0.25、match使用4.8%)でも13.726と悪化。
- **学習ゲート**(Ridge/RF/HistGBM):改善予測のOOF相関は0.02〜0.05と極弱。静的井レベルメタデータでは選別不能→path-level情報(PF尤度・beam不一致・contact prefix RMSE・calibration残差・movement量)が必要と結論。
- **Heel/AffineGRキャリブレーション**:尤度内でのaffine補正はLB7295ベースで大幅悪化(overcorrect)。
- **マルチ参照コンタクトoverride**(ANCC/ASTNU/ASTNL/EGFDU/EGFDL/BUDA選択):LB改善せず。候補増=改善ではない。
- **Bayesian前向き後ろ向きスムーザー**(NaNリークバグ修正後):last-known 12.49に対しmixed smoother 21.39、structural prior 24.09。ノイズGR残差を過学習しアンカーに劣後。
- **blend重みスイープ**(例`PP.w_sub1=0.64`):LB悪化。微調整単独は頑健改善でない。
- **外部model-package微小blend**:弱ベース(ROGII v3 Heel-Calibrated Contact Geosteering)ではLB 7.261→7.218改善。しかし強いPF+Contact+Goldベースではpublic-overlap RMSEが0.0132→0.0237(gated0.005 blend後)と悪化→最良ベースでは棄却。base依存性の教訓。

## 不確実性推定・未決事項

- 不確実性信号:prefix GR/型井相関、GR欠損、PF/beam不一致、contact prefix RMSE、model-package vs base差、最終movement量、public-overlap検証。
- 不確実性は**非対称**:安定井はアンカー近くに留めるべき、高ドリフト井はmovementが有用だが誤ブランチGRマッチが高コスト。よって攻めの平均改善より保守的信頼ゲートを選好。
- public vs hidden risk:可視test井はtrainにも存在するためoverlap挙動が過度に効きうる/誤導しうる。sample submission行は隠しTVT_input行と正確に一致。overlapのみを唯一の検証信号にせず、hidden rerunでのロバスト性を優先設計。
- trust問題(いつGRを信頼するか)の一般解は未達で、path-level信頼指標が次の攻め所として残る。

## キーナンバー一覧

| 項目 | 値 |
|------|-----|
| Train井数 | 773 |
| 平均井長 | 6,587.65 行 |
| 平均隠し末尾長 | 4,895.20 行(中央4,840) |
| 平均隠し割合 | 73.3% |
| 隠しブロック数/井 | 正確に1 |
| TVT全体域 | 約9,245〜12,894 ft |
| 末尾TVTレンジ 平均/中央/95%/最大 | 29.41 / 26.37 / 54.42 / 121.84 ft |
| GR欠損(全/prefix/末尾) 平均 | 29.4% / 23.6% / 31.5% |
| prefix GR/型井相関 平均/中央 | 0.8005 / 0.8141 |
| 相関>0.5 井 / 負相関井 | 98.97% / 0% |
| 平坦ベースライン RMSE 平均/中央/95%/最大 | 12.81 / 10.67 / 29.01 / 70.64 ft |
| slope外挿 平均RMSE / 平坦超え率 | 59.33 ft / 13.2% |
| always-match / oracle min RMSE | 32.88 / 11.94 |
| oracle match採用割合 | 約9.4% |
| 学習ゲート OOF相関 | 0.02〜0.05 |
| 最良メタゲート(match4.8%) | 13.726 |
| Bayesianスムーザー(last-known/mixed/structural) | 12.49 / 21.39 / 24.09 |
| model-package 弱ベースLB | 7.261 → 7.218 |
| model-package 強ベース overlap RMSE | 0.0132 → 0.0237 |
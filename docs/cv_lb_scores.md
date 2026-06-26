# ローカルCV ↔ public LB 対応表

実際に Kaggle へ提出した施策の **ローカルCV(773坑井プールRMSE = 公式集計と同じ)** と
**public LB(200坑井の26% ≈ 52坑井プール)** の対応を記録する。**提出したら1行追記する。**

| exp | 手法 | local CV (pooled, 773坑井) | public LB (≈52坑井) | LB − CV | 備考 |
|---|---|---|---|---|---|
| exp001 | flat persistence | 15.9099 | **15.883** | −0.03 | CVがLBをほぼ的中 |
| exp004 | offset spatial (K=3) | 12.2919 | **14.419** | +2.13 | spatial単体。CV楽観(test周辺)でLB悪化 |
| 公開NB | 9-251 dwt-based(LGB×3+CB×3+hill+後処理) | 10.4046 | **9.8** | **−0.60** | 強NB。LB<CV(public52坑井が易しめ) |
| exp007 | 公開NB + 点群平面(cloudplane) | 9.9754 | **9.587** | **−0.39** | **CV −0.43 → LB −0.21 ≈ 半分**。点群平面が実LBでも改善 |
| exp011 | PF物理モデルNB(本番=PF-only) | **11.0791** | **9.15** | **−1.93** | ★最大の負ギャップ。**重テール手法**でLBが楽観。9.15は52井drawの~21%ile=favorable draw(過信禁物)。private 148井は ~10.5-11 へ回帰見込み。詳細 [pf_cv_lb_gap_analysis.md](pf_cv_lb_gap_analysis.md) |
| exp012 | PF + global縮小 c=0.78(PF自信過剰補正) | **10.5688** | **8.942** | **−1.63** | ゲートでCV/LB両改善(11.08→10.57, 9.15→8.94)。だが**重テール楽観は継続**:LB=52井draw**26%ile**。private予測 **~10.4** [8.7,12.5]。⚠**public では cloud-plane(9.587)に勝つが privateで逆転の罠**(下記★) |
| exp013 | exp007 cloudplane の学習を **CatBoost1本**に(lgbm×3+cb×3→cb×1, hill pass-through) | **10.1964** | **10.084** | **−0.11** | 反復コスト削減版。raw cb 10.2258 → 後処理Optuna best **10.1964**(α=1.0/tau=75/w_pf=0.07, 後処理ほぼ無効)。フルensemble(exp007: CV9.975/LB9.587)→ cb×1 で **CV +0.22 / LB +0.50**。**単体化の代償はLBで大きめ**(CV劣化の倍以上LBに乗った)。LB−CVギャップは−0.11と従来の強NB(−0.39〜−0.60)より小さい |
| exp017 | PF + global縮小 c=0.78 + **seed_std_max shrink-ramp** | **10.4867** | **8.986** | **−1.50** | exp012 の純global縮小に seed_std_max ramp を追加(`predict_gated_seedmax.py`)。CVは exp012(10.5688)から −0.082。**LB は exp012(8.942)とほぼ同値**(8.942→8.986, 52井ノイズ±1.6 内 = ramp は LB を動かさず)。LB−CV=−1.50 で **PF重テール楽観の系譜継続**(exp011 −1.93 / exp012 −1.63)。public 8.986 は過信禁物、private は ~10.4 へ回帰見込み |
| exp019 | **global PF+KNN ブレンド**(a=0.596·d_pf + b=0.581·d_knn, honestスタック) | **9.5119**(tw 9.4988) | **9.559** | **+0.05** | `predict_stack.py`。PF(exp011)⊥KNN(exp004)の直交ブレンド。well-fold 9.5119/typewell-fold 9.4988 と一致=リークなし・堅牢。**CV≈LB(+0.05)で珍しくギャップ消失**: KNNのspatial CV楽観(exp004 −2)とPFの重テールCV悲観(exp011 +1.9)が**逆向きに相殺**したと解釈。cloud-plane(CV9.975/LB9.587)に CV では勝つが **LB ではほぼ同値**(9.559 vs 9.587, ノイズ内) |
| exp023 | 公開NB `physical-model-less-overfitting-noise`(=`lb8-781-sel15-spread3` の PF seed 128→64)の**隠れ井セレクタエンジン** | **10.3680** | **8.777** | **−1.59** | LB は本NB(64-seed版)の実測値。**CVは リーク排除773井 honest**(`exp023_cv.py`, NBバイト一致移植・多agent検証済)。**LB−CV=−1.59 の大負ギャップ=PF系重テールの罠**(exp011 −1.93 / exp012 −1.63 の系譜): 52井小標本が壊滅井を取りこぼす(top-10井でSSE 26.3%)→ public 8.777 は favorable draw、private は ~10.37(CI[9.35,11.43])回帰見込み。**親NB 128-seed の LB 8.781 と 64-seed 8.777 は Δ0.004 = 52井ノイズ(±1.6)内で識別不能** → 著者の「128→64 で過学習減」主張は LB では裏付けられず(seed数は微レバー、前身解説§2 と整合)。セレクタは単一PF(11.00)を井別scale出し分け+persistence holdで −0.63 改善するが、本線 cloud-plane(9.98)/PF+KNN stack(9.51)に及ばず、DWT baseline(10.40)とほぼ互角。詳細 [pub_nb_physical_model_less_overfitting_analysis.md](pub_nb_physical_model_less_overfitting_analysis.md) |
| exp021 | offset **Universal Kriging**(exp004後継, 残差バリオグラム+1次トレンド, `exp021_offset_uk.py`) | **10.8638** | **12.197** | **+1.33** | exp004(plane)の form_f を UK に置換。**CV改善 −1.43 が LB に上乗せ(14.419→12.197, ΔLB −2.22)**。KNN offset は exp004 同様 **CV>LB(LB楽観でなく悲観)継続**だが gap は **+2.13→+1.33 に縮小**(exp021検証の「利得の主成分 ~1.12ft はリーク非依存」と整合; exp004 LB14.419 が高めdrawだった分も含む)。**flat 比 LB −3.69(exp004は−1.46)= offset単体ではLB最良**。ただし NB/stack(9.5-9.6)には及ばず → 本筋は cloud-plane/stack の平面材料を UK に差替 |
| exp024 | offset-UK + **shrink-to-persistence**(cdist=定数×距離で `damp·blend` を置換, `exp024_submit_cdist.py`) | **9.875** | **12.329** | **+2.45** | ★**CVは−0.99改善なのにLBは+0.13悪化**(exp021 10.864/12.197 → 9.875/12.329)。**CV利得がLBへ全く転移せず微改悪** = exp027 で機序判明した「damp下限を緩める/置換」レバーは **train特定分布への過適合**で本質改善でない(exp027 のholdout頑健性 −1.0 も LB では蒸発)。**閾値/shrinkチューニングはこれ以上やらない**判断の実証。教訓: 重テールの少数井に局在する CV利得(top3井依存)は52井LBにも148井privateにも乗らない。根本原因(UK面自体が外す井)を断つ必要 → exp028 |
| exp029 | offset-UK **近傍数 K=3→4**(`exp029_offset_uk_k4.py`, 他は exp021 と完全同一) | **10.6414** | **12.005** | **+1.36** | ★**CV −0.22 が LB −0.19 にほぼ等倍転移**(exp021 10.864/12.197 → 10.641/12.005, 転移率~86%)。**exp024(de-damp)が非転移だったのと対照的=「面の推定を良くする(近傍増・dipを保持)」改善は転移する**(信頼の再重み付けexp024✗ / 信号抑制trend-decay✗ とは別種)。exp029 検証: 近傍数スイープ最小が K=4(typewell-group holdout 頑健)、「外挿ほど多くの近傍」適応Kは全滅([[rogii-exp029-interp-extrap-k]])。**offset-UK 単体 LB 最良を更新**(12.197→12.005, flat比 −3.91)だが NB/stack(9.5-9.6)には依然及ばず。K方向は K=4 で頭打ち(K≥5 はCV悪化) |
| exp047(再fit) | exp029 + **test-peer 増強**(geomatch+augment+gate0.5), JSON未添付=**再fit変分** | (CV spatial −1.43) | **14.413** | — | 第1提出(`fisrts_submit.ipynb`)。当初peer害と誤判定→真因は**再fit変分**(下記exp047と変分のみ差) |
| **exp047(凍結)** | 同上 だが **凍結変分インライン**(`exp047_submit.py`) | (CV spatial −1.43) | **11.844** | — | ★**offset単体LB最良更新(exp029 12.005 → 11.844, −0.16)**。第1提出との差は**変分の出どころだけ**(再fit→凍結, ファイルdiff確認)で **LB −2.57**。再fitはrange短く(ANCC1972 vs凍結2859)peer点を過重み付けし害増幅。⚠CVは変分感度を再現せず(凍結≈再fit, gate振っても差+0.03)=**CVは変分×peer相互作用の物差しでない**。−0.16はpublic52井ノイズ内の可能性、robustには「凍結+peerは害でなく僅か助」。教訓=**JSONレス再fitは病的になりうる→凍結値を必ずインライン**。次手=frozen --no-peer提出でpeer単独寄与確定 |
| exp117 | offset-UK K=4 + **augment**(距離4近傍を維持 + 同typewell-group最近傍を1本追加, `submission_augment_uk.ipynb`) | **10.6217**(honest, exp029 10.6414比 −0.0196) | **11.523** | **+0.90** | exp029(K=4, CV10.6414/LB12.005)に typewell-group 情報を載せた変分。**honest CV 改善 −0.0196 は境界19井に律速されノイズ規模**(exp117 全26config中 唯一プラスの augment_k4_a1)。**LB は 12.005→11.523 で −0.482** だが **52井ノイズ(±1.6)内で識別不能**=exp029 と LB 上有意差なし。CV≫LB(+0.90)は offset-UK系の spatial CV楽観の系譜(exp029 +1.36 / exp021 +1.33 と同系, gap やや縮小)。**augment は test の typewell を train group へ best-lag 照合できた井のみ発火、未照合(grp=−1)は exp029 と bit 一致**(ユーザ要件「同group不明なら exp029 と同挙動」を厳守, max\|Δ\|=0.00 検証済)。offset-UK 単体としては exp047凍結(11.844)に及ばず、本線 NB/stack(8.5-8.7)には遠い。**結論不変=group-aware 近傍選択はスコアレバーにならない**([exp117 README](../../EXP/exp117/README.md), [[exp117-group-aware-neighbor-selection-nogo]]) |
| exp116 | **近傍掘削方位b + 収縮 deviation補正**(`TVT=TVT(PS)−c·(ΔZ−b·ΔN)`, b=近傍K=80井の既知ディップを掘削方位ベクトルDで投影, c=0.6, **blendなし単独**, `EXP/exp116/submission_exp116.ipynb`) | **12.15**(honest LOO pooled, nested-c OOF 12.18) | **11.989** | **−0.16** | ★**offset-UK系と違い良転移**。LB−CV=−0.16=52井ノイズ±1.6内でほぼ一致(むしろ良化)= flat persistence(−0.03)と同系の **well-internal 良転移**。**spatial offset系(exp004 +2.13 / exp021 +1.33 / exp029 +1.36 / exp117 +0.90)の CV楽観を回避**=本手法は予測に**既知Z軌道**を厳密利用(`TVT=EGFDL−Z+C` 由来)しディップ b のみ近傍依存のため、純空間内挿の「test周辺で利得目減り」を受けにくい。**persistence(15.91)を −3.9 改善**だが NB/stack(7.6〜8.7)・offset-UK(12.0)帯で本線未満。掘削方位は PS前既知=リーク無([[exp116-tvt-egfdl-z-identity]]) |
| exp034 | **洗練版 PF×KNN stack**: selector-PF(sp45) ⊥ offset-UK-k4 の固定2スカラ線形ブレンド(a=0.627·selPF + 0.707·UK, `predict_stack.py`) | **8.6175**(well=tw 8.6179) | **9.221** | **+0.60** | ★**robust honest-CV stack で LB 最良を更新**(exp019 9.559 / cloud-plane 9.587 を **−0.34〜−0.37**)。exp019(raw-PF⊥offset-plane)を両成分とも洗練版に格上げ(selector-PF sp45=10.59 / offset-UK-k4=10.64)。**CV は exp019 から −0.89 改善したが LB は −0.34 しか乗らず(転移率 ~38% ≒「LB改善≒CV改善の約半分」目安どおり)**。LB−CV=+0.60 の正ギャップ = **offset-UK の spatial CV楽観(単体 CV10.64→LB12.0, +1.36)が selector-PF の重テール CV悲観(単体 CV10.59→LB~8.78)を相殺しきれなかった**(exp019 は gap+0.05 で相殺成立 → exp034 は magnitude が非対称で釣り合わず, exp034 README §5 の予測が的中)。well=tw 一致で**リークは無く CV 8.618 は真値**、+0.60 は純粋に転移性の問題。selector の favorable-draw 楽観は UK 混合でヘッジ済 → 純 selector(exp023 単体 LB 8.78)より信頼できる blend 値。**結合器分析**: 周辺特徴(cloud_comb/beam/raw-PF)・regime handoff・per-point GBDT(型井過学習 gap+0.26)は全て lin2 を超えず、gated-per-well のみ CV 8.44 だが微過学習 → 2成分が直交かつ tamed で固定2スカラが最堅牢([[rogii-exp034-refined-stack]]) |
| exp041 | **soft gated combiner**(井別oracle重み (a*,b*)→GBDT回帰→λ=0.5 で global(.627,.707)へ縮小, **consistency-only特徴**=予測統計12のみ, `predict_gated.py`) | **8.396**(tw-OOF, lin2比 −0.222, P(gain)0.98) | **8.907** | **+0.51** | ★★**robust honest-CV stack の LB 最良を更新**(exp034 lin2 9.221 を **−0.314**)。exp034 の固定2スカラを **per-well 2重み gating** に格上げ(井別の信頼配分を leak-free 整合性特徴から GBDT 回帰し λ=0.5 縮小)。**CV改善 −0.222 が LB に −0.314 と等倍超で転移(転移率 ~1.4倍)= 事前予測 ~9.11 を上回る好結果**。exp034 の「半分転移(~38%)」や旧目安「LB改善≒CV改善の半分」を**上回る稀な over-transfer** = gated 利得は重テール少数井でなく**多数井の地質/整合性 aware な穏やかな再加重**が担う(diffuse で小標本でも目減りしにくい, [[rogii-exp041-gated-combiner]] アブレ NO-SPATIAL/seed_std除外でも利得残存と整合)。LB−CV=+0.51 の正ギャップは exp034(+0.60)と同系(offset-UK spatial CV楽観 × selector-PF 重テール CV悲観)。**重テール favorable-draw 系(exp012 8.942 / exp017 8.986 / exp023 8.777)に public で肉薄しつつ honest CV 裏付けあり → private でも崩れにくい本命**。consistency-only(テスト不在列=surface/geology に非依存, train/test 完全一致 max\|Δ\|4e-07 検証済)を採用したので surface混入の幻(NO-SPATIAL −0.285)に依存せず安全 |
| exp059 | **exp041 × ridge-sp45 sub_1 の出力線形結合** `0.9·exp041 + 0.1·sub_1(GBDT)`(`submission_blend_nb.ipynb`) | **8.354**(⚠**CV訂正 exp119**: 旧公表 8.305 は surface特徴リーク汚染値→clean=deployed CONSIST-only gate。exp041単体 8.396比 −0.042, P(gain)0.91) | **8.729** | **+0.38** | ★**我々の honest stack で LB 最良更新(exp041 8.907 → 8.729, −0.178)**。honest CV −0.044(8.349→8.305)が **LB −0.178 へ ~4倍 over-transfer**=**モデルクラス多様性(sub_1=GBDT回帰 ⊥ exp041=gated物理ブレンド)が素直に転移**([[rogii-exp019-stack]] PF×KNN CV≈LB と同系)。LB−CV=+0.42 は exp041(+0.51〜+0.56)より**ギャップ縮小**=多様性分が目減りせず乗った。sub_1=公開NB dual-pipeline の Pipeline A "ridge-sp45" GBDTスタック(LGB×3+CB×2+Ridge, honest tw-fold 単体10.633・[[rogii-exp059-dualpipeline-sub1-blend]])を artifacts同梱**学習済モデルで fast-load**。proj/selector/override は不採用。第2提出(多様性ヘッジ)として private 本命候補。w=0.85〜0.92 はほぼ同等 |
| exp075 | **combined_top40 単一HGB standalone**(parquet系31 + exp070近傍幾何9, apply_pp[α1/τ85/wpf.09], ブレンドなし, `submission_top40_nb.ipynb`) | **10.4373**(tw-OOF, sub_1単体) | **9.971** | **−0.47** | ★**初の単一HGB sub_1 standalone 提出**。**LB−CV=−0.47(LB<CV)= DWT-NB系譜の転移パターン**(公開NB baseline −0.60 / cloud-plane −0.39 と同帯=public 52井が易しめ + sub_1の主信号に well-internal GR予測子[PF]を含む)。**懸念した新フィールド崩落(LB≫CV)は public draw では発生せず**(支配特徴 tvt_dense50_d/geom_drift_o の optimistic近傍が public では効いた)。特徴選択の効果が honest に LB へ転移: exp072(公開NB195→top50で CV11.04→10.67)+ exp075(top50に exp070近傍幾何geom_drift_o足して→10.44)→ LB 9.971。**ただし standalone は中位**: 我々の stack(exp041 8.907 / exp059 8.729 / exp034 9.221)に遠く及ばず=sub_1単体でなく**blend材料としての価値**(combined_top50×exp041 は honest CV **8.258** だが未提出)。⚠public favorable の可能性、private 148井は ~CV 10.4 へ回帰見込み。次手=combined_top50 を exp041 と 0.85/0.15 ブレンドして提出(CV系統最良8.258の転移確認)→ **実施: 下の exp075(blend) 行, LB 8.640** |
| **exp075(blend)** | **combined_top50 単一HGB × exp041(gated) `0.85·exp041 + 0.15·sub_1`**(`submission_blend_top50_nb.ipynb`) | **8.311**(⚠**CV訂正 exp119**: 旧公表 8.2582 は surface特徴リーク汚染値→clean=deployed CONSIST-only gate。exp041単体 8.396比 −0.085 / exp059 8.354比 −0.043, sub_1単体 10.406) | **8.640** | **+0.33** | ★★**我々の honest stack で LB 最良更新(exp059 8.729 → 8.640, −0.089)**。honest CV −0.047(exp059 8.305→8.258)が **LB −0.089 へ ~1.9倍 over-transfer**(exp059 4倍 / exp041 1.4倍 と同系)。**= exp075 の特徴選択(公開NB195→top50 + exp070近傍幾何 geom_drift_o)が単一HGB のままでも honest に LB へ乗る**(exp075 standalone LB9.971<CV と整合)。★**exp093 の知見「sub_1 の standalone 精度向上は直交性天井でブレンドに効かず、top50 単一HGB ≈ top50 5モデルスタック(blend 8.258 vs 8.257)」を実LBで裏付け** = 重い LGB×3+CB×2+Ridge(exp059)でなく **軽い単一HGB + 良特徴で同等以上**([[exp093-blend-orthogonality-ceiling]])。LB−CV=+0.38 は exp041(+0.51)/exp059(+0.42)と同系(offset-UK spatial CV楽観 × selector-PF 重テール CV悲観)で**ギャップ漸減**=多様性が目減りせず乗った。⚠**新フィールド崩落(LB≫CV)は public draw では発生せず**(`_o` optimistic近傍が public で機能)。koolbox/LGB/CB非依存・CPU可、ローカル端到端smoke+4レンズ敵対監査+robustness修正済。private 本命候補(第2提出ヘッジ) |
| **exp094(blend+proj)** | **exp075 blend `0.85·exp041 + 0.15·sub_1` に projection 後処理**(dU=(tvt+Z)−anchor 空間の robust deg-4 多項式射影, raw_w=0.45, 公開NB lb7295 cell20 同型・**後処理のみ再学習不要**, `EXP/exp094/submission_blend_proj_nb.ipynb`) | **8.236**(⚠**CV訂正 exp119**: 旧公表 8.1824 は surface特徴リーク汚染値→clean=deployed CONSIST-only gate。exp075 blend 8.311比 **−0.075**=projection利得は clean でも維持, P(gain)1.00) | **8.545** | **+0.31** | ★★★**我々の honest stack で LB 最良更新(exp075 blend 8.640 → 8.545, −0.095)**。honest CV −0.0758(8.2582→8.1824)が **LB −0.095 へ ~1.25倍 over-transfer**(exp059 4倍 / exp075 blend 1.9倍 / exp041 1.4倍 と同系の over-transfer 群)。**= 後処理(幾何平滑)も honest CV 改善が LB に素直に乗る**ことを実証。LB−CV=+0.36 は exp075 blend(+0.38)/exp059(+0.42)よりさらに**ギャップ漸減**=projection 利得が目減りせず転移。**機序**: 生 blend の eval zone 予測を `dU`(地層に沿う幾何残差・PS点で0アンカー)空間の低次多項式へ robust(Cauchy重み)射影し、滑らかな dip/curvature を復元しつつ wrong-branch 外れ点(GRマッチ非一意 dominance≈1.10)をダウンウェイトして除去([[exp093-blend-orthogonality-ceiling]] とは別軸=base精度でなく**幾何後処理**で稼ぐ)。**leak-free**(eval点の予測と幾何MD/Zのみ・真値不参照, exp094 多agent敵対監査=確定欠陥0・絶対TVT空間とΔ空間一致4.6e-12)。**後処理のみ・CPU一瞬・koolbox/LGB/CB非依存** = exp075 blend NB に1セル足すだけ。⚠ honest かつ well-internal で draw 依存低いため private 転移も崩れにくい見込みだが、public 52井ノイズ±1.6内の可能性は残る。**private 本命候補(exp075 blend を更新)**。比較: exp094 で SavGol≈無効・apply_pp再適用 非頑健・Gold honest 悪化(projection のみ採用, `EXP/exp094/README.md`) |
| **exp119(UK→exp117augment)** | **exp94 の offset-UK 片腕を exp117 augment-UK(距離K4 + 同typewell-group最近傍1本追加)へ差替**(gate も augment UK で再学習=`exp119_train_table.csv`, projection 据置, `EXP/exp119/submission_blend_proj_augUK_refit_nb.ipynb`, CONSIST-only gate=leak-free) | **8.229**(clean CONSIST-only, exp94 clean 8.236比 **−0.0070**, 19境界井律速) | **8.399** | **+0.17** | ★**我々の honest stack で LB 最良更新(exp094 clean 8.236/LB8.545 → LB 8.399, −0.146)**。⚠ honest 773 CV は **−0.0070(noise規模)なのに LB −0.146 = ~20倍 over-transfer** → **favorable public draw の公算大**: augment が大きく直す境界井(例 91db7070 per-well RMSE 26.6→22.3, [[exp117-group-aware-neighbor-selection-nogo]])が public 52井に1本でも入れば pooled は −0.15 規模動く(検算: 1井 5000点 26→22ft で 52井RMSE 8.545→~8.33)。**±1.5 の 52井ノイズ band 内**でもある。**ただし downside 無し**: exp119 は exp94 と **19境界井のみ差**(全て augment が改善/中立を期待・754井は exp94 と同等)→ private でも境界井は同様に改善するが **margin は full-773 の −0.007 へ回帰見込み**。public 8.399 を最終選択の絶対指標にしない(重テール/少数井 favorable-draw, 上の★ルール)。leak-free([[exp119-gate-blend-cv-leak-surface-feats]]) |
| **exp124(3腕joint shallow gate)** | **3腕 joint gate{pf,uk,hgb}(HGBを固定0.15でなく per-well 重みで gate)+ shallow GBDT(depth2/leaf7/min_leaf40)+ λ0.5 + projection**(`EXP/exp124/submission_exp124_joint_gate_nb.ipynb`, clean CONSIST-3 gate=leak-free) | **~8.06**(tw, clean prod 8.236比 −0.18; wf平均~8.10; nested-CV 8.064) | **8.831** | **+0.77** | 🔴**明確な悪化・REFUTED**(exp119 LB 8.399 → **+0.43 後退**, 我々stack系譜 exp041→119 で初の LB 後退)。**LB−CV=+0.77 は stack系(exp041〜119 の +0.17〜+0.51)を大きく逸脱**=CV利得が転移せず逆噴射。**機序=thin-tail 過適合**: 本変更の honest CV −0.18 利得は破綻 PF/UK 井の **HGB joint 救済に支配**(top10井除外で利得消失 +0.002, helped399/hurt374)=[[exp012]]/[[exp024]]「少数井局在の CV利得は 52井LB/148井private に乗らない」罠そのもの。**exp041 gate が転移した理由(diffuse=多数井の穏やかな再加重 [[rogii-exp041-gated-combiner]])と真逆**: shallow tree + 3腕で per-well 重みに自由度を与えると CV は下がるが sharp/brittle な配分になり public draw で誤配分。**敵対検証は CONFIRMED_THIN(符号は全seed正だが利得は少数井支配)と正しく警告**していた=警告を過小評価して提出したのが判断ミス。leak は検証済で無関係(target摂動0.0)=純過適合。→**revert to exp119(8.399)**。**教訓=gate は exp041 の default GBDT(diffuse)版を保て。CV最適化のための gate shallow化/腕追加は thin-tail 過適合で LB 逆効果**([[exp124-blend-search-joint-hgb-gate]]) |
| **exp132(simplePF ramp)** | **単純PF(128seed lik-ens, scale5)の尤度参照を ramp(自ビルド×型井 距離合体 w=clip(1−d/2400))へ差替**(`EXP/exp132/submission_simplePF_ramp_nb.ipynb`, USE_RAMP toggle, 可視井=物理/隠れ井=PF-ramp) | honest 773 force-hidden(12seed計測): tw 11.274 / **ramp 10.784(−0.49)** | **9.220** | — | 🔴**改善なし(NO-GO)**。simple-PF typewell baseline=exp011 LB **9.15** → ramp 9.220=**+0.07(52井ノイズ±1.6内=改善せず・点推定は僅か悪化)**。**honest CV −0.49 が LB へ転移せず**=exp132診断どおり thin-tail(利得の~83%が~10-15発散井救済/excl-div −0.08/median0)。[[exp132-pf-combined-reference-thin-tail]]/[[exp124-blend-search-joint-hgb-gate]]/[[exp012]]「少数発散井のCV利得は52井LB/private非転移」確定。⚠提出は128seed・CVは12seed計測で非対称 |
| **exp133(selPF ramp)** | **最良PF=selector-PF(公開sel15-spread3: 128seed lik-ens scale選択+beam14+hold)の尤度参照を ramp へ差替**(`EXP/exp133/submission_selPF_ramp_nb.ipynb`, USE_RAMP toggle, selector/hold/beam不変=ramp純効果) | honest 773 force-hidden(128seed): tw 10.371 / **ramp 10.055(−0.32)** | **8.817** | −1.24 | 🔴**改善なし=ramp/合体参照路線は LB改善に NO-GO 確定**。selector-PF typewell baseline=公開sel15-spread3 LB **8.781**(exp023/親NB)→ ramp 8.817=**+0.036(±1.6ノイズ内=改善せず・点推定僅か悪化)**。**honest CV −0.32 が LB へ転移せず**=exp133診断どおり thin-tail(利得の~63%が11発散井/excl-div −0.12/median−0.002)。selectorが既にhold/128seedで発散処理済→test hidden井でramp救済が冗長/不在。[[exp133-ramp-on-selector-pf]]/[[exp124-blend-search-joint-hgb-gate]]。LB−CV=−1.24はPFエンジンの all-hidden CV vs 物理混在LB の常gap(exp023 −1.59同系) |
| 公開NB(dual-pipeline-self-verifying) | **ridge-sp45(A) + fleongg(B) 0.55/0.45 + ガード付き重複オーバーライド + 0.7 selector** | 未測定(honest成分: sub_1 tw-fold 10.633 / selector ~10.37) | **7.620** | — | ★**現 public 最強(我々の最良8.729を 1.1ft 超)だが honest でない**。差の主因は(a)**重複井オーバーライド=test井idがtrainにも在る時 train コピーの真TVTを読むラベルリーク**([[rogii-exp059-dualpipeline-sub1-blend]])が **public で発火している強い証拠**(7.620の跳ね = 過去分析「scored setでは無発火寄り」を**更新**)+(b)0.7 selector 重テール favorable-draw([[rogii-exp023-sel15-cv]] public 8.78は52井楽観)。**両者とも private 非転移リスク大**: override は完全hidden private で no-op(著者 caveat)・selector は148井で honest ~10.37 へ回帰見込み → **private では honest核 + selector崩壊で 8.7〜9.5 帯へ後退の公算**。public 7.620 を最終選択基準にしない(重テール+リークの罠) |

> ⚠**[exp119 で発見・要訂正] ゲートブレンド系の "local CV" 列は ~+0.05 リーク楽観だった**(2026-06-24)。
> exp041 gated combiner の honest-CV 解析(`build_exp041_oof` の full-FEATS gate=bundle d41)が
> `well_features.csv` の **surface/geology 群**(n_surf, layer_thick_*, surf_prox_*, n_surf_crossed_eval, surf_dip, surf_roughness)を
> gate 特徴に含んでいた。これは `extract_features.py:92` で **eval-zone の地層トップ FORMS(ANCC..BUDA)**から算出され、
> [exp116](../EXP/exp116/README.md) の恒等式 `TVT+Z=EGFDL+C`(eval std 0.005ft)より **eval-zone TVT を符号化したリーク**
> (しかも **test の horizontal_well.csv に FORMS 列は無い**=test 算出不能, ablation で +surface のみ −0.23ft が well-fold でも残存=リーク署名)。
> **deployed 提出 NB は全て CONSIST-only gate(`train_gbdt: X=tbl[CONSIST]` 12特徴のみ)=クリーン**なので
> **public/private LB は無汚染・有効**。汚染は**報告された CV 数値のみ**。clean(=deployed CONSIST-only)再計測値:
>
> | exp | CV列(published, 汚染) | clean CV(CONSIST-only=deployed) | LB |
> |---|---|---|---|
> | exp041(gated 単体) | 8.396(=元々clean, 該当列は consistency-only) | 8.396 | — |
> | exp059(blend) | **8.305 → 8.354** | 8.354 | 8.729 |
> | exp075(blend) | **8.2582 → 8.311** | 8.311 | 8.640 |
> | exp094(blend+proj) | **8.1824 → 8.236** | 8.236 | 8.545 |
> | exp119(exp94+UK→exp117augment) | — | **8.229**(−0.0070 vs exp94 clean, 19境界井律速の noise) | **8.399**(★stack最良; だが favorable public draw 公算=CV −0.007 vs LB −0.146) |
>
> 検算: full-FEATS が published を厳密再現(8.3492/8.2582/8.1824)・CONSIST-only d41=8.3962 が exp041=8.396 を再現。
> exp034(固定lin2, gate無)と sub_1(HGB arm, FormationPlaneKNN/DenseANCC は self除外の近傍補間)はクリーン。
> 詳細 [EXP/exp119/remeasure_cleancv.py](../EXP/exp119/remeasure_cleancv.py)。**LB−CV gap も clean 値で +0.31〜+0.42 と他stack行に整合化**(exp094 +0.36→+0.31)。

> private LB(残り74% ≈ 148坑井)は最終提出後に判明。

> ★**最終提出を public LB で選ぶな(重テール手法の罠, 2026-06-02 実測確定)**: gated PF(exp012)は public LB **8.942**
> で cloud-plane(9.587)に勝つが、これは **PF が重テール(壊滅井が pooled 支配)で 52井小標本だと楽観に出る**ため
> ([pf_cv_lb_gap_analysis.md](pf_cv_lb_gap_analysis.md))。well-bootstrap で **private ~148井の予測: gated PF ~10.4 / cloud-plane ~9.8**
> → **private では cloud-plane が勝つ公算**。public LB の順位は信用せず、**773 honest CV** と private bootstrap で選ぶ。
> per-well RMSE 中央値 ≪ pooled なら(重テール)その手法の小標本LBは絶対指標にしない。

## 公開NB(9-251 dwt-based)系の CV↔LB 関係 ★重要(2点で実測確定)

提出実測(2026-06-01, public LB ≈52坑井):

| | local CV(773坑井, 後処理) | public LB | LB−CV(絶対) |
|---|---|---|---|
| 公開NB(baseline) | 10.4046 | 9.8 | −0.60 |
| + 点群平面(cloudplane) | 9.9754 | **9.587** | −0.39 |
| **改善(baseline→cloud)** | **−0.429** | **−0.213** | |

**2つの読み取り**:
1. **絶対では LB < CV**(公開NB系は LB が CV より良い)。理由: public 52坑井サンプルが train 中央値より易しめ
   (52坑井LBは std≈1.6 ノイズ)+ 強NBは効きの主体が GR予測子(坑井内完結, オフセット密度非依存)で
   spatial単体のような CV楽観(exp004: CV12.29→LB14.419)を受けにくい。
2. **改善の乗り方は ~半分**: CV −0.43 に対し LB −0.21(比 ≈ 0.50)。**team の旧知見「LB改善 ≒ CV改善の約半分」が
   強NBでも成立**(前ターンに書いた「強NBは等倍で乗る」は **この提出で否定された**ので撤回)。
   半分になる機序: 点群平面の利得は**周辺/難坑井で大きい**(exp008 honest −0.65 vs pooled −0.37)が、public 52坑井は
   易しめ → そこでの利得は小さく出る。LB<CV のオフセットも改善で縮む(−0.60→−0.39)。

**運用**:
- 主指標は **773坑井 local CV(低分散)**。**LB への伝達は「CV改善の約半分」を見込む**(強弱問わずこの目安で扱う)。
- 点群平面は **CV −0.43 / LB −0.21 = 実LBで本物の改善**。さらに伸ばす施策も同じ「CV改善×~0.5 が LB」で評価する。

**公開NB(9-251 dwt-based)のベースライン CV(2026-05-31, Kaggle 実行ログより)**: 773坑井 5-fold OOF
(RMSE on ΔTVT=TVT)。単体 CatBoost 最良 10.474 → **hill climbing 結合 10.429** → 後処理 Optuna **10.4046**
(alpha=1.0/w_pf≈0.07=後処理ほぼ無効, 「後処理は脇役」を再確認)。**= 点群平面を足す前の基準 10.40**。
exp007 で点群多地層平面を組み込んだ `...-cloudplane.ipynb` を Kaggle で再ラン(artifacts無効化→再学習)した結果
(`EXP/exp007/rogii-exp007.log`, 2026-06-01): 単体 LGB 10.23-10.30 / CatBoost 10.09-10.12 →
**hill-climbing 10.003 → 後処理 9.9754**。**baseline 10.40 から −0.43ft(−4.1%)の確かな改善**。
exp008 のローカル full pipeline(--fast)とも delta 一致(local baseline 10.52→+cloud 10.15=−0.37、
Kaggle full=−0.43; local --fast は ×3+GPU でない分だけ絶対値 ~0.1 高いが delta は同方向同規模)。
→ 点群平面(exp004 主役レバー)の組込が full pipeline で実証。**実LB: baseline 9.8 → cloudplane 9.587(−0.21)**
(CV −0.43 の約半分が LB に伝達。詳細は下の「公開NB系の CV↔LB 関係」節)。

## 読み方 / 知見

- **flat は CV≈LB(差 0.03)。** flat の per-well 誤差は坑井固有の TVT wander で train/test 間で
  安定 → **ローカルCV(773坑井)が LB の良い予測子**になる。
- **spatial は CV が約 2 楽観的(12.29 → 14.419)。** 近傍ベース手法は、CV だと同一集団(train)の
  密な近傍で利得が膨らむが、test 坑井は **train 限定近傍(エッジで疎)** で利得が目減りするため。
  実際 flat は自CVブートストラップの ~55%ile(典型)に着地したのに、spatial は **91%ile**(高め)に
  着地 = 一律に難しいのではなく spatial 特有の CV 楽観。診断: `EXP/exp004/diag_cvlb.py`。
- **しかし spatial(14.419) < flat(15.883) は LB で直接確認 = レバーは本物。**
  **目安: LB の改善幅 ≒ ローカルCV 改善幅の約半分**(CV −22.7% → LB −9.2%)。
- **運用ルール**:
  - 52坑井LBは **std ≈ 1.6 のノイズ**(提出ごと ±3 揺れる)。**±1.5 未満の差は誤差**として扱う。
  - **主指標はローカルCV(773坑井, 低分散)**。LB は「方向(flat に勝てているか)」の確認に使う。
  - **LB の 1 値を追ってハイパラを弄らない**(過学習)。LB を動かすのは材料の質×多様性(exp005 以降)。

### exp005 による spatial CV-LB ギャップの校正(2026-05-31, 敵対的検証2ラウンド済)

[`EXP/exp005/`](../EXP/exp005/) で、test 坑井の周辺性(diag: 見えてる3坑井の nbr_dist = 937/961/1261ft
= train の 52〜67%ile)を**近傍を削らずに**再現する物差し(自然 nbr 部分集合での full_ref 採点)を作った。

- **full_ref 12.29 は楽観**。自然に周辺な坑井だけ採点すると `nbr∈[937,1261]`(test実帯)=12.47、`nbr≥960`=13.33。
  → **honest spatial CV は単一値でなく不確実な帯 ≈ 12.4〜13.3**(裾の扱いで上下)。
- **「楽観 半分 + 標本分散 半分」のきれいな分解は成立しない**(検証で脆いと判明)。忠実帯12.47(std0.85)では
  LB14.419 は 99.5%ile = **見えてる3坑井は full test を代表せず、full test はより周辺/難**の可能性が高い。
- **不適な物差し**: バッファLOO(近傍を削る)は11%しか動かさず非対称、地理クラスタ holdout は nbr が
  実坑井最大8665すら超え過補正 → どちらも使わない。**自然 nbr 周辺帯の pooled を保守側指標として併記**する。
- 副産物(最重要): 公開NB の `FormationPlaneKNN`(1井1median点平面)は単体 RMSE 18+ で flat に負ける弱 feature。
  **点群ベース平面(exp004, 12.29)が圧倒**(効きの正体は重みでなくデータ=点群 vs 1点, 検証 confirmed)。
  → 改善の本丸は「PLANE_K を下げる」ではなく「**NB の空間特徴を点群ベース多地層平面に置換/拡張**」(exp006)。

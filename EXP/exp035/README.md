# exp035 — bi-GRU kill-test: 「系列融合した GR は転移する信号を持つか?」

> 動機: [exp034](../exp034/) の固定2スカラ stack `pred = last + 0.627·selPF_δ + 0.707·UK_δ`(honest 773 CV = **8.6175**)を
> アンカーに固定し、**Mamba を書く前に**、安い **bi-GRU** で「評価ゾーン GR を系列融合すると、stack を超える *転移する* 上積みが出るか」だけを検定する。
>
> 設計判断(ユーザ確定): **アンカー = lin2**(残差ターゲット `target − lin2`)。GRU は lin2 へ加える **±6ft cap 補正**のみを出す → 最悪でも 8.6175 stack に戻る。
> bi-GRU が転移信号を出せなければ、容量の大きい bi-Mamba は過学習を増やすだけ = **Mamba ルートを安く棄却できる**。

## なぜ bi-GRU が正しい代理か

- GRU と Mamba(selective SSM)は「系列を双方向に1パスで畳み込み、長距離状態を保つ」同型の道具。**54 型井群しかない**以上、Mamba の追加容量は新しい信号を生み出さず過学習を増やすだけ。
- GRU は **CUDA カーネル不要**(Kaggle オフライン import リスクなし)。kill-test の合否は GRU で十分判定できる。

## 入力チャネル(全て本番テスト合法 / リーク列 ANCC..BUDA・真TVT は不使用)

| チャネル | 中身 | 役割 |
|---|---|---|
| `sel_delta` | selector-PF(sp45)の PS残差 | lin2 第1成分(入力にも供給) |
| `uk_delta` | offset-UK(K=4)の PS残差 | lin2 第2成分(最強の空間レバー) |
| `sel_seed_std` | PF の seed-spread | 最強の honest 困難度軸([exp031]) |
| `md_since` | PS からの MD 距離(kft) | 外挿度。**suspect**(overshoot 再導出の罠)→ ablation 監査 |
| `gr_z` | 評価ゾーン GR を**PS前統計のみ**で robust 標準化 | 主信号 |
| `gr_missing` | GR 観測フラグ(~30%NaN) | 双方向読みを正当化 |
| `dgr` | gr_z の系列勾配 | 局所形状 |
| `gr_mismatch` | `(GR − typewell_GR(UK予測TVT)) / gs` | 「baseline が層位を外しているか」の安い信号(真TVTでは絶対 sample しない) |
| `dz_dmd` | 評価ゾーンの (ΔZ/ΔMD) | `TVT=pos−Z` の観測ドライバ |

## ターゲット / モデル

- ターゲット = `target − lin2_resid`、`lin2_resid = a·sel_delta + b·uk_delta`(a,b は **fold内 train で no-intercept LS 再fit** → OOF lin2 = 8.6175 を checksum で再現)。
- 最終予測 = `lin2_resid + tanh(g)·6ft`(g = bi-GRU 出力)。Huber 損失。PS連続性は残差定義で自動。

## 実験段階

- **Stage A(ゲート)**: 2層 bi-GRU(hidden 48, ~80–120k params)、**54 型井 GroupKFold 5-fold**(保守)＋ **well 5-fold**(楽観)。grouped-OOF pooled RMSE のみで選択/early-stop。
- **Stage B(必須 ablation)**: `gr_*` チャネルを well 内シャッフル → 再fit。利得が GR から来ることを証明。

## 合否(3条件すべて)

1. grouped-OOF pooled RMSE ≤ **8.42**(lin2 −0.20 以上)
2. well-fold と typewell-fold の gap < **0.10**(>0.10 = 55群暗記 = 撤退)
3. GR-permutation が利得の **≥60%** を消す(残りが md_since/dz の overshoot 再導出なら LB 逆行の罠)

→ いずれか1つでも外せば **Mamba ルート棄却**。

## ファイル

| ファイル | 役割 |
|---|---|
| `prep_features.py` | キャッシュ(exp034/exp019)+ 生ファイルから per-point 特徴 npz を正準順で構築・checksum |
| `gru_killtest.py` | bi-GRU Stage A/B 学習・CV・合否判定 |
| `exp035_features.npz` | 前処理出力(中間) |

## 結果

(実行後に追記)

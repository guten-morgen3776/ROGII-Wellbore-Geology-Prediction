# GeomGate / GeomFiLM 設計メモ

対象モデル: `WARP_U2Net`（`SCA_U2Net_Reg`をバックボーンとする1次元波形回帰モデル、GR系波形＋坑跡幾何＋typewell cross-attentionで構成）

作成日: 2026-07-17

---

## 1. 背景・動機

### 1.1 SAMの5foldアブレーション結果

| arm | 終盤20ep平均 | Δbase | best(参考) |
|---|---|---|---|
| base | 10.130 | +0.000 | 9.383 |
| no_sam | 9.725→（5fold平均） | 約-0.1（fold間ばらつきあり） | ほぼ同等 |

1foldだけ見た際は-0.405の改善に見えたが、5fold通すと「あってもなくても大差ない」という結論に収束した。1fold結果はrun間ノイズの範囲内だったと判断できる。

### 1.2 SAMが冗長だった理由（3つの仮説）

1. **構造的に迂回可能**: SAMはUSAE内でRSUの生出力`y1`をゲートした`y2`をスキップ接続にのみ使っており、エンコーダのトランク自体（次段へのpooling入力）はゲート前の`y1`を使っている。decoder側の最初のREBNCONVが`cat([upsample, skip])`をすぐ畳み込むため、SAMが行う位置ごとの重み付けをdecoderの畳み込み自体が学習で代替できてしまう。
2. **content-blind**: SAMは`out_ch=64`チャンネルのmax/avgという2つのスカラー系列だけを根拠にゲートを作る。入力が15ch程度の物理的に異質な少数チャンネル（GR系7ch＋幾何系8ch）であるため、チャンネル方向のmax/avg集約に意味のある分散が乗りにくい。
3. **deep supervisionとの役割競合**: side1〜side6による多重解像度supervisionが「MD軸上のどこが重要か」を直接勾配で教えているため、SAMの自己教師的（max/avgヒューリスティック）な空間ゲートと役割が被る。

対照的にCAMは、ボトルネック段（e6）では**唯一の経路**としてゲート後の値がそのまま下流全部に伝播するため、除去すると明確に悪化する（Δ+1.126〜+1.119クラス）。SAMとCAMは同じ「attention」でもネットワーク内での迂回可能性が全く異なる。

### 1.3 q_geomの成功事例

TypewellCrossAttnの幾何側query（q_geom）は除去するとΔ+1.119の明確な悪化を示しており、必須パーツと確認済み。これは「幾何情報にconditionした機構はこのアーキテクチャで実際に効く」という数少ない実績であり、GeomGate提案の直接の根拠になっている。

---

## 2. 提案: GeomGate / GeomFiLM

SAMの「content-blindなmax/avgゲート」を、幾何特徴（`dxdmd, dydmd, dzdmd, azimuth`等）を条件とするゲート／条件付けに置き換える。

### 2.1 設計パターン1: GeomGate（乗算ゲート）

```python
class GeomGate(nn.Module):
    def __init__(self, channels, geom_ch=8, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(geom_ch, channels, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, y1, geom_feat):
        # geom_feat: (B, geom_ch, L) -- y1と同じ解像度に揃えたもの
        gate = self.sigmoid(self.conv(geom_feat))
        return gate * y1
```

「この位置は坑跡がどう振る舞っている場所か（直線区間か、屈曲区間か、方位が変わっている区間か）」を根拠にGR側特徴を強調/減衰させるゲート。

### 2.2 設計パターン2: GeomFiLM（scale + shift）

sigmoidの乗算だけだと表現力が弱い（0〜1の減衰しかできない）ため、scaleとshiftの両方を予測するFiLM形式も検討する。

```python
class GeomFiLM(nn.Module):
    def __init__(self, channels, geom_ch=8, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(geom_ch, channels * 2, kernel_size, padding=kernel_size // 2)

    def forward(self, y1, geom_feat):
        gamma, beta = self.conv(geom_feat).chunk(2, dim=1)
        return y1 * (1 + gamma) + beta  # 初期値をほぼ恒等写像にできる
```

`1 + gamma`により初期化時にほぼ恒等写像から始められるため、学習序盤の破壊的な影響を避けやすい。

---

## 3. 実装上の必須事項: 幾何特徴ピラミッド

`e2, e3, e4`は生の15chではなく、前段でpoolingされた64ch（out_ch）のRSU出力を受け取る構造になっている。

```python
e2c1, e2c2 = self.e2(self.pool(e1c1))  # 入力は幾何chではなくe1のRSU出力
```

つまりe1より深い段では、生の`dxdmd`等の幾何chには直接アクセスできない。GeomGate/GeomFiLMをe2〜e4にも入れる場合、**メイン特徴と同じpoolingスケジュールで幾何chだけを別途ダウンサンプルしたピラミッド**を並走させる必要がある。

```python
# forward内、xから幾何chだけ抜き出して並走ピラミッドを作る
geom_raw = x[:, gr_ch:gr_ch + 8, :]           # (B, 8, L0)
pool = nn.AvgPool1d(2, stride=2, ceil_mode=True)
geom_e1 = geom_raw
geom_e2 = pool(geom_e1)
geom_e3 = pool(geom_e2)
geom_e4 = pool(geom_e3)
```

**maxpoolではなくavgpoolを使うこと**。方向微分のような符号付き量をmaxpoolで潰すと物理的な意味が壊れる（急な屈曲の符号が消える）。

---

## 4. リスク・留意点

### 4.1 feature engineering失敗からの教訓

直近の実験で、azimuthのsin/cos化は明確に悪化、曲率特徴も明確な改善なしという結果が出ている。

- **azimuth sin/cos悪化の仮説**: `dxdmd ≈ sin(I)sin(Az)`, `dydmd ≈ sin(I)cos(Az)`という形で、水平接線成分にすでに方位情報が実質的に含まれている。生のazimuthをsin/cosに分解して追加したのは新情報の追加ではなく、`dxdmd/dydmd`と強く相関する冗長チャンネルの追加に近く、多重共線性が学習を悪化させた可能性が高い。
- **曲率が伸びない仮説**: RSU4Fの膨張畳み込み（dilation=1,2,4,8）が有限差分による微分演算を内部で学習・近似できてしまっている可能性、および2階微分はノイズに敏感でサーベイ間隔次第では真の構造情報よりノイズが支配的になる可能性。

**GeomGate/FiLMへの含意**: ゲートの条件入力には、失敗が確認された派生特徴（azimuth sin/cos、曲率）を安易に混ぜず、既に必須パーツと確認済みの生の幾何ch（`dxdmd, dydmd, dzdmd, z_rel, md_since, frac, dxy`）に限定するのが安全。

ただし、azimuth sin/cosの失敗は「入力チャンネルとして単純結合（concatenation）した」ことによる冗長性の問題であり、GeomGateは幾何情報を**既存のcontent特徴を変調（modulation）するために使う**という質的に異なる操作である。同じ情報でも「足す」のと「使って重み付けする」のとでは効果が異なりうるため、feature engineeringの失敗がGeomGateの失敗を直接予測するわけではない。ただし確信度は下げ、慎重に小さく検証すべき。

### 4.2 未解決の懸念: 配置による迂回可能性

GeomGateをSAMと同じ位置（USAEのスキップ接続）に置くだけでは、SAMが抱えていた「構造的に迂回可能」という問題は解消されない。中身をcontentからgeometryに変えても、decoderがまた同じように無視することを学習してしまう可能性がある。CAMがボトルネック（唯一の経路）に置かれていたから効いたという分析を踏まえると、GeomGateもボトルネック相当の位置（e5/e6）で試す価値がある。

### 4.3 深い段でのスケール不整合リスク

height=4〜7という深いpoolingを経る段では、幾何ピラミッドをavgpoolで潰し続けることになり、肝心の「局所的な屈曲」情報がぼやけて、SAMと同じように無意味な平滑ゲートに退化する可能性がある。

---

## 5. 検証プラン

1. **e1限定・既存幾何chのみ**でGeomGate（シンプル版）を実装し、`base` / `no_sam` / `geom_gate_e1`を同一seed・foldで比較。no_samを上回るかを確認する。
2. 効果が確認できれば、e1〜e4全段への展開、FiLM版との比較に進む。
3. ボトルネック（e5/e6）への配置も別途試し、スキップ接続限定の配置と比較する。
4. SAMの1fold結果がミスリーディングだった教訓を踏まえ、良い結果が出ても即断せず、**複数fold・複数seedで再現性を確認してから確定させる**。

---

## 6. まとめ

| 項目 | 内容 |
|---|---|
| 目的 | SAMのcontent-blindな空間ゲートを、幾何conditionedなゲートに置き換えて実効性を持たせる |
| 根拠 | q_geomが必須パーツと確認済み（幾何conditioningが効く実績） |
| 候補設計 | GeomGate（乗算sigmoid）/ GeomFiLM（scale+shift） |
| 実装必須事項 | 幾何特徴の並走ピラミッド（avgpoolで構築） |
| 主リスク | ①派生特徴の冗長性、②配置起因の迂回可能性、③深い段での情報希薄化 |
| 初手 | e1限定・生の幾何chのみでシンプル版を検証 |

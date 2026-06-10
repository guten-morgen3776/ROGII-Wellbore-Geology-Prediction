# CNN-SDF honest 773 CV — サマリ

- folds present: [np.int64(0)]  / wells covered: 8/773 / typewell groups: 2
- eval rows pooled: 37,069

## pooled per-1ft RMSE
- **CNN-SDF: 63.1622 ft**
- persistence: 10.5786 ft  (Δ = +52.584)

## 既存手法(honest 773 CV)
- CNN-SDF (this): 63.162 ft
- flat persistence (exp001): 15.910 ft
- PF single (exp033): 11.080 ft
- offset-UK K=4 (exp029): 10.640 ft
- cloud-plane (exp033): 12.290 ft
- stack lin2 (exp034): 8.618 ft

## 井別
- CNN RMSE median=64.56 mean=62.36
- CNN > persistence の井: 0/8 (0%)
- worst5 wells (cnn_rmse): [['200d233d', 75.21468072801902], ['0be01c24', 70.53306818275077], ['1f9afacb', 65.07389031365257], ['14ad5efb', 65.02550451468741], ['12f0cd90', 64.10308566127716]]

※ 全 fold 完了で n_wells=773 になれば公式 773 CV と直接比較可能。
※ persistence pooled が 15.91(exp001)に近いほど集計が公式と整合(部分集計ではズレる)。
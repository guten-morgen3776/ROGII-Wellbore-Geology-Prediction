# exp257 — exp249 の 3-arm blend の WARP を **2-seed film_e6** に差し替え

## 問い(ユーザ)

> 一番大事なのは他手法とのブレンドでの利得です。したがって **exp249 を比率固定で WARP を今回の
> 2seed film_e6 に差し替えた ipynb** を exp257 に作成してください。

## 位置づけ

[[exp253]] で分かったのは **standalone の話**だった:

| arm(standalone) | CV | LB | gap |
|---|---:|---:|---:|
| exp207 WARP raw(= exp249 の WARP アーム) | 11.3089 | 9.422 | −1.887 |
| film_e6 1seed raw | 10.9135 | 9.454 | −1.460 |
| **film_e6 2seed raw(本 exp で使う)** | **10.5536** | **9.292** | −1.262 |

転移率の分解: **アーキ効果 0% 転移 / multi-seed 効果 45% 転移**。
→ standalone では multi-seed が効いた。**本 exp が測るのは「それが blend でも利得になるか」**。

⚠ **standalone の −0.130 がそのまま乗る保証はない**。[[exp253]] の相関分析では
**multi-seed は WARP を base に似せる**(ρ(base WARP) 0.904 → **0.930**)ので、
blend アームとしての**多様性はむしろ落ちる**方向。standalone 改善と blend 利得は別物
([[exp249]] で multi-seed WARP の standalone 改善が blend では ρ 上昇に食われた前例あり)。

## 差し替えの中身(★重みは exp249 から一切動かさない)

| | exp249 | **exp257** |
|---|---|---|
| モジュール | `deploy_warp`(exp207 純GR WARP) | **`deploy_geom`**(film_e6 = e6 に GeomFiLM) |
| 重み | `warp_raw_bundle.pt` 1本(seed49 5-fold) | **2本**(seed49 + seed777)= **10モデル平均** |
| 呼び出し | `warp.load_bundle(...)` | `[m for _b in WARP_BUNDLES for m in warp.load_bundle(...)]` |
| **ブレンド重み** | 0.60 / 0.20 / 0.20 | **0.60 / 0.20 / 0.20(同一)** |

`build_gr_features_one` / `predict_ensemble` のシグネチャは deploy_warp と同一なので、
**アーム2 の残りのコードは1文字も変えていない**([[exp253]] `verify_deploy.py` で
deploy_geom の特徴ビルダーが exp204 cache と bit 一致 = deploy_warp と同一であることを確認済)。

## ★clean A/B であることの検証

[build_submission_nb.py](build_submission_nb.py) は **exp249 のビルダーの複製 + 上記 patch のみ**。
生成NB を exp249 のNBとセル単位で diff:

| cell | 内容 | exp249 との差分 |
|---|---|---|
| 0 | MD(説明・アタッチ表) | 差分あり(説明のみ) |
| 1 | CFG(パス設定) | 差分あり(`WARP_ASSET`/`WARP_BUNDLES` のみ。**重みは同一**) |
| 2 | full249 + WARP アーム | ★**差分は4行のみ**(モジュール import とロード行) |
| 3 | HMM 実装 | **完全に同一** |
| 4 | HMM ドライバ | **完全に同一** |
| 5 | BLEND | **完全に同一** |

cell2 の実差分:
```
-import deploy_warp as warp
+import deploy_geom as warp
-warp_models = warp.load_bundle(WARP_ASSET / "warp_raw_bundle.pt", device)
+warp_models = [m for _b in WARP_BUNDLES for m in warp.load_bundle(WARP_ASSET / _b, device)]
+assert len(warp_models) == 5 * len(WARP_BUNDLES)
```

ビルダーの自動 assert(exp249 から継承 + exp257 固有):
- `deploy_geom` に差し替わり `import deploy_warp` が残っていない
- 2seed bundle 両方が参照されている
- **`.load_bundles(` を呼んでいない**(1seed 提出時にアップ済みの古い `deploy_geom.py` でも動く)
- ★**`0.60, 0.20, 0.20` が維持されている**(比率固定の指示)
- exp249 由来: `cache=True` 無し / cross-import 無し / [[exp235]] rates バグ修正の存在 / Path 型 / 自動探索無し

**ローカル配線検証**(`input/test` 3井, NB と同一コード):
`10 models = 2 seed x 5 fold` のロード成功、3/3 井で drift 算出成功
(drift mean −0.891 / +0.603 / −2.935、std 4.65-9.12 = 妥当なスケール)。

## アタッチ(exp249 から1つだけ変更)

| 用途 | データセット | パス |
|---|---|---|
| コンペデータ | rogii-wellbore-geology-prediction | `/kaggle/input/competitions/...` |
| full249 | full249yiyu | `/kaggle/input/datasets/taka3776toshi/full249yiyu/full249` |
| ★**film_e6** | **rogii-exp253-film-e5** | `/kaggle/input/datasets/taka3776toshi/rogii-exp253-film-e5` |
| HMM | — | 不要(NB に inline) |

★film_e6 のデータセットは **exp253 の 2seed 提出で使ったものと同一**(`deploy_geom.py` +
`warp_film_e6_raw_bundle.pt` + `warp_film_e6_s777_raw_bundle.pt`)= **再アップ不要**。

- **Accelerator = GPU (T4)** 必須(HMM の numba.cuda)。film_e6 は CPU 強制。
- ⚠ 2seed = 10モデルなので WARP アームの推論時間は exp249 の約2倍(全体では非支配的)。
- 出力: `submission.csv`。想定時間 15-20分。

## 結果 — ⚪ 実質ゼロ(LB 6.556, exp249 から **−0.002**)

| | exp249 | **exp257** | Δ |
|---|---:|---:|---:|
| **blend public LB** | 6.558 | **6.556** | **−0.002** |
| (参考)WARP アーム standalone LB | 9.422 | 9.292 | −0.130 |

**転移の度合い**

| 指標 | 値 |
|---|---:|
| 重み 0.20 での素朴按分の期待 | −0.026 |
| 実測 / 素朴期待 | **7.7%** |
| 実測 / standalone 利得 | **1.5%** |

**事前予測「±0.03 程度の小動き」の範囲内**に着地した。

### 🔴 当初の機序説明は誤り(ユーザ指摘で訂正)

> 「multi-seed は WARP を **base に似せる**(ρ(base WARP) 0.904→0.930)ので blend の多様性が落ちて相殺」

**これは二重に間違っていた**。ユーザ指摘: 「base に似せることは関係なくない? WARP base は使ってないよ」

1. **参照アームが違う**。blend の同僚は **full249 と HMM** であって、base WARP(exp207)は
   blend の中に居ない(差し替えられる側)。ρ(base WARP) は blend の多様性と無関係な量だった。
2. **そもそも相殺されていない**。正しい参照で測り直すと、**blend の CV は実際に改善している**。

### ★測り直した正しい数字

**blend の同僚アームとの誤差相関**(773 honest OOF)

| WARP 枠に入るもの | ρ(full249) | ρ(HMM) |
|---|---:|---:|
| WARP base(exp207) | 0.5047 | 0.2586 |
| film_e6 s49 | 0.5217 | 0.2640 |
| **film_e6 2seed** | **0.5349** | 0.2648 |

(参考: ρ(full249, HMM)=0.4938 / standalone RMSE: full249 7.877, HMM 11.044, WARP base 11.309)

相関が上がる方向自体は正しかった(**ρ(full249) +0.030**)。しかし——

**0.60/0.20/0.20 の blend を OOF で計算**

| WARP 枠 | blend CV |
|---|---:|
| WARP base(exp207) | 7.4831 |
| film_e6 s49 | 7.4560 |
| **film_e6 2seed** | **7.4233** |

→ **ρ が +0.030 上がってもなお blend CV は −0.060 改善している**。
「相関上昇で相殺された」は**誤り**。

### ★★正しい機序 = これは CV→LB の転移失敗

| | CV | LB | 転移率 |
|---|---:|---:|---:|
| [[exp249]] の HMM 追加(**新しい脱相関軸**) | −0.223 | −0.203 | **91%** |
| **本 exp の WARP 差し替え**(既存アームの改良) | **−0.060** | **−0.002** | **3.3%** |

失敗したのは **blend 内での相殺ではなく、blend CV 改善の public への転移**。
機序は [[exp253]] の standalone と同一のはず: **film_e6 の CV 改善は、WARP が public で
得ていた favorable draw を削る形で実現されている**(standalone の gap が
**−1.887 → −1.460 → −1.262** と単調縮小)。blend の中でも WARP 枠が担っていたのは
その favorable draw で、**CV を磨くほどそれが減る**。

### ★★一般則(対比自体は成立)

| 施策の型 | 例 | CV→LB 転移率 |
|---|---|---:|
| **新しい脱相関軸の追加** | [[exp249]] HMM | **91%** |
| **既存アームの精度改善** | **本 exp** | **3.3%** |

→ **blend を伸ばすなら、アームを磨くのではなく新しい脱相関軸を足すべき**。
[[exp248]]/[[exp250]] の「level 補正の上塗りは非転移」も同じ家族の教訓。

⚠ **ただし private 期待(honest CV)では blend も −0.060 改善している**点は要注意。
public LB が動かなかっただけで、**private では効いている可能性がある**
(このプロジェクトの原則: [[exp175]]/[[exp226]] 最終選定は honest CV)。

### 派生する判断(訂正後)

- **public LB を基準にするなら差し替える理由は無い**(−0.002 = 52井ノイズ内)。
- ★**しかし private 期待(honest CV)では blend が −0.060 改善している**。
  このプロジェクトの確立した原則([[exp175]] 2軸 / [[exp226]] 最終選定は honest CV)に従うなら、
  **差し替えは defensible どころか推奨側**。public が動かないのは
  「WARP 枠の favorable draw を CV 改善と引き換えに手放した」ためで、
  **private 148井では CV 改善がそのまま効く見込み**。
  → **最終提出の2枠を選ぶ段階で、exp257 は「private 寄り」の候補として残す価値がある**。
- **次に blend を伸ばす手は「4本目の脱相関アーム」**であって、既存3本の改良ではない
  (public/private どちらの軸でも転移するのは脱相関の方)。
- ⚠ 本 exp の blend CV(7.4831 / 7.4233)は **base WARP=1seed OOF vs film_e6=2seed 平均**で
  計算しており、[[exp253]] と同じ **multi-seed 交絡**を含む(base の 2seed 版が無い)。
  「film_e6 のアーキが効いた」証明にはならない。

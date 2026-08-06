#!/usr/bin/env python3
"""exp292 deploy — 提出用 NB を生成する(exp289 ModelB(421列)+ TabM の5アーム P3)。

★2026-08-03 にユーザ指摘で土台を差し替えた。
  初版は exp287(ModelB **411列**, LB 5.822)の上に TabM を載せていたが、
  team 最良は **exp289**(ModelB **421列** = 411 + UPF10, LB **5.814**)である。
  ModelB を 421列に差し替えると 5アーム CV が **6.3392 → 6.3134(−0.0258)** になる。
  (旧版は `_build_nb_411base.py.bak` に退避)

構成 = [exp289/deploy/build_nb.py](../../exp289/deploy/build_nb.py) が作るエンジン
      (exp287 エンジン + ModelB 421列 + UPF10)に、さらに3点パッチする:

  1. ★**SDF アームの savgol を外す**(`avg_argmin_sg` → `avg_argmin`)
     exp292 のブレンド重みは savgol 無しのアームで fit している。
     揃えないと「重みを fit したアーム」と「配るアーム」が別物になる。
  2. **TabM アームを追加**(seed 42/43 × 5fold = 10モデル平均)。
     ★入力は ModelB と**同じ 421特徴**(exp289 features.json と exp292 meta421 が順序込みで一致)。
  3. アームを 4 → **5** にし `BLEND_W`/`BLEND_CUBIC` を exp292 の full-fit に差し替え、
     CONFIG に `TABM_ASSET` を追加。

  773 honest CV: exp289 4アーム 6.4305 → **本 NB 6.3134**

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/deploy/build_nb.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E292 = HERE.parent
REPO = E292.parents[1]
E289 = REPO / "EXP" / "exp289" / "deploy"
NB_NAME = "submission_exp292_tabm5arm_p3.ipynb"
TABM_DS = HERE / "datasets" / "rogii-exp292-tabm"

sys.path.insert(0, str(E289))
import build_nb as B289  # noqa: E402  ★exp289 のエンジン生成をそのまま再利用する

# ---- exp292 の full-fit ブレンド定数(swap_modelb421.json が唯一の出所。丸めない)----
_SWAP = json.loads((E292 / "artifacts" / "swap_modelb421.json").read_text(encoding="utf-8"))
_KEY = "★  5arm  ModelB421 s42 +TabM"
BLEND_W = tuple(_SWAP[_KEY]["fullfit_weights"])
BLEND_CUBIC = tuple(_SWAP[_KEY]["fullfit_cubic"])
CV = float(_SWAP[_KEY]["cv"])
assert abs(sum(BLEND_W) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W)!r}"
assert len(BLEND_W) == 5, f"アームが5本でない: {len(BLEND_W)}"

TABM_FUNC = '''

# =====================================================================
# ★exp292 — TabM アーム(BatchEnsemble MLP)
#   入力は ModelB と **同じ 421特徴**(exp289 features.json == exp292 meta421.json、順序込み)
# =====================================================================
# ★エンジン本体は torch を **関数内で遅延 import** しているため、モジュール直下で
#   torch.nn.Module を継承するここでは明示 import が要る
#   (2026-08-03 の e2e で NameError を実測。静的チェックでは検出できなかった)
import torch  # noqa: E402


class _BELinear(torch.nn.Module):
    """BatchEnsemble 線形層。x: (k, B, d_in) -> (k, B, d_out)"""

    def __init__(self, d_in, d_out, k):
        super().__init__()
        self.W = torch.nn.Parameter(torch.empty(d_in, d_out))
        self.r = torch.nn.Parameter(torch.empty(k, d_in))
        self.s = torch.nn.Parameter(torch.empty(k, d_out))
        self.b = torch.nn.Parameter(torch.zeros(k, d_out))

    def forward(self, x):
        return torch.matmul(x * self.r[:, None, :], self.W) * self.s[:, None, :] + self.b[:, None, :]


class _TabM(torch.nn.Module):
    def __init__(self, d_in, k=32, width=512, depth=3, dropout=0.1):
        super().__init__()
        self.k = k
        dims = [d_in] + [width] * depth
        self.blocks = torch.nn.ModuleList([_BELinear(dims[i], dims[i + 1], k) for i in range(depth)])
        self.drop = torch.nn.Dropout(dropout)
        self.head = _BELinear(width, 1, k)

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.k, -1, -1)
        for blk in self.blocks:
            h = self.drop(torch.relu(blk(h)))
        return self.head(h).squeeze(-1)


def _qt_apply(Z, quantiles, references):
    """QuantileTransformer(output_distribution='normal') の transform を再現する。

    sklearn 本体を使わないのは、学習時の QT オブジェクトを pickle で持ち回らずに
    quantiles_/references_ の2配列だけで再現するため(バージョン差の事故を避ける)。

    ★sklearn `_transform_col` と 1:1 で対応させること。2026-08-03 の検証で、
      **境界の強制上書きを省くと max|Δ|=6.18 ずれる**ことが判明した(実測)。
      同値が大量に繰り返される列(upf_neartie_10_25 / sc_trust / upf_mode_std 等)で
      最頻値が quantiles[0] と一致し、sklearn はそれを p=0 に叩き落とすが、
      素の補間だと中間値になるため。
    """
    from scipy.stats import norm
    BT = 1e-7                                   # sklearn の BOUNDS_THRESHOLD
    clip_min = norm.ppf(BT - np.spacing(1))
    clip_max = norm.ppf(1 - (BT - np.spacing(1)))
    out = np.empty_like(Z, dtype=np.float64)
    for j in range(Z.shape[1]):
        q = quantiles[:, j].astype(np.float64)
        col = Z[:, j]
        # (1) 境界の判定は **生の値** に対して行う(確率ではない)
        lower_idx = col - BT < q[0]
        upper_idx = col + BT > q[-1]
        # (2) 上下から補間して平均(同値の平坦部の扱いを合わせる)
        p = 0.5 * (np.interp(col, q, references)
                   - np.interp(-col, -q[::-1], -references[::-1]))
        # (3) ★境界を強制上書き。順序も sklearn と同じ(upper → lower、両方真なら lower が勝つ)
        p[upper_idx] = 1.0
        p[lower_idx] = 0.0
        out[:, j] = np.clip(norm.ppf(p), clip_min, clip_max)
    return out


def compute_tabm_arm(test_df, final_features, tabm_asset):
    """10モデル(seed42/43 x 5fold)の平均 drift を返す."""
    meta = json.loads((Path(tabm_asset) / "meta.json").read_text(encoding="utf-8"))
    cols = list(final_features)
    if cols != meta["feats"]:
        bad = [(i, a, b) for i, (a, b) in enumerate(zip(cols, meta["feats"])) if a != b][:5]
        raise RuntimeError(f"TabM の列順が学習時と不一致(len {len(cols)} vs {len(meta['feats'])}, "
                           f"先頭5件 {bad})")
    X = test_df[cols].to_numpy(np.float64)
    if not np.isfinite(X).all():
        raise RuntimeError("TabM 入力に非有限値")
    arch = meta["arch"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    acc = np.zeros(len(X), np.float64)
    nmod = 0
    for seed in meta["seeds"]:
        for k in range(5):
            pz = np.load(Path(tabm_asset) / f"prep_s{seed}_fold{k}.npz")
            Z = _qt_apply(X, pz["quantiles"], pz["references"]).astype(np.float32)
            m = _TabM(len(cols), k=arch["k"], width=arch["width"], depth=arch["depth"],
                      dropout=arch["dropout"]).to(dev)
            m.load_state_dict(torch.load(Path(tabm_asset) / f"tabm_s{seed}_fold{k}.pt",
                                         map_location=dev))
            m.eval()
            out = np.empty(len(Z), np.float64)
            with torch.no_grad():
                for s in range(0, len(Z), 4096):
                    p = m(torch.as_tensor(Z[s:s + 4096]).to(dev))
                    out[s:s + 4096] = p.mean(0).float().cpu().numpy()
            acc += out * float(pz["sd"]) + float(pz["mu"])
            nmod += 1
            del m, Z
    if nmod != 10:
        raise RuntimeError(f"TabM モデル数が 10 でない: {nmod}")
    d = (acc / nmod).astype(np.float64)
    print(f"[tabm] models={nmod} drift mean={d.mean():+.4f} std={d.std():.4f} "
          f"p1={np.percentile(d,1):+.2f} p99={np.percentile(d,99):+.2f}", flush=True)
    return d

'''

PATCHES = [
    # 1) ★SDF アームの savgol を外す(exp292 のブレンド重みは savgol 無しで fit)
    ("        # (2) アーム用: 10モデル場平均 → argmin → savgol future\n"
     "        pred_arm = _savgol_future(_decode_to_full(np.mean(sa + sb, axis=0),\n"
     "                                                  np.mean(ga + gb, axis=0)), ps_idx)",
     "        # ★(2) アーム用: 10モデル場平均 → argmin(**savgol 無し** = exp284 avg_argmin)\n"
     "        #    exp292 のブレンド重みは savgol 無しのアームで fit している。\n"
     "        #    exp287 §6-6 の追試で単体は sg が良いのにブレンド後は逆転すると判明済み。\n"
     "        pred_arm = _decode_to_full(np.mean(sa + sb, axis=0), np.mean(ga + gb, axis=0))"),
    ('    arm_drift = _to_drift(arm_tvt_map, "arm_avg_argmin_sg")\n'
     '    # ★2つが同一なら savgol / 2バンドル平均のどちらかが効いていない = 配線ミス\n'
     '    if float(np.max(np.abs(feat_drift - arm_drift))) < 1e-6:\n'
     '        raise RuntimeError("[sdf] feat と arm が同一。2バンドル平均か savgol が効いていない")',
     '    arm_drift = _to_drift(arm_tvt_map, "arm_avg_argmin")\n'
     '    # ★savgol を外したので feat と arm を分けているのは **2バンドル平均のみ**。\n'
     '    #   同一なら v3.51 が読めていない = 配線ミス。\n'
     '    if float(np.max(np.abs(feat_drift - arm_drift))) < 1e-6:\n'
     '        raise RuntimeError("[sdf] feat と arm が同一。2バンドル(v3.1+v3.51)平均が効いていない")'),
    # 2) アーム名と定数(★exp289 が既に置換した値をアンカーにする)
    ('BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm")',
     'BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm")   # ★exp292'),
    (f"BLEND_W = {B289.BLEND_W_289!r}          # ★exp289 upf10_s42 full-fit",
     f"BLEND_W = {BLEND_W!r}   # ★exp292 5arm full-fit"),
    (f"BLEND_CUBIC = {B289.BLEND_CUBIC_289!r}  # ★exp289 upf10_s42 full-fit",
     f"BLEND_CUBIC = {BLEND_CUBIC!r}   # ★exp292 5arm full-fit"),
    # 3) アームを5本にする
    ('    arms = np.vstack([\n'
     '        modelb_v4_drift.astype(np.float64),          # ModelB geo_v5na\n'
     '        test_df["warp_base_d"].to_numpy(np.float64),  # WARP e207 bundle\n'
     '        test_df["hmm_base_d"].to_numpy(np.float64),   # HMM exp224\n'
     '        sdf_arm_d.astype(np.float64),                 # ★CNN-SDF exp284 avg_argmin_sg\n'
     '    ])\n'
     '    if arms.shape != (4, len(test_df)):',
     '    tabm_d = compute_tabm_arm(test_df, final_features, cfg["TABM_ASSET"])\n'
     '    t = stamp("tabm_arm", t)\n'
     '    arms = np.vstack([\n'
     '        modelb_v4_drift.astype(np.float64),          # ModelB exp289 upf10(421列)\n'
     '        test_df["warp_base_d"].to_numpy(np.float64),  # WARP e207 bundle\n'
     '        test_df["hmm_base_d"].to_numpy(np.float64),   # HMM exp224\n'
     '        sdf_arm_d.astype(np.float64),                 # CNN-SDF exp284 avg_argmin(savgol 無し)\n'
     '        tabm_d,                                       # ★exp292 TabM(421列, 10モデル平均)\n'
     '    ])\n'
     '    if arms.shape != (5, len(test_df)):'),
    ('    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(4)]',
     '    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(5)]'),
    ('        "mode": "4arm convex blend: winsor(1.25) -> convex weights -> odd cubic",',
     '        "mode": "exp292 5arm (exp289 ModelB421 + TabM): winsor(1.25) -> convex -> odd cubic",'),
    ('                  "sdf_arm_source": "exp284 avg_argmin_sg (v3.1+v3.51 10model map-avg -> argmin -> savgol(101,3))",',
     '                  "sdf_arm_source": "exp284 avg_argmin (v3.1+v3.51 10model map-avg -> argmin, NO savgol)",'),
]


def build_engine_source() -> str:
    """★exp289 のエンジン(ModelB 421列 + UPF10)を土台に、exp292 の差分を当てる."""
    src = B289.build_engine_source()
    for old, new in PATCHES:
        if old not in src:
            raise SystemExit(f"パッチのアンカーが見つからない:\n---\n{old[:200]}\n---")
        if src.count(old) != 1:
            raise SystemExit(f"アンカーが {src.count(old)} 箇所ある(一意でない): {old[:80]}")
        src = src.replace(old, new)
    i = src.index("\ndef main(")
    return (src[:i] + TABM_FUNC + src[i:]).rstrip() + "\n"


ATTACH_MD = f"""# exp292 提出 — exp289 ModelB(421列)+ **TabM** の5アーム P3 ブレンド

[exp289](../../exp289/deploy/)(public LB **5.814** = team 最良)のエンジンに
**TabM を第5アームとして追加**したもの。
TabM = BatchEnsemble MLP、入力は **ModelB と同じ 421特徴**、seed 42/43 × 5fold の **10モデル平均**。

| | 773 honest CV | public LB |
|---|---:|---:|
| exp287(ModelB 411列, 4アーム) | 6.4932 | 5.822 |
| exp289(ModelB 421列, 4アーム) | 6.4432 | **5.814**(team 最良) |
| exp292 4アーム(ModelB421 + SDF savgol 無し) | 6.4305 | — |
| **本 NB(5アーム = 上記 + TabM)** | **{CV:.4f}** | 未提出 |

TabM 単体は **6.7157**(ModelB 421列 6.6913 とほぼ同等)、ブレンド重みは **{BLEND_W[4]:.3f}**。
井単位 paired bootstrap で P(改善)=**0.995**([../README.md](../README.md) §15)。

★exp289 からの差分3点(すべて [build_nb.py](build_nb.py) のパッチで表現):
1. **SDF アームの savgol を外す**(`avg_argmin_sg` → `avg_argmin`)。exp292 の重みはこちらで fit している
2. TabM アーム(10モデル平均)を追加
3. アーム 4 → 5、`BLEND_W`/`BLEND_CUBIC` を exp292 の full-fit に差し替え

---

## 🗂️ アタッチが必要なデータセット

| # | 名前 | Kaggle 上の絶対パス | 状態 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | **既存** |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | **既存** |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | **既存** |
| 5 | `rogii-upf-code-geo5` | `/kaggle/input/rogii-upf-code-geo5` | **既存**(exp289 と同一) |
| 6 | `rogii-exp289-modelb-upf10` | `/kaggle/input/rogii-exp289-modelb-upf10` | **既存**(exp289 と同一) |
| 7 | ★**`rogii-exp292-tabm`** | `/kaggle/input/rogii-exp292-tabm` | ★**新規**。`EXP/exp292/deploy/datasets/rogii-exp292-tabm/` を上げる(101MB) |

★ 新規アタッチは **#7 だけ**。#1-#6 は exp289 提出時と同一。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp289 からの追加コスト | TabM 10モデル推論 = GPU で約1分 |

## 実行時に見るべきログ

```
[cfg] ...                       全パスが OK
[asset] final_features=421      ★421(exp289 ModelB)
[sdf:arm_avg_argmin] ...        ★"_sg" が付かないこと(savgol を外した証拠)
[upf] 9列が井ごとに定数=True
[tabm] models=10 drift ...      ★10 であること
[blend] w={{'modelb': {BLEND_W[0]:.3f}, 'warp': {BLEND_W[1]:.3f}, 'hmm': {BLEND_W[2]:.3f}, 'sdf_arm': {BLEND_W[3]:.3f}, 'tabm': {BLEND_W[4]:.3f}}}
[sanity] rows=... wells=...
```
"""

CONFIG_TMPL = B289.CONFIG_TMPL.replace(
    "# ---- #1 コンペデータ ----",
    '''# ---- #7 ★exp292 新規: TabM(10モデル + 前処理)----
TABM_ASSET = Path("/kaggle/input/rogii-exp292-tabm")
_TABM_LOCAL = Path("{local_tabm}")
if not TABM_ASSET.exists() and _TABM_LOCAL.exists():
    TABM_ASSET = _TABM_LOCAL

# ---- #1 コンペデータ ----''').replace(
    '    "UPF_CODE": UPF_CODE,\n}}',
    '    "UPF_CODE": UPF_CODE, "TABM_ASSET": TABM_ASSET,\n}}').replace(
    '           ("  pf_torch_motion", UPF_CODE / "pf_torch_motion_prior_exact.py")]',
    '           ("  pf_torch_motion", UPF_CODE / "pf_torch_motion_prior_exact.py"),\n'
    '           ("TABM_ASSET", TABM_ASSET), ("  tabm meta.json", TABM_ASSET / "meta.json"),\n'
    '           ("  tabm s42 fold0", TABM_ASSET / "tabm_s42_fold0.pt"),\n'
    '           ("  tabm s43 fold4", TABM_ASSET / "tabm_s43_fold4.pt")]').replace(
    'print("[cfg] exp289 4arm blend + UPF10  WARP_VARIANT=e207  SDF_DECODE=argmin  CV_ref={cv:.4f}")',
    'print("[cfg] exp292 5arm (exp289 ModelB421 + TabM)  WARP=e207  '
    'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")')


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code_cell(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.rstrip("\n").splitlines(True)}


def build_notebook() -> dict:
    config = CONFIG_TMPL.format(
        nb=NB_NAME, cv=CV,
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_upf=str(REPO / "EXP/exp289/kaggle/upload"),
        local_modelb=str(E289 / "datasets" / "rogii-exp289-modelb-upf10"),
        local_tabm=str(TABM_DS),
        local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"),
    )
    cells = [md_cell(ATTACH_MD), code_cell(config), code_cell(build_engine_source()),
             code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n")]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine = build_engine_source()
    tmeta = json.loads((TABM_DS / "meta.json").read_text()) if (TABM_DS / "meta.json").exists() else {}
    e289_feats = json.loads((E289 / "datasets" / "rogii-exp289-modelb-upf10" /
                             "features.json").read_text())
    checks = [
        ("ブレンド重みの和が 1(1e-12)", abs(sum(BLEND_W) - 1.0) < 1e-12),
        ("アームが5本", "!= (5, len(test_df))" in engine and "!= (4, len(test_df))" not in engine),
        ("BLEND_ARMS に tabm", '"tabm")' in engine),
        ("★ModelB は 421列(exp289)", "!= 421" in engine and "!= 411" not in engine),
        ("★UPF10 が ModelB 特徴に入る", "build_upf_sidecar" in engine),
        ("★savgol を外した", "_savgol_future(_decode_to_full" not in engine
         and 'arm_avg_argmin")' in engine),
        ("TabM 関数が入った", "def compute_tabm_arm" in engine and "class _TabM" in engine),
        ("TabM が main() で呼ばれる", "compute_tabm_arm(test_df, final_features" in engine),
        ("★_qt_apply が境界上書きを持つ",
         "p[upper_idx] = 1.0" in engine and "p[lower_idx] = 0.0" in engine),
        ("clip_rate が 5本", "for j in range(5)]" in engine),
        ("BLEND_W が差し替わった", repr(BLEND_W) in engine),
        ("BLEND_CUBIC が差し替わった", repr(BLEND_CUBIC) in engine),
        ("build_config が _CFG を返すスタブ", "return _CFG" in engine),
        ("★エンジン内蔵の旧パス探索を除去", "_first_existing" not in engine),
        ("main() が verify_cross を呼んでいない",
         "verify_cross()" not in engine.split("def main()")[1].split("\ndef ")[0]),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
        ("TABM_ASSET が CONFIG にある", "TABM_ASSET" in CONFIG_TMPL),
        ("★TabM の特徴 == exp289 features.json", tmeta.get("feats") == e289_feats),
        ("TabM モデル 10本", len(list(TABM_DS.glob("tabm_s*_fold*.pt"))) == 10),
        ("TabM prep が全て float64",
         all(np.load(p)["quantiles"].dtype.name == "float64"
             for p in TABM_DS.glob("prep_s*_fold*.npz"))),
    ]
    ok = True
    for name, cond in checks:
        print(f"[check] {'OK  ' if cond else '✗ NG'} {name}")
        ok &= bool(cond)
    if not ok:
        raise SystemExit("事前チェックに失敗した")

    nb = build_notebook()
    out = HERE / NB_NAME
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n[write] {out}  cells={len(nb['cells'])}  engine={len(engine)} chars")
    print(f"[blend] w={BLEND_W}\n        cubic={BLEND_CUBIC}  CV={CV:.4f}")


if __name__ == "__main__":
    main()

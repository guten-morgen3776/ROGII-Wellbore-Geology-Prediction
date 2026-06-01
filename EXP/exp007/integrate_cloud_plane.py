"""
exp007: 公開NB に FormationCloudPlane(点群多地層平面)を組み込んだ提出版 .ipynb を生成。

元NB: pub_nb/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb
出力: pub_nb/9-251-...-cloudplane.ipynb

変更点(最小・モデルロジック不変、空間特徴 representation の追加のみ):
  R1: CFG.artifacts_path を存在しないパスへ → train.csv 再構築 & 6モデル再学習を強制
      (特徴が変わるので事前artifacts(旧特徴)はロード不可)
  R2: cell4 に FormationCloudPlane クラス + CP定数を挿入(検証済 standalone 12.29)
  R3: FI/DI と並べて _CP を構築
  R4: build_well の global に _CP 追加
  R5: build_well の feats 構築直後に cloud_* 特徴をマージ
      (cell5 の features = 全列なので cloud_* は自動でモデル特徴に入る)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "pub_nb" / "9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb"  # 公開NB原本
DST = HERE / "9-251-rogii-wellbore-geology-prediction-cloudplane.ipynb"           # 派生物は exp007 に
CLASS_FILE = HERE / "formation_cloud_plane.py"


def extract_cloud_block():
    """formation_cloud_plane.py から CP定数+_rmse+クラス を取り出し、_rmse→_cp_rmse に改名。
    FORMATIONS は NB cell が定義済みなので再定義しない。"""
    txt = CLASS_FILE.read_text()
    start = txt.index("CP_K = ")           # 定数ブロックの先頭から EOF まで
    block = txt[start:]
    block = block.replace("_rmse", "_cp_rmse")
    header = (
        "# ========================================================================\n"
        "# exp007: 点群ベース多地層平面(FormationCloudPlane) — 検証済 standalone 12.29\n"
        "#   公開NB の FormationPlaneKNN(各井1median点平面, 単体18+)を補完する主役レバー。\n"
        "#   近傍K井の地層トップ点群に距離重み平面(全6地層)+ PSアンカー + drift cap + blend。\n"
        "# ========================================================================\n"
    )
    return header + block


def get_src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def main():
    nb = json.loads(SRC.read_text())
    cloud_block = extract_cloud_block()

    n_r1 = n_r2 = n_r3 = n_r4 = n_r5 = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        s = get_src(cell)

        # R1: artifacts を存在しないパスへ(CFG セル)
        a1 = '    artifacts_path = Path("/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts")'
        if a1 in s:
            s = s.replace(a1,
                '    artifacts_path = Path("/kaggle/input/__no_artifacts_exp007__")  '
                '# exp007: 強制 rebuild+retrain(特徴変更のため旧artifactsは使わない)')
            n_r1 += 1

        # cell4(build_well を含む)への挿入
        if "def build_well(" in s:
            # R2: FormationCloudPlane クラスを hw_paths 構築の直前に挿入
            a2 = "hw_paths = sorted((CFG.dataset_path / \"train\").glob('*__horizontal_well.csv'))"
            assert a2 in s, "R2 anchor not found"
            s = s.replace(a2, cloud_block + "\n\n" + a2, 1)
            n_r2 += 1

            # R3: _CP を FI/DI と並べて構築
            a3 = "_FI = FI; _DI = DI"
            assert a3 in s, "R3 anchor not found"
            s = s.replace(a3,
                a3 + "\n_CP = FormationCloudPlane(train_wids, CFG.dataset_path / \"train\")", 1)
            n_r3 += 1

            # R4: build_well の global に _CP
            a4 = "    global _FI, _DI"
            assert a4 in s, "R4 anchor not found"
            s = s.replace(a4, "    global _FI, _DI, _CP", 1)
            n_r4 += 1

            # R5: feats 構築直後に cloud_* をマージ
            a5 = "    result = pd.DataFrame(feats)"
            assert a5 in s, "R5 anchor not found"
            merge = (
                "    _cpf = _CP.well_features(hw, wid, is_train)\n"
                "    if _cpf is not None:\n"
                "        for _k, _v in _cpf.items():\n"
                "            feats[_k] = _v\n"
            )
            s = s.replace(a5, merge + a5, 1)
            n_r5 += 1

        cell["source"] = s

    assert n_r1 == 1, f"R1 count={n_r1}"
    assert n_r2 == n_r3 == n_r4 == n_r5 == 1, f"R2-5 counts={n_r2},{n_r3},{n_r4},{n_r5}"

    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"[exp007] wrote {DST}")
    print(f"  replacements: R1={n_r1} R2={n_r2} R3={n_r3} R4={n_r4} R5={n_r5}")


if __name__ == "__main__":
    main()

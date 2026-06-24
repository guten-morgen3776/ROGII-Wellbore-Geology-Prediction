"""
exp119 / build_refit_nb.py
ユーザ指摘採用版: UK を augment に替えたので gate も augment UK で再学習する「full re-fit」提出NB。
= augUK NB(submission_blend_proj_augUK_nb.ipynb)の gate が読むテーブルを
  exp041_train_table.csv → exp119_train_table.csv(augment UK で再生成)に差し替えるだけ。

gate HGB はその場学習(重み保存せず)なので、テーブルを差し替えれば再学習される。
honest CV(提出 gate=CONSIST-only): baseline 8.2360 → full re-fit 8.2290(−0.0070, faithful −0.0093 とほぼ同等)。

usage: python EXP/exp119/build_refit_nb.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "submission_blend_proj_augUK_nb.ipynb")
DST = os.path.join(HERE, "submission_blend_proj_augUK_refit_nb.ipynb")


def main():
    nb = json.load(open(SRC))
    # gate セル(predict_gated モジュール)の find_train_table が読むファイル名を差し替え
    n_rep = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "find_train_table" in s and "exp041_train_table.csv" in s:
            s2 = s.replace("exp041_train_table.csv", "exp119_train_table.csv")
            c["source"] = s2.splitlines(keepends=True)
            n_rep += s.count("exp041_train_table.csv")
    # find_train_table has 3 functional refs (2 cands + 1 glob) + error msg + module docstring = 5
    assert n_rep >= 3, f"expected >=3 table-name replacements, got {n_rep}"
    assert all("exp041_train_table.csv" not in "".join(c["source"])
               for c in nb["cells"] if c["cell_type"] == "code"), "exp041 table ref still present"

    # title
    c0 = "".join(nb["cells"][0]["source"]).rstrip()
    # 既存の exp119 注記行を re-fit 版に置換
    if "gate モデルは exp94 のまま" in c0:
        c0 = c0.replace(
            "> gate モデルは exp94 のまま(再学習せず=churn 回避)、UK が変わる境界井(~19/773)だけ更新。",
            "> **gate も augment UK で再学習**(exp119_train_table.csv=oracle/整合性特徴を augment UK で再計算)。"
            "gate HGB はその場学習なのでテーブル差替で再学習される。")
        c0 = c0.replace(
            "> honest 773 CV: exp94 proj 8.1824 → **8.1731**(−0.0093, leak-free, 754井は exp94 と byte一致)。",
            "> honest 773 CV(**提出 gate=CONSIST-only**): exp94 baseline 8.2360 → full re-fit **8.2290**(−0.0070)。"
            "(full-FEATS 解析系では 8.1824→8.1512 だが、その余分 spillover は提出 gate に無く churn と判明)")
    nb["cells"][0]["source"] = c0.splitlines(keepends=True)

    json.dump(nb, open(DST, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {DST}  ({len(nb['cells'])} cells, {n_rep} table-name replacements)")


if __name__ == "__main__":
    main()

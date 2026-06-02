"""exp014 ノートブック生成スクリプト。

exp013(cb単一)ノートブックをベースに、特徴量の PF 部分だけを差し替える:
  - pf_ancc(内蔵 numba 単発 PF)→ exp011 の尤度加重 PF アンサンブル(run_pf_ancc_ens)
  - 新規の信頼度特徴 pf_seed_std(per-point seed_std, シード間不一致)を追加
学習(cb×1)・後処理・推論・その他特徴は exp013 のまま。注入する PF 関数は
pf_ens.py(ローカルで exp011 とビット一致を検証済)から抜き出して埋め込む。
"""
import json
from pathlib import Path

SRC = Path("../exp013/9-251-rogii-wellbore-geology-prediction-cb-single.ipynb")
DST = Path("9-251-rogii-wellbore-geology-prediction-pf-ens.ipynb")

nb = json.loads(SRC.read_text())
cells = nb["cells"]

# --- pf_ens.py から関数定義ブロック(_pf_sim 〜 run_pf_ancc_ens)を抽出 ---
pf_src = Path("pf_ens.py").read_text()
fn_start = pf_src.index("def _pf_sim(")
fn_end = pf_src.index("# ----------------------------- smoke test")
FN_BLOCK = pf_src[fn_start:fn_end].rstrip() + "\n"
assert "def run_pf_ancc_ens(" in FN_BLOCK

# ---- cell 4 (feature extraction) を編集 ----
c4 = "".join(cells[4]["source"])

# Edit 1: PF アンサンブル定数を ANCC 定数の直後に追加
A1 = ("ANCC_ALPHA = 0.998; ANCC_RN = 0.002; ANCC_PN = 0.005\n"
      "ANCC_IR = 0.01; ANCC_IS = 0.3; ANCC_RP = 0.1; ANCC_RR = 0.001")
assert c4.count(A1) == 1, "anchor1"
c4 = c4.replace(A1, A1 + "\n"
    "# exp014: exp011 PF アンサンブル(pf_ancc 差し替え)。seeds: 32=高速/64=均衡(既定)/128=exp011一致\n"
    "PF_ENS_N = 500; PF_ENS_SEEDS = 64; PF_ENS_SCALE = 5.0; PF_ENS_IS = 2.0")

# Edit 2: run_pf_ancc の直後に exp011 移植の PF 関数を挿入
A2 = ("                        gs, ls, ir, N, ANCC_ALPHA, ANCC_RN, ANCC_PN, ANCC_IS, ANCC_RP, ANCC_RR, PF_RESAMP)\n"
      "    return pts.astype(np.float32), std.astype(np.float32)")
assert c4.count(A2) == 1, "anchor2"
c4 = c4.replace(A2, A2 + "\n\n\n"
    "# === exp014: exp011/predict_min.py の PF を忠実移植したアンサンブル(pf_ancc を差し替え) ===\n"
    "# コア動力学/尤度/リサンプルは exp011 と完全一致(MOM=0.998,VN=0.002,PN=0.005,RP=0.1,RR=0.001,clip±100)。\n"
    "# 内蔵 pf_ancc との差: 初期分散 IS=2.0(内蔵0.3), GR欠損を補間し毎ステップ尤度, 尤度加重64シードアンサンブル。\n"
    "# 返り値は eval 点ごとの (mean_tvt, post_std, seed_std)。seed_std=シード間不一致=新規信頼度特徴 pf_seed_std。\n"
    "# ローカルで exp011 run_pf_lik_ensemble とビット一致(max|Δ|=4.9e-4=float32丸め)を検証済。\n"
    + FN_BLOCK)

# Edit 3: build_well の PF 呼び出しをアンサンブルに差し替え(float64 typewell で exp011 一致)
A3 = ("    pf_a, std_a = run_pf_ancc(hw, tw_tvt, tw_gr)\n"
      "    if len(pf_a) == 0: return None\n"
      "    pf_z, std_z = run_pf_z(hw, tw_tvt, tw_gr)\n"
      "    pf_use = pf_a.astype(np.float32); std_use = std_a.astype(np.float32)")
assert c4.count(A3) == 1, "anchor3"
c4 = c4.replace(A3,
    "    pf_a, std_a, seed_std_a = run_pf_ancc_ens(hw, tw['TVT'].to_numpy(np.float64), tw['GR'].to_numpy(np.float64))  # exp014: exp011 PF lik-ensemble\n"
    "    if len(pf_a) == 0: return None\n"
    "    pf_z, std_z = run_pf_z(hw, tw_tvt, tw_gr)\n"
    "    pf_use = pf_a.astype(np.float32); std_use = std_a.astype(np.float32)\n"
    "    seed_std_use = seed_std_a.astype(np.float32)")

# Edit 4: feats 辞書に pf_seed_std を追加
A4 = ("        'pf_ancc': pf_use, 'pf_ancc_std': std_use,\n"
      "        'pf_ancc_delta': (pf_use - last_tvt).astype(np.float32),")
assert c4.count(A4) == 1, "anchor4"
c4 = c4.replace(A4,
    "        'pf_ancc': pf_use, 'pf_ancc_std': std_use,\n"
    "        'pf_seed_std': seed_std_use,  # exp014: per-point seed_std(信頼度特徴)\n"
    "        'pf_ancc_delta': (pf_use - last_tvt).astype(np.float32),")

cells[4]["source"] = c4

# ---- cell 2 (CFG): artifacts_path を exp014 に(強制 retrain 維持) ----
c2 = "".join(cells[2]["source"])
c2 = c2.replace("__no_artifacts_exp013__", "__no_artifacts_exp014__").replace(
    "# exp013: 存在しないパス=強制 rebuild+retrain",
    "# exp014: 存在しないパス=強制 rebuild+retrain(PF差し替えで特徴が変わるため)")
cells[2]["source"] = c2

DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", DST, "| cells:", len(cells), "| FN_BLOCK chars:", len(FN_BLOCK))

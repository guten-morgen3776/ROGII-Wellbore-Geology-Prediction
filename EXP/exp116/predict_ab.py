"""
exp116 続き: 近傍井(a,b)→未知坑道(a,b)推定で TVT 予測する方法の検証(網羅版)。

予測式: TVT_pred(MD) = TVT(PS) + a*(Z(MD)-Z(PS)) + b*(MD-MD_PS)   (eval点ごと,1ft刻み)
全 773 train honest CV(pooled RMSE)。persistence=15.9099 で集計検算。

検証する仮説:
 (i) a=-1(既知Zの厳密利用)で b·N(ディップ線形外挿)を足せば persistence を超えるか
 (ii) b の起源=ディップ×掘削方位(リーク無)を使えば operational に b を当てられるか
 (iii) 近傍井の(a,b)平均で未知井(a,b)を推定できるか

参照: persistence 15.9099 / UK 10.6414 / blend honest 8.26
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
az_rad = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az_rad), np.cos(az_rad)]
B_struct = ref["b_full"].values           # 構造ディップ投影量 (azimuth×dip と等価, corr0.9935)
PSxy = ref[["ps_x", "ps_y"]].values
cases_ref = ref.index.to_numpy()
cidx = {c: i for i, c in enumerate(cases_ref)}

# ---------- Pass 1: 各井の eval 配列と per-well スカラを収集 ----------
wells = {}
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in cidx:
        continue
    df = pd.read_csv(f)
    md, Z, TVT = df["MD"].values, df["Z"].values, df["TVT"].values
    known = df["TVT_input"].notna().values
    ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]
    dtvt = true - tps

    # eval free oracle (a,b) no-intercept
    Xm = np.c_[dZ, dN]
    cf, *_ = np.linalg.lstsq(Xm, dtvt, rcond=None)
    # eval oracle a=-1 best b   min_b ||b*dN - (dtvt+dZ)||
    b_am1 = float(np.sum(dN * (dtvt + dZ)) / np.sum(dN * dN))
    # eval oracle a=0 best drift  min_b ||b*dN - dtvt||  (= persistence+drift)
    b_a0 = float(np.sum(dN * dtvt) / np.sum(dN * dN))

    # pre-PS free (a,b): 既知区間で ΔTVT~a*ΔZ+b*ΔMD を fit(リーク無)
    kk = np.where(known)[0]
    zk, tk, mk = Z[kk], TVT[kk], md[kk]
    dz_k = zk - zk[0]; dn_k = mk - mk[0]; dt_k = tk - tk[0]
    cf_pre, *_ = np.linalg.lstsq(np.c_[dz_k, dn_k], dt_k, rcond=None) if len(kk) > 5 else (np.array([-1.0, 0.0]),)
    # pre-PS a=-1 の b
    b_pre_am1 = float(np.sum(dn_k * (dt_k + dz_k)) / np.sum(dn_k * dn_k)) if np.sum(dn_k**2) > 0 else 0.0

    wells[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps,
                       orc_a=cf[0], orc_b=cf[1], b_am1=b_am1, b_a0=b_a0,
                       pre_a=cf_pre[0], pre_b=cf_pre[1], b_pre_am1=b_pre_am1)

cases = list(wells.keys())
print(f"n wells scored = {len(cases)}")

# 近傍木(評価対象もref内)
tree = cKDTree(PSxy)
KNN = 12


def localD(i_ref):
    d, nb = tree.query(PSxy[i_ref], k=KNN + 1)
    nb = np.array([j for j in nb if j != i_ref][:KNN])
    D, *_ = np.linalg.lstsq(U_all[nb], B_struct[nb], rcond=None)
    return D, nb


D_global, _ = np.linalg.lstsq(U_all, B_struct, rcond=None), None
D_global = D_global[0]

# ---------- Pass 2: 全 variant を採点 ----------
acc = {}
def add(name, err):
    s = acc.setdefault(name, [0.0, 0]); s[0] += float(np.sum(err**2)); s[1] += len(err)

diag = []
for case in cases:
    w = wells[case]; dZ, dN, true, tps = w["dZ"], w["dN"], w["true"], w["tps"]
    i = cidx[case]; u = U_all[i]
    def P(a, b): return (tps + a * dZ + b * dN) - true

    # --- baseline / oracles ---
    add("A0_persistence", P(0.0, 0.0))
    add("ORC_free_ab", P(w["orc_a"], w["orc_b"]))
    add("ORC_aem1_b", P(-1.0, w["b_am1"]))
    add("ORC_a0_drift", P(0.0, w["b_a0"]))           # persistence+最適ドリフト

    # --- a=-1 系(既知Z厳密利用) ---
    add("am1_b0", P(-1.0, 0.0))
    Dl, nb = localD(i)
    add("am1_localD_az", P(-1.0, float(Dl @ u)))
    add("am1_globalD_az", P(-1.0, float(D_global @ u)))
    add("am1_naive_meanb", P(-1.0, float(np.mean(B_struct[nb]))))
    add("am1_prePSb", P(-1.0, w["b_pre_am1"]))

    # --- a=0 系(persistence + ディップドリフト) ---
    add("a0_localD_az", P(0.0, float(Dl @ u)))        # 構造ドリフトを persistence に加算
    add("a0_struct_bfull", P(0.0, B_struct[i]))       # 自分の構造b(=azimuth×dip)
    # a=0, b は eval ドリフト率を近傍 oracle から
    b_a0_nb = float(np.mean([wells[cases_ref[j]]["b_a0"] for j in nb if cases_ref[j] in wells]))
    add("a0_neighbor_driftrate", P(0.0, b_a0_nb))

    # --- 近傍(a,b)平均(ユーザ「近傍a,b」忠実) ---
    nb_cases = [cases_ref[j] for j in nb if cases_ref[j] in wells]
    a_nb = float(np.mean([wells[c]["orc_a"] for c in nb_cases]))
    b_nb = float(np.mean([wells[c]["orc_b"] for c in nb_cases]))
    add("neighbor_orc_ab", P(a_nb, b_nb))

    # --- pre-PS free (a,b) 外挿 ---
    add("prePS_free_ab", P(w["pre_a"], w["pre_b"]))

    diag.append(dict(case=case, orc_a=w["orc_a"], orc_b=w["orc_b"],
                     b_struct=B_struct[i], b_a0=w["b_a0"], b_am1=w["b_am1"], pre_a=w["pre_a"],
                     dN_max=float(dN.max()), n_eval=len(true)))

res = {k: (np.sqrt(v[0] / v[1]), v[1]) for k, v in acc.items()}
order = ["A0_persistence", "ORC_free_ab", "ORC_aem1_b", "ORC_a0_drift",
         "am1_b0", "am1_localD_az", "am1_globalD_az", "am1_naive_meanb", "am1_prePSb",
         "a0_localD_az", "a0_struct_bfull", "a0_neighbor_driftrate",
         "neighbor_orc_ab", "prePS_free_ab"]
labels = {
    "A0_persistence": "persistence (a=0,b=0) baseline",
    "ORC_free_ab": "★oracle 自由(a,b) =天井",
    "ORC_aem1_b": "★oracle a=-1,best b",
    "ORC_a0_drift": "★oracle persistence+最適ドリフト",
    "am1_b0": "a=-1, b=0 (既知Zのみ)",
    "am1_localD_az": "a=-1, b=局所D·方位 (本命:方位aware)",
    "am1_globalD_az": "a=-1, b=大域D·方位",
    "am1_naive_meanb": "a=-1, b=近傍b平均 (方位無視)",
    "am1_prePSb": "a=-1, b=自分pre-PS",
    "a0_localD_az": "a=0, b=局所D·方位 (persistence+構造ドリフト)",
    "a0_struct_bfull": "a=0, b=自分の構造b(azimuth×dip)",
    "a0_neighbor_driftrate": "a=0, b=近傍evalドリフト率",
    "neighbor_orc_ab": "近傍(a,b)平均 (ユーザ案)",
    "prePS_free_ab": "pre-PS free(a,b) 外挿",
}
print(f"\n{'variant':34s} {'RMSE':>9s}   note")
for k in order:
    mark = "  <<beats persist" if res[k][0] < 15.9099 - 1e-6 else ""
    print(f"{k:34s} {res[k][0]:9.4f}   {labels[k]}{mark}")
print(f"\n[check] persistence={res['A0_persistence'][0]:.4f} (期待 15.9099)")

dg = pd.DataFrame(diag)
dg.to_csv(os.path.join(OUT, "predict_diag.csv"), index=False)
pd.DataFrame([{"variant": k, "label": labels[k], "rmse": res[k][0], "n": res[k][1]} for k in order]).to_csv(
    os.path.join(OUT, "predict_ab_results.csv"), index=False)

# 核心診断: 構造ディップ b は eval の TVT ドリフト率を予測するか?
print("\n=== 診断: 構造ディップ b_struct は eval の TVT ドリフト率(b_a0)を予測するか ===")
m = dg.dropna(subset=["b_struct", "b_a0"])
print(f" corr(b_struct, eval_drift_rate b_a0) = {np.corrcoef(m['b_struct'], m['b_a0'])[0,1]:.3f}")
print(f" b_struct: median={m['b_struct'].median():.4f}  eval_drift b_a0: median={m['b_a0'].median():.4f}")
print(f" oracle 自由a: median={dg['orc_a'].median():.3f} (±{dg['orc_a'].std():.2f})  自由b median={dg['orc_b'].median():.4f}")
print("saved predict_ab_results.csv, predict_diag.csv")

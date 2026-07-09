"""exp202 — 提出用 NB を生成: aug_top50 単一HGB standalone(exp075 pool + ★exp195(K16-kNN) + exp160 128-seed PF)。

= exp170 の提出NB(build_aug50_submission_nb.py)の **UK 部品を exp195(K16-kNN ドリフト)に差し替え**た版。
honest tw-fold 773 CV(単一HGB, apply_pp)= 8.3540(exp170 UK版 aug50 8.4275 を −0.07 更新)。

構成: ENV / build_well(公開NB cell10) / e70_infer / PF engine(exp166) は exp170 verbatim。
  UK_CELL → ★EXP195_CELL(自己完結 K16-spline+kernel-kNN+adaptive-kappa; train から場+κを組み test 予測)。
  TEST per-well 特徴 = {exp195_d, pf_combined_d, pf_seedstd}。
アタッチ: コンペデータ + (推奨)exp202_train_aug50.parquet(train 特徴 fast-path)。
出力: EXP/exp202/submission_exp202_nb.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "pub_nb", "rogii-dual-pipeline-self-verifying.ipynb")
E70 = os.path.join(ROOT, "EXP", "exp075", "e70_infer.py")
EXP169_BS = os.path.join(ROOT, "EXP", "exp169", "build_submission.py")
OUT = os.path.join(HERE, "submission_exp202_nb.ipynb")

AUG50 = json.load(open(os.path.join(HERE, "feature_sets_exp202.json")))["aug_topK"]["50"]
NEW = ["exp195_d", "pf_combined_d", "pf_seedstd"]            # exp202: exp195 + exp160 PF
E70C = [c for c in AUG50 if c.startswith("e70_")]
PAR = [c for c in AUG50 if (not c.startswith("e70_")) and (c not in NEW)]
assert len(AUG50) == 50 and set(PAR) | set(E70C) | set(NEW) == set(AUG50)
assert set(NEW) <= set(AUG50), NEW
print(f"aug50: {len(AUG50)} = PAR {len(PAR)} + e70 {len(E70C)} + NEW {len(NEW)}")


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ---- pull verified sources (exp170 verbatim: build_well / e70 / PF engine) ----
src = json.load(open(SRC_NB))
CELL10 = "".join(src["cells"][10]["source"]).replace("cache=True", "cache=False")
E70SRC = open(E70).read()
_src169 = open(EXP169_BS).read()
_head = _src169.split("# ---------------------------------------------------------------- gate cell (Blend B)")[0]
_ns = {"__file__": EXP169_BS}
exec(_head, _ns)
CELL_ENGINE = _ns["CELL_ENGINE"]      # exp166 pf_engine インライン(run_store/combine/prep_well/build_setup)
# UK_CELL は使わない(exp195 に差し替え)


# ======================= ★exp195 K16-kNN model cell (self-contained) =======================
EXP195_CELL = r'''# ===== exp195: K16-spline + kernel-kNN + adaptive-kappa ドリフトモデル(自己完結) =====
# 全 train 井から脱投影ドリフト場 + ドナー距離適応 kappa を組み、test 井の exp195_d(=pred−anchor)を返す。
# leak-free: 予測は anchor(=PS既知TVT)と Z(既知幾何)しか自坑井から使わず、ドリフトは他井の実測ドリフトを内挿。
E195_THETA0 = 118.4; E195_K = 16; E195_KNN_K = 15; E195_KNN_H = 500.0
E195_GATE = 0.35; E195_FMINPROJ = 0.3
E195_KBINS = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])
E195_REG = [0.0, 1000.0, 1500.0, 2000.0]

def _e195_seg_geom(X, Y, s, n):
    edges = np.linspace(0, n, E195_K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, E195_K - 1)
    mid = np.empty((E195_K, 2)); proj = np.empty(E195_K)
    for j in range(E195_K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        az = np.degrees(np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])) % 360
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(np.radians(az - E195_THETA0))
    return segid, mid, proj

def _e195_knn(field, own, mid, min_dist=0.0):
    keep = field[:, 3] != own
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    Dh = np.empty(E195_K); dd = np.empty(E195_K)
    for j in range(E195_K):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        kk = min(E195_KNN_K, len(cand) - 1)
        sel = cand[np.argpartition(d2[cand], kk)[:E195_KNN_K]]
        w = np.exp(np.maximum(-d2[sel] / (2 * E195_KNN_H ** 2), -700))
        Dh[j] = np.sum(w * fD[sel]) / np.sum(w); dd[j] = np.sqrt(np.median(d2[sel]))
    return Dh, dd

def _e195_load(fp):
    w = pd.read_csv(fp, usecols=["X", "Y", "Z", "TVT", "TVT_input"])
    X, Y, Z = w.X.to_numpy(float), w.Y.to_numpy(float), w.Z.to_numpy(float)
    tvt, ti = w.TVT.to_numpy(float), w.TVT_input.to_numpy(float)
    fin = np.where(np.isfinite(ti))[0]
    if len(fin) == 0: return None
    s = int(fin.max()); ndz = -np.diff(Z)[s:]; n = len(ndz)
    if n < 1: return None
    U = np.cumsum(ndz); R0 = tvt[s + 1:] - tvt[s]
    if not np.isfinite(R0).all(): return None
    t = np.arange(1, n + 1.0); edges = np.linspace(0, n, E195_K + 1)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(E195_K)])
    c = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]
    if not np.isfinite(c).all(): return None
    segid, mid, proj = _e195_seg_geom(X, Y, s, n)
    return dict(ndz=ndz, R0=R0, c=c, segid=segid, mid=mid, proj=proj, n=n)

print("[exp195] building drift field + kappa from train ...")
_e195_t0 = time.time(); _e195_train = []
for _fp in sorted(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))):
    _wd = _e195_load(_fp)
    if _wd is not None:
        _wd["wi"] = len(_e195_train); _e195_train.append(_wd)
EXP195_FIELD = np.array([(w["mid"][j, 0], w["mid"][j, 1], w["c"][j] / w["proj"][j], w["wi"])
                         for w in _e195_train for j in range(E195_K) if abs(w["proj"][j]) > E195_FMINPROJ])
_e195_NBIN = len(E195_KBINS) - 1
_e195_A = np.zeros((_e195_NBIN, _e195_NBIN)); _e195_y = np.zeros(_e195_NBIN)
for _wd in _e195_train:
    for _R in E195_REG:
        _Dh, _dd = _e195_knn(EXP195_FIELD, _wd["wi"], _wd["mid"], min_dist=_R)
        _g = _wd["ndz"] + (_Dh * _wd["proj"])[_wd["segid"]]
        _g = np.where(np.abs(_wd["proj"][_wd["segid"]]) < E195_GATE, 0.0, _g)
        _b = np.digitize(_dd, E195_KBINS[1:-1])[_wd["segid"]]
        _G = np.column_stack([np.cumsum(np.where(_b == k, _g, 0.0)) for k in range(_e195_NBIN)])
        _e195_A += _G.T @ _G; _e195_y += _G.T @ _wd["R0"]
EXP195_KAPPA = np.linalg.solve(_e195_A, _e195_y)
print(f"[exp195] field pts={len(EXP195_FIELD)}  kappa={np.round(EXP195_KAPPA,3).tolist()}  "
      f"train wells={len(_e195_train)}  ({time.time()-_e195_t0:.0f}s)")

def exp195_eval(hw, ev_idx):
    """test 井 hw の eval 行(ev_idx)に対する exp195_d(=pred−anchor)。donor=全train(除外なし)。"""
    X = hw["X"].to_numpy(float); Y = hw["Y"].to_numpy(float); Z = hw["Z"].to_numpy(float)
    ti = hw["TVT_input"].to_numpy(float)
    fin = np.where(np.isfinite(ti))[0]
    if len(fin) == 0: return None
    s = int(fin.max()); ndz = -np.diff(Z)[s:]; n = len(ndz)
    if n < 1: return None
    segid, mid, proj = _e195_seg_geom(X, Y, s, n)
    Dh, dd = _e195_knn(EXP195_FIELD, -1, mid)
    g = ndz + (Dh * proj)[segid]
    g = np.where(np.abs(proj[segid]) < E195_GATE, 0.0, g)
    kstep = EXP195_KAPPA[np.digitize(dd, E195_KBINS[1:-1])][segid]
    drift = np.cumsum(kstep * g)                         # = pred − anchor = exp195_d
    row2d = {int(s + 1 + k): float(drift[k]) for k in range(n)}
    return np.array([row2d.get(int(r), np.nan) for r in ev_idx], float)
'''


# ======================= cell0 markdown (attach table) =======================
intro = md("""# 🛢️ ROGII — exp202 提出: aug_top50 単一HGB(exp075 pool + ★exp195(K16-kNN)+ exp160 128-seed PF)

**honest tw-fold 773 CV(単一HGB, apply_pp)= 8.3540**（exp170 の UK 版 aug50 **8.4275** を −0.07 更新。standalone 特徴では exp195 が UK を −0.32 上回る）。
= exp170 提出NB の **UK 特徴を exp195(K16-spline + kernel-kNN + adaptive-kappa ドリフト)に差し替え**た版:
- **exp195_d** = exp195 K16-kNN ドリフト予測 − last（permutation importance rank1/85、honest standalone 9.78 で UK 10.62 を上回る）
- **pf_combined_d** = exp160 128-seed lik-PF（combined-ref ramp, rank2）
- **pf_seedstd** = 128 seed 予測の点別 std（seed 不一致=confidence）

ブレンドなしの **standalone**（UK→exp195 差し替えの LB 転移を実測）。

## ★アタッチするデータセット（パスは自動検出）
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/**`（train/ test/ sample_submission.csv を自動検出） | **必須** |
| **exp202_train_aug50.parquet** | `/kaggle/input/**/exp202_train_aug50.parquet`（~480MB） | **推奨**（train 特徴 fast-path = CV 厳密一致）。無ければ FileNotFound で停止 |
| 外部モデル/コード | — | **不要**（build_well=numba/scipy・PF=numba・exp195=numpy インライン・HGB=sklearn） |

- **Accelerator**: **CPU** ・ **Internet**: Off 可 ・ **出力**: `submission.csv`
- **コスト**: 隠し井あたり build_well + exp160 PF **2 arm**(base 128seed=seedstd / combined 128seed)+ exp195(numpy軽量)。exp170 と同程度（≤9h 想定、逼迫時 `N_SEEDS`→64）。

## CV↔LB を読む上の注意
- honest CV は **leak-free**（exp195 は PS前 anchor + 他井の実測ドリフト内挿 + 幾何Z のみ、評価真値不使用）。
- ⚠ exp195 は UK 族 spatial で **CV-LB ギャップ**あり（exp195 standalone CV9.78→LB10.79、UK も CV10.62→LB11.52）。この HGB の CV 改善(−0.07〜−0.32)が LB 転移するかは本提出で実測（過信禁物）。
- 後処理は **apply_pp(α1/τ85/w_pf.09)のみ**（CV と一致）。提出は **TVT 絶対値**(=last_known+Δ)。
""")


# ======================= ENV (unified imports + paths + constants) =======================
env = code(r'''import os, glob, time, json, warnings, multiprocessing
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")

NUMBA_OK = False
try:
    import numba
    from numba import njit, prange
    NUMBA_OK = True
    print(f"[numba] version={numba.__version__} threads={numba.get_num_threads()} (prange並列)")
except Exception as e:
    print(f"[numba] import失敗 -> numpy フォールバックで継続: {e!r}")

N_SEEDS = 128
N_PART  = 500
SCALE   = 5.0
SPREAD  = 2.0
ENTROPY = 12345
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5

def _find_comp():
    cands = []
    for base in ["/kaggle/input", "input", "."]:
        if not os.path.isdir(base):
            continue
        for d in [base] + sorted(glob.glob(base + "/*")):
            if (os.path.isdir(os.path.join(d, "train")) and os.path.isdir(os.path.join(d, "test"))
                    and os.path.exists(os.path.join(d, "sample_submission.csv"))):
                cands.append(d)
    if not cands:
        raise FileNotFoundError("competition data (train/ test/ sample_submission.csv) not found")
    return Path(cands[0])

class CFG:
    dataset_path = _find_comp()

INPUT_DIR = str(CFG.dataset_path)
TRAIN_DIR = os.path.join(INPUT_DIR, "train")
TEST_DIR  = os.path.join(INPUT_DIR, "test")

def load_well(wid, base):
    return (pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv")),
            pd.read_csv(os.path.join(base, f"{wid}__typewell.csv")))

print("dataset_path =", CFG.dataset_path)
print("n train:", len(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))),
      " n test:", len(glob.glob(os.path.join(TEST_DIR, "*__horizontal_well.csv"))))
''')

hdr_bw = md("""---
## Cell · build_well（公開NB dual-pipeline cell10 verbatim; parquet 特徴）
`@njit(cache=True)` はノート制約で `cache=False` に変換済。""")
hdr_e70 = md("""---
## Cell · e70_infer（exp070 特徴の self-contained 推論）""")
hdr_eng = md("""---
## Cell · exp160/exp166 PF エンジン（numba_grid, exp169 と bit 一致）
`run_store` / `combine` / `prep_well(hw,tw)` / `build_setup(hw)`。""")
hdr_e195 = md("""---
## Cell · ★exp195 K16-spline + kernel-kNN + adaptive-kappa（UK の差し替え, self-contained）
train 全井から脱投影ドリフト場 + ドナー距離適応 kappa を組み、test 井の `exp195_d` を返す。""")

cfg_train = code(f'''# ===== aug_top50 特徴セット(exp202 importance 刈込)=====
AUG50 = {json.dumps(AUG50)}
NEW   = {json.dumps(NEW)}                    # exp202 追加: exp195 + exp160 PF
PAR   = {json.dumps(PAR)}                    # build_well 由来
E70C  = {json.dumps(E70C)}                   # e70_infer 由来
assert len(AUG50) == 50

HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
              l2_regularization=10.0, max_bins=255, random_state=0)
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: fast-path(exp202_train_aug50.parquet)=====
slim = (glob.glob("/kaggle/input/**/exp202_train_aug50.parquet", recursive=True)
        + glob.glob("input/**/exp202_train_aug50.parquet", recursive=True)
        + ([os.path.join("EXP", "exp202", "exp202_train_aug50.parquet")]
           if os.path.exists(os.path.join("EXP", "exp202", "exp202_train_aug50.parquet")) else []))
t0 = time.time()
if slim:
    train_df = pd.read_parquet(slim[0])
    print(f"[TRAIN] fast-path: {{slim[0]}}  {{train_df.shape}}")
else:
    raise FileNotFoundError(
        "exp202_train_aug50.parquet が見つかりません。データセットとしてアタッチしてください。")
miss = [c for c in AUG50 if c not in train_df.columns]
assert not miss, f"train missing cols: {{miss}}"
y = train_df["target"].to_numpy(np.float64)
Xtr = train_df[AUG50]
print(f"[TRAIN] X={{Xtr.shape}} persistence(ΔTVT rms)={{np.sqrt(np.mean(y**2)):.3f}} ({{time.time()-t0:.0f}}s)")
''')

hgb_train = code('''# ===== 単一 HGB を全 train で学習(CV と同一 warm_start 10%well-holdout 早停止 → best_iter 全再fit)=====
ES_STEP, ES_PATIENCE, ES_MAXCAP = 50, 3, 1500
t0 = time.time()
rng = np.random.default_rng(0)
wtr = train_df["well"].to_numpy().astype(str)
uw = np.unique(wtr)
es_wells = set(rng.choice(uw, max(1, len(uw) // 10), replace=False))
es_mask = np.isin(wtr, np.array(list(es_wells)))
Xf, yf = Xtr[~es_mask], y[~es_mask]
Xe, ye = Xtr[es_mask], y[es_mask]
m = HistGradientBoostingRegressor(warm_start=True, max_iter=ES_STEP, early_stopping=False, **HGB_KW)
best_rmse, best_it, bad, it = np.inf, ES_STEP, 0, ES_STEP
while it <= ES_MAXCAP:
    m.max_iter = it
    m.fit(Xf, yf)
    r = float(np.sqrt(np.mean((m.predict(Xe) - ye) ** 2)))
    if r < best_rmse - 1e-4:
        best_rmse, best_it, bad = r, it, 0
    else:
        bad += 1
        if bad >= ES_PATIENCE:
            break
    it += ES_STEP
print(f"[FIT] best_iter={best_it}  well-holdout raw-delta RMSE={best_rmse:.4f}  (5-fold CV raw=8.35)")
m_es = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xf, yf)
d_es = apply_pp(train_df["md_since"].to_numpy(np.float64)[es_mask], m_es.predict(Xe),
                train_df["pf_ancc_delta"].to_numpy(np.float64)[es_mask], **PP)
print(f"[SANITY] holdout apply_pp RMSE = {np.sqrt(np.mean((d_es - ye)**2)):.4f}  (5-fold CV apply_pp=8.3540)")
model = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xtr, y)
print(f"[FIT] refit on all train (n_iter={model.n_iter_})  ({time.time()-t0:.0f}s)")
''')

hdr_test = md("""---
## Cell · TEST 特徴 = build_well(parquet)+ e70(batch)+ per-well{exp195_d, pf_combined_d, pf_seedstd}""")

test_feats = code('''# ===== TEST 特徴 =====
t0 = time.time()
test_paths = sorted((CFG.dataset_path / "test").glob("*__horizontal_well.csv"))
test_wells = [p.name.split("__")[0] for p in test_paths]
print(f"[TEST] {len(test_paths)} wells")

# --- (1) parquet 特徴(build_well)---
test_par = build_dataset(test_paths, is_train=False, label="test")
print(f"[TEST] build_well: {test_par.shape} ({time.time()-t0:.0f}s)")

# --- (2) e70 特徴 ---
cloud = load_wells_e70(sorted((CFG.dataset_path / "train").glob("*__horizontal_well.csv")), is_train=True)
qtest = load_wells_e70(test_paths, is_train=False)
test_e70 = build_e70(qtest, cloud)
test = test_par.merge(test_e70[["id"] + E70C], on="id", how="left")
print(f"[TEST] e70: {test_e70.shape} ({time.time()-t0:.0f}s)")

# --- (3) per-well 新特徴: exp195_d(K16-kNN)/ pf_combined_d, pf_seedstd(exp160 128-seed PF)---
new_rows = []
n_e195fail = 0
for wi, wid in enumerate(test_wells):
    try:
        hw, tw = load_well(wid, TEST_DIR)
    except Exception as e:
        print("  load fail", wid, repr(e)); continue
    S = prep_well(hw, tw)
    if S is None:
        continue
    ev_idx = S["ev_index"]; last = float(S["last_tvt"])
    # exp160 base 128-seed -> seedstd
    pb, lb = run_store(S, "base", n_seeds=N_SEEDS, init_spread=SPREAD)
    seedstd = pb.std(axis=0)
    # exp160 combined(ramp)128-seed -> pf_combined_d
    bs = build_setup(hw)
    pc, lc = run_store(S, "combined", n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    pf_comb_d = combine(pc, lc, SCALE) - last
    # exp195 K16-kNN -> exp195_d
    e195_d = np.full(len(ev_idx), np.nan)
    try:
        u = exp195_eval(hw, ev_idx)
        if u is not None:
            e195_d = np.asarray(u, float)
        else:
            n_e195fail += 1
    except Exception as e:
        n_e195fail += 1
    for k, ridx in enumerate(ev_idx):
        new_rows.append({"id": f"{wid}_{int(ridx)}", "exp195_d": e195_d[k],
                         "pf_combined_d": pf_comb_d[k], "pf_seedstd": seedstd[k]})
    if (wi + 1) % 20 == 0:
        print(f"  new-feat {wi+1}/{len(test_wells)} wells  {time.time()-t0:.0f}s")

new_df = pd.DataFrame(new_rows)
n_match = int(test["id"].isin(set(new_df["id"])).sum())
print(f"[NEW] rows={new_df.shape} matched test ids={n_match}/{len(test)} e195_fail_wells={n_e195fail}")
assert n_match > 0, "id merge failed — abort"
test = test.merge(new_df, on="id", how="left")
# NaN fill を train 中央値で(CV と揃える)
for c in NEW:
    test[c] = test[c].fillna(float(train_df[c].median()))
for c in E70C:
    test[c] = test[c].fillna(float(train_df[c].median()))
miss = [c for c in AUG50 if c not in test.columns]
assert not miss, f"test missing cols: {miss}"
Xte = test[AUG50]
print(f"[TEST] X={Xte.shape} ({time.time()-t0:.0f}s)")
''')

hdr_pred = md("""---
## Cell · 予測 → apply_pp → submission.csv""")

predict = code('''# ===== 予測 → apply_pp → submission.csv =====
model_delta = model.predict(Xte)
pf_delta = test["pf_ancc"].to_numpy(np.float64) - test["last_known_tvt"].to_numpy(np.float64)
d = apply_pp(test["md_since"].to_numpy(np.float64), model_delta, pf_delta, **PP)
test["pred"] = test["last_known_tvt"].to_numpy(np.float64) + d
last_arr = test["last_known_tvt"].to_numpy(np.float64)
bad = ~np.isfinite(test["pred"].to_numpy(float))
if bad.any():
    fill = np.where(np.isfinite(last_arr), last_arr, np.nanmedian(test["pred"]))
    test.loc[bad, "pred"] = fill[bad]
pred_df = test[["id", "pred"]].rename(columns={"pred": "tvt"}).copy()

_sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")[["id"]]
submission = _sample.merge(pred_df, on="id", how="left")
n_missing = int(submission["tvt"].isna().sum())
if n_missing:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(pred_df["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"wrote submission.csv {submission.shape} | non_finite_filled={int(bad.sum())} sample_filled={n_missing} "
      f"| tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f} "
      f"min={submission['tvt'].min():.1f} max={submission['tvt'].max():.1f}")
assert len(submission) == len(_sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
''')

cells = [intro, env,
         hdr_bw, code(CELL10),
         hdr_e70, code(E70SRC),
         hdr_eng, code(CELL_ENGINE),
         hdr_e195, code(EXP195_CELL),
         cfg_train, hgb_train,
         hdr_test, test_feats,
         hdr_pred, predict]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "accelerator": "none"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells))

"""
exp152 — 「迂回路(detour)」探索の共有ハーネス。

全アーム(stack/U2Net/HGB)の honest OOF を **同一 3,783,989 点・delta空間**で
整列ロードし、pooled-RMSE / per-well RMSE / diffuseness 判定 / projection / nested-CV
ブレンド評価をまとめて提供する。各 detour スクリプトはこれを import して使う。

予測は全て「予測 delta (= TVT_pred - last_known_tvt)」で表現。persistence = 0。
target = TVT_true - last_known_tvt。pooled RMSE(delta) = pooled RMSE(TVT)。

整列の根拠: exp119_oof.npz / exp144 oof.csv / exp075・exp143 の npz は全て同一の
評価点集合(773井, well連続, well内MD昇順)。well 列一致を検証済(mismatch=0)。
"""
import numpy as np, pandas as pd, os, sys

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp094"))
import postproc  # projection(), savgol_blend()

# ---------------------------------------------------------------- load aligned arms
def load():
    z = np.load(os.path.join(ROOT, "EXP/exp119/exp119_oof.npz"), allow_pickle=True)
    well = z["well"]; target = z["target"].astype(np.float64); group = z["group"]
    D = dict(
        well=well, target=target, group=group,
        # --- GBDT/PF/UK stack family (delta preds) ---
        d41=z["d41_base"], blend=z["blend_base"], proj=z["proj_base"], proj_aug=z["proj_aug"],
    )
    # --- U2Net kitchen-sink (exp144 full64 lr5e3) ---
    u = pd.read_csv(os.path.join(ROOT, "EXP/exp144/retrain/full64_lr5e3/oof.csv"))
    assert np.all(well == u["wid"].values.astype("U8")), "exp144 align fail"
    D["u2net_ks"] = (u["pred_tvt"].values - u["true_tvt"].values) + target  # pred delta
    # --- U2Net refined (exp137) ---
    try:
        u2 = pd.read_csv(os.path.join(ROOT, "EXP/exp137/oof_honest.csv"))
        if np.all(well == u2["wid"].values.astype("U8")):
            D["u2net_ref"] = (u2["pred_tvt"].values - u2["true_tvt"].values) + target
    except Exception as e:
        print("warn u2net_ref:", e)
    # --- HGB family ---
    D["hgb_top50"] = np.load(os.path.join(ROOT, "EXP/exp075/oof_combined_top50.npz"))["d_sub1"]
    D["hgb_likpf"] = np.load(os.path.join(ROOT, "EXP/exp143/oof_plus_likpf.npz"))["d_sub1"]
    D["hgb_base"]  = np.load(os.path.join(ROOT, "EXP/exp143/oof_base_top30.npz"))["d_sub1"]
    # --- geometry for projection (baseline_cache: md_since, dz) ---
    bc = np.load(os.path.join(ROOT, "EXP/exp119/baseline_cache.npz"), allow_pickle=True)
    assert np.all(well == bc["well"]), "baseline_cache align fail"
    D["md_since"] = bc["md_since"]; D["dz"] = bc["dz"]
    return D

# ---------------------------------------------------------------- metrics
def rmse(pred, target):
    pred = np.asarray(pred, float)
    return float(np.sqrt(np.mean((pred - target) ** 2)))

def perwell_rmse(pred, target, well):
    df = pd.DataFrame({"w": well, "e2": (np.asarray(pred, float) - target) ** 2})
    return np.sqrt(df.groupby("w")["e2"].mean())

def diffuse_screen(pred, base, target, well, Ks=(5, 20, 50)):
    """pred vs base の利得が diffuse か thin-tail か。
       返り値: median per-well 改善 / 改善井数 / worst-K除外後の pooled 利得。"""
    rp = perwell_rmse(pred, target, well)
    rb = perwell_rmse(base, target, well)
    d = (rp - rb)  # neg = pred better
    out = dict(pooled_pred=rmse(pred, target), pooled_base=rmse(base, target),
               median_perwell_delta=float(d.median()),
               n_improved=int((d < 0).sum()), n_wells=len(d))
    worst = np.maximum(rp.values, rb.values)
    order = rp.index.values[np.argsort(-worst)]
    dfp = pd.DataFrame({"w": well, "p": np.asarray(pred, float), "b": np.asarray(base, float), "t": target})
    for K in Ks:
        excl = set(order[:K]); m = ~dfp["w"].isin(excl)
        gp = np.sqrt(np.mean((dfp["p"][m] - dfp["t"][m]) ** 2))
        gb = np.sqrt(np.mean((dfp["b"][m] - dfp["t"][m]) ** 2))
        out[f"excl{K}_gain"] = float(gp - gb)
    return out

# ---------------------------------------------------------------- projection wrapper
def project(pred, D, deg=4, raw_w=0.25):
    return postproc.projection(np.asarray(pred, float), D["well"], D["md_since"], D["dz"],
                               deg=deg, raw_w=raw_w)

# ---------------------------------------------------------------- nested-CV blend (honest, no overfit)
def well_folds(well, group, K=5, seed=0):
    """typewell-group 単位の GroupKFold 風 fold (well連続前提)。group リーク無し。"""
    uniq = pd.unique(group)
    rng = np.random.RandomState(seed); rng.shuffle(uniq)
    fold_of = {g: (i % K) for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in group])

def nested_convex_blend(arm_list, D, K=5, seed=0, nonneg=True, simplex=True):
    """各 fold で凸/NNLS重みを train で学習→held で評価し pooled RMSE。in-sample 過適合を排除。"""
    from scipy.optimize import nnls
    target = D["target"]; folds = well_folds(D["well"], D["group"], K, seed)
    A = np.column_stack([D[a] if isinstance(a, str) else a for a in arm_list])
    pred = np.zeros_like(target)
    wsum = np.zeros(A.shape[1])
    for k in range(K):
        tr = folds != k; te = folds == k
        if simplex:
            # project onto simplex via NNLS on centered (sum=1): solve min||Aw-t|| s.t. w>=0,sum=1
            # 近似: augment with large-lambda row for sum=1
            lam = 1e3
            Aa = np.vstack([A[tr], lam * np.ones((1, A.shape[1]))])
            ta = np.concatenate([target[tr], [lam]])
            w, _ = nnls(Aa, ta)
        elif nonneg:
            w, _ = nnls(A[tr], target[tr])
        else:
            w, _, _, _ = np.linalg.lstsq(A[tr], target[tr], rcond=None)
        pred[te] = A[te] @ w
        wsum += w
    return rmse(pred, target), (wsum / K)

if __name__ == "__main__":
    D = load()
    print("loaded arms:", [k for k in D if k not in ("well","target","group","md_since","dz")])
    print("persistence sanity:", rmse(np.zeros_like(D["target"]), D["target"]))
    for a in ["d41","blend","proj","proj_aug","u2net_ks","u2net_ref","hgb_top50","hgb_likpf","hgb_base"]:
        if a in D: print(f"  {a:12s}: {rmse(D[a], D['target']):.4f}")

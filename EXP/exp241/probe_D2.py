"""
exp241 D2: 誤差を「削減可能な分散(seed/ensemble余地)」と「irreducible bias(nugget)」に分離。

データ: exp229/idea5 の full 5-fold × 3seed OOF(results-5/oof_multiseed.npz, 773井/3.78M点)。
  → fold0 のみでなく **773 フル**で variance 成分を実測できる(task の fold0 caveat を解消)。
基盤: probe_lib3(P3)で exp207 単seed の honest OOF(11.3089)を offset/shape 分解(canonical base)。

分解モデル(等相関 equicorrelation):
  単seed 残差 σ、seed 間 Pearson 相関 ρ →  RMSE_ens(S) = σ·√(ρ + (1−ρ)/S)。
    S→∞ 床 = σ√ρ  (= seed 全員が共有する成分 = irreducible / bias 側)。
    variance headroom = σ − σ√ρ = σ(1−√ρ)  (= 単seed 独立ノイズ, ensemble で消える)。
  これを total / offset(井別平均=nugget) / shape(井内残差) の各成分で実測する。
    capacity(表現力)が触れるのは共有 bias 側だけ、しかも offset-nugget は入力から不可視で
    どんな model でも回収不能(exp029)。→ 情報律速か capacity 律速かの切り分け。
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
IDEA5 = HERE.parent / "exp229" / "idea5"
sys.path.insert(0, str(HERE))
import probe_lib3 as P3  # noqa: E402

t0 = time.time()
rng = np.random.default_rng(0)

# ─────────────────────────────────────────────────────────────────────────────
# 1) full 773 multi-seed OOF を読み、per-seed / ensemble RMSE を確認
# ─────────────────────────────────────────────────────────────────────────────
d = np.load(IDEA5 / "results-5" / "oof_multiseed.npz", allow_pickle=True)
n = d["n"].astype(np.int64)              # (773,) 各井点数
true = d["true"].astype(np.float64)      # (N,)
per_seed = d["per_seed"].astype(np.float64)  # (3, N)
ens = d["ensemble"].astype(np.float64)   # (N,)
seed_roots = [int(x) for x in d["seed_roots"]]
wid = list(d["wid"])
N = len(true)
S = per_seed.shape[0]
# 井境界(wid 順連結)
bnd = np.concatenate([[0], np.cumsum(n)])
well_id = np.repeat(np.arange(len(n)), n)  # 各点 -> 井index

def rmse(a, b=None):
    r = a if b is None else (a - b)
    return float(np.sqrt(np.mean(r ** 2)))

resid = per_seed - true[None, :]          # (3, N) 各seed残差
resid_ens = ens - true                    # ensemble 残差

per_seed_rmse = [rmse(per_seed[i], true) for i in range(S)]
ens_rmse = rmse(ens, true)
sigma = float(np.sqrt(np.mean([r ** 2 for r in per_seed_rmse])))  # 単seed pooled-RMS

# ─────────────────────────────────────────────────────────────────────────────
# 2) offset / shape 分解(井別平均=nugget, 井内残差=shape)を各 seed + ensemble で
# ─────────────────────────────────────────────────────────────────────────────
def offset_shape_arrays(r):
    """r: (N,) 残差 -> (off_pt, shape_pt): off_pt=各点の所属井の平均残差, shape_pt=r-off_pt。"""
    # 井別平均(点数で重み付き=単純平均 per well)
    sums = np.bincount(well_id, weights=r, minlength=len(n))
    means = sums / n
    off_pt = means[well_id]
    return off_pt, r - off_pt, means

def rms_components(r):
    off_pt, sh_pt, means = offset_shape_arrays(r)
    tot = rmse(r); off = rmse(off_pt); sh = rmse(sh_pt)
    return dict(total=tot, offset=off, shape=sh), off_pt, sh_pt, means

# 各 seed の成分
seed_off_pt = np.zeros((S, N)); seed_sh_pt = np.zeros((S, N)); seed_means = np.zeros((S, len(n)))
seed_comp = []
for i in range(S):
    c, op, sp, mn = rms_components(resid[i])
    seed_comp.append(c); seed_off_pt[i] = op; seed_sh_pt[i] = sp; seed_means[i] = mn
ens_comp, ens_off_pt, ens_sh_pt, ens_means = rms_components(resid_ens)

# 単seed の成分 sigma(RMS over seeds)
sigma_off = float(np.sqrt(np.mean([c["offset"] ** 2 for c in seed_comp])))
sigma_sh = float(np.sqrt(np.mean([c["shape"] ** 2 for c in seed_comp])))

# ─────────────────────────────────────────────────────────────────────────────
# 3) 成分ごとの seed 間相関 ρ(total / offset / shape)
# ─────────────────────────────────────────────────────────────────────────────
def mean_pairwise_corr(mat, w=None):
    """mat: (S, M) 各 seed のベクトル。ペアワイズ Pearson(w で重み付き)平均。"""
    S_ = mat.shape[0]
    if w is None:
        w = np.ones(mat.shape[1])
    w = w / w.sum()
    mu = (mat * w).sum(axis=1, keepdims=True)
    c = mat - mu
    cov = np.array([[np.sum(w * c[i] * c[j]) for j in range(S_)] for i in range(S_)])
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    iu = np.triu_indices(S_, 1)
    return float(np.mean(corr[iu])), corr

rho_total, _ = mean_pairwise_corr(resid)                       # 全残差(点等重み)
rho_shape, _ = mean_pairwise_corr(seed_sh_pt)                  # 井内残差(点等重み)
rho_offset, _ = mean_pairwise_corr(seed_means, w=n.astype(float))  # 井別offset(点数重み)

# ─────────────────────────────────────────────────────────────────────────────
# 4) 等相関 ensemble 曲線 & S→∞ 床(total / offset / shape)
# ─────────────────────────────────────────────────────────────────────────────
def ens_curve(sig, rho, Smax=50):
    return {int(s): sig * np.sqrt(rho + (1 - rho) / s) for s in list(range(1, 11)) + [15, 20, 30, Smax]}

def floor_inf(sig, rho):   # S→∞
    return sig * np.sqrt(rho)

comp_tab = {}
for name, sig, rho in [("total", sigma, rho_total),
                       ("offset", sigma_off, rho_offset),
                       ("shape", sigma_sh, rho_shape)]:
    fl = floor_inf(sig, rho)
    comp_tab[name] = dict(
        sigma_single=sig, rho=rho,
        floor_Sinf=fl,
        variance_headroom=sig - fl,                 # ensemble で削れる分(RMSE 低下量)
        var_std_indep=sig * np.sqrt(max(1e-9, 1 - rho)),  # 独立ノイズ std
        theory_S3=sig * np.sqrt(rho + (1 - rho) / 3),
        theory_S5=sig * np.sqrt(rho + (1 - rho) / 5),
        curve=ens_curve(sig, rho),
    )

# 実測 ensemble(S=3) 成分 vs 理論
meas_vs_theory = {
    "total":  dict(measured_S3=ens_comp["total"],  theory_S3=comp_tab["total"]["theory_S3"]),
    "offset": dict(measured_S3=ens_comp["offset"], theory_S3=comp_tab["offset"]["theory_S3"]),
    "shape":  dict(measured_S3=ens_comp["shape"],  theory_S3=comp_tab["shape"]["theory_S3"]),
}

# 累積 ensemble(S=1,2,3)の実測 RMSE(順に seed 追加)
cum = []
acc = np.zeros(N)
for i in range(S):
    acc = acc + per_seed[i]
    cum.append(rmse(acc / (i + 1), true))

print(f"[D2] full 773  per-seed RMSE {[round(x,4) for x in per_seed_rmse]}  ens {ens_rmse:.4f}  sigma {sigma:.4f}")
print(f"[D2] rho: total {rho_total:.4f} / offset {rho_offset:.4f} / shape {rho_shape:.4f}")
for k, v in comp_tab.items():
    print(f"[D2] {k:6s} sigma {v['sigma_single']:.4f} floor(S->inf) {v['floor_Sinf']:.4f} "
          f"headroom {v['variance_headroom']:.4f}  theoryS3 {v['theory_S3']:.4f}")
for k, v in meas_vs_theory.items():
    print(f"[D2] {k:6s} ensS3 measured {v['measured_S3']:.4f} vs theory {v['theory_S3']:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5) canonical single-seed(exp207 MPS = D1 基盤 11.3089)を offset/shape 分解 + in-sample(train)
#    → capacity 側の証拠(in-sample でも床なら memorize 不能=情報律速)
# ─────────────────────────────────────────────────────────────────────────────
print("[D2] loading exp207 assets for canonical val/train decomposition (CPU) ...")
dev = P3.PL.get_device()
wells = P3.PL.load_wells()
assets = P3.PL.load_fold_assets(wells, device=dev)
val_pred = P3.predict_valset(wells, assets, dev)
tr_pred = P3.predict_trainset(wells, assets, dev)
dv = P3.decompose_offset_shape(val_pred, wells)
dt = P3.decompose_offset_shape(tr_pred, wells)
flat = P3.PL.flat_cv(wells) if hasattr(P3.PL, "flat_cv") else None
print(f"[D2] canonical VAL   total {dv['total']:.4f} offset {dv['offset']:.4f} shape {dv['shape']:.4f}")
print(f"[D2] canonical TRAIN total {dt['total']:.4f} offset {dt['offset']:.4f} shape {dt['shape']:.4f}")

# offset / shape が SSE に占める割合(canonical val)
sse_off_frac = dv["offset"] ** 2 / dv["total"] ** 2
sse_sh_frac = dv["shape"] ** 2 / dv["total"] ** 2

# ─────────────────────────────────────────────────────────────────────────────
# まとめ: irreducible(S→∞ 床)= √(offset_floor² + shape_floor²)、variance headroom を成分別に
# ─────────────────────────────────────────────────────────────────────────────
off_floor = comp_tab["offset"]["floor_Sinf"]
sh_floor = comp_tab["shape"]["floor_Sinf"]
irr_total_from_comp = float(np.hypot(off_floor, sh_floor))

res = dict(
    source="exp229/idea5/results-5/oof_multiseed.npz (full 5-fold x 3seed, 773 wells / 3.78M pts)",
    seed_roots=seed_roots, n_wells=len(n), n_pts=N,
    per_seed_rmse={str(seed_roots[i]): per_seed_rmse[i] for i in range(S)},
    ensemble_rmse_S3=ens_rmse, single_seed_sigma=sigma, cum_ens_rmse=cum,
    rho=dict(total=rho_total, offset=rho_offset, shape=rho_shape),
    components=comp_tab,
    ensemble_S3_measured_vs_theory=meas_vs_theory,
    seed_component_rms={str(seed_roots[i]): seed_comp[i] for i in range(S)},
    ensemble_component_rms=ens_comp,
    irreducible=dict(
        total_Sinf=comp_tab["total"]["floor_Sinf"],
        total_from_components=irr_total_from_comp,
        offset_Sinf=off_floor, shape_Sinf=sh_floor,
    ),
    variance_headroom=dict(
        total=comp_tab["total"]["variance_headroom"],
        offset=comp_tab["offset"]["variance_headroom"],
        shape=comp_tab["shape"]["variance_headroom"],
    ),
    canonical_exp207=dict(
        val=dv, train_in_sample=dt,
        sse_offset_frac=sse_off_frac, sse_shape_frac=sse_sh_frac,
        gap_shape_val_minus_train=dv["shape"] - dt["shape"],
        gap_offset_val_minus_train=dv["offset"] - dt["offset"],
    ),
    flat_cv=flat,
    elapsed_min=(time.time() - t0) / 60.0,
)
with open(HERE / "res_D2.json", "w") as f:
    json.dump(res, f, indent=2)
print(f"[D2] wrote res_D2.json  ({res['elapsed_min']:.1f} min)")

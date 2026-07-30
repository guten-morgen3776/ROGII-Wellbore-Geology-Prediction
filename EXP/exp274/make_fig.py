"""exp274 — GRNoise 転移拡張の機構を可視化(実井 A + donor C)+ smoke の raw/EMA val 安定性差。"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: py3.11 なので直接利用可

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aug_dataset import build_aug_features

wells = joblib.load(HERE / "gr_features_aug_cache.pkl")
by = {w["wid"]: w for w in wells}

# 構造化ノイズが分かりやすい井を選ぶ(eval GR の分散が大きい井)
def structuredness(w):
    ev = slice(w["ev_start"], w["ev_start"] + w["n_eval"])
    return float(np.std(w["gr_full"][ev] - w["gr_sim_full"][ev]))
order = sorted(range(len(wells)), key=lambda i: -structuredness(wells[i]))
A = order[3]                 # 適度に構造化した井
wa = wells[A]
rng = np.random.default_rng(7)
C = int(rng.integers(len(wells)))
while C == A:
    C = int(rng.integers(len(wells)))
wc = wells[C]

ev = slice(wa["ev_start"], wa["ev_start"] + wa["n_eval"])
md_idx = np.arange(wa["n_eval"])
real_gr = wa["gr_full"][ev]
gr_sim = wa["gr_sim_full"][ev]
tvt_fut = wa["tvt_full"][ev]
noise_A = real_gr - gr_sim


def transferred_noise(wd):
    return np.interp(tvt_fut, wd["noise_tvt"], wd["noise_val"],
                     left=float(wd["noise_val"][0]), right=float(wd["noise_val"][-1]))


# random donor(既定=CNN-SDF)と KNN donor(同フィールド)の両方
from aug_dataset import WARPAugDataset
_norm = dict(fmean=np.zeros(15, np.float32), fstd=np.ones(15, np.float32),
             tmean=np.zeros(2, np.float32), tstd=np.ones(2, np.float32))
ds_knn = WARPAugDataset(wells, _norm, n_synth=1, donor="knn", knn_k=5, seed=0)
Cknn = ds_knn._pick_donor(A)
noise_rand = transferred_noise(wc)                 # random donor C
noise_knn = transferred_noise(wells[Cknn])          # knn donor
aug_gr = gr_sim + noise_rand                        # 合成 GR(random)
aug_gr_knn = gr_sim + noise_knn                     # 合成 GR(knn)

fig, ax = plt.subplots(2, 2, figsize=(15, 9))

# (1) 実 GR vs 理想 GR(typewell 内挿)= 構造化ノイズの正体
a = ax[0, 0]
a.plot(md_idx, real_gr, color="#1f77b4", lw=1.1, label="実 水平井 GR (gr_obs)")
a.plot(md_idx, gr_sim, color="#d62728", lw=1.6, label="理想 GR = typewell内挿 (gr_sim)")
a.set_title(f"① 実 GR と理想 GR の乖離 = 構造化残差\n(井 {wa['wid'][:14]}…, eval {wa['n_eval']}点)")
a.set_xlabel("eval 内 位置 (点)"); a.set_ylabel("GR (API)"); a.legend(fontsize=9); a.grid(alpha=0.3)

# (2) ★機構: 自井残差は構造化。random donor は TVT非overlap→定数化 / KNN は構造保持
a = ax[0, 1]
a.plot(md_idx, noise_A, color="#2ca02c", lw=1.0, alpha=0.8, label="自井 A の残差 gr_noise(A)(構造)")
a.plot(md_idx, noise_rand, color="#9467bd", lw=1.6,
       label=f"random donor 転移(std={np.std(noise_rand):.1f}≈定数offset)")
a.plot(md_idx, noise_knn, color="#ff7f0e", lw=1.0, alpha=0.9,
       label=f"KNN donor 転移(std={np.std(noise_knn):.1f}=構造)")
a.axhline(0, color="k", lw=0.6)
a.set_title("② ★機構: TVT整合転移。TVTは絶対深度なので\nrandom(別フィールド)は67.9%が定数offset化 / KNNは構造保持")
a.set_xlabel("eval 内 位置 (点)"); a.set_ylabel("残差 GR (API)"); a.legend(fontsize=8); a.grid(alpha=0.3)

# (3) 合成 GR: random=レベルjitter / KNN=波形reshape、いずれも実GRと同域
a = ax[1, 0]
a.plot(md_idx, real_gr, color="#1f77b4", lw=1.0, alpha=0.5, label="実 GR(本物)")
a.plot(md_idx, aug_gr, color="#9467bd", lw=1.1, label="合成 GR = gr_sim+random noise(定数shift)")
a.plot(md_idx, aug_gr_knn, color="#ff7f0e", lw=1.0, alpha=0.9, label="合成 GR = gr_sim+KNN noise(reshape)")
a.set_title("③ 合成井の未来 GR(幾何・typewell は自井のまま)\nrandom=GRレベルjitter拡張 / KNN=構造ノイズ移植")
a.set_xlabel("eval 内 位置 (点)"); a.set_ylabel("GR (API)"); a.legend(fontsize=8); a.grid(alpha=0.3)

# (4) smoke: raw val は不安定 / EMA は平滑(EMA 併走の根拠)
a = ax[1, 1]
ep = [1, 2, 3]
val_raw = [15.9059, 16.5933, 16.7829]
val_ema = [14.2739, 14.2678, 14.2449]
a.plot(ep, val_raw, "o-", color="#7f7f7f", label="val_raw(不安定)")
a.plot(ep, val_ema, "s-", color="#e377c2", label="val_ema(平滑)")
a.axhline(14.2705, color="k", ls=":", lw=1.0, label="flat persistence(fold0)")
a.set_title("④ smoke(fold0, n_synth=2, 3ep): raw val は振動\nEMA が平滑化 = raw WARP 損失不安定への対処")
a.set_xlabel("epoch"); a.set_ylabel("val pooled RMSE (ft)"); a.set_xticks(ep)
a.legend(fontsize=9); a.grid(alpha=0.3)

fig.suptitle("exp274 — GRNoise 転移拡張の WARP 移植(残差転移の機構 + raw/EMA 安定性)",
             fontsize=14, y=1.00)
fig.tight_layout()
out = HERE / "grnoise_mechanism.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved -> {out}")
print(f"[well A={wa['wid']}] structured-noise sd={np.std(noise_A):.1f} API | "
      f"real GR [{real_gr.min():.0f},{real_gr.max():.0f}] aug GR [{aug_gr.min():.0f},{aug_gr.max():.0f}]")

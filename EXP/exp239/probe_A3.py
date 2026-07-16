"""
exp239 A3 — 合成入力による dGR->dTVT 伝達関数 + 幾何ゲーティング(★シナジー内部機序)
問い Q2,Q3。

やること:
 1. 合成 GR ログ g(x) から 7ch を build_gr_features.py と厳密同一に生成(self-check あり)。
 2. 平坦幾何 + GR ガウシアンバンプ(振幅 A / 幅 sigma 掃引)-> inc(s) 応答カーネル。
    - 局所インパルス応答(inc vs p 周辺)= 学習された dGR->dTVT 空間応答。
    - 応答 vs A の傾き = 線形ゲイン / 飽和。
 3. ★幾何ゲーティング: 同一 GR バンプを幾何 present/absent/zero、および dzdmd(動き)段階別で比較。
    -> GR 応答が幾何文脈で乗算的に変調されれば内部ゲーティング=展開済みシナジー確定。
 4. z_rel DC オフセット感度(exp229 案1 の先取り: 絶対レベルを使うか局所差分のみか)。

出力: figs/A3_*.png, res_A3.json。 device=CPU。
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import probe_lib as PL

t0 = time.time()
dev = PL.get_device()
plt = PL.setup_jp_font()
wells = PL.load_wells()
assets = PL.load_fold_assets(wells, device=dev)
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

# ---- pooled real distribution (合成の妥当性チェック用) ----
allf = np.concatenate([w["features"] for w in wells], 0)
REAL = {PL.CH_NAMES[i]: dict(mean=float(allf[:, i].mean()), std=float(allf[:, i].std()),
                             p1=float(np.percentile(allf[:, i], 1)),
                             p99=float(np.percentile(allf[:, i], 99))) for i in range(15)}


# ===================================================================
# 合成チャネルビルダー(build_gr_features.py と bit 一致を目指す)
# ===================================================================
def build_gr_channels(g):
    """1D GR 系列 g(全系列=eval帯とみなす) -> 7ch (L,7)。build_one と同一ロジック。"""
    g = np.asarray(g, float)
    gr_s = pd.Series(g)

    def roll(w, fn):
        return getattr(gr_s.rolling(w, center=True, min_periods=1), fn)().to_numpy(np.float32)

    hgr = g.astype(np.float32)
    gr_d1 = gr_s.diff().fillna(0.).to_numpy(np.float32)
    gr_d2 = gr_s.diff().diff().fillna(0.).to_numpy(np.float32)
    gr_env = roll(21, "max")
    gr_sm5 = roll(5, "mean")
    gr_sm15 = roll(15, "mean")
    gr_lstd = roll(15, "std")
    ch = np.column_stack([hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd]).astype(np.float32)
    return np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)


def build_geo(L, dz_val=0.02, z_dc=0.0, z_slope=None, dxdmd=-0.06, dydmd=0.72,
              md0=50.0, zero=False):
    """幾何 8ch。★z_rel と dzdmd を分離: z_rel = z_dc + z_slope*idx (z_slope 既定は
    物理整合 dz_val)。dz_val は dzdmd チャネル。両者を独立に掃引できる。
    zero=True で全 0(hard absent)。"""
    if zero:
        return np.zeros((L, 8), np.float32)
    if z_slope is None:
        z_slope = dz_val
    idx = np.arange(L)
    z_rel = (z_dc + z_slope * idx).astype(np.float32)
    dz = np.full(L, dz_val, np.float32)
    dx = np.full(L, dxdmd, np.float32)
    dy = np.full(L, dydmd, np.float32)
    md_since = (md0 + idx).astype(np.float32)
    frac = (idx / max(L - 1, 1)).astype(np.float32)
    dxy = (md0 + idx).astype(np.float32)
    azimuth = np.full(L, np.arctan2(dydmd, dxdmd), np.float32)
    return np.column_stack([z_rel, dz, dx, dy, md_since, frac, dxy, azimuth]).astype(np.float32)


def assemble(g, geo):
    return np.concatenate([build_gr_channels(g), geo], axis=1).astype(np.float32)


def gauss_bump(L, p, A, sigma):
    x = np.arange(L)
    return A * np.exp(-((x - p) ** 2) / (2.0 * sigma ** 2))


# ===================================================================
# 0) self-check: 実在井 hgr から 7ch 再構成 -> cached と一致するか
# ===================================================================
selfcheck = {}
w_chk = wells[5]
g_real = w_chk["features"][:, 0].astype(float)          # hgr = 補間 GR = g
rebuilt = build_gr_channels(g_real)
cached = w_chk["features"][:, :7]
# 内部(idx 50..-50)は bit 一致すべき。境界は full-series スライスの窓差で不一致=想定内。
maxabs_int, maxabs_bd = {}, {}
for i, nm in enumerate(PL.CH_NAMES[:7]):
    maxabs_int[nm] = float(np.abs(rebuilt[50:-50, i] - cached[50:-50, i]).max())
    maxabs_bd[nm] = float(np.abs(rebuilt[1:, i] - cached[1:, i]).max())
selfcheck["max_abs_diff_interior"] = maxabs_int
selfcheck["max_abs_diff_incl_boundary"] = maxabs_bd
selfcheck["wid"] = str(w_chk["wid"])
print("[self-check] GR 7ch 再構成 内部 max|diff| (idx 50..-50, ~0 なら忠実):",
      {k: round(v, 6) for k, v in maxabs_int.items()})
print("[self-check]   (境界含む max|diff| は窓差で非0=想定内:",
      {k: round(v, 3) for k, v in maxabs_bd.items()}, ")")

# 合成 GR の分布内チェック(flat=88 + 代表バンプ)
g_demo = np.full(2000, 88.0) + gauss_bump(2000, 1000, 40, 10)
ch_demo = build_gr_channels(g_demo)
synth_ok = {}
for i, nm in enumerate(PL.CH_NAMES[:7]):
    v = ch_demo[:, i]
    r = REAL[nm]
    synth_ok[nm] = dict(synth_min=float(v.min()), synth_max=float(v.max()),
                        real_p1=r["p1"], real_p99=r["p99"])
print("[self-check] 合成 GR チャネル値域 vs 実 p1/p99 (代表 A=40,sig=10):")
for nm in PL.CH_NAMES[:7]:
    s = synth_ok[nm]
    print(f"    {nm:8s} synth[{s['synth_min']:8.2f},{s['synth_max']:8.2f}] "
          f"real_p1/99=[{s['real_p1']:8.2f},{s['real_p99']:8.2f}]")


# ===================================================================
# 代表 typewell ruler を実在井から借用(K本)
# ===================================================================
nev = np.array([w["n_eval"] for w in wells])
order = np.argsort(nev)
K = 8
pick_idx = [order[int(q)] for q in np.linspace(0.1, 0.9, K) * (len(order) - 1)]
RULERS = [wells[i]["tw_tokens"].copy() for i in pick_idx]
ruler_main = RULERS[K // 2]

model0 = assets[0]["model"]
norm0 = assets[0]["norm"]

L = 2000
P = 1000
WIN = 110         # 応答窓 [P-WIN, P+WIN](σ=20 のカーネル+微分広がりを内包)
ws, we = P - WIN, P + WIN


def inc_response(model, norm, g_base, g_pert, geo, ruler):
    """(inc_pert - inc_base) と delta 応答を返す。"""
    f0 = assemble(g_base, geo)
    f1 = assemble(g_pert, geo)
    d0, inc0 = PL.forward_delta(model, f0, ruler, norm, dev)
    d1, inc1 = PL.forward_delta(model, f1, ruler, norm, dev)
    return inc1 - inc0, d1 - d0, inc0


def resp_metrics(r_inc, r_delta):
    seg = r_inc[ws:we]
    k = int(np.argmax(np.abs(seg)))
    peak = float(seg[k])
    peak_abs = float(np.abs(seg).max())
    integ = float(seg.sum())                     # 純 delta ステップ(近傍積分)
    energy = float(np.abs(seg).sum())            # 応答エネルギー
    # 純ステップ = 窓右端の delta 応答 - 左端(cumsum の段差)
    step = float(r_delta[we - 1] - r_delta[ws])
    return dict(peak=peak, peak_abs=peak_abs, integ=integ, energy=energy, step=step)


# ===================================================================
# 1) 伝達関数: インパルス応答カーネル + ゲイン/飽和
#    平坦寄り代表幾何(mild dip dzdmd=0.02)、flat GR baseline
# ===================================================================
GEO_REP = build_geo(L, dz_val=0.02, z_dc=0.0)     # 代表 mild dip
BASE_GR = 88.0
A_list = [2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100]   # sigmoid を細かく
SIG_list = [2, 5, 10, 20]

# カーネル(A=40, 各 sigma)
kernels = {}
for sig in SIG_list:
    g0 = np.full(L, BASE_GR)
    g1 = g0 + gauss_bump(L, P, 40.0, sig)
    r_inc, r_delta, _ = inc_response(model0, norm0, g0, g1, GEO_REP, ruler_main)
    kernels[sig] = dict(inc=r_inc[ws:we].tolist(), delta=r_delta[ws:we].tolist(),
                        offsets=list(range(-WIN, WIN)))

# ゲイン曲線(sigma=10 固定、A 掃引)。ruler 平均で頑健化。
gain = {"A": A_list, "peak_abs": [], "step_abs": [], "energy": []}
for A in A_list:
    pk, st, en = [], [], []
    for ruler in RULERS:
        g0 = np.full(L, BASE_GR)
        g1 = g0 + gauss_bump(L, P, float(A), 10.0)
        r_inc, r_delta, _ = inc_response(model0, norm0, g0, g1, GEO_REP, ruler)
        m = resp_metrics(r_inc, r_delta)
        pk.append(m["peak_abs"]); st.append(abs(m["step"])); en.append(m["energy"])
    gain["peak_abs"].append(float(np.mean(pk)))
    gain["step_abs"].append(float(np.mean(st)))
    gain["energy"].append(float(np.mean(en)))

# ★伝達関数はシグモイド(不感帯→急峻→飽和)。線形フィットは不適 → 特性値で記述。
A_arr = np.array(A_list, float)
st_arr = np.array(gain["step_abs"])
smax = float(st_arr.max())
half = smax / 2.0
# 閾値 = step が half を越える最小 A(線形補間)
thr = float("nan")
for i in range(1, len(A_arr)):
    if st_arr[i - 1] < half <= st_arr[i]:
        thr = float(A_arr[i - 1] + (half - st_arr[i - 1]) /
                    (st_arr[i] - st_arr[i - 1]) * (A_arr[i] - A_arr[i - 1]))
        break
deadzone_A = float(A_arr[st_arr < 0.05 * smax].max()) if np.any(st_arr < 0.05 * smax) else 0.0
# 活性域傾き(閾値近傍 20..60 API)= dTVT-step per API
act = (A_arr >= 20) & (A_arr <= 60)
active_slope = float(np.polyfit(A_arr[act], st_arr[act], 1)[0])
# 飽和: 60->100 の傾き / 活性傾き
sat = (A_arr >= 60)
sat_slope = float(np.polyfit(A_arr[sat], st_arr[sat], 1)[0])
sat_frac = float(sat_slope / active_slope) if active_slope > 0 else float("nan")
print(f"[transfer] シグモイド: 不感帯≲{deadzone_A:.0f}API  半値閾値={thr:.1f}API  "
      f"活性ゲイン={active_slope:.4f}ft/API  飽和(60-100傾き/活性)={sat_frac:.3f}  最大step={smax:.2f}ft")


# ===================================================================
# 2) ★幾何ゲーティング
#    (a) present(dip) / flat(no motion) / zero(全 0) で同一バンプ応答比較
#    (b) dzdmd を段階変化 -> 応答倍率(乗算ゲートなら単調スケール)
#    ruler K本 × fold5 で頑健化。バンプ A=40, sig=10 固定。
# ===================================================================
Abump, Sbump = 40.0, 10.0

def bump_response_over(model, norm, geo, rulers):
    pks, sts, ens = [], [], []
    for ruler in rulers:
        g0 = np.full(L, BASE_GR)
        g1 = g0 + gauss_bump(L, P, Abump, Sbump)
        r_inc, r_delta, _ = inc_response(model, norm, g0, g1, geo, ruler)
        m = resp_metrics(r_inc, r_delta)
        pks.append(m["peak_abs"]); sts.append(abs(m["step"])); ens.append(m["energy"])
    return np.array(pks), np.array(sts), np.array(ens)


# (a) present/flat/zero(位置ch は自然のまま。zero のみ全 8ch=0)
GEO_PRESENT = build_geo(L, dz_val=0.03, z_dc=0.0, z_slope=0.03)   # 現実的に動く文脈
GEO_FLAT = build_geo(L, dz_val=0.0, z_dc=0.0, z_slope=0.0)        # 動きなし(z=0,dip=0, 位置ch自然)
GEO_ZERO = build_geo(L, zero=True)                               # 幾何 hard 0(位置ch も 0)
gating_ab = {}
for name, geo in [("present_dip", GEO_PRESENT), ("flat_nomotion", GEO_FLAT), ("zero_geo", GEO_ZERO)]:
    pk, st, en = bump_response_over(model0, norm0, geo, RULERS)
    gating_ab[name] = dict(peak_abs_mean=float(pk.mean()), peak_abs_std=float(pk.std()),
                           step_mean=float(st.mean()), step_std=float(st.std()),
                           energy_mean=float(en.mean()))
r_present = gating_ab["present_dip"]["step_mean"]
r_flat = gating_ab["flat_nomotion"]["step_mean"]
r_zero = gating_ab["zero_geo"]["step_mean"]
ratio_present_flat = float(r_present / r_flat) if r_flat > 0 else float("inf")
ratio_present_zero = float(r_present / r_zero) if r_zero > 0 else float("inf")
print(f"[gating a] step 応答: present={r_present:.4f} flat={r_flat:.4f} zero={r_zero:.4f} "
      f"| present/flat={ratio_present_flat:.3f} present/zero={ratio_present_zero:.3f}")

# (b) ★dzdmd 段階(z_rel を 0 に固定=脱交絡。dzdmd チャネル単独の変調)
DZ_list = [-0.08, -0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.08]
dip_sweep = {"dzdmd": DZ_list, "step_mean": [], "step_std": [],
             "peak_abs_mean": [], "energy_mean": []}
for dz in DZ_list:
    geo = build_geo(L, dz_val=dz, z_dc=0.0, z_slope=0.0)   # ★z_rel=0 固定
    pk, st, en = bump_response_over(model0, norm0, geo, RULERS)
    dip_sweep["step_mean"].append(float(st.mean()))
    dip_sweep["step_std"].append(float(st.std()))
    dip_sweep["peak_abs_mean"].append(float(pk.mean()))
    dip_sweep["energy_mean"].append(float(en.mean()))
print("[gating b] dzdmd(z固定)->step:",
      {round(dz, 3): round(s, 4) for dz, s in zip(DZ_list, dip_sweep["step_mean"])})

# fold 一貫性: dzdmd の変調幅(max/min step)を 5 fold で
fold_dz_ratio = []
for f in range(5):
    m, n = assets[f]["model"], assets[f]["norm"]
    ss = []
    for dz in DZ_list:
        _, st, _ = bump_response_over(m, n, build_geo(L, dz_val=dz, z_dc=0.0, z_slope=0.0), RULERS)
        ss.append(float(st.mean()))
    ss = np.array(ss)
    fold_dz_ratio.append(float(ss.max() / ss.min()) if ss.min() > 0 else float("inf"))
print("[gating] fold別 dzdmd変調幅(max/min):", [round(x, 3) for x in fold_dz_ratio])


# ===================================================================
# 3) ★z_rel 絶対レベル(DC)感度 — 最もクリーンなゲート & exp229 案1 先取り
#    dzdmd=0, z_slope=0, z_rel=定数 DC を掃引 -> 同一 GR バンプ応答が変わるか。
#    additive なら不変。変われば non-additive=内部ゲート & 絶対レベル使用(案1 非neutral)。
# ===================================================================
DC_list = [-200, -100, -50, 0, 50, 100, 200]
dc_sweep = {"z_dc": DC_list, "bump_step": [], "base_inc_mean_abs": []}
for dc in DC_list:
    geo = build_geo(L, dz_val=0.0, z_dc=float(dc), z_slope=0.0)
    pk, st, en = bump_response_over(model0, norm0, geo, RULERS)
    dc_sweep["bump_step"].append(float(st.mean()))
    base_abs = []
    for ruler in RULERS:
        f0 = assemble(np.full(L, BASE_GR), geo)
        _, inc0 = PL.forward_delta(model0, f0, ruler, norm0, dev)
        base_abs.append(float(np.abs(inc0[ws:we]).mean()))
    dc_sweep["base_inc_mean_abs"].append(float(np.mean(base_abs)))
dc_bump = np.array(dc_sweep["bump_step"])
dc_span_bump = float(dc_bump.max() - dc_bump.min())
dc_ratio = float(dc_bump.max() / dc_bump.min()) if dc_bump.min() > 0 else float("inf")
dc_rel_var = float(dc_span_bump / dc_bump.mean()) if dc_bump.mean() > 0 else float("nan")
print(f"[z_rel DC] bump_step max/min={dc_ratio:.3f} rel={dc_rel_var:.3f} "
      f"(大=DC 依存=絶対レベル使用=案1 非neutral)")

# fold 一貫性: z_rel DC の変調幅
fold_dc_ratio = []
for f in range(5):
    m, n = assets[f]["model"], assets[f]["norm"]
    ss = []
    for dc in DC_list:
        _, st, _ = bump_response_over(m, n, build_geo(L, dz_val=0.0, z_dc=float(dc), z_slope=0.0), RULERS)
        ss.append(float(st.mean()))
    ss = np.array(ss)
    fold_dc_ratio.append(float(ss.max() / ss.min()) if ss.min() > 0 else float("inf"))
print("[z_rel DC] fold別 変調幅(max/min):", [round(x, 3) for x in fold_dc_ratio])


# ===================================================================
# 4) 幾何サブグループ occlusion — どの幾何 group が GR 応答をゲートするか
#    現実的文脈から各 group を train mean(正規化 0=中立)に潰し GR バンプ応答比較。
# ===================================================================
GEO_CTX = build_geo(L, dz_val=0.03, z_dc=0.0, z_slope=0.03)      # full context
fmean = norm0["fmean"]                                           # (15,) train mean
GROUPS = {"z_rel": [7], "motion(dz,dx,dy)": [8, 9, 10],
          "positional(md,frac,dxy)": [11, 12, 13], "azimuth": [14]}
_, st_full, _ = bump_response_over(model0, norm0, GEO_CTX, RULERS)
occl = {"full_context": float(st_full.mean())}
for gname, chs in GROUPS.items():
    def geo_occl(base=GEO_CTX, chs=chs):
        g = base.copy()
        for c in chs:
            g[:, c - 7] = fmean[c]      # geo 内 index = feat index - 7
        return g
    _, st_o, _ = bump_response_over(model0, norm0, geo_occl(), RULERS)
    occl[gname] = float(st_o.mean())
print("[occlusion] GR応答 full vs group中立化:",
      {k: round(v, 4) for k, v in occl.items()})


# ===================================================================
# 図
# ===================================================================
# --- 図1: インパルス応答カーネル(a) + ゲイン(b) ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
off = np.arange(-WIN, WIN)
for sig in SIG_list:
    ax.plot(off, kernels[sig]["inc"], label=f"σ={sig}ft")
ax.axvline(0, color="k", lw=0.6, ls=":")
ax.set_title("(a) dGR→dTVT インパルス応答カーネル\n(GR バンプ A=40API, 位置0中心, inc応答)")
ax.set_xlabel("バンプ中心からの位置オフセット [ft]")
ax.set_ylabel("inc 応答 Δinc [ft/step]")
ax.legend(title="バンプ幅"); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(A_list, gain["step_abs"], "o-", label="|delta step| (純TVTシフト)")
if not np.isnan(thr):
    ax.axvline(thr, color="r", ls="--", lw=1, label=f"半値閾値 {thr:.0f}API")
ax.axvspan(0, deadzone_A, color="gray", alpha=0.15, label=f"不感帯 <{deadzone_A:.0f}API")
ax.set_title(f"(b) 伝達関数=シグモイド(不感帯→急峻→飽和)\n活性ゲイン={active_slope:.3f}ft/API, 飽和(60-100傾き/活性)={sat_frac:.2f}")
ax.set_xlabel("GR バンプ振幅 A [API]")
ax.set_ylabel("純TVTステップ応答 [ft]"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout()
f1 = os.path.join(FIGS, "A3_transfer_kernel_gain.png")
fig.savefig(f1, bbox_inches="tight"); plt.close(fig)

# --- 図2: ★幾何ゲーティング ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
names = ["present_dip", "flat_nomotion", "zero_geo"]
labels = ["幾何present\n(dip=0.03,z動)", "幾何flat\n(動きなし)", "幾何zero\n(全0)"]
vals = [gating_ab[n]["step_mean"] for n in names]
errs = [gating_ab[n]["step_std"] for n in names]
bars = ax.bar(labels, vals, yerr=errs, capsize=5,
              color=["#d62728", "#1f77b4", "#7f7f7f"])
ax.set_title(f"(a) 同一 GR バンプ(A=40)の応答 vs 幾何文脈\npresent/flat={ratio_present_flat:.2f}x  present/zero={ratio_present_zero:.2f}x")
ax.set_ylabel("純TVTステップ応答 |Δdelta| [ft]"); ax.grid(alpha=0.3, axis="y")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

ax = axes[1]
dc = np.array(DC_list)
dcb = np.array(dc_sweep["bump_step"])
ax.plot(dc, dcb, "o-", color="#2ca02c", label="z_rel DC 掃引 (dz=0)")
ax.axvline(0, color="k", lw=0.6, ls=":")
ax.set_title(f"(b) ★内部ゲート: 同一GRバンプ応答 vs z_rel 絶対レベル\n変調 max/min={dc_ratio:.2f}x (additive なら平坦→非additive=乗算ゲート確定)")
ax.set_xlabel("z_rel 絶対レベル(DC)[ft]")
ax.set_ylabel("GRバンプ純ステップ応答 [ft]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
f2 = os.path.join(FIGS, "A3_geometric_gating.png")
fig.savefig(f2, bbox_inches="tight"); plt.close(fig)

# --- 図3: dzdmd(脱交絡)/ present-flat-zero / occlusion ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
ax = axes[0]
dz = np.array(DZ_list)
st = np.array(dip_sweep["step_mean"]); se = np.array(dip_sweep["step_std"])
ax.errorbar(dz, st, yerr=se, fmt="o-", capsize=3, color="#d62728")
ax.axvline(0, color="k", lw=0.6, ls=":")
dz_ratio = float(st.max() / st.min()) if st.min() > 0 else float("inf")
ax.set_title(f"(a) dzdmd 単独変調(z_rel=0固定)\n変調 max/min={dz_ratio:.2f}x")
ax.set_xlabel("wellbore 傾斜率 dzdmd [ft/ft]")
ax.set_ylabel("GRバンプ純ステップ応答 [ft]"); ax.grid(alpha=0.3)
ax = axes[1]
names = ["present_dip", "flat_nomotion", "zero_geo"]
labels = ["present\n(dip+z動)", "flat\n(動きなし)", "zero\n(全ch=0)"]
vals = [gating_ab[n]["step_mean"] for n in names]
errs = [gating_ab[n]["step_std"] for n in names]
ax.bar(labels, vals, yerr=errs, capsize=5, color=["#d62728", "#1f77b4", "#7f7f7f"])
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_title(f"(b) GR応答 vs 幾何文脈\npresent/zero={ratio_present_zero:.2f}x")
ax.set_ylabel("GRバンプ純ステップ応答 [ft]"); ax.grid(alpha=0.3, axis="y")
ax = axes[2]
ok = list(occl.keys())
ov = [occl[k] for k in ok]
oc = ["#2ca02c"] + ["#ff7f0e"] * (len(ok) - 1)
ax.barh(range(len(ok)), ov, color=oc)
ax.set_yticks(range(len(ok))); ax.set_yticklabels(ok, fontsize=8)
ax.axvline(occl["full_context"], color="#2ca02c", ls="--", lw=1)
for i, v in enumerate(ov):
    ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
ax.set_title("(c) 幾何サブgroup 中立化 → GR応答\n(full 未満=その group が GR をゲート)")
ax.set_xlabel("GRバンプ純ステップ応答 [ft]"); ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
f3 = os.path.join(FIGS, "A3_gating_decomposition.png")
fig.savefig(f3, bbox_inches="tight"); plt.close(fig)


# ===================================================================
# JSON
# ===================================================================
res = dict(
    meta=dict(L=L, P=P, WIN=WIN, base_gr=BASE_GR, bump_A=Abump, bump_sigma=Sbump,
              K_rulers=K, device=str(dev), runtime_s=round(time.time() - t0, 1)),
    selfcheck=selfcheck,
    synth_in_dist=synth_ok,
    transfer=dict(kernels=kernels, gain=gain,
                  deadzone_A=deadzone_A, half_threshold_A=thr,
                  active_gain_step_per_API=active_slope,
                  saturation_frac=sat_frac, max_step_ft=smax),
    gating_present_flat_zero=gating_ab,
    ratio_present_over_flat=ratio_present_flat,
    ratio_present_over_zero=ratio_present_zero,
    dip_sweep=dip_sweep,
    dip_modulation_max_over_min=float(np.array(dip_sweep["step_mean"]).max() /
                                      np.array(dip_sweep["step_mean"]).min()),
    fold_dz_modulation=fold_dz_ratio,
    zrel_dc_sweep=dc_sweep,
    zrel_dc_modulation_max_over_min=dc_ratio,
    zrel_dc_rel_variation=dc_rel_var,
    fold_dc_modulation=fold_dc_ratio,
    occlusion_group=occl,
    figs=[f1, f2, f3],
)
outp = os.path.join(HERE, "res_A3.json")
with open(outp, "w") as fp:
    json.dump(res, fp, indent=2, default=float)
print(f"[done] {time.time()-t0:.1f}s -> {outp}")
print(f"  figs: {f1}\n        {f2}\n        {f3}")

"""
exp239 敵対検証 V2 — A3(幾何ゲーティング=内部シナジー)を REAL 井で独立再検証。

A3(合成井ベース)の主張:
  「exp214 の幾何×GR シナジーは展開済みネット内部の乗算ゲート。合成 GR バンプ周辺の dTVT 応答が
   幾何値で 2.4-4.9x 変調され(加法なら不変)、z_rel 絶対レベルがその利得を単調に(4.88x)ゲートする。」

本検証(probe_A3.py を一切使わず独立実装):
  ★合成井の分布妥当性論争を回避するため REAL 井を使う。
  1) 実在井(全773 + 代表 mover)に、GR ログへ小バンプ(A=20/40, σ=10)を interior に注入し
     (GR7ch を build_gr_features.py 定義から独立に再構築して inc 応答を測る)、
     幾何 present(実データ) vs 幾何 absent(8ch を train mean=正規化0 に occlude)で応答を比較。
     → 幾何を潰すと GR 応答が有意に縮む(absent/present < 1)なら「幾何が GR をゲート=内部シナジー」CONFIRMED。
  2) group 別 occlusion(z_rel のみ / motion のみ)でどの幾何が GR をゲートするか。
  3) 実在 mover 井で z_rel に DC オフセットを実際に加え、同一バンプ応答の変調幅(A3 の 4.88x 相当)を測る。
  4) 参考: 全773 で full / geo-occl / GR-occl の予測 RMSE(実依存)。

honest 規律: 各井は自分の hold-out fold の model+norm で評価。集約は 773 フル。device=CPU。
出力: figs/A3v_*.png, res_A3v.json。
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

GR_CH = list(range(0, 7))
GEO_CH = list(range(7, 15))


# ============================================================
# 独立 GR 7ch ビルダー(build_gr_features.py の定義から自前再実装)
#   hgr, gr_d1=diff, gr_d2=diff.diff, gr_env=roll21max, gr_sm5=roll5mean,
#   gr_sm15=roll15mean, gr_lstd=roll15std  (center=True, min_periods=1)
# ============================================================
def build_gr7(g):
    g = np.asarray(g, float)
    s = pd.Series(g)

    def roll(w, fn):
        return getattr(s.rolling(w, center=True, min_periods=1), fn)().to_numpy(float)

    hgr = g
    d1 = s.diff().fillna(0.0).to_numpy(float)
    d2 = s.diff().diff().fillna(0.0).to_numpy(float)
    env = roll(21, "max")
    sm5 = roll(5, "mean")
    sm15 = roll(15, "mean")
    lstd = roll(15, "std")
    out = np.column_stack([hgr, d1, d2, env, sm5, sm15, lstd])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# self-check: 実在井の interior で cached GR7ch を再現できるか(独立ビルダーの忠実性)
_wc = wells[5]
_g = _wc["features"][:, 0].astype(float)
_rb = build_gr7(_g)
_cached = _wc["features"][:, :7]
selfcheck_maxdiff = {PL.CH_NAMES[i]: float(np.abs(_rb[50:-50, i] - _cached[50:-50, i]).max())
                     for i in range(7)}
print("[self-check] 独立GR7ch再構築 interior max|diff|:",
      {k: round(v, 6) for k, v in selfcheck_maxdiff.items()})


def gauss_bump(L, p, A, sig):
    x = np.arange(L)
    return A * np.exp(-((x - p) ** 2) / (2.0 * sig ** 2))


def occlude(feat, chs, fmean):
    """指定 ch を train mean(=正規化0)に潰した copy を返す。"""
    f = feat.copy()
    for c in chs:
        f[:, c] = fmean[c]
    return f


# 幾何バンプ注入した特徴を返す(GR ログに bump→7ch を独立再構築し cached との delta を GR ch に加算)
def inject_gr_bump(feat, p, A, sig):
    g0 = feat[:, 0].astype(float)
    g1 = g0 + gauss_bump(len(g0), p, A, sig)
    dGR = build_gr7(g1) - build_gr7(g0)          # (L,7) 非線形 delta を厳密捕捉
    fp = feat.copy()
    fp[:, :7] = fp[:, :7] + dGR
    return fp


HW = 250          # プラトー計測半幅(ERF 120-165ft を内包)
PK = 150          # inc ピーク計測半幅


def response(model, norm, base_feat, pert_feat, tw, p):
    """base vs pert の delta/inc 応答から persistent net_step と inc peak を返す。"""
    d0, i0 = PL.forward_delta(model, base_feat, tw, norm, dev)
    d1, i1 = PL.forward_delta(model, pert_feat, tw, norm, dev)
    rd = d1 - d0
    ri = i1 - i0
    # persistent step = バンプ後プラトー中央値 - バンプ前プラトー中央値
    left = np.median(rd[p - HW: p - HW // 2])
    right = np.median(rd[p + HW // 2: p + HW])
    net_step = float(right - left)
    seg = ri[p - PK: p + PK]
    k = int(np.argmax(np.abs(seg)))
    peak = float(seg[k])
    return net_step, peak, rd, ri


# ============================================================
# 井選択: mover(max|z_rel| 上位)+ 全773 集約
# ============================================================
maxexc = np.array([float(np.max(np.abs(w["features"][:, 7]))) for w in wells])
order_mov = np.argsort(-maxexc)             # 大きい順
movers_idx = order_mov[:30].tolist()        # 代表 mover 30
A_MAIN, SIG = 40.0, 10.0
A_SMALL = 20.0

# 各井の bump 注入位置(interior 3点: 0.35/0.5/0.65 frac)。
# 応答窓 [p-HW,p+HW] と inc窓 [p-PK,p+PK] が完全に収まる位置のみ許可。
# 短すぎる井(margin が取れない)は [] を返す→応答テスト対象外(RMSE には含める)。
def bump_positions(L, fracs=(0.35, 0.5, 0.65)):
    margin = HW + PK + 10
    lo, hi = margin, L - margin
    if hi <= lo:
        return []
    ps = [int(round(np.clip(L * fr, lo, hi))) for fr in fracs]
    return sorted(set(ps))


# ============================================================
# 1) ★ 全773 集約: 幾何 present vs absent の GR バンプ応答(headline)
#    + group occl(z_rel / motion)  + occlusion 予測 RMSE
# ============================================================
rows = []
sse_full = sse_geoOccl = sse_grOccl = 0.0
n_tot = 0
kernel_example = None
for wi, w in enumerate(wells):
    a = assets[w["fold"]]
    model, norm, fmean = a["model"], a["norm"], a["norm"]["fmean"]
    feat, tw = w["features"], w["tw_tokens"]
    L = len(feat)

    # --- occlusion 予測 RMSE(参考) ---
    d_full, _ = PL.forward_delta(model, feat, tw, norm, dev)
    pred_full = d_full + w["last_tvt"]
    feat_geoOccl = occlude(feat, GEO_CH, fmean)
    feat_grOccl = occlude(feat, GR_CH, fmean)
    d_go, _ = PL.forward_delta(model, feat_geoOccl, tw, norm, dev)
    d_gr, _ = PL.forward_delta(model, feat_grOccl, tw, norm, dev)
    tgt = w["target_tvt"]
    sse_full += float(np.sum((tgt - pred_full) ** 2))
    sse_geoOccl += float(np.sum((tgt - (d_go + w["last_tvt"])) ** 2))
    sse_grOccl += float(np.sum((tgt - (d_gr + w["last_tvt"])) ** 2))
    n_tot += len(tgt)

    # --- GR バンプ応答: present vs absent(全幾何 occl) 3位置平均 ---
    positions = bump_positions(L)
    if not positions:                               # 短すぎる井=応答テスト対象外
        rows.append(dict(wid=str(w["wid"]), n_eval=L, maxexc=float(maxexc[wi]),
                         ns_present=np.nan, ns_absent=np.nan,
                         ns_present_signed=np.nan, ns_absent_signed=np.nan,
                         pk_present=np.nan, pk_absent=np.nan,
                         ns_zrelOccl=np.nan, ns_motOccl=np.nan))
        continue
    pmid = positions[len(positions) // 2]
    ns_pres, ns_abs, pk_pres, pk_abs = [], [], [], []
    for p in positions:
        fp = inject_gr_bump(feat, p, A_MAIN, SIG)
        fp_go = occlude(fp, GEO_CH, fmean)     # bump は GR ch のみ→geo occl と両立
        ns_p, pk_p, rd_p, ri_p = response(model, norm, feat, fp, tw, p)
        ns_a, pk_a, rd_a, ri_a = response(model, norm, feat_geoOccl, fp_go, tw, p)
        ns_pres.append(ns_p); ns_abs.append(ns_a); pk_pres.append(pk_p); pk_abs.append(pk_a)
        # 代表 mover のカーネル図: mid 位置で捕捉(bump 中心と窓中心を一致させる)
        if kernel_example is None and wi == movers_idx[0] and p == pmid:
            kernel_example = dict(off=list(range(-PK, PK)),
                                  inc_present=ri_p[p - PK: p + PK].tolist(),
                                  inc_absent=ri_a[p - PK: p + PK].tolist(),
                                  wid=str(w["wid"]))
    # group occl は mid 位置のみ
    fp_mid = inject_gr_bump(feat, pmid, A_MAIN, SIG)
    feat_zrelOccl = occlude(feat, [7], fmean)
    feat_motOccl = occlude(feat, [8, 9, 10], fmean)
    ns_zrel, _, _, _ = response(model, norm, feat_zrelOccl,
                                occlude(fp_mid, [7], fmean), tw, pmid)
    ns_mot, _, _, _ = response(model, norm, feat_motOccl,
                               occlude(fp_mid, [8, 9, 10], fmean), tw, pmid)

    rows.append(dict(
        wid=str(w["wid"]), n_eval=L, maxexc=float(maxexc[wi]),
        ns_present=float(np.mean(np.abs(ns_pres))),
        ns_absent=float(np.mean(np.abs(ns_abs))),
        ns_present_signed=float(np.mean(ns_pres)),
        ns_absent_signed=float(np.mean(ns_abs)),
        pk_present=float(np.mean(np.abs(pk_pres))),
        pk_absent=float(np.mean(np.abs(pk_abs))),
        ns_zrelOccl=float(abs(ns_zrel)),
        ns_motOccl=float(abs(ns_mot)),
    ))
    if (wi + 1) % 100 == 0:
        print(f"  ..{wi+1}/{len(wells)}  ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
rmse_full = float(np.sqrt(sse_full / n_tot))
rmse_geoOccl = float(np.sqrt(sse_geoOccl / n_tot))
rmse_grOccl = float(np.sqrt(sse_grOccl / n_tot))
print(f"[occl RMSE 773] full={rmse_full:.4f} geo-occl={rmse_geoOccl:.4f} gr-occl={rmse_grOccl:.4f} "
      f"(flat={PL.flat_cv(wells):.4f})")

# ---- headline 集約(短井の NaN を除外) ----
pres_all = df["ns_present"].to_numpy()
absn_all = df["ns_absent"].to_numpy()
fin = np.isfinite(pres_all) & np.isfinite(absn_all)
n_used = int(fin.sum())
pres = pres_all[fin]; absn = absn_all[fin]
ratio = absn / np.maximum(pres, 1e-9)                 # absent/present: <1 = 幾何が GR を増幅=gating
mean_pres = float(pres.mean()); mean_abs = float(absn.mean())
pooled_ratio = mean_abs / mean_pres
median_ratio = float(np.median(ratio))
frac_shrink = float(np.mean(absn < pres))             # 幾何除去で縮む井の割合
print(f"[GATING] 応答テスト使用井 = {n_used}/{len(wells)}(短井 {len(wells)-n_used} 除外)")
# 対応 bootstrap CI on pooled_ratio
rng = np.random.default_rng(0)
boot = []
idx = np.arange(n_used)
for _ in range(2000):
    b = rng.choice(idx, n_used, replace=True)
    boot.append(absn[b].mean() / pres[b].mean())
ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
# present_over_absent = A3 の present/zero(=1.37) 相当
present_over_absent = mean_pres / mean_abs
print(f"[GATING 773] mean|net_step| present={mean_pres:.4f} absent={mean_abs:.4f}")
print(f"   pooled absent/present={pooled_ratio:.3f} (CI95 {ci[0]:.3f},{ci[1]:.3f})  "
      f"present/absent={present_over_absent:.3f}  median井比={median_ratio:.3f}  幾何除去で縮む井={frac_shrink*100:.1f}%")
# group occl
mean_zrel = float(df["ns_zrelOccl"].mean())
mean_mot = float(df["ns_motOccl"].mean())
print(f"[group occl 773] mid-bump net_step: present={mean_pres:.4f} zrel-occl={mean_zrel:.4f} "
      f"motion-occl={mean_mot:.4f} full-geo-occl={mean_abs:.4f}")


# ============================================================
# 2) ★ 実在 mover 井で z_rel DC を実際に加える(A3 の 4.88x を real 幾何で)
# ============================================================
DC_list = [-200, -100, -50, 0, 50, 100, 200]
zdc = {"z_dc": DC_list, "net_step_mean": [], "net_step_std": []}
for dc in DC_list:
    vals = []
    for wi in movers_idx:
        w = wells[wi]; a = assets[w["fold"]]
        model, norm = a["model"], a["norm"]
        feat, tw = w["features"], w["tw_tokens"]
        L = len(feat)
        positions = bump_positions(L)
        if not positions:
            continue
        f = feat.copy(); f[:, 7] = f[:, 7] + dc          # z_rel を実際に DC シフト
        p = positions[len(positions) // 2]
        fp = inject_gr_bump(f, p, A_MAIN, SIG)
        ns, _, _, _ = response(model, norm, f, fp, tw, p)
        vals.append(abs(ns))
    zdc["net_step_mean"].append(float(np.mean(vals)))
    zdc["net_step_std"].append(float(np.std(vals)))
zvals = np.array(zdc["net_step_mean"])
zdc_ratio = float(zvals.max() / zvals.min()) if zvals.min() > 0 else float("inf")
print(f"[z_rel DC on REAL movers] net_step by DC:",
      {d: round(v, 4) for d, v in zip(DC_list, zdc["net_step_mean"])})
print(f"   変調 max/min = {zdc_ratio:.2f}x  (A3 合成主張=4.88x)")


# ============================================================
# 3) 小バンプ A=20 でも幾何ゲートが出るか(頑健性: 全773, mid のみ)
# ============================================================
sp, sa = [], []
for wi, w in enumerate(wells):
    a = assets[w["fold"]]; model, norm, fmean = a["model"], a["norm"], a["norm"]["fmean"]
    feat, tw = w["features"], w["tw_tokens"]; L = len(feat)
    positions = bump_positions(L)
    if not positions:
        continue
    p = positions[len(positions) // 2]
    fp = inject_gr_bump(feat, p, A_SMALL, SIG)
    fg = occlude(feat, GEO_CH, fmean)
    ns_p, _, _, _ = response(model, norm, feat, fp, tw, p)
    ns_a, _, _, _ = response(model, norm, fg, occlude(fp, GEO_CH, fmean), tw, p)
    sp.append(abs(ns_p)); sa.append(abs(ns_a))
sp = np.array(sp); sa = np.array(sa)
small_pooled_ratio = float(sa.mean() / sp.mean())
print(f"[A=20 small bump 773] present={sp.mean():.4f} absent={sa.mean():.4f} "
      f"absent/present={small_pooled_ratio:.3f}")


# ============================================================
# 図
# ============================================================
# 図1: gating (a) present vs absent bar, (b) per-well scatter, (c) ratio hist
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
bars = ax.bar(["幾何present\n(実データ)", "幾何absent\n(8ch→mean)"], [mean_pres, mean_abs],
              yerr=[pres.std() / np.sqrt(len(pres)), absn.std() / np.sqrt(len(absn))],
              capsize=6, color=["#d62728", "#7f7f7f"])
for b, v in zip(bars, [mean_pres, mean_abs]):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=11)
ax.set_title(f"(a) 実在井773 GRバンプ(A=40)応答\npresent/absent={present_over_absent:.2f}x  "
             f"(absent/present={pooled_ratio:.2f}, CI[{ci[0]:.2f},{ci[1]:.2f}])")
ax.set_ylabel("持続 net_step |Δdelta| [ft]"); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
maxexc_fin = df["maxexc"].to_numpy()[fin]
sc = ax.scatter(pres, absn, c=maxexc_fin, cmap="viridis", s=14, alpha=0.7)
mx = max(pres.max(), absn.max())
ax.plot([0, mx], [0, mx], "k--", lw=1, label="y=x(ゲート無し)")
ax.set_xlabel("present net_step [ft]"); ax.set_ylabel("absent(幾何潰す) net_step [ft]")
ax.set_title(f"(b) 井別 present vs absent\n下方=幾何除去で縮小(縮む井 {frac_shrink*100:.0f}%)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.colorbar(sc, ax=ax, label="max|z_rel| [ft]")

ax = axes[2]
ax.hist(np.clip(ratio, 0, 3), bins=40, color="#1f77b4", alpha=0.8)
ax.axvline(1.0, color="k", ls="--", lw=1, label="比=1(ゲート無し)")
ax.axvline(pooled_ratio, color="r", ls="-", lw=1.5, label=f"pooled={pooled_ratio:.2f}")
ax.set_xlabel("absent/present 応答比"); ax.set_ylabel("井数")
ax.set_title("(c) 幾何除去 GR応答比 分布\n<1=幾何が GR をゲート")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout()
f1 = os.path.join(FIGS, "A3v_gating_response.png")
fig.savefig(f1, bbox_inches="tight"); plt.close(fig)

# 図2: (a) kernel present vs absent, (b) z_rel DC on real, (c) group occl
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
if kernel_example:
    off = np.array(kernel_example["off"])
    ax.plot(off, kernel_example["inc_present"], color="#d62728", label="幾何present")
    ax.plot(off, kernel_example["inc_absent"], color="#7f7f7f", label="幾何absent")
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_title(f"(a) GRバンプ inc応答カーネル(mover {kernel_example['wid']})\n幾何present vs absent")
    ax.set_xlabel("バンプ中心からのオフセット [ft]"); ax.set_ylabel("Δinc [ft/step]")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axes[1]
z = np.array(DC_list); zv = np.array(zdc["net_step_mean"]); ze = np.array(zdc["net_step_std"])
ax.errorbar(z, zv, yerr=ze / np.sqrt(len(movers_idx)), fmt="o-", capsize=4, color="#2ca02c")
ax.axvline(0, color="k", lw=0.6, ls=":")
ax.set_title(f"(b) 実在mover井で z_rel を実DCシフト\nGRバンプ応答 変調 max/min={zdc_ratio:.2f}x (A3合成=4.88x)")
ax.set_xlabel("z_rel に加えた DC [ft]"); ax.set_ylabel("GRバンプ net_step [ft]"); ax.grid(alpha=0.3)
ax = axes[2]
gv = [mean_pres, mean_zrel, mean_mot, mean_abs]
gl = ["present\n(全幾何)", "z_rel\nocclのみ", "motion\nocclのみ", "全幾何\noccl"]
ax.bar(gl, gv, color=["#d62728", "#ff7f0e", "#9467bd", "#7f7f7f"])
for i, v in enumerate(gv):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
ax.set_title("(c) group別 occlusion → GRバンプ応答\n(present未満=その幾何がGRをゲート)")
ax.set_ylabel("GRバンプ net_step [ft]"); ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
f2 = os.path.join(FIGS, "A3v_kernel_zrelDC_groupoccl.png")
fig.savefig(f2, bbox_inches="tight"); plt.close(fig)

# 図3: occlusion 予測 RMSE
fig, ax = plt.subplots(figsize=(6.5, 4.4))
rv = [rmse_full, rmse_grOccl, rmse_geoOccl, float(PL.flat_cv(wells))]
rl = ["full\n(全ch)", "GR occl\n(GR7ch→mean)", "geo occl\n(幾何8ch→mean)", "flat\n(persistence)"]
bars = ax.bar(rl, rv, color=["#2ca02c", "#ff7f0e", "#d62728", "#7f7f7f"])
for b, v in zip(bars, rv):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
ax.set_title("全773 予測 RMSE: 推論時 occlusion\n幾何occlで壊滅=幾何が主柱(GR単独では warp 不能)")
ax.set_ylabel("pooled RMSE [ft]"); ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
f3 = os.path.join(FIGS, "A3v_occlusion_rmse.png")
fig.savefig(f3, bbox_inches="tight"); plt.close(fig)


# ============================================================
# 判定
# ============================================================
# 広義ゲート(幾何が GR 応答を非加法的に変調)= present vs absent が有意に違う & 大半で縮む
broad_gating_confirmed = (ci[1] < 1.0) and (frac_shrink > 0.5)
# 狭義 A3 機序(z_rel 絶対 DC が単調 4.88x ゲート)が real で再現するか
zdc_monotonic = bool(np.all(np.diff(zvals) > 0))    # 単調増加か
zrel_specific_reproduced = (zdc_ratio >= 3.0) and zdc_monotonic
res = dict(
    meta=dict(n_wells=len(wells), n_used_response=n_used, device=str(dev),
              A_main=A_MAIN, A_small=A_SMALL,
              sigma=SIG, HW=HW, PK=PK, n_movers=len(movers_idx),
              runtime_s=round(time.time() - t0, 1)),
    selfcheck_gr7ch_interior_maxdiff=selfcheck_maxdiff,
    occlusion_rmse=dict(full=rmse_full, gr_occl=rmse_grOccl, geo_occl=rmse_geoOccl,
                        flat=float(PL.flat_cv(wells))),
    gating_headline=dict(
        mean_net_step_present=mean_pres, mean_net_step_absent=mean_abs,
        pooled_ratio_absent_over_present=pooled_ratio,
        pooled_ratio_ci95=ci,
        present_over_absent=present_over_absent,
        median_well_ratio=median_ratio,
        frac_wells_shrink_when_geo_removed=frac_shrink,
    ),
    small_bump_A20_pooled_ratio=small_pooled_ratio,
    group_occlusion=dict(present=mean_pres, zrel_occl=mean_zrel,
                         motion_occl=mean_mot, full_geo_occl=mean_abs),
    zrel_DC_on_real_movers=dict(sweep=zdc, modulation_max_over_min=zdc_ratio,
                                A3_synthetic_claim=4.88),
    A3_key_numbers_compare=dict(
        A3_present_over_zero=1.37, verify_present_over_absent=present_over_absent,
        A3_zrel_DC_modulation=4.88, verify_zrel_DC_modulation_real=zdc_ratio,
    ),
    verdict_broad_gating_confirmed=bool(broad_gating_confirmed),
    verdict_zrel_DC_specific_reproduced=bool(zrel_specific_reproduced),
    zrel_DC_monotonic_on_real=zdc_monotonic,
    figs=[f1, f2, f3],
)
outp = os.path.join(HERE, "res_A3v.json")
with open(outp, "w") as fp:
    json.dump(res, fp, indent=2, default=float)
print(f"\n[VERDICT] 広義gating(幾何が GR 応答を非加法変調) CONFIRMED = {broad_gating_confirmed}")
print(f"[VERDICT] 狭義 A3(z_rel 絶対DC 単調4.88x ゲート) real 再現 = {zrel_specific_reproduced} "
      f"(real変調 {zdc_ratio:.2f}x, 単調={zdc_monotonic})")
print(f"[done] {time.time()-t0:.1f}s -> {outp}\n  figs: {f1}\n        {f2}\n        {f3}")

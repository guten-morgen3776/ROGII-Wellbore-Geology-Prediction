"""exp260: Kaggle GPU 特徴生成ノートブック(.ipynb)を生成する。

生成物: EXP/exp260/gpu/exp260_gpu_features.ipynb

このNBがやること:
  1. prefix-cut を **決定的に再生成**(cut_info.npz と照合) — 577MB のアップロードを回避
  2. GPU PF (exp219 派生, with_spread) を orig / cut の両方に対して実行
     → 温度3種 (s1/s5/s20) + seed spread を1回のカーネル起動から取得
  3. GPU HMM (exp224 hmm2_cuda) を orig / cut に対して実行 [任意]
  4. 健全性ゲート: GPU base の pooled CV が exp180/181/186 アンカー 10.8123 に着地するか
  5. npz を /kaggle/working に書き出す(ダウンロードして学習に使う)

★CLAUDE.md の提出NB規約に準拠:
  - 冒頭セルにアタッチ必要データセットを明示パス付きで列挙
  - パスは「パス設定」コードセル1つに集約(自動探索 glob は使わない)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "exp260_gpu_features.ipynb")

# ============================================================== cell 0: 説明
MD_HEADER = r"""# exp260 — GPU 特徴生成 (PF + HMM)

`writeups/control_first_geosteering.md` の biGRU アーム用の特徴を **Kaggle GPU で生成**する。

## 🗂️ アタッチが必要なデータセット

| # | データセット | Kaggle 上の絶対パス | 必須 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須** |
| 2 | exp260 ソース一式 | `/kaggle/input/rogii-exp260-src` | **必須** |

データセット2 の中身(`EXP/exp260/gpu/pack_src.py` で生成、合計 ~60KB):

- `pf_gpu_features.py` … GPU PF エンジン(exp219 派生 + `with_spread`、**カーネル無改変**)
- `pf_common.py` … 井ローダ / `prep_well` / `pooled_rmse` (exp160)
- `hmm2_cuda.py` … GPU HMM (exp224、exp235 の rates バグ修正済み)
- `hmm2_gpu.py` … `hmm2_cuda` が `_prep` / `_identity_pad_tables` を借りる(**必須**)
- `prep_cuts.py` … prefix-cut(決定的)
- `common260.py` … 4ft 変換 / 集計ゲート
- `cut_info.npz` … ★cut 再生成の照合用チェックサム
- `fold_map.json` … exp140 recovered fold

## ⚙️ 設定

- **Accelerator: GPU (T4) 必須** — PF/HMM とも `numba.cuda`
- インターネット: 不要
- 想定実行時間: PF ~10分 + HMM ~15分 = **~25分**

## 📤 出力 (`/kaggle/working`)

`cache_pf_orig.npz` / `cache_pf_cut.npz` / `cache_hmm_orig.npz` / `cache_hmm_cut.npz` / `provenance.json`

## ⚠️ なぜ GPU で作るのか(重要)

学習時の特徴を CPU PF、推論時を GPU PF にすると **train/serve skew** が生じる。
両者は RNG 実現差だけでなく**系統差**がある(粒子数 500 vs 512 / 尤度 cap 600 vs 120 /
f64 vs 混合f32 / seed 脱相関機構が MT-per-seed vs xoroshiro-per-particle)。
とくに `pf_spread` は seed 間分散そのものを測るので影響を受けうる。
先例: exp231 は GPU-PF を特徴にして CV +0.0156 に対し **public LB +0.185 悪化**。
→ **学習も推論も同じ GPU エンジンで作る**のが唯一の整合解。
"""

# ========================================================= cell 1: パス設定
CELL_CONFIG = r'''# ============================================================================
# 🗂️ パス設定 — ★変更が必要なのはこのセルだけ。他セルは全てここの変数を参照する
# ============================================================================
import os, sys, json

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
SRC_DIR  = "/kaggle/input/rogii-exp260-kaggle-src"   # ← 実データセット名に合わせてある
OUT_DIR  = "/kaggle/working"
# ※マウント形式が /kaggle/input/datasets/<user>/<slug> の場合はここを書き換える。
#   例: SRC_DIR = "/kaggle/input/datasets/taka3776toshi/rogii-exp260-kaggle-src"

# ---- 実行ノブ(★特徴の値に影響するので provenance に記録する) --------------
PF_TPB       = 512          # = 粒子数。CUDA block size ゆえ 2 の冪のみ
PF_SEEDS     = 128
PF_SCALES    = (1.0, 5.0, 20.0)   # likelihood temperature(1カーネル起動から3本)
PF_MAX_BUF_GB = 2.0         # ★chunk 構成が xoroshiro substream を決める → 固定必須
PF_VARIANT   = "base"       # exp260 v1 は base のみ(stiff/combined/cseg は使わない)
HMM_TPB      = 128
HMM_BUDGET_GB = 6.0         # ★HMM のバケット分割メモリ予算。OOM したら 4.0 / 3.0 に下げる
RUN_HMM      = True         # ローカルで HMM 済みなら False にできる
SKIP_PF      = False        # ★PF 済みで HMM だけやり直す場合に True
LIMIT        = 0            # >0 でスモーク実行(井数を絞る)

# PF 健全性ゲート: exp180/exp181/exp186 で3回再現された GPU base の pooled CV
PF_CV_ANCHOR, PF_CV_TOL = 10.8123, 0.15

os.environ["EXP180_TPB"] = str(PF_TPB)      # ★engine import より前に設定すること
sys.path.insert(0, SRC_DIR)

print("=== パス存在チェック ===")
for name, p in [("COMP_DIR", COMP_DIR), ("SRC_DIR", SRC_DIR), ("OUT_DIR", OUT_DIR)]:
    print(f"  {name:9s} {'OK ' if os.path.exists(p) else '⚠ MISSING'}  {p}")
for f in ["pf_gpu_features.py", "pf_common.py", "hmm2_cuda.py",
          "prep_cuts.py", "common260.py", "cut_info.npz", "fold_map.json"]:
    p = os.path.join(SRC_DIR, f)
    print(f"    {'OK ' if os.path.exists(p) else '⚠ MISSING'}  {f}")

import numba, numba.cuda as _c
print(f"\nnumba {numba.__version__}  cuda.is_available()={_c.is_available()}")
assert _c.is_available(), "★GPU が有効になっていません。Accelerator を GPU T4 にしてください"
print(_c.get_current_device().name)
'''

# ================================================ cell 2: データ + cut 再生成
CELL_CUTS = r'''# ============================================================================
# prefix-cut を決定的に再生成し、ローカルで作った cut_info.npz と照合する
#   ★577MB の cut_wells をアップロードしないための仕掛け。
#   build_cut_set は np.random を使わず linspace + k=ks[0] なので完全に決定的。
# ============================================================================
import numpy as np, pandas as pd, time

os.environ["ROGII_INPUT_DIR"] = COMP_DIR      # pf_common の探索用(効かなくても下で上書き)
import pf_common, prep_cuts

# pf_common のパス解決を COMP_DIR に固定(自動探索は使わない)
TRAIN_DIR = os.path.join(COMP_DIR, "train")
assert os.path.isdir(TRAIN_DIR), f"train ディレクトリが無い: {TRAIN_DIR}"
pf_common.train_dir = lambda: TRAIN_DIR
pf_common.find_input_dir = lambda: COMP_DIR

WIDS = sorted({f.split("__")[0] for f in os.listdir(TRAIN_DIR) if f.endswith("__horizontal_well.csv")})
if LIMIT:
    WIDS = WIDS[:LIMIT]
print(f"train wells = {len(WIDS)}")

# ---- cut 位置を再生成 -------------------------------------------------------
t0 = time.time()
cut_k, cut_row, skipped = {}, {}, []
for wid in WIDS:
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f"{wid}__horizontal_well.csv"))
    cal = prep_cuts.cal_indices(hw)
    ks = prep_cuts.lateral_split_ks(hw, cal, len(cal), 1, 20)
    if not ks:
        skipped.append(wid); continue
    cut_k[wid] = int(ks[0]); cut_row[wid] = int(cal[ks[0]])
print(f"再生成: augment {len(cut_k)} / skip {len(skipped)}  ({time.time()-t0:.0f}s)")

# ---- ★ローカル生成物と一致するかの照合ゲート -------------------------------
ci = np.load(os.path.join(SRC_DIR, "cut_info.npz"), allow_pickle=True)
ref = {str(w): int(k) for w, k in zip(ci["wids"], ci["k"])}
common = set(ref) & set(cut_k)
mism = [w for w in common if ref[w] != cut_k[w]]
print(f"[gate] 照合: 共通 {len(common)} 井, 不一致 {len(mism)} 井"
      f"{'  ✅ 完全一致' if not mism else '  *** 不一致あり ***'}")
if not LIMIT:
    assert not mism, f"cut 位置がローカルと不一致: {mism[:5]}"
    assert len(common) == len(ref), f"井数不一致 {len(common)} vs {len(ref)}"
'''

# ============================================== cell 3: prep(orig / cut 両方)
CELL_PREP = r'''# ============================================================================
# prep 辞書を作る。cut 側は truncated DataFrame をメモリ上で作って渡す
#   (CSV を書き出さない = /kaggle/working を 577MB 汚さない)
# ============================================================================
def prep_from_frames(wid, hw, tw):
    """pf_common.prep_well と同一処理を DataFrame 直渡しで行う。"""
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(np.float64)
    tw_gr  = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(np.float64)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 5:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    return dict(wid=wid,
                md_v=ev["MD"].values.astype(np.float64), z_v=ev["Z"].values.astype(np.float64),
                gr_v=gr_interp.values.astype(np.float64)[ev.index],
                true=ev["TVT"].values.astype(np.float64) if "TVT" in hw.columns else None,
                tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
                lo=float(tw_tvt[0] - 100), hi=float(tw_tvt[-1] + 100), n=len(ev))

# ---- ★prep_from_frames が pf_common.prep_well と一致することの回帰ゲート ----
_chk = WIDS[:5]
for wid in _chk:
    hw, tw = pf_common.load_well(wid, TRAIN_DIR)
    a = pf_common.prep_well(wid, TRAIN_DIR); b = prep_from_frames(wid, hw, tw)
    for key in ("md_v", "z_v", "gr_v", "tw_tvt", "tw_gr", "true"):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), f"{wid}/{key} 不一致"
    for key in ("gs", "last_tvt", "last_Z", "last_MD", "ir", "lo", "hi", "n"):
        assert a[key] == b[key], f"{wid}/{key} 不一致 {a[key]} vs {b[key]}"
print(f"[gate] prep_from_frames == pf_common.prep_well  ({len(_chk)}井で完全一致) ✅")

# ---- orig / cut の prep を構築 ---------------------------------------------
t0 = time.time()
PREP = {"orig": {}, "cut": {}}
FRAMES = {}                      # HMM 用に (hw, tw) も保持
for i, wid in enumerate(WIDS):
    hw, tw = pf_common.load_well(wid, TRAIN_DIR)
    s = prep_from_frames(wid, hw, tw)
    if s is not None:
        PREP["orig"][wid] = s; FRAMES.setdefault("orig", {})[wid] = (hw, tw)
    if wid in cut_row:
        hw_t = hw.copy()
        hw_t.loc[hw_t.index >= cut_row[wid], "TVT_input"] = np.nan
        s2 = prep_from_frames(wid, hw_t, tw)
        if s2 is not None:
            PREP["cut"][wid] = s2; FRAMES.setdefault("cut", {})[wid] = (hw_t, tw)
    if (i + 1) % 200 == 0:
        print(f"  prep {i+1}/{len(WIDS)}  ({time.time()-t0:.0f}s)", flush=True)
print(f"prep 完了: orig={len(PREP['orig'])} cut={len(PREP['cut'])}  ({time.time()-t0:.0f}s)")
'''

# ==================================================== cell 4: GPU PF + ゲート
CELL_PF = r'''# ============================================================================
# GPU PF (exp219 派生 + with_spread)。温度3種 + seed spread を1回の起動から取得
# ============================================================================
PF_OUT = {}
cv = flat = float("nan")
if SKIP_PF:
    print("SKIP_PF=True — PF はスキップ(既存の cache_pf_*.npz を使う)")

import pf_gpu_features as PFE
print(f"engine TPB(=粒子数) = {PFE.TPB}   (設定値 {PF_TPB})")
assert PFE.TPB == PF_TPB, "★EXP180_TPB が engine import 前に設定されていない"

eng = PFE.build_momentum_engine(PF_VARIANT, pn_mult=1.0, prec="f32", rng_seed=12345)

for tag in ([] if SKIP_PF else ("orig", "cut")):
    preps = PREP[tag]
    if not preps:
        continue
    t0 = time.time()
    res = eng["run_batched"](preps, sorted(preps), n_seeds=PF_SEEDS,
                             scales=PF_SCALES, max_buf_gb=PF_MAX_BUF_GB,
                             with_spread=True)
    el = time.time() - t0
    print(f"[pf/{tag}] {len(res)} wells  {el:.0f}s  ({el/max(len(res),1)*1000:.0f} ms/well)")
    PF_OUT[tag] = res

# ---- ★健全性ゲート: GPU base の pooled CV が既知アンカーに着地するか --------
# flat persistence はハーネス自体の正しさの検算(PF をスキップしても常に実行)
sse = n = 0.0
for wid, s in PREP["orig"].items():
    sse += float(np.sum((s["true"] - s["last_tvt"]) ** 2)); n += len(s["true"])
flat = float(np.sqrt(sse / n))
print(f"\n[gate] flat persistence  = {flat:.4f}  (ref 15.9099)"
      f"  {'✅ OK' if abs(flat-15.9099) < 1e-3 or LIMIT else '*** 集計バグ ***'}")
if not LIMIT:
    assert abs(flat - 15.9099) < 1e-3, f"集計バグ: flat={flat}"

if "orig" in PF_OUT:
    res = PF_OUT["orig"]
    sse = n = 0.0
    for wid, d in res.items():
        t = PREP["orig"][wid]["true"]
        sse += float(np.sum((t - d[5.0]) ** 2)); n += len(t)
    cv = float(np.sqrt(sse / n))
    ok = abs(cv - PF_CV_ANCHOR) < PF_CV_TOL
    print(f"[gate] GPU base pooled CV = {cv:.4f}  (anchor {PF_CV_ANCHOR} ± {PF_CV_TOL})"
          f"  {'✅ OK' if ok else '*** 逸脱 — 移植が壊れている可能性 ***'}")
    if not LIMIT:
        assert ok, f"PF 健全性ゲート不通過: CV={cv}"
'''

# ========================================================= cell 5: GPU HMM
CELL_HMM = r'''# ============================================================================
# GPU HMM (exp224 hmm2_cuda)。★exp235 の batched rates 初期事前バグは修正済み
#   HMM は RNG を使わない厳密 forward-backward なので CPU 版と実現差は生じない
#
# 🔴★必ずバケット分割して呼ぶこと(2026-07-19 に OOM で実害)★
#   hmm2_cuda.run_batch() は内部で run_batch_cuda() に **全井を一度に**渡し、
#   run_batch_cuda は d_alpha = (T+1, B, P, R) float32 を **一括確保**する。
#   773井をそのまま渡すと B=773 で確実に OOM("allocate more memory than available")。
#   バケット分割は hmm2_cuda の外側(ドライバ側)にあるのが仕様 →
#   exp224/run773_cuda.py:26 make_buckets を移植して使う。
#   目安: P≈1502, R=41 なら 1井1ステップ ≈ 246KB → (T+1)*B ≲ 24,000 で 6GB
# ============================================================================
HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
HMM_R = HMM_CFG["n_rates"]


def make_buckets(preps, budget_gb, R=HMM_R):
    """T 昇順ソート後、動的 B(メモリ予算)でバケット化。exp224/run773_cuda.py:26 と同一。"""
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    budget = budget_gb * 1e9
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * R * 4 > budget and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


def run_bucket(hmm2_cuda, sub, tpb, depth=0):
    """OOM したらバケットを半分にして再帰リトライ(予算見積りが外れた時の保険)。"""
    try:
        return hmm2_cuda.run_batch_cuda(sub, tpb=tpb)
    except Exception as e:
        if len(sub) == 1 or depth > 6:
            raise
        print(f"    ⚠ bucket(size={len(sub)}) で {type(e).__name__} → 半分に分割して再試行")
        h = len(sub) // 2
        return run_bucket(hmm2_cuda, sub[:h], tpb, depth + 1) + \
               run_bucket(hmm2_cuda, sub[h:], tpb, depth + 1)


HMM_OUT = {}
if RUN_HMM:
    import hmm2_cuda
    for tag in ("orig", "cut"):
        fr = FRAMES.get(tag, {})
        if not fr:
            continue
        t0 = time.time()
        wids_t, preps_h = [], []
        for wid, (hw, tw) in sorted(fr.items()):
            S = hmm2_cuda._prep(hw, tw, **HMM_CFG)
            if S is None:
                continue
            wids_t.append(wid); preps_h.append(S)
        bks = make_buckets(preps_h, HMM_BUDGET_GB)
        print(f"[hmm/{tag}] {len(preps_h)} wells → {len(bks)} buckets "
              f"(size {min(map(len,bks))}-{max(map(len,bks))}, budget {HMM_BUDGET_GB}GB)")
        res_t = {}
        for bi, bk in enumerate(bks):
            out_b = run_bucket(hmm2_cuda, [preps_h[i] for i in bk], HMM_TPB)
            for i, (mean, std) in zip(bk, out_b):
                res_t[wids_t[i]] = dict(mean_eval=mean, std_eval=std)
            if (bi + 1) % 20 == 0:
                el = time.time() - t0
                print(f"    bucket {bi+1}/{len(bks)}  {el:.0f}s  "
                      f"eta {el/(bi+1)*(len(bks)-bi-1):.0f}s", flush=True)
        el = time.time() - t0
        print(f"[hmm/{tag}] 完了 {len(res_t)} wells  {el:.0f}s  ({el/max(len(res_t),1)*1000:.0f} ms/well)")
        HMM_OUT[tag] = res_t

    # HMM standalone の健全性(exp223 CPU の 773 honest CV = 11.0444、|Δ|<=0.02 で CV等価)
    if "orig" in HMM_OUT and not LIMIT:
        sse = n = 0.0
        for wid, d in HMM_OUT["orig"].items():
            t = PREP["orig"][wid]["true"]
            sse += float(np.sum((t - d["mean_eval"]) ** 2)); n += len(t)
        hmm_cv = float(np.sqrt(sse / n))
        print(f"\n[gate] GPU HMM pooled CV = {hmm_cv:.4f}  (exp223 CPU = 11.0444, |Δ|≤0.02 で等価)"
              f"  {'✅ OK' if abs(hmm_cv-11.0444) < 0.05 else '*** 逸脱 ***'}")
else:
    print("RUN_HMM=False — HMM はスキップ(ローカル生成物を使う)")
'''

# ============================================================ cell 6: 書き出し
CELL_DUMP = r'''# ============================================================================
# 書き出し + provenance。★特徴に影響するノブは必ず記録する
# ============================================================================
for tag, res in PF_OUT.items():
    flat_d = {}
    for wid, d in res.items():
        for s in PF_SCALES:
            flat_d[f"{wid}|s{int(s)}"] = np.asarray(d[s], np.float32)
        flat_d[f"{wid}|spread"] = np.asarray(d["spread"], np.float32)
    p = os.path.join(OUT_DIR, f"cache_pf_{tag}.npz")
    np.savez_compressed(p, **flat_d)
    print(f"wrote {p}  ({len(res)} wells, {os.path.getsize(p)/1e6:.1f} MB)")

for tag, res in HMM_OUT.items():
    flat_d = {}
    for wid, d in res.items():
        flat_d[f"{wid}|mean"] = np.asarray(d["mean_eval"], np.float32)
        flat_d[f"{wid}|std"]  = np.asarray(d["std_eval"], np.float32)
    p = os.path.join(OUT_DIR, f"cache_hmm_{tag}.npz")
    np.savez_compressed(p, **flat_d)
    print(f"wrote {p}  ({len(res)} wells, {os.path.getsize(p)/1e6:.1f} MB)")

prov = dict(source="gpu", engine="exp219/pf_gpu_engine.py + exp260 with_spread",
            pf_tpb=PF_TPB, pf_seeds=PF_SEEDS, pf_scales=list(PF_SCALES),
            pf_max_buf_gb=PF_MAX_BUF_GB, pf_variant=PF_VARIANT, pf_prec="f32",
            pf_rng_seed=12345, hmm_tpb=HMM_TPB, hmm_cfg=HMM_CFG,
            pf_cv=float(cv), flat=float(flat),
            n_orig=len(PREP["orig"]), n_cut=len(PREP["cut"]),
            gpu=str(_c.get_current_device().name))
with open(os.path.join(OUT_DIR, "provenance.json"), "w") as f:
    json.dump(prov, f, indent=1, default=str)
print("\n=== provenance ===")
print(json.dumps(prov, indent=1, default=str))
print("\n★このノブ(特に PF_TPB / PF_MAX_BUF_GB)が変わると特徴の値が変わる。"
      "\n  再生成するときは必ず同じ値を使うこと。")
'''


def cell_code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip("\n").split("\n")}


def cell_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").split("\n")}


def main():
    cells = [cell_md(MD_HEADER),
             cell_code(CELL_CONFIG),
             cell_code(CELL_CUTS),
             cell_code(CELL_PREP),
             cell_code(CELL_PF),
             cell_code(CELL_HMM),
             cell_code(CELL_DUMP)]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"},
                       "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"wrote {OUT}  ({len(cells)} cells)")

    # ---- 生成物の自動検査 --------------------------------------------------
    txt = json.dumps(nb, ensure_ascii=False)
    assert "glob(" not in txt, "★自動探索が混入している(CLAUDE.md 規約違反)"
    assert txt.count("/kaggle/input/competitions/rogii-wellbore-geology-prediction") == 2, \
        "★COMP_DIR はヘッダ表と config セルの2箇所だけであるべき"
    assert "cache=True" not in txt, "★ノート内 njit に cache=True があると Kaggle で落ちる"
    for must in ("EXP180_TPB", "with_spread=True", "PF_CV_ANCHOR", "15.9099",
                 "prep_from_frames", "provenance"):
        assert must in txt, f"★{must} が欠けている"
    print("  [gate] 自動探索なし / パス集約 / cache=True なし / 全ゲート存在 ✅")


if __name__ == "__main__":
    main()

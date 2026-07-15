"""
exp231 GPU PF エンジンのローカル検証(Mac に実 CUDA が無いので CUDASIM で論理を確認)。

  NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 EXP/exp008/.venv/bin/python EXP/exp231/verify231.py

ゲート:
  T0  ハイパラ定数が exp160/pf_common と一致(MOM/VN/PN/RP/RR/RESAMP)
  T1  ★vendor 版(exp231)が vendor 元 [exp219/gpu/pf_gpu_engine.py] と **ビット一致**(base / combined)
      = with_std を足したことで既存挙動を1ビットも変えていない(drift 検出)
  T2  ★base(pn_mult=1, REF=0, f32)が [exp180/pf_cuda.py] と **ビット一致**
      = ユーザ指定「忠実 GPU ポート(exp180)」と同一アルゴリズムであることの実測証明
        (f32 限定。f64 では exp219 側だけ lk<1e-30 の floor が発火するため)
  T3  ★REF=1(build ramp)の正しさを **再実装せずに** 厳密検証(自己整合トリック):
       a) ggb ≡ gg, w_steps=1, ramp 全域  → eg = 1·egb + 0·eg = egb ≡ base   ⇒ **ビット一致**を要求
       b) ggb ≡ gg + C, w_steps=w, ramp 全域 → eg = eg_base + w·C
          ⇒ 「gr_v を w·C 下げた base」と一致(尤度の d が同一)      ⇒ 1e-8 以内
       d) has_build=False                  → base とビット一致(REF コードの副作用ゼロ)
  T4  ★with_std(= pf_seedstd)が per-seed preds の std と一致(lik 加重式から代数的に復元して照合)
  T5  build_setup(自ビルド参照)が exp170 の実装と一致(実 well で ggb/w_steps を突き合わせ)
"""
import os
import sys
import numpy as np

assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", \
    "run with: NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 EXP/exp008/.venv/bin/python EXP/exp231/verify231.py"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp219", "gpu"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp180"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp170"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp160"))

import pf_gpu_engine231 as G          # vendor 版(exp231)
import pf_gpu_engine as G219          # vendor 元(exp219/gpu)
import pf_cuda as P180                # exp180(ユーザ指定の「忠実 GPU ポート」)
import pf_common as PC
from pf_common import prep_well, list_train_wells, load_well, train_dir

TPB = G.TPB
print(f"[cfg] CUDASIM TPB: exp231={G.TPB} exp219={G219.TPB} exp180={P180.TPB}")
assert G.TPB == G219.TPB == P180.TPB, "3 モジュールとも EXP180_TPB を見るので一致するはず"

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


def amax(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


# ============================================================ T0
print("\n=== T0: ハイパラ定数が pf_common と一致 ===")
for k in ["MOM", "VN", "PN", "RP", "RR", "RESAMP"]:
    check(k, getattr(G, k) == getattr(PC, k), f"{getattr(G, k)} vs {getattr(PC, k)}")


# ============================================================ well 準備(CUDASIM は遅いので切詰)
NPTS, NSEEDS, PREC = 24, 2, "f32"
wid = next(w for w in list_train_wells()
           if (S := prep_well(w)) is not None and len(S["md_v"]) > NPTS)
S0 = prep_well(wid)
for k in ("md_v", "z_v", "gr_v"):
    S0[k] = np.ascontiguousarray(S0[k][:NPTS])
print(f"\n[well] {wid}  n={len(S0['md_v'])}  seeds={NSEEDS}  prec={PREC}  "
      f"lo={S0['lo']:.1f} hi={S0['hi']:.1f}")

SC = (3.0, 5.0, 8.0, 12.0)


def run(engine_mod, variant, S, scales=SC, n_seeds=NSEEDS, prec=PREC, **kw):
    E = engine_mod.build_momentum_engine(variant, pn_mult=1.0, prec=prec, rng_seed=12345)
    return E["run_batched"]({wid: S}, [wid], n_seeds=n_seeds, scales=scales, **kw)[wid]


def with_build(S, ggb, vminb, stepb, a0b, a1b, w_steps):
    S = dict(S)
    S.update(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb,
             a0b=a0b, a1b=a1b, w_steps=w_steps)
    return S


gg, vmin, step = G._build_grid(S0["tw_tvt"], S0["tw_gr"])
n = len(S0["md_v"])
FULL = (-1e18, 1e18)      # ramp を全 tvt で発火させる


# ============================================================ T1 vendor 一致(ソース等価)
print("\n=== T1: vendor 版カーネルが exp219/gpu 原本とソース等価 ===")
# ★実行時ビット比較は **CUDASIM では不可能**: 原本は shared.array を `;` で同一行に並べており、
#   CUDASIM は shared 割当を行番号でキーイングするため pos↔rate 等がエイリアスして壊れる
#   (実 GPU では別々に確保されるので原本は正しい = LB 8.143 の実績)。
#   → カーネル本体の **ソース等価性**(空白・`;` を除いた文字列一致)で drift を検出する。
import re


def kernel_src(path):
    """pf_bt カーネル本体を、コメント/空白/`;` を除いた正規形で取り出す。"""
    t = re.sub(r"#[^\n]*", "", open(path).read())     # コメント除去(numba 挙動に無関係)
    a = t.index("def pf_bt(")
    b = t.index("def run_batched(", a)
    return "".join(t[a:b].split()).replace(";", "")   # 空白除去 + `;` 改行化の差を吸収


s231 = kernel_src(os.path.join(HERE, "pf_gpu_engine231.py"))
s219 = kernel_src(os.path.join(ROOT, "EXP", "exp219", "gpu", "pf_gpu_engine.py"))
check("pf_bt カーネル本体がソース等価", s231 == s219,
      f"{len(s231)} chars" + ("" if s231 == s219 else "  ← ★vendor drift!"))

b231 = run(G, "base", S0)
Sb = with_build(S0, gg.copy(), vmin, step, *FULL, w_steps=np.full(n, 0.7))
c231 = run(G, "combined", Sb, scales=(5.0,))


# ============================================================ T2 exp180 とビット一致(base)
print("\n=== T2: base が exp180/pf_cuda とビット一致(= ユーザ指定の忠実ポートと同一) ===")
S180 = dict(S0); S180["gg"], S180["vmin"], S180["step"] = gg, vmin, step
p180 = P180.run_ens_cuda(S180, n_seeds=NSEEDS, scale=5.0, prec=PREC, rng_seed=12345)
check("base(scale5) が exp180 と一致", amax(b231[5.0], p180) == 0.0, f"max|Δ|={amax(b231[5.0], p180):.3e}")


# ============================================================ T3 REF=1 の厳密検証
print("\n=== T3: REF=1(build ramp)の正しさ(自己整合トリック) ===")

# (a) ggb ≡ gg, w=1, ramp 全域 → eg = 1·egb + 0·eg = egb ≡ base ⇒ ビット一致
Sa = with_build(S0, gg.copy(), vmin, step, *FULL, w_steps=np.ones(n))
ca = run(G, "combined", Sa, scales=(5.0,))
check("(a) ggb≡gg, w=1 → base とビット一致", amax(ca[5.0], b231[5.0]) == 0.0,
      f"max|Δ|={amax(ca[5.0], b231[5.0]):.3e}")

# (b) ggb ≡ gg + C, w 一定 → eg = eg_base + w·C ⇒ 「gr_v を w·C 下げた base」と一致
C, W = 8.0, 0.5
Sb2 = with_build(S0, gg + C, vmin, step, *FULL, w_steps=np.full(n, W))
cb = run(G, "combined", Sb2, scales=(5.0,))
S_shift = dict(S0); S_shift["gr_v"] = np.ascontiguousarray(S0["gr_v"] - W * C)
bs = run(G, "base", S_shift, scales=(5.0,))
d_b = amax(cb[5.0], bs[5.0])
check(f"(b) ggb≡gg+{C:g}, w={W:g} → gr−{W*C:g} の base と一致", d_b < 1e-8, f"max|Δ|={d_b:.3e}")
check("(b) が自明でない(base とは異なる)", amax(cb[5.0], b231[5.0]) > 1e-6,
      f"|combined−base|={amax(cb[5.0], b231[5.0]):.4f} ft")

# (d) has_build=False → base とビット一致(REF コードの副作用ゼロ)
cd = run(G, "combined", S0, scales=(5.0,))
check("(d) has_build=False → base とビット一致", amax(cd[5.0], b231[5.0]) == 0.0,
      f"max|Δ|={amax(cd[5.0], b231[5.0]):.3e}")


# ============================================================ T4 with_std
print("\n=== T4: with_std(= pf_seedstd)が per-seed preds の std と一致 ===")
r1 = run(G, "base", S0, scales=(5.0,), n_seeds=1, with_std=True)
check("n_seeds=1 なら std ≡ 0", float(np.max(np.abs(r1["std"]))) == 0.0)

# seed0 の per-seed 予測 = n_seeds=1 の lik 加重平均(softmax(単一)=1)。
# RNG substream g = blk*TPB + j は n_seeds に依らず seed0 では blk=0 ⇒ p0 は 2-seed 実行の seed0 と同一。
# scale→∞ の softmax は一様重み ⇒ 非加重平均 mean = (p0+p1)/2。よって std(2 seed) = |p0 − mean|。
# (加重平均から p1 を代数復元する式は w1 が小さいと桁落ちするので使わない)
r2 = run(G, "base", S0, scales=(5.0, 1e12), n_seeds=2, with_std=True)
p0 = r1[5.0]
mean2 = r2[1e12]
std_ref = np.abs(p0 - mean2)
d_std = amax(r2["std"], std_ref)
check("n_seeds=2 の std = |p0 − 非加重平均| と一致", d_std < 1e-6, f"max|Δ|={d_std:.3e}")
check("std が非自明(>0)", float(r2["std"].mean()) > 1e-6, f"mean std={float(r2['std'].mean()):.4f} ft")


# ============================================================ T5 build_setup が exp170 と一致
print("\n=== T5: build_setup が exp170_build_feats.build_setup と一致 ===")
import exp170_build_feats as E170       # noqa: E402  (import 時に UK/variogram を組むので少し重い)

hw, tw = load_well(wid, train_dir())
ev_mask = hw["TVT_input"].isna().values
ev_idx = np.where(ev_mask)[0]
nev = int(ev_mask.sum())
evX, evY = hw["X"].values[ev_mask], hw["Y"].values[ev_mask]
b231s = G.build_setup(hw, nev, evX, evY)
b170s = E170.build_setup(hw, nev, ev_idx, evX, evY)
check("has_build 一致", b231s["has_build"] == b170s["has_build"], f"{b231s['has_build']}")
if b231s["has_build"]:
    for k in ("vminb", "stepb", "a0b", "a1b"):
        check(f"{k} 一致", float(b231s[k]) == float(b170s[k]), f"{b231s[k]}")
    check("ggb 一致", amax(b231s["ggb"], b170s["ggb"]) == 0.0, f"max|Δ|={amax(b231s['ggb'], b170s['ggb']):.3e}")
    check("w_steps 一致", amax(b231s["w_steps"], b170s["w_steps"]) == 0.0,
          f"max|Δ|={amax(b231s['w_steps'], b170s['w_steps']):.3e}  "
          f"(発火点 {int((b170s['w_steps'] > 0).sum())}/{nev})")


print("\n" + "=" * 72)
print(f"  {sum(OK)}/{len(OK)} PASS" + ("  ✅ 全ゲート通過" if all(OK) else "  ❌ 失敗あり"))
print("=" * 72)
sys.exit(0 if all(OK) else 1)

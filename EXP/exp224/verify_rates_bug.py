"""
exp224 追検証(2026-07-14) — バッチ版の「初期rate事前」が S_list[0]["rates"] を全井に流用している疑義。

_prep: rates = linspace(-span, span, n_rates), span = max(rate_span, |ir|+0.04)  ← ir は井ごと
   → 773井中 27井(3.5%) が span=0.11/0.12 で他(746井, 0.10)と食い違う。
     (|ir|=0.06 ちょうどの井は span=max(0.10, 0.10)=0.10 で影響なし。影響井は |ir|>0.06 の 27 井)
_fb_torch_batch / _batch_arrays: A0 の rate_term を S_list[0]["rates"] で作る(遷移テーブルは井ごと=正しい)。
   → バッチ先頭と span が違う井は「初期dip事前が誤ったrateセルに置かれる」はず。

テスト(全て torch-CPU / f32, 参照=numba CPU hmm2_cpu):
  (a) B=1 単体   … 自分が先頭 → 正しい rates → 参照一致のはず
  (b) B=2 混在   … 先頭 span=0.10, 対象 span=0.12 → 対象井がズレるはず(バグなら)
バグなら (b) だけ参照から乖離する。

  ../exp008/.venv/bin/python verify_rates_bug.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "exp160")))
from pf_common import load_well, train_dir, list_train_wells  # noqa
from hmm2_cpu import run_hmm2  # noqa  (numba CPU 参照)
from hmm2_gpu import _prep, _fb_torch_batch  # noqa

CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
           sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")


def span_of(S):
    r = S["rates"]
    return float(r[-1])


def main():
    base = train_dir()
    wells = list_train_wells(base)
    # span>0.10 の井(|ir|>0.06)と span=0.10 の井を全スキャンし、T最小のペアを選ぶ(torch-CPU で回せる規模に)
    cand_big, cand_std = [], []
    for w in wells:
        hw, tw = load_well(w, base)
        S = _prep(hw, tw, **CFG)
        if S is None:
            continue
        T = len(S["dm"])
        sp = span_of(S)
        (cand_big if sp > 0.105 else cand_std).append((w, T, sp))
    cand_big.sort(key=lambda x: x[1]); cand_std.sort(key=lambda x: x[1])
    print(f"span>0.10 井: {len(cand_big)} (T最小 3件: {cand_big[:3]})")
    print(f"span=0.10 井: {len(cand_std)} (T最小 3件: {cand_std[:3]})")
    assert cand_big and cand_std, "候補井が見つからない"

    wb, Tb, spb = cand_big[0]
    ws, Ts, sps = cand_std[0]
    hwb, twb = load_well(wb, base)
    hws, tws = load_well(ws, base)
    Sb = _prep(hwb, twb, **CFG); Sb["_wid"] = wb
    Ss = _prep(hws, tws, **CFG); Ss["_wid"] = ws
    print(f"\n対象井 {wb}: T={Tb} span={spb:.3f}  |  バッチ先頭井 {ws}: T={Ts} span={sps:.3f}")

    # 参照: numba CPU
    ref = run_hmm2(hwb, twb, **CFG)["pred"][hwb["TVT_input"].isna().to_numpy()]

    # (a) B=1(自分が先頭)
    (mean_a, _), = _fb_torch_batch([Sb], "cpu")
    # (b) B=2 混在(先頭 = span0.10 の井)
    res_b = _fb_torch_batch([Ss, Sb], "cpu")
    mean_b = res_b[1][0]

    da = float(np.abs(mean_a - ref).max())
    db = float(np.abs(mean_b - ref).max())
    print(f"\n(a) B=1   max|Δ vs numba CPU| = {da:.6f} ft")
    print(f"(b) B=2   max|Δ vs numba CPU| = {db:.6f} ft   <- バグならここだけ乖離")
    print(f"    per-well RMSE: ref-vs-(a) {np.sqrt(np.mean((mean_a-ref)**2)):.6f} / ref-vs-(b) {np.sqrt(np.mean((mean_b-ref)**2)):.6f}")

    if db > 0.05 and da < 0.05:
        print("\n🔴 BUG CONFIRMED: バッチ混在時のみ乖離 = 初期rate事前が先頭井の rates 格子で作られている")
    elif db < 0.05:
        print("\n🟢 NO BUG: 混在バッチでも一致(初期事前の影響が無視できる)")
    else:
        print("\n⚠ 単体でも乖離 = 別要因(要調査)")

    # ---- CUDA 側 _batch_arrays の A0 はホスト numpy なので GPU 無しで突合できる ----
    from hmm2_cuda import _batch_arrays  # noqa
    A = _batch_arrays([Ss, Sb])
    a0_cuda = A["A0"][1]                     # 対象井(index1)の A0[P,R]
    # 参照: 対象井自身の rates で作った A0(=正しい初期事前)
    Pw = Sb["em"].shape[1]
    pcol = np.arange(Pw)
    lp0 = -0.5 * ((pcol - Sb["start_p"]) * Sb["sp"] / Sb["start_sig"]) ** 2
    rterm = -0.5 * ((Sb["rates"] - Sb["r0"]) / Sb["r0_sig"]) ** 2
    ref0 = (lp0[:, None] + rterm[None, :]).astype(np.float32)
    ref0[lp0 < -60.0, :] = np.float32(-1.0e18)
    d0 = float(np.abs(a0_cuda[:Pw] - ref0).max())
    print(f"\n[CUDA _batch_arrays] 混在バッチの A0 max|Δ vs 自井rates参照| = {d0:.3e}"
          f"   {'🟢 OK' if d0 < 1e-3 else '🔴 依然ズレ'}")


if __name__ == "__main__":
    main()

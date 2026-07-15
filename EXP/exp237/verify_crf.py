"""
exp237 — 微分可能 CRF の検証ゲート。

ゲートA(最重要): **lambda = lambda_HMM(use_* 全 False)で、numba CPU 参照 hmm2_cpu.run_hmm2 の予測を復元する**。
  → 「CRF の出発点は 11.0444(HMM)であって exp088 の 15.35 ではない」の実証。合格線 max|Δ| <= 0.02 ft。
ゲートB: 勾配の有限差分検証(autograd が導出した FB 後ろ向きパスが正しいこと)。
ゲートC: use_jump=True かつ eps -> 0 で base に一致(ジャンプ項が「切れている」こと)。
ゲートD: 周辺分布 q が各時刻で 1 に正規化されている / NaN 無し。

使い方:  python EXP/exp237/verify_crf.py [--wells 6] [--device cpu]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp237"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp224"))

import crf  # noqa: E402
import hmm2_cpu  # noqa: E402

# exp223/224 の deploy config(hmm2_cpu.run_hmm2 の引数)
CPU_KW = dict(step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
              emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
              r0_sig=0.01, band_pad=150.0, mom=0.998, rate_center="zero")


def load(wid):
    hw = pd.read_csv(f"{ROOT}/input/train/{wid}__horizontal_well.csv")
    tw = pd.read_csv(f"{ROOT}/input/train/{wid}__typewell.csv")
    return hw, tw


def pick_wells(n):
    """eval 長 T が短い順に n 井(検証を速くするため)+ 中規模 1 井。"""
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/input/train/*__horizontal_well.csv")):
        wid = f.split("/")[-1].split("__")[0]
        d = pd.read_csv(f, usecols=["TVT_input"])
        rows.append((wid, int(d["TVT_input"].isna().sum())))
    rows = [r for r in rows if r[1] >= 50]
    rows.sort(key=lambda r: r[1])
    sel = rows[:n - 1] + [rows[len(rows) // 2]]
    return sel


def gate_A(wells, device, dtype):
    print("\n=== ゲートA: lambda=lambda_HMM で numba CPU 参照(HMM)を復元するか ===")
    par = crf.CRFParams(dtype=dtype).to(device)      # 全 use_* False = 素の HMM
    ok = True
    for wid, n in wells:
        hw, tw = load(wid)
        t0 = time.time()
        ref = hmm2_cpu.run_hmm2(hw, tw, **CPU_KW)
        t_cpu = time.time() - t0

        S = crf.prep_well(hw, tw, **crf.HMM_CFG)
        t0 = time.time()
        out = crf.predict(par, [S], device=device, dtype=dtype, chunk=16)[0]
        t_crf = time.time() - t0

        a = ref["pred"][S["ev_index"]]
        b = out["mean_eval"]
        d = np.abs(a - b)
        tru = hw["TVT"].to_numpy(float)[S["ev_index"]]
        r_ref = float(np.sqrt(np.mean((a - tru) ** 2)))
        r_crf = float(np.sqrt(np.mean((b - tru) ** 2)))
        good = d.max() <= 0.02
        ok &= good
        print(f"  {wid} T={n:5d} P={len(S['grid']):5d} | max|Δ|={d.max():.5f} med={np.median(d):.2e} "
              f"| RMSE cpu={r_ref:.4f} crf={r_crf:.4f} | {t_cpu:.1f}s/{t_crf:.1f}s  {'OK' if good else 'FAIL'}")
    print(f"  ゲートA: {'PASS' if ok else 'FAIL'}(合格線 max|Δ| <= 0.02 ft)")
    return ok


def gate_B(wells, device, dtype):
    """有限差分で勾配を検証(短い井 1 本、損失 = 事後平均の MSE)。"""
    print("\n=== ゲートB: 勾配の有限差分検証(autograd が導出した後ろ向きパス)===")
    wid, n = wells[0]
    hw, tw = load(wid)
    S = crf.prep_well(hw, tw, **crf.TRAIN_CFG)        # 粗格子で速く
    tru = hw["TVT"].to_numpy(float)[S["ev_index"]]
    y = torch.as_tensor(tru, dtype=dtype, device=device).view(1, -1)

    par = crf.CRFParams(use_tstud=True, use_emgate=True, use_jump=True,
                        use_gamma=True, use_calib=True, dtype=dtype).to(device)
    with torch.no_grad():                              # eps を 0 から動かして jump 経路にも勾配を流す
        par.eps_w0.fill_(-4.0)
        par.g_s.fill_(0.05)
    ba = crf.build_batch([S], device, dtype)

    def loss_of():
        mean, _ = crf.posterior_mean(par, ba, chunk=32, create_graph=True)
        return ((mean[:, :len(tru)] - y) ** 2).mean()

    L = loss_of()
    L.backward()
    ana = {k: float(getattr(par, k).grad) for k in ["log_lam", "log_sig_p", "log_sig_r",
                                                    "logit_mom", "log_start_sig", "eps_w0",
                                                    "log_sig_w", "log_gamma", "g_s", "logit_pi"]}
    print(f"  loss={float(L):.6f}")
    ok = True
    for k, g in ana.items():
        p = getattr(par, k)
        h = 1e-5
        with torch.no_grad():
            p += h
        with torch.no_grad():
            pass
        lp = float(crf_loss_nograd(par, ba, y, len(tru)))
        with torch.no_grad():
            p -= 2 * h
        lm = float(crf_loss_nograd(par, ba, y, len(tru)))
        with torch.no_grad():
            p += h
        num = (lp - lm) / (2 * h)
        rel = abs(num - g) / max(abs(num), abs(g), 1e-8)
        # |g| が極小の項は有限差分側のノイズ床(~1e-7: 損失~80 の f64 丸め / h)に埋もれる → 絶対許容も併用
        good = rel < 2e-3 or abs(num - g) < 5e-7
        ok &= good
        print(f"  {k:14s} analytic={g:+.6e}  numeric={num:+.6e}  rel={rel:.2e}  {'OK' if good else 'FAIL'}")
    print(f"  ゲートB: {'PASS' if ok else 'FAIL'}")
    return ok


def crf_loss_nograd(par, ba, y, T):
    with torch.enable_grad():
        mean, _ = crf.posterior_mean(par, ba, chunk=32, create_graph=False)
    return ((mean[:, :T].detach() - y) ** 2).mean()


def gate_C(wells, device, dtype):
    print("\n=== ゲートC: use_jump=True かつ eps->0 で base(HMM)に一致するか ===")
    wid, n = wells[0]
    hw, tw = load(wid)
    S = crf.prep_well(hw, tw, **crf.HMM_CFG)
    base = crf.predict(crf.CRFParams(dtype=dtype).to(device), [S], device, dtype, chunk=16)[0]["mean_eval"]
    pj = crf.CRFParams(use_jump=True, dtype=dtype).to(device)   # eps_w0 = -12 -> eps ~ 6e-6
    jmp = crf.predict(pj, [S], device, dtype, chunk=16)[0]["mean_eval"]
    d = np.abs(base - jmp).max()
    ok = d < 0.05          # eps=sigmoid(-12)=6e-6/step は T~400 で累積 ~0.25% → 事後平均が ~0.01ft 動くのは正常
    print(f"  {wid}: max|Δ(base, jump@eps~6e-6)| = {d:.6f} ft  {'OK' if ok else 'FAIL'}")

    with torch.no_grad():
        pj.eps_w0.fill_(-3.0)                                    # eps ~ 0.047 = 明確に効くはず
    jm2 = crf.predict(pj, [S], device, dtype, chunk=16)[0]["mean_eval"]
    d2 = np.abs(base - jm2).max()
    print(f"  {wid}: max|Δ(base, jump@eps=0.047)| = {d2:.4f} ft(★0 でないこと = ジャンプ経路が生きている)")
    ok &= d2 > 0.01
    print(f"  ゲートC: {'PASS' if ok else 'FAIL'}")
    return ok


def gate_D(wells, device, dtype):
    print("\n=== ゲートD: 周辺分布 q の正規化 / NaN ===")
    wid, n = wells[0]
    hw, tw = load(wid)
    S = crf.prep_well(hw, tw, **crf.HMM_CFG)
    ba = crf.build_batch([S], device, dtype)
    par = crf.CRFParams(dtype=dtype).to(device)
    with torch.enable_grad():
        mean, q = crf.posterior_mean(par, ba, chunk=16, create_graph=False)
    s = q.sum(-1)[0, :len(S["dm"])]
    ok = bool(torch.isfinite(q).all()) and float((s - 1).abs().max()) < 1e-6
    print(f"  q.sum(p): min={float(s.min()):.8f} max={float(s.max()):.8f} | NaN={not bool(torch.isfinite(q).all())}"
          f" | mean 有限={bool(torch.isfinite(mean).all())}  {'OK' if ok else 'FAIL'}")
    print(f"  ゲートD: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dtype = torch.float64 if a.device == "cpu" else torch.float32
    torch.set_num_threads(8)

    wells = pick_wells(a.wells)
    print("検証井(wid, eval長 T):", wells)
    res = dict(A=gate_A(wells, a.device, dtype),
               C=gate_C(wells, a.device, dtype),
               D=gate_D(wells, a.device, dtype),
               B=gate_B(wells, a.device, dtype))
    print("\n===== 総合 =====")
    for k in "ABCD":
        print(f"  ゲート{k}: {'PASS' if res[k] else 'FAIL'}")
    sys.exit(0 if all(res.values()) else 1)

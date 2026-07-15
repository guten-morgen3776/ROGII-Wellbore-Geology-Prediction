"""
exp237 — CRF の lambda 学習(standalone-first)。

★ユーザ指示(2026-07-14): 「まず standalone RMSE を出せ。ブレンドはその後」。
  出発点は **HMM 11.0444**(verify_crf.py ゲートA で lambda=lambda_HMM 復元を実証済)。
  この学習が **11.0444 を割れるか** が問い。

損失 = soft-CLL(crf.soft_cll_loss)。★MSE-on-mean は二階微分が要り checkpoint が無効化されて
RSS 9GB(B=2/T=1200)= 実行不能だったため。soft-CLL は一階微分のみでメモリがチャンク幅で頭打ち。
読み出しの sharpening(gamma)は FB を変えない → **学習後に held-out で 1 次元探索**して決める。

段階(README §8):
  Stage1 = 大域スカラのみ(lam, sig_p, sig_r, mom, start_sig, r0_sig, r0_scale)
    → ★学習後の lambda は **既存の hmm2_cuda/hmm2_cpu にそのまま渡せる**(engine 改造不要)ので、
      773 honest CV は exp224 の高速エンジン(32分/773)で測れる。sig_p は学習で 0.07 超へ動くので床に当たらない。
  Stage2 = + 条件付きゲート / Student-t / 断層ジャンプ(engine 拡張が要る = 評価も torch CRF で)

CV = typewell-group 5-fold(exp041 combiner.make_folds(kind="tw"), seed 不使用の決定論)。
  lambda は train fold の井のみで学習 → held-out fold の井を予測 = leak-free。
  ★スコア(採否)は必ず 773 井フル(CLAUDE.md 鉄則)。学習のサブサンプル/T truncate は「学習」にのみ使う。

使い方(Kaggle T4 想定):
  python train_crf.py --fold 0 --stage 1 --steps 300 --batch 24 --tmax 1500 --device cuda
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crf  # noqa: E402


# =====================================================================
# fold(exp041 combiner.make_folds(kind="tw") と同一: group を昇順ソートし rank % 5)
# =====================================================================
def load_folds(root, K=5):
    st = pd.read_csv(f"{root}/EXP/exp019/cache_well_stats.csv")
    col = "typewell_group"
    grp = st.set_index(st.columns[0])[col].to_dict() if col in st.columns else None
    if grp is None:
        raise RuntimeError(f"typewell_group 列が無い: {list(st.columns)}")
    order = sorted(set(grp.values()))
    rank = {g: i for i, g in enumerate(order)}
    return {w: rank[g] % K for w, g in grp.items()}


def all_wids(root):
    return sorted(f.split("/")[-1].split("__")[0]
                  for f in glob.glob(f"{root}/input/train/*__horizontal_well.csv"))


def load_prep(root, wid, cfg, tmax=None):
    hw = pd.read_csv(f"{root}/input/train/{wid}__horizontal_well.csv")
    tw = pd.read_csv(f"{root}/input/train/{wid}__typewell.csv")
    S = crf.prep_well(hw, tw, **cfg)
    if S is None:
        return None
    S["_true"] = hw["TVT"].to_numpy(float)[S["ev_index"]]
    S["_wid"] = wid
    if tmax and len(S["dm"]) > tmax:                     # ★学習のみ(スコアには使わない)
        for k in ["gr", "miss", "xj", "dmd", "dm", "dz", "_true"]:
            S[k] = S[k][:tmax]
        S["ev_index"] = S["ev_index"][:tmax]
    return S


def make_batch(preps, device, dtype):
    ba = crf.build_batch(preps, device, dtype)
    B, T = ba["B"], ba["T"]
    y = torch.zeros((B, T), dtype=dtype, device=device)
    m = torch.zeros((B, T), dtype=dtype, device=device)
    for b, S in enumerate(preps):
        t = len(S["dm"])
        y[b, :t] = torch.as_tensor(S["_true"], dtype=dtype, device=device)
        m[b, :t] = 1.0
    return ba, y, m


STAGE_FLAGS = {
    1: dict(use_tstud=False, use_emgate=False, use_jump=False, use_pull=False,
            use_gamma=False, use_calib=False),
    2: dict(use_tstud=True, use_emgate=True, use_jump=True, use_pull=False,
            use_gamma=False, use_calib=True),
}
# Stage1 で学習させるパラメータ(それ以外は凍結 = HMM 値のまま)
# ★この 6 個は **exp224 の hmm2_gpu/_cuda がそのまま引数で受け取れるノブ** に限定してある。
#   → 学習後の λ を高速 CUDA エンジン(2.487 s/well = 32分/773)にそのまま渡して honest CV を測れる
#     (学習エンジンと評価エンジンを別物にしない)。`r0_scale`(ir のスケール)は engine が受け取れないので Stage1 では凍結。
STAGE1_TRAIN = ["log_lam", "log_sig_p", "log_sig_r", "logit_mom", "log_start_sig", "log_r0_sig"]
STAGE2_TRAIN = STAGE1_TRAIN + ["logit_pi", "log_df", "g_s", "g_m", "logit_wmad", "beta_b",
                               "eps_w0", "eps_w", "log_sig_w"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tmax", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--reg", type=float, default=1e-3)      # lambda_HMM への L2(exp088 防御)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_train", type=int, default=0)       # 0 = fold の全 train 井
    ap.add_argument("--n_val", type=int, default=40)        # held-out の評価に使う井(gamma 探索用)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dtype = torch.float64 if a.device == "cpu" else torch.float32
    dev = a.device
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    folds = load_folds(a.root)
    wids = [w for w in all_wids(a.root) if w in folds]
    tr = [w for w in wids if folds[w] != a.fold]
    va = [w for w in wids if folds[w] == a.fold]
    if a.n_train:
        tr = list(rng.choice(tr, size=min(a.n_train, len(tr)), replace=False))
    print(f"fold {a.fold}: train {len(tr)} 井 / val {len(va)} 井  (stage {a.stage}, device {dev}, {dtype})")

    par = crf.CRFParams(**STAGE_FLAGS[a.stage], dtype=dtype).to(dev)
    train_names = STAGE1_TRAIN if a.stage == 1 else STAGE2_TRAIN
    for n, p in par.named_parameters():
        p.requires_grad_(n in train_names)
    tuned = [p for n, p in par.named_parameters() if p.requires_grad]
    print(f"  学習するパラメータ: {train_names}  (計 {sum(p.numel() for p in tuned)} 個)")

    opt = torch.optim.Adam(tuned, lr=a.lr)
    cache = {}

    def get(wid):
        if wid not in cache:
            cache[wid] = load_prep(a.root, wid, crf.TRAIN_CFG, tmax=a.tmax)
        return cache[wid]

    hist = []
    t_start = time.time()
    for it in range(a.steps):
        sel = rng.choice(tr, size=min(a.batch, len(tr)), replace=False)
        preps = [get(w) for w in sel]
        preps = [S for S in preps if S is not None]
        ba, y, m = make_batch(preps, dev, dtype)
        L = crf.soft_cll_loss(par, ba, y, m, tau=a.tau, chunk=a.chunk)
        obj = L + a.reg * par.l2_to_hmm()
        opt.zero_grad(); obj.backward()
        torch.nn.utils.clip_grad_norm_(tuned, 5.0)
        opt.step()
        hist.append(float(L))
        if it % 10 == 0 or it == a.steps - 1:
            r = par.report()
            el = time.time() - t_start
            print(f"  it{it:4d}  cll={float(L):.5f}  lam={r['lam']:.3f} sig_p={r['sig_p']:.4f} "
                  f"sig_r={r['sig_r']:.5f} mom={r['mom']:.5f} ssig={r['start_sig']:.3f} "
                  f"| {el/60:.1f}min", flush=True)

    out = a.out or f"{HERE}/lambda_fold{a.fold}_stage{a.stage}.json"
    rep = par.report()
    rep["_meta"] = dict(fold=a.fold, stage=a.stage, steps=a.steps, batch=a.batch, tmax=a.tmax,
                        lr=a.lr, tau=a.tau, reg=a.reg, n_train=len(tr),
                        cll_first=hist[0], cll_last=hist[-1], minutes=(time.time() - t_start) / 60)
    json.dump(rep, open(out, "w"), indent=2)
    print(f"\n保存: {out}")
    print(json.dumps(rep["raw"], indent=2))
    print("\n★次: この lambda を hmm2_cuda/hmm2_cpu の引数に渡して **773 井フル honest CV** を測る"
          "(Stage1 は engine 改造不要。lam/sig_p/sig_r/mom/start_sig/r0_sig をそのまま渡せる)。")


if __name__ == "__main__":
    main()

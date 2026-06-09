"""
exp035 step2 — bi-GRU kill-test.

「lin2 stack(honest CV 8.6175)に固定アンカーし、評価ゾーン GR を双方向 GRU で系列融合すると
 *転移する* 上積みが出るか」だけを検定する。

設計:
  * ターゲット = target - lin2_resid,  lin2_resid = a·sel + b·uk  (a,b は fold内 train で no-intercept LS 再fit)
  * 最終予測 = lin2_resid + CAP·tanh(g),  g = 2層 bi-GRU(hidden 48)出力。  → 最悪でも lin2 に戻る
  * GRU 入力は stride で粗視化(target は滑らか, 過学習抑制&高速化), スコアは全点 broadcast で pooled RMSE
  * CV 2系統: typewell-group 5-fold(保守, 本指標)+ well 5-fold(楽観) → gap で 55群暗記を検出
  * Stage B: GR チャネルを well 内シャッフルして再fit → 利得が GR 由来か検定

合否(全て): (1) typewell-OOF ≤ 8.42  (2) |well-OOF − tw-OOF| < 0.10  (3) GR-perm が利得の ≥60% を消す
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = Path(__file__).resolve().parent
FEAT = HERE / "exp035_features.npz"
CH = ["sel_delta", "uk_delta", "sel_seed_std", "md_since",
      "gr_z", "gr_missing", "dgr", "gr_mismatch", "dz_dmd"]
GR_IDX = [4, 5, 6, 7]   # channels destroyed in the GR-permutation ablation
CAP = 6.0


def load_wells(stride, ablate_gr):
    d = np.load(FEAT, allow_pickle=True)
    feats_all = np.stack([d[c].astype(np.float32) for c in CH], 1)  # (M,9)
    target = d["target"].astype(np.float32)
    sel = d["sel_delta"].astype(np.float32)
    uk = d["uk_delta"].astype(np.float32)
    widx = d["well_idx"].astype(np.int64)
    group = d["group"].astype(np.int64)
    md_raw = feats_all[:, 3].copy()
    feats_all[:, 3] = md_raw / 1000.0  # md_since -> kft

    nW = int(widx.max()) + 1
    # widx is non-decreasing & contiguous per well -> block boundaries via searchsorted
    starts = np.searchsorted(widx, np.arange(nW + 1))
    wells = []
    rng = np.random.default_rng(0)
    for w in range(nW):
        sl = np.arange(starts[w], starts[w + 1])
        f = feats_all[sl]              # (T,9) full-res
        tgt = target[sl]; s = sel[sl]; u = uk[sl]
        g = int(group[sl][0])
        if ablate_gr:                 # destroy GR<->position alignment within this well
            perm = rng.permutation(len(sl))
            for ci in GR_IDX:
                f[:, ci] = f[perm, ci]
        # coarse pooling for the GRU input (mean over stride windows)
        T = len(sl)
        nC = (T + stride - 1) // stride
        pad = nC * stride - T
        if pad:
            fp = np.concatenate([f, np.repeat(f[-1:], pad, 0)], 0)
        else:
            fp = f
        f_coarse = fp.reshape(nC, stride, f.shape[1]).mean(1)   # (nC,9)
        wells.append(dict(idx=sl, group=g, well=w, T=T, nC=nC,
                          f_coarse=f_coarse.astype(np.float32),
                          tgt=tgt, sel=s, uk=u))
    return wells, len(target)


class BiGRU(nn.Module):
    def __init__(self, n_in=9, hid=48, layers=2, drop=0.15):
        super().__init__()
        self.gru = nn.GRU(n_in, hid, layers, batch_first=True,
                          bidirectional=True, dropout=drop)
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(hid, 1))

    def forward(self, x, lengths):
        p = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.gru(p)
        o, _ = pad_packed_sequence(o, batch_first=True)
        return CAP * torch.tanh(self.head(o).squeeze(-1))   # (B, Tmax) coarse correction


def fit_lin2(wells, train_w):
    s = np.concatenate([wells[w]["sel"] for w in train_w]).astype(np.float64)
    u = np.concatenate([wells[w]["uk"] for w in train_w]).astype(np.float64)
    y = np.concatenate([wells[w]["tgt"] for w in train_w]).astype(np.float64)
    A = np.stack([s, u], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)   # no-intercept LS
    return float(coef[0]), float(coef[1])


def coarse_corr_target(w, a, b, stride):
    """pooled correction target = mean_window(target - lin2_resid)."""
    c = w["tgt"] - (a * w["sel"] + b * w["uk"])      # full-res correction
    T = w["T"]; nC = w["nC"]
    pad = nC * stride - T
    cp = np.concatenate([c, np.zeros(pad, np.float32)]) if pad else c
    cnt = np.full(nC * stride, 1.0);
    if pad: cnt[T:] = 0.0
    cs = cp.reshape(nC, stride).sum(1)
    cc = cnt.reshape(nC, stride).sum(1)
    return (cs / np.maximum(cc, 1)).astype(np.float32)


def batches(wpos, wells, bs):
    """wpos = list of positional well indices; yield batches sorted long->short."""
    order = sorted(wpos, key=lambda w: -wells[w]["nC"])
    for i in range(0, len(order), bs):
        yield order[i:i + bs]


def train_predict(wells, train_w, val_w, a, b, stride, device,
                  epochs=40, bs=24, lr=1e-3, wd=0.05, patience=6, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    # input normalization from train coarse feats
    allf = np.concatenate([wells[w]["f_coarse"] for w in train_w], 0)
    mu = allf.mean(0); sd = allf.std(0) + 1e-6
    # inner train/val split (well-level) for early stopping — never touches val_w
    rng = np.random.default_rng(seed)
    tw = list(train_w); rng.shuffle(tw)
    n_inner = max(1, int(0.15 * len(tw)))
    inner_val = set(tw[:n_inner]); inner_tr = [w for w in tw if w not in inner_val]
    inner_va = [w for w in tw if w in inner_val]

    model = BiGRU().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    huber = nn.HuberLoss(delta=5.0, reduction="none")

    def make_batch(bw):
        nC = [wells[w]["nC"] for w in bw]
        Tmax = max(nC)
        X = np.zeros((len(bw), Tmax, len(CH)), np.float32)
        Y = np.zeros((len(bw), Tmax), np.float32)
        Mk = np.zeros((len(bw), Tmax), np.float32)
        for k, w in enumerate(bw):
            f = (wells[w]["f_coarse"] - mu) / sd
            ct = coarse_corr_target(wells[w], a, b, stride)
            X[k, :len(f)] = f; Y[k, :len(ct)] = ct; Mk[k, :len(ct)] = 1.0
        return (torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device),
                torch.from_numpy(Mk).to(device), torch.tensor(nC))

    best = (1e9, None); bad = 0
    for ep in range(epochs):
        model.train()
        for bw in batches(inner_tr, wells, bs):
            X, Y, Mk, L = make_batch(bw)
            opt.zero_grad()
            pred = model(X, L)
            loss = (huber(pred, Y) * Mk).sum() / Mk.sum()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        # inner-val pooled (coarse proxy)
        model.eval(); se = 0.0; n = 0
        with torch.no_grad():
            for bw in batches(inner_va, wells, bs):
                X, Y, Mk, L = make_batch(bw)
                pred = model(X, L)
                e = ((pred - Y) ** 2 * Mk)
                se += float(e.sum()); n += int(Mk.sum())
        rmse = (se / max(n, 1)) ** 0.5
        if rmse < best[0] - 1e-4:
            best = (rmse, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best[1] is not None:
        model.load_state_dict(best[1])

    # predict val wells -> full-res correction (broadcast), return per-point final pred
    model.eval()
    out = {}
    with torch.no_grad():
        for bw in batches(list(val_w), wells, bs):
            X, Y, Mk, L = make_batch(bw)
            cc = model(X, L).cpu().numpy()   # (B,Tmax) coarse
            for k, w in enumerate(bw):
                nC = wells[w]["nC"]; T = wells[w]["T"]
                c_coarse = cc[k, :nC]
                c_full = np.repeat(c_coarse, stride)[:T]
                lin2 = a * wells[w]["sel"] + b * wells[w]["uk"]
                out[w] = (lin2 + c_full).astype(np.float64)
    return out


def make_folds(wells, by, k=5, seed=1):
    nW = len(wells)
    if by == "well":
        idx = np.arange(nW); np.random.default_rng(seed).shuffle(idx)
        return [idx[i::k] for i in range(k)]
    else:  # typewell group
        groups = np.array([wells[w]["group"] for w in range(nW)])
        ug = np.unique(groups); np.random.default_rng(seed).shuffle(ug)
        gfold = {g: i % k for i, g in enumerate(ug)}
        folds = [[] for _ in range(k)]
        for w in range(nW):
            folds[gfold[groups[w]]].append(w)
        return [np.array(f) for f in folds]


def run_cv(wells, M, by, stride, device, epochs, seeds=1):
    folds = make_folds(wells, by)
    pred = np.full(M, np.nan)
    lin2_pred = np.full(M, np.nan)
    tgt = np.full(M, np.nan)
    for w in range(len(wells)):
        tgt[wells[w]["idx"]] = wells[w]["tgt"]
    for fi, val in enumerate(folds):
        train = np.array([w for w in range(len(wells)) if w not in set(val.tolist())])
        a, b = fit_lin2(wells, train)
        for w in val:
            lin2_pred[wells[w]["idx"]] = a * wells[w]["sel"] + b * wells[w]["uk"]
        acc = None
        for sd in range(seeds):
            out = train_predict(wells, train, val, a, b, stride, device,
                                 epochs=epochs, seed=sd)
            if acc is None:
                acc = {w: out[w].copy() for w in val}
            else:
                for w in val:
                    acc[w] += out[w]
        for w in val:
            pred[wells[w]["idx"]] = acc[w] / seeds
        print(f"    fold{fi+1}/{len(folds)} done (a={a:.3f} b={b:.3f})", flush=True)
    m = np.isfinite(pred)
    gru = float(np.sqrt(np.mean((pred[m] - tgt[m]) ** 2)))
    lin = float(np.sqrt(np.mean((lin2_pred[m] - tgt[m]) ** 2)))
    return gru, lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", default="both", choices=["A", "both"])
    args = ap.parse_args()
    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[cfg] device={dev} stride={args.stride} epochs={args.epochs} seeds={args.seeds} smoke={args.smoke}")
    t0 = time.time()

    results = {}
    for stage, ablate in ([("A_full", False)] if args.stage == "A" else
                          [("A_full", False), ("B_grperm", True)]):
        wells, M = load_wells(args.stride, ablate_gr=ablate)
        if args.smoke:
            wells = wells[:80]   # M stays full length; unfilled points remain NaN (excluded)
        print(f"\n[{stage}] {len(wells)} wells, M_arr={M:,}, ablate_gr={ablate}")
        tw_gru, tw_lin = run_cv(wells, M, "group", args.stride, dev, args.epochs, args.seeds)
        wl_gru, wl_lin = run_cv(wells, M, "well", args.stride, dev, args.epochs, args.seeds)
        gain = tw_lin - tw_gru
        gap = abs(wl_gru - tw_gru)
        print(f"[{stage}] typewell-OOF: lin2={tw_lin:.4f}  gru={tw_gru:.4f}  gain={gain:+.4f}")
        print(f"[{stage}] well-OOF:     lin2={wl_lin:.4f}  gru={wl_gru:.4f}")
        print(f"[{stage}] gap |well-tw|={gap:.4f}")
        results[stage] = dict(tw_gru=tw_gru, tw_lin=tw_lin, gain=gain, gap=gap,
                              wl_gru=wl_gru, wl_lin=wl_lin)

    print(f"\n===== VERDICT ({(time.time()-t0)/60:.1f} min) =====")
    A = results["A_full"]
    print(f"(1) typewell-OOF {A['tw_gru']:.4f} ≤ 8.42 ?  {'PASS' if A['tw_gru'] <= 8.42 else 'FAIL'}")
    print(f"(2) gap {A['gap']:.4f} < 0.10 ?            {'PASS' if A['gap'] < 0.10 else 'FAIL'}")
    if "B_grperm" in results:
        B = results["B_grperm"]
        frac = (A["gain"] - B["gain"]) / A["gain"] if A["gain"] > 1e-6 else 0.0
        print(f"    GR-perm gain={B['gain']:+.4f} (full gain={A['gain']:+.4f}) -> GR explains {frac*100:.0f}%")
        print(f"(3) GR explains ≥60% of gain ?        {'PASS' if frac >= 0.60 else 'FAIL'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
exp049 v1a — bi-encoder + column-InfoNCE OVERFIT SANITY (sharpened gate).

idea.md's core change vs CNN-SDF: replace the 2D-coupled SDF U-Net with a FACTORIZED
bi-encoder — f(i) from typewell-GR only, g(j) from horizontal-GR only — and a cost
volume C(i,j) = -<f(i),g(j)>/tau. The exp049 probe (README §9) proved this factorization
PRESERVES type-C aliasing by construction (the tie is bilinear in the typewell-side gap),
which is the whole point: don't commit, defer to the Step-6 spatial prior.

This script is the v1a GATE: can the factorized formulation + column-InfoNCE + the SAME
leak-free Viterbi decode (exp046/exp045 infer) FIT a tiny train set? We reuse exp046's
exact harness (data plumbing, persistence floor, true-SDF oracle floor, Viterbi recovery)
so the bi-encoder is DIRECTLY comparable to the CNN-SDF overfit (exp046: oracle 0.66 /
SDF train ~0.71). Only the model + loss change.

Branches (sharpened gate):
  (1) InfoNCE -> low AND train-RMSE -> ~oracle floor (<< persistence, << SDF val ~15)
      => factorized formulation is SOUND; giving up joint coupling does NOT destroy
         fit capacity. Per-column hit-rate climbs far above the probe's raw ~3%.
         => proceed to v1b honest 773-CV OOF.
  (2) InfoNCE -> low BUT train-RMSE stuck high
      => the factorization cannot memorize even a tiny set (bi-encoder capacity limit).
         The point-accuracy cost of abandoning the 2D CNN is large => weakens the bet.
  (3) InfoNCE won't drop => plumbing/capacity bug.

Run:  EXP/exp042/.venv/bin/python EXP/exp049/biencoder_overfit.py --n_wells 4 --epochs 400
"""
import os, sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# --- wire in exp045/_build (config/dataset/infer) + exp046 helpers ---
BUILD = Path(__file__).resolve().parent.parent / "exp045" / "_build"
sys.path.insert(0, str(BUILD))
from config import Config                                       # noqa: E402
from dataset import WellboreSDFDataset                          # noqa: E402
from infer import viterbi_decode_future, map_h_to_original     # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LOCAL_TRAIN = REPO / "input" / "train"
OUT = Path(__file__).resolve().parent / "out_v1a"
OUT.mkdir(exist_ok=True)


# ════════════════════════════════════════════════════════════════════════
# bi-encoder model  (FACTORIZED: f sees typewell only, g sees horizontal only)
# ════════════════════════════════════════════════════════════════════════
class Branch1D(nn.Module):
    """1D dilated-conv encoder over ONE branch's own axis. Within-branch context only
    (RF ~31). This is SAFE for aliasing preservation (README §0): it never sees the
    other axis, so it cannot break the i*<->i' tie; it only sharpens type-B."""
    def __init__(self, D=64, ch=96, kernel=3, dilations=(1, 2, 4, 8)):
        super().__init__()
        layers = []
        c_in = 1
        for d in dilations:
            layers += [nn.Conv1d(c_in, ch, kernel, padding=d * (kernel - 1) // 2,
                                 dilation=d), nn.GELU()]
            c_in = ch
        self.body = nn.Sequential(*layers)
        self.proj = nn.Conv1d(ch, D, 1)

    def forward(self, x):                       # x: (B, N) GR
        h = x.unsqueeze(1)                      # (B,1,N)
        h = self.body(h)                        # (B,ch,N)
        h = self.proj(h)                        # (B,D,N)
        h = h.transpose(1, 2)                   # (B,N,D)
        h = F.normalize(h, dim=-1)              # cosine
        return h


class BiEncoder(nn.Module):
    def __init__(self, D=64, ch=96, tau=0.1):
        super().__init__()
        self.f = Branch1D(D, ch)   # typewell branch
        self.g = Branch1D(D, ch)   # horizontal branch
        self.tau = tau
        self.label_sigma = 2.0

    @staticmethod
    def _znorm(gr, mask):
        """per-sample z-score over valid entries."""
        m = mask > 0.5
        cnt = m.sum(1, keepdim=True).clamp_min(1.0)
        mu = (gr * m).sum(1, keepdim=True) / cnt
        var = (((gr - mu) ** 2) * m).sum(1, keepdim=True) / cnt
        return (gr - mu) / var.clamp_min(1e-6).sqrt()

    def cost_and_loss(self, batch, device):
        t_gr = batch["t_gr"].to(device).float()        # (B,T)
        h_gr = batch["h_gr"].to(device).float()        # (B,H)
        t_mask = batch["t_mask"].to(device).float()    # (B,T)
        h_mask = batch["h_mask"].to(device).float()    # (B,H)
        matched_idx = batch["matched_idx"].to(device)  # (B,H) int64
        matched_mask = batch["matched_mask"].to(device).float()  # (B,H)

        f = self.f(self._znorm(t_gr, t_mask))           # (B,T,D)
        g = self.g(self._znorm(h_gr, h_mask))           # (B,H,D)
        sim = torch.einsum("btd,bhd->bth", f, g) / self.tau   # (B,T,H)

        B, T, H = sim.shape
        row_valid = (t_mask > 0.5)                      # (B,T)
        NEG = -1.0e4
        logits = sim.masked_fill(~row_valid[:, :, None], NEG)
        logp = F.log_softmax(logits, dim=1)             # over rows i

        rows = torch.arange(T, device=device).float()
        center = matched_idx.clamp(0, T - 1).float()    # (B,H)
        d2 = (rows[None, :, None] - center[:, None, :]) ** 2     # (B,T,H)
        q = torch.exp(-d2 / (2 * self.label_sigma ** 2))
        q = q.masked_fill(~row_valid[:, :, None], 0.0)
        q = q / q.sum(1, keepdim=True).clamp_min(1e-8)
        ce = -(q * logp).sum(1)                          # (B,H)
        loss = (ce * matched_mask).sum() / matched_mask.sum().clamp_min(1.0)

        # cost volume for decode: per-column NLL, lower=better, >=0
        cost = -logp                                     # (B,T,H)
        return cost.detach(), loss, logits.detach()


# ════════════════════════════════════════════════════════════════════════
# helpers (copied from exp046/overfit.py; recover_one takes a cost source)
# ════════════════════════════════════════════════════════════════════════
def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def select_wells(train_dir, n, min_eval=200):
    import pandas as pd
    files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    chosen = []
    for f in files:
        name = f.name.split("__")[0]
        tw = f.parent / f"{name}{Config.TYPEWELL_SUFFIX}"
        if not tw.exists():
            continue
        try:
            import pandas as pd
            df = pd.read_csv(f)
        except Exception:
            continue
        if "TVT" not in df.columns or df["TVT"].notna().sum() == 0:
            continue
        if "TVT_input" not in df.columns or df["TVT_input"].notna().sum() == 0:
            continue
        ps = int(np.flatnonzero(df["TVT_input"].notna().values)[-1])
        o_len = len(df)
        if (o_len - 1 - ps) >= min_eval:
            chosen.append((name, f, o_len - 1 - ps))
        if len(chosen) >= n:
            break
    return chosen


def collate(samples):
    out = {}
    for k in samples[0].keys():
        v0 = samples[0][k]
        if torch.is_tensor(v0):
            out[k] = torch.stack([s[k] for s in samples], dim=0)
        else:
            out[k] = [s[k] for s in samples]
    return out


def recover_one(cost_b, batch, b, transition_penalty):
    """Viterbi-recover trajectory from a (T,H) COST source (lower=better) on eval zone.
    Returns (SE, n_points)."""
    path = viterbi_decode_future(cost_b.astype(np.float32),
                                 anchor_t_idx=int(batch["anchor_t_idx"][b]),
                                 H_H=Config.H_H, transition_penalty=transition_penalty)
    t_seg_tvt = batch["t_seg_tvt"][b].numpy()
    h_seg_tvt = batch["h_seg_tvt"][b].numpy()
    pred_tvt_H = t_seg_tvt[path].copy()
    pred_tvt_H[:Config.H_H] = h_seg_tvt[:Config.H_H]
    o_len = int(batch["orig_len"][b]); ps = int(batch["h_ps"][b])
    pred_res = map_h_to_original(pred_tvt_H, o_len, ps, Config.H_S, Config.H_H, Config.H_F)
    true = batch["orig_tvt"][b].numpy()[:o_len]
    if ps >= o_len - 1:
        return 0.0, 0
    ep, et = pred_res[ps + 1:], true[ps + 1:]
    return float(np.sum((ep - et) ** 2)), len(et)


def persistence_rmse(batch):
    se, n = 0.0, 0
    for b in range(len(batch["id"])):
        o_len = int(batch["orig_len"][b]); ps = int(batch["h_ps"][b])
        true = batch["orig_tvt"][b].numpy()[:o_len]
        if ps >= o_len - 1:
            continue
        et = true[ps + 1:]
        se += float(np.sum((true[ps] - et) ** 2)); n += len(et)
    return float(np.sqrt(se / n)) if n else 0.0


def oracle_rmse(batch, transition_penalty=0.10):
    """true-SDF -> SAME Viterbi recovery = pipeline/resolution floor (exp046: ~0.66)."""
    se, n = 0.0, 0
    sdf_true = batch["sdf"].squeeze(1).numpy()  # (B,T,H)
    for b in range(len(batch["id"])):
        s, c = recover_one(np.abs(sdf_true[b]), batch, b, transition_penalty)
        se += s; n += c
    return float(np.sqrt(se / n)) if n else 0.0


def col_hit_rate(cost, batch, device, band=2):
    """Fraction of FUTURE columns (with a close GT match) whose per-column argmin row
    lands within +/-band rows of matched_idx. The sharpened gate metric (probe raw ~3%)."""
    hit, tot = 0, 0
    matched_idx = batch["matched_idx"].numpy()
    matched_mask = batch["matched_mask"].numpy()
    for b in range(len(batch["id"])):
        cb = cost[b]                         # (T,H)
        argrow = cb.argmin(0)                # (H,)
        H = cb.shape[1]
        for j in range(Config.H_H, H):
            if matched_mask[b, j] > 0.5:
                tot += 1
                if abs(int(argrow[j]) - int(matched_idx[b, j])) <= band:
                    hit += 1
    return (hit / tot) if tot else float("nan"), tot


@torch.no_grad()
def model_rmse_and_hit(model, batch, device, tps=(0.02, 0.05, 0.10, 0.2, 0.5)):
    model.eval()
    cost, _, _ = model.cost_and_loss(batch, device)
    cost = cost.float().cpu().numpy()       # (B,T,H)
    # sweep transition_penalty, return best pooled RMSE (overfit capacity test)
    best = (np.inf, None)
    for tp in tps:
        se, n = 0.0, 0
        for b in range(len(batch["id"])):
            s, c = recover_one(cost[b], batch, b, tp)
            se += s; n += c
        rmse = float(np.sqrt(se / n)) if n else float("nan")
        if rmse < best[0]:
            best = (rmse, tp)
    hit, ntot = col_hit_rate(cost, batch, device)
    return best[0], best[1], hit, ntot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_wells", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_eval", type=int, default=200)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.1)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = pick_device()
    print(f"device = {device}", flush=True)

    chosen = select_wells(LOCAL_TRAIN, args.n_wells, min_eval=args.min_eval)
    print(f"selected {len(chosen)} wells (name, eval_len):")
    for nm, _, el in chosen:
        print(f"  {nm}  eval_len={el}")
    files = [f for _, f, _ in chosen]

    ds = WellboreSDFDataset(well_files=files, is_train=False)
    batch = collate([ds[i] for i in range(len(ds))])

    persist = persistence_rmse(batch)
    oracle = oracle_rmse(batch)
    print(f"\nReference floors on these wells:")
    print(f"  persistence RMSE      = {persist:.2f} ft")
    print(f"  true-SDF oracle RMSE  = {oracle:.2f} ft   (pipeline/resolution floor, decode-identical)\n", flush=True)

    model = BiEncoder(D=args.D, tau=args.tau).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"bi-encoder params = {n_params/1e6:.3f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {"persistence": persist, "oracle": oracle, "n_params": n_params,
            "wells": [nm for nm, _, _ in chosen], "epoch": [], "loss": [],
            "train_rmse": [], "best_tp": [], "hit_rate": [], "lr": []}

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        _, loss, _ = model.cost_and_loss(batch, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        do_eval = (ep % args.eval_every == 0) or (ep == 1) or (ep == args.epochs)
        if do_eval:
            rmse, tp, hit, ntot = model_rmse_and_hit(model, batch, device)
            el = time.time() - t0
            hist["epoch"].append(ep); hist["loss"].append(float(loss.item()))
            hist["train_rmse"].append(rmse); hist["best_tp"].append(tp)
            hist["hit_rate"].append(hit); hist["lr"].append(float(opt.param_groups[0]["lr"]))
            print(f"ep {ep:4d} | InfoNCE {loss.item():.4f} | train-RMSE {rmse:6.2f} ft (tp={tp}) "
                  f"| hit@2 {hit*100:5.1f}% | (persist {persist:.2f} / oracle {oracle:.2f}) | {el:5.1f}s",
                  flush=True)
        else:
            hist["epoch"].append(ep); hist["loss"].append(float(loss.item()))
            hist["train_rmse"].append(None); hist["best_tp"].append(None)
            hist["hit_rate"].append(None); hist["lr"].append(float(opt.param_groups[0]["lr"]))

    json.dump(hist, open(OUT / "history.json", "w"), indent=2)

    # --- plot ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        try:
            import japanize_matplotlib  # noqa
        except Exception:
            pass
        ev = [(e, r, h) for e, r, h in zip(hist["epoch"], hist["train_rmse"], hist["hit_rate"])
              if r is not None]
        ee, er, eh = zip(*ev)
        fig, ax1 = plt.subplots(figsize=(9.5, 5.5))
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("InfoNCE loss (train)", color="tab:blue")
        ax1.plot(hist["epoch"], hist["loss"], color="tab:blue", lw=1.4, label="InfoNCE (train)")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.set_yscale("log")
        ax2 = ax1.twinx()
        ax2.set_ylabel("RMSE [ft]", color="tab:red")
        ax2.plot(ee, er, "o-", color="tab:red", lw=1.8, ms=4, label="train RMSE (honest 1ft Viterbi)")
        ax2.axhline(persist, ls="--", color="gray", label=f"persistence {persist:.1f}")
        ax2.axhline(oracle, ls=":", color="green", lw=2, label=f"true-SDF oracle {oracle:.2f}")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        l1, lab1 = ax1.get_legend_handles_labels()
        l2, lab2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, lab1 + lab2, loc="upper right", fontsize=8)
        plt.title(f"exp049 v1a — bi-encoder + InfoNCE overfit ({len(chosen)} wells)\n"
                  "does the factorized formulation FIT? (vs SDF oracle floor)")
        fig.tight_layout()
        fig.savefig(OUT / "biencoder_overfit_curve.png", dpi=130)
        print(f"\nsaved plot -> {OUT/'biencoder_overfit_curve.png'}", flush=True)
    except Exception as e:
        print(f"[plot skipped] {e}", flush=True)

    # --- verdict ---
    fr = [r for r in hist["train_rmse"] if r is not None][-1]
    fh = [h for h in hist["hit_rate"] if h is not None][-1]
    fl = hist["loss"][-1]
    print("\n" + "=" * 64)
    print(f"FINAL: InfoNCE {fl:.4f} | train-RMSE {fr:.2f} ft | hit@2 {fh*100:.1f}%")
    print(f"       persistence {persist:.2f} | oracle floor {oracle:.2f}")
    near_oracle = fr <= oracle + 0.15 * max(1.0, persist - oracle)
    stuck = fr >= persist - 0.15 * max(1.0, persist - oracle)
    if fl > 0.2 and fr > oracle + 2.0:
        print("VERDICT: (3?) InfoNCE did not collapse -> check capacity/plumbing/epochs/tau.")
    elif near_oracle:
        print("VERDICT: (1) train-RMSE reached the oracle floor -> FACTORIZED FORMULATION SOUND. "
              "Giving up joint coupling did NOT destroy fit capacity on train. -> proceed to v1b honest CV.")
    elif stuck:
        print("VERDICT: (2) InfoNCE fell but RMSE stuck near persistence -> factorization cannot "
              "memorize even a tiny set => large point-accuracy cost (weakens the bet).")
    else:
        print("VERDICT: partial -> RMSE between oracle and persistence. See curve; report the gap.")
    print("=" * 64, flush=True)


if __name__ == "__main__":
    main()

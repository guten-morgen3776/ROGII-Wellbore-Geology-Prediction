#!/usr/bin/env python
"""
exp046 — CNN-SDF overfit sanity test.

Train the current GeoSteerNet + current hybrid loss on a few wells only
(no augmentation, no early stop), and watch:
  - train SDF-loss            (does the chosen objective minimize?)
  - train honest-1ft RMSE     (does the TASK metric follow? recovered via the same Viterbi)
against two reference floors on the SAME wells:
  - persistence RMSE          (do-nothing baseline)
  - true-SDF oracle RMSE      (true SDF -> same Viterbi recovery = pipeline/resolution floor)

Branches:
  (1) SDF-loss->~0 AND RMSE -> oracle floor    => formulation sound (gap is generalization/aliasing)
  (2) SDF-loss->~0 BUT RMSE stuck @ persistence => "shadow regression" => ranking loss needed
  (3) SDF-loss won't drop                       => capacity/plumbing bug
"""
import os, sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch

# --- wire in exp045/_build (config/model/dataset/infer) ---
BUILD = Path(__file__).resolve().parent.parent / "exp045" / "_build"
sys.path.insert(0, str(BUILD))
from config import Config                              # noqa: E402
from dataset import WellboreSDFDataset                 # noqa: E402
from model import GeoSteerNet, do_masked_hybrid_loss   # noqa: E402
from infer import viterbi_decode_future, map_h_to_original  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LOCAL_TRAIN = REPO / "input" / "train"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def select_wells(train_dir, n, min_eval=200):
    """Deterministically pick n wells with a substantial eval zone + valid typewell/TVT."""
    import pandas as pd
    files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    chosen = []
    for f in files:
        name = f.name.split("__")[0]
        tw = f.parent / f"{name}{Config.TYPEWELL_SUFFIX}"
        if not tw.exists():
            continue
        try:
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


def recover_one(sdf_b, batch, b):
    """Viterbi-recover trajectory from a (T,H) sdf cost source -> pooled (SE, n_points) on eval zone."""
    cost = np.abs(sdf_b)
    path = viterbi_decode_future(cost, anchor_t_idx=int(batch["anchor_t_idx"][b]),
                                 H_H=Config.H_H, transition_penalty=0.10)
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


def oracle_rmse(batch):
    """True-SDF -> same Viterbi recovery = pipeline/resolution floor."""
    se, n = 0.0, 0
    sdf_true = batch["sdf"].squeeze(1).numpy()  # (B,T,H)
    for b in range(len(batch["id"])):
        s, c = recover_one(sdf_true[b], batch, b)
        se += s; n += c
    return float(np.sqrt(se / n)) if n else 0.0


@torch.no_grad()
def model_rmse(model, batch, device):
    model.eval()
    out = model(batch)
    sdf = out["sdf"].squeeze(1).float().cpu().numpy()  # (B,T,H)
    se, n = 0.0, 0
    for b in range(len(batch["id"])):
        s, c = recover_one(sdf[b], batch, b)
        se += s; n += c
    return float(np.sqrt(se / n)) if n else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_wells", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_eval", type=int, default=200)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = pick_device()
    print(f"device = {device}")

    chosen = select_wells(LOCAL_TRAIN, args.n_wells, min_eval=args.min_eval)
    print(f"selected {len(chosen)} wells (name, eval_len):")
    for nm, _, el in chosen:
        print(f"  {nm}  eval_len={el}")
    files = [f for _, f, _ in chosen]

    # build ONE fixed batch (no aug), reuse every epoch
    ds = WellboreSDFDataset(well_files=files, is_train=False)
    batch = collate([ds[i] for i in range(len(ds))])

    persist = persistence_rmse(batch)
    oracle = oracle_rmse(batch)
    print(f"\nReference floors on these wells:")
    print(f"  persistence RMSE   = {persist:.2f} ft")
    print(f"  true-SDF oracle RMSE = {oracle:.2f} ft   (pipeline/resolution floor)\n")

    model = GeoSteerNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params = {n_params/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {"persistence": persist, "oracle": oracle, "n_params": n_params,
            "wells": [nm for nm, _, _ in chosen], "epoch": [], "sdf_loss": [],
            "train_rmse": [], "lr": []}

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(batch)
        loss = out["sdf_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        do_eval = (ep % args.eval_every == 0) or (ep == 1) or (ep == args.epochs)
        rmse = model_rmse(model, batch, device) if do_eval else None
        hist["epoch"].append(ep); hist["sdf_loss"].append(float(loss.item()))
        hist["train_rmse"].append(rmse); hist["lr"].append(float(opt.param_groups[0]["lr"]))
        if do_eval:
            el = time.time() - t0
            print(f"ep {ep:3d} | SDF-loss {loss.item():.4f} | train-RMSE {rmse:6.2f} ft "
                  f"| (persist {persist:.2f} / oracle {oracle:.2f}) | {el:5.1f}s")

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
        ev = [(e, r) for e, r in zip(hist["epoch"], hist["train_rmse"]) if r is not None]
        ee, er = zip(*ev)
        fig, ax1 = plt.subplots(figsize=(9, 5.5))
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("train SDF-loss", color="tab:blue")
        ax1.plot(hist["epoch"], hist["sdf_loss"], color="tab:blue", lw=1.5, label="SDF-loss (train)")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.set_yscale("log")
        ax2 = ax1.twinx()
        ax2.set_ylabel("RMSE [ft]", color="tab:red")
        ax2.plot(ee, er, "o-", color="tab:red", lw=1.8, ms=4, label="train RMSE (honest 1ft)")
        ax2.axhline(persist, ls="--", color="gray", label=f"persistence {persist:.1f}")
        ax2.axhline(oracle, ls=":", color="green", lw=2, label=f"true-SDF oracle {oracle:.1f}")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        lines1, lab1 = ax1.get_legend_handles_labels()
        lines2, lab2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=9)
        plt.title(f"exp046 overfit test ({len(chosen)} wells) — does the task metric follow the loss?")
        fig.tight_layout()
        fig.savefig(OUT / "overfit_curve.png", dpi=130)
        print(f"\nsaved plot -> {OUT/'overfit_curve.png'}")
    except Exception as e:
        print(f"[plot skipped] {e}")

    # --- verdict ---
    final_rmse = er[-1]
    final_loss = hist["sdf_loss"][-1]
    print("\n" + "=" * 60)
    print(f"FINAL: SDF-loss {final_loss:.4f} | train-RMSE {final_rmse:.2f} ft")
    print(f"       persistence {persist:.2f} | oracle floor {oracle:.2f}")
    near_oracle = final_rmse <= oracle + 0.15 * max(1.0, persist - oracle)
    stuck = final_rmse >= persist - 0.15 * max(1.0, persist - oracle)
    if final_loss > 0.05 and final_rmse > oracle + 1.0:
        print("VERDICT: (3?) SDF-loss did not collapse -> check capacity/plumbing/epochs.")
    elif near_oracle:
        print("VERDICT: (1) RMSE reached the oracle floor -> formulation SOUND. "
              "The persistence-floor *generalization* is a wall/data issue, not a loss-design bug.")
    elif stuck:
        print("VERDICT: (2) SDF-loss fell but RMSE stuck near persistence -> SHADOW REGRESSION. "
              "Objective<->metric decoupled even on train => ranking loss (exp045 §3-A) is motivated.")
    else:
        print("VERDICT: partial -> RMSE between persistence and oracle. See curve; "
              "loss drives the metric only partway (inefficient surrogate).")
    print("=" * 60)


if __name__ == "__main__":
    main()

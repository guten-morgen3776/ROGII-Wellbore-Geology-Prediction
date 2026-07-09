"""
exp204: 保存済み fold checkpoint から per-point honest OOF を書き出し、PF(exp201 base)との
誤差相関を測る。standalone は弱くても PF と decorrelated なら blend 価値がある(writeup WARP は
corr 0.52 で LB 主役)。→ この純GR WARP アームが PF とどれだけ非相関かを定量。

  ../exp008/.venv/bin/python dump_oof_and_corr.py --tag tw
"""
import sys, argparse
from pathlib import Path
import numpy as np
import torch
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from warp_model import WARP_U2Net  # noqa
from train_warp import compute_norm, predict_well, DEVICE  # noqa

EXP201 = HERE.parent / "exp201" / "blend_cache.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tw")  # tw / notw
    args = ap.parse_args()
    use_tw = (args.tag == "tw")

    wells = joblib.load(HERE / "gr_features_cache.pkl")
    by_wid = {w["wid"]: w for w in wells}

    # 各 fold の norm は「その fold の train 井」で再計算(train_warp と同一手順)
    oof = {}
    for f in range(5):
        ckpt = HERE / f"warp_{args.tag}_fold{f}.pt"
        if not ckpt.exists():
            print(f"[skip] {ckpt} 無し"); continue
        tr = [w for w in wells if w["fold"] != f]
        va = [w for w in wells if w["fold"] == f]
        norm = compute_norm(tr)
        model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                           use_typewell=use_tw).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        for w in va:
            oof[w["wid"]] = predict_well(model, w, norm, DEVICE)

    # 保存(exp140 順)
    wid_order = [w["wid"] for w in wells]
    preds = np.concatenate([oof[w] for w in wid_order])
    true = np.concatenate([by_wid[w]["target_tvt"] for w in wid_order])
    ns = np.array([by_wid[w]["n_eval"] for w in wid_order])
    np.savez_compressed(HERE / f"oof_preds_{args.tag}.npz",
                        wid=np.array(wid_order), n=ns, pred=preds, true=true)
    pooled = float(np.sqrt(np.mean((true - preds) ** 2)))
    print(f"[exp204 {args.tag}] per-point OOF pooled TVT RMSE = {pooled:.4f}")

    # PF(exp201 base) との誤差相関
    d = np.load(EXP201, allow_pickle=True)
    pf_wid = list(d["wid"]); pf_base = d["base"]; pf_bounds = d["bounds"]; pf_true = d["true"]
    # exp201 と exp204 で well 集合/順序が一致するはず(共に exp140 順の 773)
    if list(pf_wid) == wid_order:
        err_warp = preds - true
        err_pf = pf_base - pf_true
        assert len(err_warp) == len(err_pf)
        corr = float(np.corrcoef(err_warp, err_pf)[0, 1])
        pf_pooled = float(np.sqrt(np.mean(err_pf ** 2)))
        print(f"[corr] PF pooled={pf_pooled:.4f} | WARP↔PF 誤差相関 = {corr:.4f} "
              f"(writeup WARP↔pipeline=0.52。低いほど blend 価値)")
        # 簡易 blend 掃引(WARP は弱いので PF 主体)
        best = (1.0, pf_pooled)
        for wb in np.arange(0.5, 1.001, 0.05):
            bl = wb * pf_base + (1 - wb) * preds
            r = float(np.sqrt(np.mean((bl - true) ** 2)))
            if r < best[1]:
                best = (round(float(wb), 2), r)
        print(f"[blend] PF×WARP 最良: w_pf={best[0]} pooled={best[1]:.4f} (PF単体 {pf_pooled:.4f}, Δ={best[1]-pf_pooled:+.4f})")
    else:
        print("[corr] well 順が exp201 と不一致のためスキップ")


if __name__ == "__main__":
    main()

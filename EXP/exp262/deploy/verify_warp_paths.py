"""
exp262: WARP e207/e229 両 deploy 経路の確定・検証。
- e207: deploy_warp.load_bundle(warp_raw_bundle.pt) → predict_ensemble(5 fold 平均)
- e229: nested bundle {seed_root:{fold:{"raw":state,"norm":{...}}}} を flatten して
        全 seed×fold(=S×5=15 model)平均で予測(deploy ensemble)。
pseudo_root/test(TVT_input NaN=eval)で予測し、train csv の TVT を正解に RMSE を出す。
"""
import sys, os, glob, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp207")
import deploy_warp as dw

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp262/artifacts/pseudo_root"
E207 = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp207/warp_raw_bundle.pt"
E229 = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp229/idea5/results-5/warp_multiseed_bundle.pt"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)


def inspect_bundle(path, label):
    b = torch.load(path, map_location="cpu", weights_only=False)
    print(f"\n=== {label} : {path} ===")
    print("top-level type:", type(b).__name__, "| keys:", list(b.keys())[:8])
    k0 = sorted(b.keys())[0]
    v0 = b[k0]
    print(f"  b[{k0!r}] type:", type(v0).__name__, "keys:", list(v0.keys()) if isinstance(v0, dict) else "N/A")
    # drill one more level if nested
    if isinstance(v0, dict):
        sub0 = list(v0.keys())[0]
        vs = v0[sub0]
        if isinstance(vs, dict):
            print(f"    b[{k0!r}][{sub0!r}] keys:", list(vs.keys()))
    return b


def load_bundle_e229(path, device):
    """nested {seed_root:{fold:{"raw":state,"norm":{fmean,fstd,tmean,tstd}}}} を
    (model, fmean, fstd, tmean, tstd) の flat list(S×5)に変換。"""
    bundle = torch.load(path, map_location=device, weights_only=False)
    models = []
    for sr in sorted(bundle.keys()):
        for f in sorted(bundle[sr].keys()):
            b = bundle[sr][f]
            m = dw.WARP_U2Net(in_ch=15, use_typewell=True).to(device)
            m.load_state_dict(b["raw"]); m.eval()
            nrm = b["norm"]
            models.append((m, nrm["fmean"], nrm["fstd"], nrm["tmean"], nrm["tstd"]))
    return models


def run(models, wids, label):
    sse = 0.0; n = 0; per = []
    for wid in wids:
        hw = pd.read_csv(f"{ROOT}/test/{wid}__horizontal_well.csv")
        tw = pd.read_csv(f"{ROOT}/test/{wid}__typewell.csv")
        S = dw.build_gr_features_one(hw, tw)
        if S is None:
            continue
        pred = dw.predict_ensemble(models, S, device)  # len n_eval, TVT
        gt = pd.read_csv(f"{ROOT}/train/{wid}__horizontal_well.csv")
        # eval zone rows = ev_index (positional index into hw); align to gt by same index
        y = gt["TVT"].to_numpy()[S["ev_index"]]
        m = ~np.isnan(y)
        e = pred[m] - y[m]
        sse += float((e ** 2).sum()); n += int(m.sum())
        per.append((wid, float(np.sqrt((e ** 2).mean()))))
    rmse = np.sqrt(sse / n)
    print(f"\n[{label}] pooled RMSE = {rmse:.4f}  over {len(per)} wells / {n} eval pts")
    return rmse, per


if __name__ == "__main__":
    inspect_bundle(E207, "e207 warp_raw_bundle")
    inspect_bundle(E229, "e229 warp_multiseed_bundle")

    # try load e229 with e207's loader (expect failure)
    print("\n--- try deploy_warp.load_bundle on e229 (expect mismatch) ---")
    try:
        m = dw.load_bundle(E229, device)
        print("  loaded?? n_models =", len(m))
    except Exception as ex:
        print("  FAILED as expected:", type(ex).__name__, str(ex)[:200])

    wids = sorted({os.path.basename(p).split("__")[0]
                   for p in glob.glob(f"{ROOT}/test/*__horizontal_well.csv")})
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    wids = wids[:N]
    print(f"\nusing {len(wids)} wells")

    t = time.time()
    m207 = dw.load_bundle(E207, device)
    print(f"e207 n_models={len(m207)}")
    r207 = run(m207, wids, "e207")

    m229 = load_bundle_e229(E229, device)
    print(f"e229 n_models(flat S×fold)={len(m229)}")
    r229 = run(m229, wids, "e229")
    print(f"\nelapsed {time.time()-t:.1f}s")

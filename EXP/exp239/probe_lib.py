"""
exp239 共有基盤: 学習済み raw WARP(exp207/228, standalone honest OOF 11.3089)を
そのまま解剖するための忠実ローダ + forward ラッパ。

方針(★重要):
- exp204/train_warp.py の compute_norm / predict_well / pooled_rmse を **import して流用**
  = 学習時と bit 一致の正規化・forward を保証(独自再実装しない)。
- honest 規律: 各井は「その井が hold-out だった fold の重み + その fold の train 統計 norm」で評価。
- device は既定 CPU(決定論・MPS マルチプロセス競合回避)。--mps で切替可。
- forward ラッパは RAW 特徴配列 + norm を受ける → プローブが RAW を摂動してから正規化できる。
- 増分 inc は delta(=cumsum後)から厳密復元: inc[0]=delta[0], inc[s]=delta[s]-delta[s-1]。

チャネル定義(build_gr_features.py 実測):
  GR  0:hgr 1:gr_d1 2:gr_d2 3:gr_env 4:gr_sm5 5:gr_sm15 6:gr_lstd
  GEO 7:z_rel 8:dzdmd 9:dxdmd 10:dydmd 11:md_since 12:frac 13:dxy 14:azimuth
  typewell tokens (T=192,2): 0:tw_gr  1:tw_tvt_rel(=tgrid-last_tvt)
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
import joblib

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXP204 = EXP / "exp204"
sys.path.insert(0, str(EXP204))
from warp_model import WARP_U2Net                      # noqa: E402
from train_warp import compute_norm, predict_well, pooled_rmse  # noqa: E402

CACHE = EXP204 / "gr_features_cache.pkl"
DEFAULT_WEIGHTS = EXP / "exp207"                       # warp_raw_fold{f}.pt

GR_CH   = list(range(0, 7))
GEO_CH  = list(range(7, 15))
CH_NAMES = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
            "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
TW_NAMES = ["tw_gr", "tw_tvt_rel"]


def setup_jp_font():
    """全プローブ共通の日本語フォント設定(japanize-matplotlib, py3.11 venv で動作確認済)。"""
    import matplotlib
    matplotlib.use("Agg")
    import japanize_matplotlib  # noqa: F401
    import matplotlib.pyplot as plt
    plt.rcParams["figure.dpi"] = 120
    return plt


def get_device(use_mps=False):
    if use_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_wells():
    wells = joblib.load(CACHE)
    assert "fold" in wells[0], "cache に fold が無い"
    return wells


def load_fold_assets(wells, weights_dir=DEFAULT_WEIGHTS, device=None):
    """各 fold の {model, norm} を返す。norm はその fold の train(4fold)統計。"""
    device = device or get_device()
    weights_dir = Path(weights_dir)
    in_ch = wells[0]["features"].shape[1]
    tw_T = wells[0]["tw_tokens"].shape[0]
    assets = {}
    for f in range(5):
        tr = [w for w in wells if w["fold"] != f]
        norm = compute_norm(tr)
        model = WARP_U2Net(in_ch=in_ch, tw_T=tw_T, use_typewell=True).to(device)
        state = torch.load(weights_dir / f"warp_raw_fold{f}.pt", map_location=device)
        model.load_state_dict(state)
        model.eval()
        assets[f] = dict(model=model, norm=norm)
    return assets


def honest_oof(wells, assets, device=None):
    """honest OOF TVT 予測 dict と pooled RMSE。11.3089 の検算に使う。"""
    device = device or get_device()
    preds = {}
    for w in wells:
        a = assets[w["fold"]]
        preds[w["wid"]] = predict_well(a["model"], w, a["norm"], device)
    cv = pooled_rmse(wells, preds)
    return preds, cv


def flat_cv(wells):
    return pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32)
                               for w in wells})


# ---- forward ラッパ(RAW 入力を受ける。プローブが摂動→正規化を制御できる)----
def _norm_feat(feat_raw, norm):
    return ((feat_raw - norm["fmean"]) / norm["fstd"]).astype(np.float32)


def _norm_tw(tw_raw, norm):
    return ((tw_raw - norm["tmean"]) / norm["tstd"]).astype(np.float32)


@torch.no_grad()
def forward_delta(model, feat_raw, tw_raw, norm, device):
    """RAW (L,C),(T,2) → (delta(L,), inc(L,))。delta は last_tvt 加算前(=cumsum(inc))。"""
    fn = _norm_feat(feat_raw, norm)
    tn = _norm_tw(tw_raw, norm)
    x = torch.from_numpy(fn.T).unsqueeze(0).to(device)      # (1,C,L)
    twt = torch.from_numpy(tn).unsqueeze(0).to(device)      # (1,T,2)
    d_fuse, _ = model(x, twt)
    delta = d_fuse[0].detach().cpu().numpy().astype(np.float64)
    inc = np.concatenate([delta[:1], np.diff(delta)])
    return delta, inc


@torch.no_grad()
def forward_norm_feat(model, feat_norm, tw_norm, device):
    """既に正規化済み (L,C),(T,2) を直接 forward(occlusion 用)。"""
    x = torch.from_numpy(feat_norm.T.astype(np.float32)).unsqueeze(0).to(device)
    twt = torch.from_numpy(tw_norm.astype(np.float32)).unsqueeze(0).to(device)
    d_fuse, _ = model(x, twt)
    return d_fuse[0].detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def cross_attn_weights(model, feat_raw, tw_raw, norm, device):
    """TypewellCrossAttn の attention 重み (L_query, T_key) を返す(need_weights=True 再現)。"""
    fn = _norm_feat(feat_raw, norm)
    tn = _norm_tw(tw_raw, norm)
    x = torch.from_numpy(fn.T).unsqueeze(0).to(device)      # (1,C,L)
    twt = torch.from_numpy(tn).unsqueeze(0).to(device)      # (1,T,2)
    xa = model.xattn
    xt = x.transpose(1, 2)                                  # (1,L,C)
    q = xa.q(xt); kv = xa.kv(twt)
    _, w = xa.attn(q, kv, kv, need_weights=True, average_attn_weights=True)
    return w[0].detach().cpu().numpy()                      # (L, T)


@torch.no_grad()
def outconv_scale_decomp(model, feat_raw, tw_raw, norm, device):
    """outconv(6 side 増分の 1x1 融合)の分解を返す。
    returns dict(W(6,), bias(float), sides(6,L), inc_fuse(L,))。
    sides[i] = outconv 入力の i 番目スケール増分(side1=最細..side6=最粗, L 整列済)。
    inc_fuse = Σ W[i]*sides[i] + bias(=cumsum 前の融合増分)。"""
    fn = _norm_feat(feat_raw, norm); tn = _norm_tw(tw_raw, norm)
    x = torch.from_numpy(fn.T).unsqueeze(0).to(device)
    twt = torch.from_numpy(tn).unsqueeze(0).to(device)
    captured = {}
    h = model.unet.outconv.register_forward_pre_hook(
        lambda m, inp: captured.__setitem__("in", inp[0].detach()))
    _ = model(x, twt)
    h.remove()
    side_in = captured["in"][0].cpu().numpy().astype(np.float64)   # (6, L)
    W = model.unet.outconv.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)  # (6,)
    b = float(model.unet.outconv.bias.detach().cpu().numpy().reshape(-1)[0])
    inc_fuse = (W[:, None] * side_in).sum(0) + b
    return dict(W=W, bias=b, sides=side_in, inc_fuse=inc_fuse)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--mps", action="store_true")
    args = ap.parse_args()
    dev = get_device(args.mps)
    wells = load_wells()
    print(f"[probe_lib] wells={len(wells)} device={dev} weights={args.weights}")
    assets = load_fold_assets(wells, args.weights, dev)
    preds, cv = honest_oof(wells, assets, dev)
    print(f"[probe_lib] honest OOF CV = {cv:.4f}  (期待 11.3089) | flat = {flat_cv(wells):.4f} (期待 15.9099)")

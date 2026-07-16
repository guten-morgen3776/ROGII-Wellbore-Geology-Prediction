"""
exp240 共有基盤(第2波「精度がどこから来るか」の正の分解)。
exp239 の検証済 probe_lib(honest OOF 11.3089 bit一致)を import 流用し、新ツールを追加:

  1) grouped_ig_increment … 展開済み WARP の per-step 増分 inc(s) を
     幾何駆動 / GR駆動 / typewellルーラー駆動 に分解(Integrated Gradients, 有限差分 directional
     derivative, mean-baseline path)。completeness: IG_geom+IG_gr+IG_tw = inc(x)-inc(baseline)。
  2) compute_dEGFDL … 地層面変化 dEGFDL = dTVT + dZ(exp116 恒等式 TVT=EGFDL-Z+C)。
     GR駆動補正が「地層面のうねり」を推定しているかの検証用。
  3) load_exp214_ablation … honest OOF(geom-only 14.15 / geom+GR all_notw 11.57)を per-well 復元。
     単一モデル内部の IG 分解を、独立に学習した2モデルの差分でクロス検証。
  4) forward_inc_norm … 正規化済み入力から増分 inc(pre-cumsum)を返す(IG の内側ループ用)。

チャネル: 0-6 GR / 7-14 幾何 / tw_tokens(192,2)=ルーラー。
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "exp239"))
import probe_lib as PL  # noqa: E402  (検証済基盤: load_wells/load_fold_assets/honest_oof/forward_delta 等)

GR_CH = PL.GR_CH          # [0..6]
GEO_CH = PL.GEO_CH        # [7..14]
CH_NAMES = PL.CH_NAMES
EXP214 = EXP / "exp214"


# ---- 正規化済み入力 → 増分 inc(pre-cumsum) ----
@torch.no_grad()
def forward_inc_norm(model, feat_norm, tw_norm, device):
    x = feat_norm.T.unsqueeze(0) if isinstance(feat_norm, torch.Tensor) else \
        torch.from_numpy(feat_norm.T.astype(np.float32)).unsqueeze(0)
    twt = tw_norm.unsqueeze(0) if isinstance(tw_norm, torch.Tensor) else \
        torch.from_numpy(tw_norm.astype(np.float32)).unsqueeze(0)
    x = x.to(device); twt = twt.to(device)
    d_fuse, _ = model(x, twt)
    delta = d_fuse[0].detach().cpu().numpy().astype(np.float64)
    inc = np.concatenate([delta[:1], np.diff(delta)])
    return inc


def _inc_from_norm_arrays(model, feat_norm, tw_norm, device):
    """feat_norm (L,C), tw_norm (T,2) numpy → inc(L,) numpy。"""
    return forward_inc_norm(model, feat_norm, tw_norm, device)


def grouped_ig_increment(model, feat_raw, tw_raw, norm, device, n_steps=16, h=1e-2):
    """展開済み WARP の増分 inc(s) を GR/幾何/ルーラー駆動に分解(mean-baseline IG, 有限差分)。
    正規化空間(baseline=0=平均井)でパス積分。completeness で自己検証可。
    returns dict(ig_gr, ig_geom, ig_tw, inc_full, inc_baseline, completeness_err, sum_ig)。"""
    xf = ((feat_raw - norm["fmean"]) / norm["fstd"]).astype(np.float64)   # (L,C)
    xt = ((tw_raw - norm["tmean"]) / norm["tstd"]).astype(np.float64)     # (T,2)
    L, C = xf.shape
    mgr = np.zeros(C); mgr[GR_CH] = 1.0
    mgeo = np.zeros(C); mgeo[GEO_CH] = 1.0

    ig_gr = np.zeros(L); ig_geo = np.zeros(L); ig_tw = np.zeros(L)
    alphas = (np.arange(n_steps) + 0.5) / n_steps           # midpoint rule
    for a in alphas:
        zf = a * xf; zt = a * xt
        # GR 方向(feat の GR ch のみ)
        vf = xf * mgr
        dp = _inc_from_norm_arrays(model, zf + h * vf, zt, device)
        dm = _inc_from_norm_arrays(model, zf - h * vf, zt, device)
        ig_gr += (dp - dm) / (2 * h)
        # 幾何方向
        vf = xf * mgeo
        dp = _inc_from_norm_arrays(model, zf + h * vf, zt, device)
        dm = _inc_from_norm_arrays(model, zf - h * vf, zt, device)
        ig_geo += (dp - dm) / (2 * h)
        # ルーラー方向(tw のみ)
        dp = _inc_from_norm_arrays(model, zf, zt + h * xt, device)
        dm = _inc_from_norm_arrays(model, zf, zt - h * xt, device)
        ig_tw += (dp - dm) / (2 * h)
    ig_gr /= n_steps; ig_geo /= n_steps; ig_tw /= n_steps
    inc_full = _inc_from_norm_arrays(model, xf, xt, device)
    inc_base = _inc_from_norm_arrays(model, np.zeros_like(xf), np.zeros_like(xt), device)
    sum_ig = ig_gr + ig_geo + ig_tw
    target = inc_full - inc_base
    comp_err = float(np.sqrt(np.mean((sum_ig - target) ** 2)))
    return dict(ig_gr=ig_gr, ig_geom=ig_geo, ig_tw=ig_tw, inc_full=inc_full,
                inc_baseline=inc_base, sum_ig=sum_ig, completeness_err=comp_err,
                completeness_rel=comp_err / (np.std(target) + 1e-9))


def compute_dEGFDL(w):
    """地層面変化 dEGFDL(s)=dTVT(s)+dZ(s)。dZ=diff(z_rel)(=diff(Z))、dTVT=diff(target_tvt)。
    exp116: TVT=EGFDL-Z+C → dEGFDL=dTVT+dZ。s=0 は 0。"""
    tvt = w["target_tvt"].astype(np.float64)
    z_rel = w["features"][:, 7].astype(np.float64)     # z_rel=Z-last_Z
    dtvt = np.concatenate([[0.0], np.diff(tvt)])
    dz = np.concatenate([[0.0], np.diff(z_rel)])
    return dtvt + dz                                    # dEGFDL


def load_exp214_ablation(kind="geom"):
    """exp214 honest OOF を per-well dict で返す。kind in {geom, all_notw}。
    returns dict(wid -> pred_tvt), plus per-well true。"""
    d = np.load(EXP214 / f"oof_{kind}_raw.npz", allow_pickle=True)
    wids = list(d["wid"]); n = d["n"]; pred = d["pred"]; true = d["true"]
    out_pred = {}; out_true = {}
    off = 0
    for wid, ln in zip(wids, n):
        out_pred[wid] = pred[off:off + ln]; out_true[wid] = true[off:off + ln]; off += ln
    return out_pred, out_true


if __name__ == "__main__":
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)
    # gate: honest OOF 11.3089
    _, cv = PL.honest_oof(wells, assets, dev)
    print(f"[probe_lib2] honest OOF = {cv:.4f} (expect 11.3089)")
    # exp214 ablation reproduces 14.15 / 11.57?
    for kind, want in [("geom", 14.1487), ("all_notw", 11.5705)]:
        pr, tr = load_exp214_ablation(kind)
        sse = sum(float(np.sum((pr[w] - tr[w]) ** 2)) for w in pr)
        nn = sum(len(pr[w]) for w in pr)
        print(f"[probe_lib2] exp214 {kind:9s} OOF = {np.sqrt(sse/nn):.4f} (expect {want})")
    # IG completeness on a representative well
    w = [x for x in wells if x["wid"] == "2c0c4a4e"][0]; a = assets[w["fold"]]
    ig = grouped_ig_increment(a["model"], w["features"], w["tw_tokens"], a["norm"], dev, n_steps=16)
    print(f"[probe_lib2] IG completeness_err={ig['completeness_err']:.4e} "
          f"rel={ig['completeness_rel']:.4f} "
          f"(sum_ig std={np.std(ig['sum_ig']):.4f}, target std={np.std(ig['inc_full']-ig['inc_baseline']):.4f})")
    print(f"[probe_lib2] IG mean|contrib|: GR={np.mean(np.abs(ig['ig_gr'])):.4f} "
          f"GEOM={np.mean(np.abs(ig['ig_geom'])):.4f} TW={np.mean(np.abs(ig['ig_tw'])):.4f}")
    # dEGFDL sanity
    deg = compute_dEGFDL(w)
    print(f"[probe_lib2] dEGFDL std={np.std(deg):.4f} (地層面変化, ft/step); dTVT std={np.std(np.diff(w['target_tvt'])):.4f}")
    print("[probe_lib2] OK")

"""
exp241 共有基盤: WARP が「幾何条件付き波形登録」情報をフル活用しているか(=capacity律速か情報律速か)。
exp239 probe_lib(honest OOF 11.3089 検証済)流用 + train/val 分解ツール。

- predict_trainset … 各 fold model を「その fold の訓練井(fold!=f)」でも予測 → in-sample(train)予測。
  train RMSE ≈ val RMSE ≈ 床 なら「登録は in-sample でも床まで学習済=capacity 余地なし」。
- decompose_offset_shape … 予測を井別 offset(nugget)と shape 残差に分解(exp228 と同定義、
  offset^2+shape^2=total^2)。capacity で触れるのは shape のみ、offset は irreducible nugget(exp029)。
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp239"))
import probe_lib as PL  # noqa: E402
from train_warp import predict_well  # noqa: E402  (exp204, exp239 が path に追加済)


def decompose_offset_shape(preds, wells):
    """preds: wid->pred_tvt。返り値 dict(total, offset, shape)pooled RMSE。
    offset=井別平均誤差, shape=offset除去後。offset^2+shape^2=total^2。"""
    sse_t = sse_o = sse_s = 0.0; N = 0
    for w in wells:
        wid = w["wid"]
        if wid not in preds:
            continue
        e = preds[wid] - w["target_tvt"]
        off = float(np.mean(e)); n = len(e)
        sse_t += float(np.sum(e ** 2)); sse_o += n * off ** 2
        sse_s += float(np.sum((e - off) ** 2)); N += n
    return dict(total=float(np.sqrt(sse_t / N)), offset=float(np.sqrt(sse_o / N)),
                shape=float(np.sqrt(sse_s / N)), n=N)


def predict_valset(wells, assets, dev):
    """honest OOF(各井 its-fold model)= 11.3089。"""
    return {w["wid"]: predict_well(assets[w["fold"]]["model"], w, assets[w["fold"]]["norm"], dev)
            for w in wells}


def predict_trainset(wells, assets, dev, use_fold_offset=1):
    """各井を『訓練に含んだ』ある fold(=(w.fold+offset)%5, これは w.fold!=その fold を保証)の model で予測
    = in-sample(train)予測。train/val 分解用。"""
    out = {}
    for w in wells:
        tf = (w["fold"] + use_fold_offset) % 5
        assert tf != w["fold"]
        out[w["wid"]] = predict_well(assets[tf]["model"], w, assets[tf]["norm"], dev)
    return out


if __name__ == "__main__":
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)
    val = predict_valset(wells, assets, dev)
    tr = predict_trainset(wells, assets, dev)
    dv = decompose_offset_shape(val, wells)
    dt = decompose_offset_shape(tr, wells)
    print(f"[probe_lib3] VAL(honest OOF) total={dv['total']:.4f} offset={dv['offset']:.4f} shape={dv['shape']:.4f} (expect total 11.3089)")
    print(f"[probe_lib3] TRAIN(in-sample) total={dt['total']:.4f} offset={dt['offset']:.4f} shape={dt['shape']:.4f}")
    print(f"[probe_lib3] gap: total {dv['total']-dt['total']:+.4f} / shape {dv['shape']-dt['shape']:+.4f} / offset {dv['offset']-dt['offset']:+.4f}")
    print(f"[probe_lib3] check offset^2+shape^2: val {np.hypot(dv['offset'],dv['shape']):.4f} vs total {dv['total']:.4f}")

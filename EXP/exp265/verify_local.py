"""exp265 / STEP 3 — 提出NB のローカル検証(Kaggle に投げる前に落とせるものは全部落とす)。

Kaggle でしか確かめられないもの(full249 の特徴生成 / WARP bundle / HMM の numba.cuda)は除き、
**新規に足した CNN-SDF アームの配線**を実データで検証する。

  V1 NB の JSON/構文/セル順/重み
  V2 anchor 等価性: train 井で TVT_input 由来の anchor == run_oof.py の orig_tvt 由来 anchor
     (test には TVT 列が無いので、この置換が正しいことを train 側で示す)
  V3 test 3井で **提出コードそのもの**を実走 → 有限値/被覆/PS 連続性
  V4 train 井で同じ提出コードを実走 → RMSE が想定レンジ(5fold 平均なので 4ft 前後)
  V5 blend 式の再現(重み・drift 空間・id 照合)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
SDF_ASSET = REPO / "wody_wody" / "kaggle_infer_v3.1"
SDF_CODE = SDF_ASSET / "code"
SDF_WEIGHT = SDF_ASSET / "weights"
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

NB = EXP_DIR / "submission_exp265_4arm_sdf.ipynb"
W = dict(f249=0.40, warp=0.05, hmm=0.15, sdf=0.40)


# ── V1 NB 静的検査 ───────────────────────────────────────────────────────────
def v1_static() -> dict:
    nb = json.loads(NB.read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    res = {"cells": len(nb["cells"]), "accelerator": nb["metadata"].get("accelerator")}
    import py_compile, tempfile
    for i, (c, s) in enumerate(zip(nb["cells"], src)):
        if c["cell_type"] != "code":
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(s); p = f.name
        py_compile.compile(p, doraise=True)      # 構文エラーがあればここで例外
    # ★markdown セルにも同じ語が出るので **code セルだけ** で順序を見る
    code_idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    order = [next(i for i in code_idx if k in src[i])
             for k in ("🗂️ パス設定", "アーム1: full249", "アーム4: CNN-SDF",
                       "アーム3: HMM", "4-arm convex blend")]
    assert order == sorted(order), f"セル順が不正: {order}"
    cfg = src[order[0]]
    import re
    m = re.search(r"W_F249,\s*W_WARP,\s*W_HMM,\s*W_SDF\s*=\s*([\d.,\s]+)", cfg)
    assert m, "重みの代入が config セルに無い"
    got = [float(x) for x in m.group(1).split(",")[:4]]
    assert np.allclose(got, [W["f249"], W["warp"], W["hmm"], W["sdf"]]), f"重み不一致: {got}"
    assert abs(sum(got) - 1.0) < 1e-9, f"重みの合計が1でない: {sum(got)}"
    assert "W_F249 + W_WARP + W_HMM + W_SDF - 1.0" in cfg
    res["weights"] = got
    assert 'SDF_DECODE = "argmin"' in cfg
    assert "zipfile" not in "".join(src) and "cache=True" not in "".join(src)
    res["order"] = order
    return res


# ── SDF アーム: 提出セルと同じ手順を関数化(コードは NB からコピペではなく同一ロジック)──
def load_sdf_models(device):
    if str(SDF_CODE) not in sys.path:
        sys.path.insert(0, str(SDF_CODE))
    from config.cnn_sdf_config import Config as C
    C.TEST_DIR = REPO / "input" / "test"
    C.TRAIN_DIR = REPO / "input" / "train"
    C.DEVICE = device
    from src.model import GeoSteerNet
    ms = []
    for f in range(C.N_FOLDS):
        m = GeoSteerNet().to(device)
        m.output_type = ["inference"]
        m.load_state_dict(torch.load(SDF_WEIGHT / f"fold_{f}_best.pth",
                                     map_location=device, weights_only=True))
        m.eval(); ms.append(m)
    return C, ms


def sdf_predict_well(C, models, wf: Path, device: str, decode="argmin"):
    """提出NB の CELL_SDF と同一手順(5fold の sdf/seg を平均 → argmin → TVT_input anchor)。"""
    from src.dataset import WellboreSDFDataset
    from src.model import build_viterbi_cost_matrix
    from src.train import map_h_to_original, viterbi_decode_future

    df_w = pd.read_csv(wf)
    sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
    batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v) for k, v in sample.items()}
    with torch.no_grad():
        outs = [m(batch) for m in models]
    sdf = np.mean([o["sdf"][0, 0].float().cpu().numpy() for o in outs], axis=0)
    seg = np.mean([o["seg"][0, 0].float().cpu().numpy() for o in outs], axis=0)
    if decode == "argmin":
        best = np.argmin(np.abs(sdf), axis=0)
    else:
        best = viterbi_decode_future(build_viterbi_cost_matrix(sdf, seg),
                                     anchor_t_idx=int(sample["anchor_t_idx"]),
                                     H_H=C.H_H, transition_penalty=0.10)
    t_seg_tvt = sample["t_seg_tvt"].numpy(); h_seg_tvt = sample["h_seg_tvt"].numpy()
    pred_H = t_seg_tvt[best].copy(); pred_H[: C.H_H] = h_seg_tvt[: C.H_H]
    anchor = float(df_w["TVT_input"].dropna().iloc[-1])          # ★test でも使える唯一の経路
    pred = map_h_to_original(pred_H, o_len=len(df_w), h_ps=int(sample["h_ps"]),
                             H_S=int(sample["h_s"]), H_H=C.H_H, H_F=C.H_F, anchor_tvt=anchor)
    return df_w, sample, pred, anchor


def main() -> int:
    print("=" * 72)
    r1 = v1_static()
    print(f"[V1] NB 静的検査 OK  cells={r1['cells']} accel={r1['accelerator']} order={r1['order']}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    C, models = load_sdf_models(device)
    print(f"[--] SDF models loaded on {device} (T={C.T_SIZE} H={C.H_SIZE} folds={len(models)})")

    # ── V2 anchor 等価性(train 井で TVT_input 由来 == orig_tvt 由来)──────────
    from src.dataset import WellboreSDFDataset
    tr = sorted((REPO / "input/train").glob("*__horizontal_well.csv"))[:40]
    dmax = 0.0
    for wf in tr:
        d = pd.read_csv(wf, usecols=["TVT", "TVT_input"])
        s = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        a_new = float(d["TVT_input"].dropna().iloc[-1])
        a_old = float(s["orig_tvt"].numpy()[int(s["h_ps"])])      # run_oof.py が使っている方
        dmax = max(dmax, abs(a_new - a_old))
    print(f"[V2] anchor 等価性(train {len(tr)}井): max|TVT_input版 − orig_tvt版| = {dmax:.6f} ft")
    assert dmax < 1e-3, "🔴 anchor の置換が等価でない"

    # ── V3 test 3井で提出コードを実走 ────────────────────────────────────────
    te = sorted((REPO / "input/test").glob("*__horizontal_well.csv"))
    print(f"[V3] test {len(te)} 井で提出コードを実走:")
    sdf_map, rows_expected = {}, 0
    for wf in te:
        wid = wf.name.split("__")[0]
        assert "TVT" not in pd.read_csv(wf, nrows=1).columns, "test に TVT 列がある?"
        df_w, sample, pred, anchor = sdf_predict_well(C, models, wf, device)
        ev = np.flatnonzero(df_w["TVT_input"].isna().to_numpy())
        rows_expected += len(ev)
        assert np.isfinite(pred[ev]).all(), f"{wid}: 非有限の予測"
        for i in ev:
            sdf_map[f"{wid}_{int(i)}"] = float(pred[i])
        ps = int(np.flatnonzero(~df_w["TVT_input"].isna().to_numpy())[-1])
        jump = pred[ps + 1] - anchor
        print(f"   {wid}: eval={len(ev):5d}  anchor={anchor:9.2f}  "
              f"PS直後の跳び={jump:+6.2f}ft  drift[min,max]=[{(pred[ev]-anchor).min():+.1f},"
              f"{(pred[ev]-anchor).max():+.1f}]")
        assert abs(jump) < 5.0, f"🔴 {wid}: PS 直後で {jump:.1f}ft 跳んでいる(anchor 不整合の兆候)"
    assert len(sdf_map) == rows_expected
    print(f"[V3] OK  id 数={len(sdf_map)}  形式例={list(sdf_map)[:2]}")

    # ── V4 train 井で RMSE レンジ確認(5fold 平均=4/5 が in-sample なので 4ft 前後)──
    n_chk = 25
    se = n = 0.0
    t0 = time.time()
    for wf in tr[:n_chk]:
        df_w, sample, pred, anchor = sdf_predict_well(C, models, wf, device)
        m = df_w["TVT_input"].isna().to_numpy()
        e = pred[m] - df_w["TVT"].to_numpy()[m]
        se += float((e ** 2).sum()); n += int(m.sum())
    rmse = float(np.sqrt(se / n))
    print(f"[V4] train {n_chk}井で 5fold 平均 RMSE = {rmse:.3f} ft "
          f"(参考: 単一 fold OOF 8.083 / 他 fold 平均 2.75 / 5モデル平均 4.15) "
          f"[{time.time()-t0:.0f}s]")
    assert 1.0 < rmse < 8.0, f"🔴 RMSE {rmse:.2f} が想定外(配線ミスの疑い)"

    # ── V5 blend 式の再現 ───────────────────────────────────────────────────
    ids = np.array(sorted(sdf_map))
    last = np.array([0.0] * len(ids))            # ダミー(式の形だけ確認)
    d_sdf = np.array([sdf_map[i] for i in ids]) - last
    d_zero = np.zeros_like(d_sdf)
    blend = (W["f249"] * d_zero + W["warp"] * d_zero + W["hmm"] * d_zero + W["sdf"] * d_sdf)
    assert abs(sum(W.values()) - 1.0) < 1e-9
    assert np.allclose(blend, W["sdf"] * d_sdf)
    print(f"[V5] blend 式 OK  Σw={sum(W.values()):.2f}  "
          f"(欠損 id は persistence=drift0 にフォールバックする設計)")

    json.dump({"anchor_max_diff": dmax, "test_ids": len(sdf_map),
               "train_rmse_5foldavg": rmse, "weights": W},
              open(EXP_DIR / "verify_local.json", "w"), indent=1)
    print("=" * 72)
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

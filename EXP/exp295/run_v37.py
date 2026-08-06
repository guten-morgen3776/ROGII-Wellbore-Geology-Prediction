"""exp295 / STEP 1 — v3.7 を加えた **7版 × 5復号** の 773井 honest OOF を実測する。

版軸 (sdf/seg マップの段階で平均する。予測値の平均ではない):
  v31   … kaggle_infer_v3.1     単独          … 陰性対照 G1(exp264 = 8.0830)
  v351  … kaggle_infer_v3.51    単独          … 陰性対照 G2(exp284 = 8.0256)
  v37   … kaggle_infer_v3.7     単独          … ★新規
  avg2  … (v31+v351)/2                        … 現行 base(exp284 `avg` = 7.5081)
  avg2b … (v351+v37)/2                        … 対照(別の2本組)
  avg2c … (v31+v37)/2                         … 対照(別の2本組)
  avg3  … (v31+v351+v37)/3                    … ★本命

復号軸は exp284 と同一の 5 種。ブレンドに使う本命は `argmin`(savgol 無し)。

★ port は [exp284/port](../exp284/port)(= v3.51 コード + ローカル3パッチ)を再利用する。
   v3.7 の code/ は v3.51 と **バイト単位で完全一致**(dataset/model/infer/kaggle_env/seed/
   setup_path/run_infer は diff 0行、config も SEED と SEG_FAR_FP_WEIGHT の2値だけ)なので、
   推論 forward は byte 同一。実際に strict=True でロードできること(G3)を実行時に assert する。

出力: artifacts/oof_per_well.csv, artifacts/oof_preds.npz, artifacts/run_meta.json,
      artifacts/fold_gate295.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
E284 = REPO / "EXP" / "exp284"
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
os.environ.setdefault("ROGII_SPLIT_CSV", str(REPO / "wody_wody" / "geo_kmeans_5fold.csv"))
sys.path.insert(0, str(E284 / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import WellboreSDFDataset  # noqa: E402
from src.model import GeoSteerNet  # noqa: E402
from src.train import map_h_to_original, viterbi_decode_future  # noqa: E402

WEIGHTS = {
    "v31": REPO / "wody_wody" / "kaggle_infer_v3.1" / "weights",
    "v351": REPO / "wody_wody" / "kaggle_infer_v3.51" / "weights",
    "v37": REPO / "wody_wody" / "kaggle_infer_v3.7" / "weights",
}
SINGLES = ["v31", "v351", "v37"]
# 合成版: キー -> 平均する単独版
COMBOS = {
    "avg2":  ("v31", "v351"),
    "avg2b": ("v351", "v37"),
    "avg2c": ("v31", "v37"),
    "avg3":  ("v31", "v351", "v37"),
}
VERSIONS = SINGLES + list(COMBOS)
SAVGOL_WINDOW, SAVGOL_POLY = 101, 3

# (name, kind, seg_w, penalty)
DECODES = [
    ("argmin",    "argmin",  None, None),
    ("argmin_sg", "argmin",  None, None),   # argmin の結果に savgol
    ("vit_e264",  "viterbi", 1.0,  0.10),
    ("vit_best",  "viterbi", 0.0,  0.05),
]
DEC_NAMES = ["argmin", "argmin_sg", "vit_e264", "vit_best", "fused"]
CELLS = [f"{v}_{d}" for v in VERSIONS for d in DEC_NAMES]

# npz に予測本体を保存するセル(全35は 500MB 超になるので絞る)。
# per-well の SE/RMSE/level は全セル分 CSV に出るので standalone 比較には困らない。
SAVE_CELLS = (
    [f"{v}_{d}" for v in ("v31", "v351", "v37", "avg2", "avg3")
     for d in ("argmin", "argmin_sg", "vit_best", "fused")]
    + [f"{v}_argmin" for v in ("avg2b", "avg2c")]
)

# exp284 run_meta.json の実測値(陰性対照 G1/G2)
CONTROL = {
    "v31_argmin": 8.083024485895935,
    "v31_argmin_sg": 8.067914157221491,
    "v31_vit_e264": 8.194611662823778,
    "v31_vit_best": 7.908582026208807,
    "v31_fused": 7.924473001380508,
    "v351_argmin": 8.02556174530586,
    "v351_argmin_sg": 8.015083805275475,
    "v351_vit_e264": 8.373153964530482,
    "v351_vit_best": 7.98651532440472,
    "v351_fused": 7.867763611325207,
    "avg2_argmin": 7.508147521813022,
    "avg2_argmin_sg": 7.490355053803213,
    "avg2_vit_e264": 8.000047426492214,
    "avg2_vit_best": 7.485055564692733,
    "avg2_fused": 7.450775015416733,
}
CONTROL_TOL = 1e-6


def decode_to_original(sample, sdf, seg, o_len, kind, seg_w, penalty):
    """src/infer.py の _decode_tvt_to_original と同一手順(exp284/run_matrix.py から不変)。"""
    t_seg_tvt = sample["t_seg_tvt"].numpy()
    h_seg_tvt = sample["h_seg_tvt"].numpy()
    h_ps = int(sample["h_ps"])
    h_s = int(sample["h_s"])
    anchor_t_idx = int(sample["anchor_t_idx"])

    if kind == "argmin":
        best = np.argmin(np.abs(sdf), axis=0)
    else:
        cost = np.abs(sdf).astype(np.float32)
        if seg_w and seg_w > 0:
            cost = cost - float(seg_w) * seg.astype(np.float32)
        best = viterbi_decode_future(
            cost, anchor_t_idx=anchor_t_idx, H_H=Config.H_H, transition_penalty=float(penalty),
        )

    pred_H = t_seg_tvt[best].copy()
    pred_H[: Config.H_H] = h_seg_tvt[: Config.H_H]
    orig_tvt = sample["orig_tvt"].numpy()
    anchor_tvt = float(orig_tvt[h_ps]) if h_ps < o_len else None
    return map_h_to_original(
        pred_H, o_len=o_len, h_ps=h_ps, H_S=h_s,
        H_H=Config.H_H, H_F=Config.H_F, anchor_tvt=anchor_tvt,
    )


def savgol_future(pred: np.ndarray, ps: int) -> np.ndarray:
    """notebook cell3 の _savgol_future と同一(exp284 から不変)。"""
    fut = pred[ps:]
    w = min(SAVGOL_WINDOW, len(fut) if len(fut) % 2 == 1 else len(fut) - 1)
    if w < 5:
        return pred.copy()
    if w % 2 == 0:
        w -= 1
    sm = savgol_filter(fut, window_length=w, polyorder=min(SAVGOL_POLY, w - 1))
    sm = sm + (pred[ps] - sm[0])
    out = pred.copy()
    out[ps:] = sm
    return out


def load_models(device: str) -> dict[str, dict[int, GeoSteerNet]]:
    """G3: 全版が strict=True でロードできる(=推論アーキが同一)ことを assert."""
    models: dict[str, dict[int, GeoSteerNet]] = {}
    for ver in SINGLES:
        wdir = WEIGHTS[ver]
        if not wdir.is_dir():
            raise SystemExit(f"weights が見つからない: {wdir}")
        models[ver] = {}
        for f in range(Config.N_FOLDS):
            path = wdir / f"fold_{f}_best.pth"
            m = GeoSteerNet().to(device)
            m.output_type = ["inference"]
            state = torch.load(path, map_location=device, weights_only=True)
            incompat = m.load_state_dict(state, strict=True)
            assert not incompat.missing_keys and not incompat.unexpected_keys, (
                f"[G3] {ver} fold{f}: state_dict mismatch (single-port assumption broken)"
            )
            m.eval()
            models[ver][f] = m
        print(f"  loaded {ver}: 5 folds from {wdir}", flush=True)
    return models


def manifest_gate() -> dict:
    """G3b: 各バンドルの weights が manifest.json の sha256 と一致するか.

    ★2026-08-04 実測: **v3.7 の fold_0_best.pth だけ manifest と不一致**
      (actual 180ed7a3… vs manifest 7e5e66e2…、サイズは一致)。v3.1/v3.51 の fold_0 とも別物。
      `train.py:619` の `if fold == 0 : continue`(= 最後の学習で fold0 を飛ばした痕跡)と整合し、
      **fold0 だけ別タイミングで作られた**ことを示唆する。素性が確認できないため
      「fold0 が fold0 の井を train で見ていないか」を §7 の leak-signature 検査で実測する。
    """
    import hashlib
    out = {}
    for ver, wdir in WEIGHTS.items():
        mf = wdir.parent / "manifest.json"
        if not mf.is_file():
            out[ver] = {"manifest": None}
            continue
        exp = {w["file"]: (w["sha256"], w["bytes"]) for w in json.loads(mf.read_text())["weights"]}
        rec = {}
        for fn, (sha, nb) in exp.items():
            p = wdir / fn
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            rec[fn] = {"match": got == sha and p.stat().st_size == nb,
                       "actual": got[:16], "manifest": sha[:16]}
        out[ver] = {"manifest_version": json.loads(mf.read_text()).get("version"),
                    "files": rec,
                    "all_match": all(v["match"] for v in rec.values())}
        bad = [f for f, v in rec.items() if not v["match"]]
        print(f"[G3b] {ver:5s} manifest sha256: "
              f"{'ALL MATCH' if not bad else '★MISMATCH ' + ','.join(bad)}", flush=True)
    return out


def fold_gate(fold_of: dict[str, int]) -> dict:
    """G4: v3.7 が使う fixed_csv の fold 表が exp284 folds.json と一致するか."""
    csv = Path(os.environ["ROGII_SPLIT_CSV"])
    df = pd.read_csv(csv)
    key = "well" if "well" in df.columns else df.columns[0]
    fcol = "fold" if "fold" in df.columns else df.columns[-1]
    csv_map = {str(w): int(f) for w, f in zip(df[key], df[fcol])}
    common = set(csv_map) & set(fold_of)
    mism = [w for w in sorted(common) if csv_map[w] != fold_of[w]]
    out = {
        "csv": str(csv),
        "n_csv": len(csv_map),
        "n_exp284": len(fold_of),
        "n_common": len(common),
        "n_mismatch": len(mism),
        "examples": mism[:5],
        "fold_sizes": {str(k): int(v) for k, v in
                       pd.Series(list(fold_of.values())).value_counts().sort_index().items()},
        "GATE_PASS": len(mism) == 0 and len(common) == len(fold_of),
    }
    print(f"[G4] fold gate: common={len(common)}/{len(fold_of)} mismatch={len(mism)} "
          f"-> {'PASS' if out['GATE_PASS'] else 'FAIL'}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=Config.DEVICE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(Config.SEED)
    print(f"device={device}  torch={torch.__version__}")
    out_dir = EXP_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_of = json.loads((E284 / "artifacts" / "folds.json").read_text())["fold_of"]
    gate3b = manifest_gate()
    gate4 = fold_gate(fold_of)
    (out_dir / f"fold_gate295{args.tag}.json").write_text(
        json.dumps({"G3b_manifest": gate3b, "G4_folds": gate4}, indent=2))

    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    if args.limit:
        well_files = well_files[: args.limit]
    models = load_models(device)

    rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    save_set = set(SAVE_CELLS)
    n_ps_mismatch = 0
    t0 = time.time()

    for wi, wf in enumerate(well_files):
        wid = wf.name.split("__")[0]
        f = fold_of[wid]
        df = pd.read_csv(wf)
        o_len = len(df)
        tvt_true = df["TVT"].values.astype(np.float64)
        eval_mask = df["TVT_input"].isna().values
        ps_idx = int(np.flatnonzero(~eval_mask)[-1])

        sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        if int(sample["h_ps"]) != ps_idx:
            n_ps_mismatch += 1
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
                 for k, v in sample.items()}

        maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ver in SINGLES:
            with torch.no_grad():
                out = models[ver][f](batch)
            maps[ver] = (out["sdf"][0, 0].float().cpu().numpy(),
                         out["seg"][0, 0].float().cpu().numpy())
        for key, srcs in COMBOS.items():
            maps[key] = (np.mean([maps[s][0] for s in srcs], axis=0),
                         np.mean([maps[s][1] for s in srcs], axis=0))

        rec = {"well_id": wid, "fold": f, "n_eval": int(eval_mask.sum()), "ps_idx": ps_idx}
        for ver in VERSIONS:
            sdf, seg = maps[ver]
            got: dict[str, np.ndarray] = {}
            for name, kind, seg_w, pen in DECODES:
                if name == "argmin_sg":
                    got[name] = savgol_future(got["argmin"], ps_idx)
                else:
                    got[name] = decode_to_original(sample, sdf, seg, o_len, kind, seg_w, pen)
            got["fused"] = 0.5 * got["vit_best"] + 0.5 * got["argmin_sg"]

            for name, pred in got.items():
                err = pred[eval_mask] - tvt_true[eval_mask]
                cell = f"{ver}_{name}"
                rec[f"se_{cell}"] = float(np.sum(err ** 2))
                rec[f"rmse_{cell}"] = float(np.sqrt(np.mean(err ** 2)))
                rec[f"level_{cell}"] = float(np.mean(err))
                if cell in save_set:
                    preds[f"{wid}__{cell}"] = pred[eval_mask].astype(np.float32)
        rows.append(rec)

        if (wi + 1) % 10 == 0 or wi == len(well_files) - 1:
            el = time.time() - t0
            done = wi + 1
            print(f"  [{done}/{len(well_files)}] {el/done:.2f}s/well "
                  f"eta {(len(well_files)-done)*el/done/60:.1f}min", flush=True)
        if (wi + 1) % 100 == 0:
            pd.DataFrame(rows).to_csv(out_dir / f"oof_per_well{args.tag}.partial.csv", index=False)

    per_well = pd.DataFrame(rows)
    per_well.to_csv(out_dir / f"oof_per_well{args.tag}.csv", index=False)
    np.savez_compressed(out_dir / f"oof_preds{args.tag}.npz", **preds)

    n = int(per_well["n_eval"].sum())
    print("\n" + "=" * 78)
    print(f"wells={len(per_well)}  eval points={n:,}  h_ps!=PS on {n_ps_mismatch} wells")
    print(f"{'cell':24s} {'pooled RMSE':>12s} {'well-mean':>10s}")
    pooled = {}
    for c in CELLS:
        pooled[c] = float(np.sqrt(per_well[f"se_{c}"].sum() / n))
        star = " ★" if c in ("avg3_argmin", "v37_argmin") else ""
        print(f"  {c:22s} {pooled[c]:12.4f} {per_well[f'rmse_{c}'].mean():10.4f}{star}")

    # ---- ★leak signature: fold 別 pooled RMSE(v3.7 fold0 は manifest 不一致なので必須)
    print("\n── fold 別 pooled RMSE (argmin) ─ v37 の特定 fold だけ極端に低ければリークの署名 ──")
    per_fold = {}
    print(f"  {'ver':6s} " + " ".join(f"fold{k:<8d}" for k in range(5)))
    for ver in SINGLES:
        vals = []
        for k in range(5):
            m = per_well["fold"] == k
            vals.append(float(np.sqrt(per_well.loc[m, f"se_{ver}_argmin"].sum()
                                      / per_well.loc[m, "n_eval"].sum())))
        per_fold[ver] = vals
        print(f"  {ver:6s} " + " ".join(f"{v:9.4f}" for v in vals))
    d0 = [per_fold["v37"][k] - 0.5 * (per_fold["v31"][k] + per_fold["v351"][k]) for k in range(5)]
    print("  v37 − mean(v31,v351): " + " ".join(f"{v:+.4f}" for v in d0))
    print("  ★fold0 だけが他 fold より大きく負ならリーク疑い(要調査)")

    # ---- 陰性対照 G1/G2
    print("\n── 陰性対照(exp284 run_meta.json と一致するか / tol=%.0e) ──" % CONTROL_TOL)
    ctrl_ok = True
    for c, exp in CONTROL.items():
        d = pooled[c] - exp
        ok = abs(d) < CONTROL_TOL
        ctrl_ok &= ok
        print(f"  {c:22s} {pooled[c]:.10f}  vs {exp:.10f}  Δ={d:+.2e}  {'OK' if ok else '✗ FAIL'}")
    print(f"  => {'G1/G2 PASS' if ctrl_ok else '★G1/G2 FAIL — R2 により全数値を破棄'}")

    (out_dir / f"run_meta{args.tag}.json").write_text(json.dumps({
        "device": str(device), "torch": torch.__version__,
        "n_wells": len(per_well), "n_points": n, "h_ps_mismatch": n_ps_mismatch,
        "versions": VERSIONS, "decodes": DEC_NAMES,
        "pooled": pooled, "control_exp284": CONTROL,
        "control_ok": bool(ctrl_ok), "control_tol": CONTROL_TOL,
        "per_fold_argmin": per_fold, "v37_minus_pairmean_by_fold": d0,
        "manifest_gate": gate3b, "fold_gate": gate4,
        "elapsed_min": (time.time() - t0) / 60,
    }, indent=2))
    print(f"\nelapsed {(time.time()-t0)/60:.1f} min")
    return 0 if ctrl_ok or args.limit else 1


if __name__ == "__main__":
    raise SystemExit(main())

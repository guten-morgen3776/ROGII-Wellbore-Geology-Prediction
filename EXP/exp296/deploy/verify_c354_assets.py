#!/usr/bin/env python3
"""C354 の推論に必要な資産が `yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729` に揃っているか検証する。

必要ファイルは yiyu の staged kernel の起動時チェックと、各 deploy コードが読む
asset 相対パス(`a2_deploy.py` / `fg2_nupf_deploy.py` / `fg2_nupf_a2_m2_deploy.py` /
`stride_deploy.py`)を全て grep して列挙したもの。

使い方: python3 EXP/exp296/deploy/verify_c354_assets.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ASSETS = REPO / "yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets"
A2 = ASSETS / "rogii-full249-a2-geo5-deploy-assets-v001"
FG2 = ASSETS / "rogii-fg2-nupf-geo5-deploy-assets-v001"
D = ASSETS / "rogii-cv609-d-geo5-deploy-assets-v001"
W = ASSETS / "rogii-physical5fold-warp-arm-v001"

# old(CV609)版 C354 の期待 sha256 — strict(CV610)版とは別物であることの担保
C354_OLD_SHA = {
    0: "408c569baf5f88959ed5388b2cea72dee90c0f75281ce6acafd25e61b190cf01",
    1: "99f5e4b774fabf881272882305535ba477beca0e4aa3710f0b5873aff5a5f0d4",
    2: "e1817ec951095ce3d5d4f664747715f0685050a81c0998033ea797920c8a9922",
    3: "227079966106aed1be412330edba28212a1b8997de98a1ba2ac1cb9f8b125d6f",
    4: "ebb73c97cca0ee0e6bbf28712a157fc9f9f990b4372088bed8ba9d93a18e9445",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    need: list[Path] = []
    for k in range(5):
        need += [
            A2 / "full249_models" / f"model_fold{k}.txt",
            A2 / "a2_models" / f"model_fold{k}.txt",
            A2 / "imputers" / f"imputers_fold{k}.joblib",
            A2 / "folds" / f"train_wells_fold{k}.json",
            A2 / "stride_models" / f"fold{k}.txt",
            FG2 / "marker_models" / f"marker_fold{k}.txt",
            FG2 / "marker_models" / f"median_tau_fold{k}.npy",
            FG2 / "surface_models" / f"surface_fold{k}.npz",
            FG2 / "fg2_nupf_models" / f"model_fold{k}.txt",
            D / "fg2_nupf_a2_m2_models" / f"model_fold{k}.txt",
        ]
    need += [
        A2 / "stride_surface_index.npz", A2 / "a2_features.json", A2 / "features.json",
        A2 / "feature_columns.json", A2 / "manifest.json", A2 / "public_xgb_train19_source.py",
        A2 / "a2_deploy.py", A2 / "stride_deploy.py",
        FG2 / "fg2_nupf_deploy.py", FG2 / "upf_torch_deploy.py", FG2 / "base_features.json",
        FG2 / "fg2_features.json", FG2 / "upf_features.json", FG2 / "upf_struct_cloud.npz",
        D / "fg2_nupf_a2_m2_deploy.py", D / "m2_arm.py", D / "m2_features.json",
        W / "deploy_warp.py", W / "warp_raw_bundle.pt",
    ]
    miss = [p for p in need if not p.exists()]
    print(f"[assets] 必要 {len(need)} 件 / 欠落 {len(miss)} 件")
    for p in miss:
        print("  ⚠ MISSING", p)

    bad = []
    for k, exp in C354_OLD_SHA.items():
        f = D / "fg2_nupf_a2_m2_models" / f"model_fold{k}.txt"
        if not f.exists():
            continue
        got = sha256(f)
        ok = got == exp
        print(f"[c354] fold{k} {'OK  ' if ok else '⚠ NG'} {got[:16]}…  ({f.stat().st_size:,} bytes)")
        if not ok:
            bad.append(k)

    if miss or bad:
        print("\n❌ 資産が不完全")
        return 1
    print("\n✅ C354 の推論に必要な資産は全て存在(old/CV609 版, sha256 一致)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

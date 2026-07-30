"""exp281 STEP2 — fresh nested physical head + U-beam の2アーム合成を集計・作図。

`scripts/run_fresh_nested_physical_on_u.sh` が出す
  artifacts/fresh_nested/assembled/{oof_direct.npy,summary.json}
  artifacts/fresh_nested/blend/{summary.json,oof_physical_u_projected.npy}
を読み、参照値(9.752183 系列)および我々の既存アームと突き合わせる。

★これは「9.752183 の再現」ではない(参照 physical OOF は非同梱で、旧 13.72 STRIDE 上で
学習されたもの)。README_REPRO 自身が「新しい実験」と明記している。ここでは
  - fresh nested physical が U-beam をどれだけ押し上げたか
  - 2アーム合成が参照 9.752183 とどの帯に来るか
  - 我々の既存4アーム(geo fold)に対する立ち位置と脱相関
を測る。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
               "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
PKG = REPO / "yiyu_" / "ROGII_STRIDE_NONPF_U_CENTERED_REPRO_CODE_20260724"
FRESH = EXP / "artifacts" / "fresh_nested"
sys.path.insert(0, str(PKG / "cv"))
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from du_projection_oof import metrics  # noqa: E402

REF = json.loads((PKG / "configs" / "reference_results.json").read_text())
REPRO = json.loads((EXP / "repro_summary.json").read_text())
# handoff 記載の参照系列(旧 13.72 STRIDE 上で学習した physical ヘッドでの値)
REF_PHYS_U = {
    "raw": 9.863163, "projected": 9.752183, "level": 7.605116, "swing": 6.104694,
    "folds": [11.063675, 9.196969, 9.099016, 10.209789, 9.059676],
    "resid_corr": 0.335606,
}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main() -> None:
    blend = json.loads((FRESH / "blend" / "summary.json").read_text())
    assembled = json.loads((FRESH / "assembled" / "summary.json").read_text())
    out = {
        "note": "fresh nested physical on U-beam — 9.752183 の再現ではなく新実験",
        "physical_alone": blend["physical"],
        "physical_fold_metrics": assembled["folds"],
        "u_beam": blend["u_beam"],
        "two_arm_raw": blend["raw"],
        "two_arm_projected": blend["projected"],
        "fold_rmse_raw": blend["fold_rmse_raw"],
        "fold_rmse_projected": blend["fold_rmse_projected"],
        "weights": blend["weights"],
        "residual_correlation_phys_vs_u": blend["residual_correlation"],
        "reference_series": REF_PHYS_U,
        "delta_vs_reference_projected":
            blend["projected"]["rmse"] - REF_PHYS_U["projected"],
    }

    # 我々の既存アームとの比較(canonical 行順)
    from correlate import load_arms  # noqa: E402
    canon_well, canon_target, canon = load_arms()
    canon_well = canon_well.astype(str)
    canon_target = canon_target.astype(np.float64)
    z = np.load(EXP / "artifacts" / "u_beam_canonical.npz", allow_pickle=True)
    assert np.array_equal(z["well"].astype(str), canon_well)
    two_arm = np.load(FRESH / "blend" / "oof_physical_u_projected.npy").astype(np.float64)
    phys = np.load(FRESH / "assembled" / "oof_direct.npy").astype(np.float64)

    zf = np.load(REPO / "EXP/exp270/artifacts/main/oof_geo.npz", allow_pickle=True)
    zw = np.load(REPO / "EXP/exp271/oof_raw_geo.npz", allow_pickle=True)
    zs = np.load(REPO / "EXP/exp264/arm264_canonical.npz", allow_pickle=True)
    arms = {
        "full249_geo": zf["oof"].astype(np.float64),
        "warp_geo": (zw["pred"].astype(np.float64) - zw["true"].astype(np.float64))
        + canon_target,
        "hmm": canon["hmm"].astype(np.float64),
        "sdf": zs["exp264_argmin"].astype(np.float64),
        "stride_2arm": two_arm,
    }
    out["standalone_rmse"] = {k: rmse(canon_target, v) for k, v in arms.items()}
    out["standalone_rmse"]["u_beam"] = rmse(canon_target, z["pred"].astype(np.float64))
    out["standalone_rmse"]["physical_alone"] = rmse(canon_target, phys)
    err = pd.DataFrame({k: canon_target - v for k, v in arms.items()})
    out["residual_correlation"] = err.corr().round(4).to_dict()

    base_w = {"full249_geo": 0.35, "warp_geo": 0.05, "hmm": 0.15, "sdf": 0.45}
    base = sum(base_w[k] * arms[k] for k in base_w)
    out["exp275_base_rmse"] = rmse(canon_target, base)
    out["fifth_arm_probe"] = [
        {"w": a, "rmse": rmse(canon_target, (1 - a) * base + a * two_arm)}
        for a in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    ]
    (EXP / "fresh_nested_summary.json").write_text(json.dumps(out, indent=2, default=str))

    # ── 作図 ──────────────────────────────────────────────────
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    steps = ["U-beam\n単体", "+ physical\nヘッド(raw)", "+ dU射影\n(2アーム)"]
    vals = [blend["u_beam"]["rmse"], blend["raw"]["rmse"], blend["projected"]["rmse"]]
    b = ax.bar(steps, vals, color=["#adb5bd", "#4c6ef5", "#2b8a3e"])
    ax.axhline(REF_PHYS_U["projected"], color="crimson", ls="--", lw=2,
               label=f"参照 9.752183\n(別 physical ヘッド)")
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.12, f"{v:.4f}",
                ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("pooled RMSE (ft)")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("① fresh nested physical の積み上げ", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)

    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(5)
    ax.plot(x, blend["fold_rmse_raw"], "o-", color="#4c6ef5", label="本 exp raw", lw=2)
    ax.plot(x, blend["fold_rmse_projected"], "o-", color="#2b8a3e",
            label="本 exp 射影", lw=2)
    ax.plot(x, REF_PHYS_U["folds"], "x--", color="crimson", ms=11, mew=2,
            label="参照 9.752 系列")
    ax.plot(x, [f["rmse_raw"] for f in REPRO["fold_rmse"]], "s:", color="#adb5bd",
            label="U-beam 単体", lw=1.5)
    ax.set_xticks(x); ax.set_xticklabels([f"fold{i}" for i in x])
    ax.set_ylabel("RMSE (ft)")
    ax.set_title("② fold 別", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    w = pd.DataFrame(blend["weights"])
    ax.bar(w["held_fold"] - 0.2, w["weight_physical"], 0.4, label="physical",
           color="#4c6ef5")
    ax.bar(w["held_fold"] + 0.2, w["weight_u_beam"], 0.4, label="U-beam",
           color="#adb5bd")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"fold{i}" for i in range(5)])
    ax.set_ylabel("outer-fold honest 重み")
    ax.set_title(f"③ 2アーム重み(参照 phys .511-.563 / U .486-.530)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)

    ax = fig.add_subplot(gs[1, 0])
    sa = out["standalone_rmse"]
    order = ["u_beam", "physical_alone", "stride_2arm", "warp_geo", "hmm",
             "sdf", "full249_geo"]
    disp = {"u_beam": "U-beam", "physical_alone": "physicalヘッド",
            "stride_2arm": "STRIDE 2アーム", "warp_geo": "WARP(exp271)",
            "hmm": "HMM(exp223)", "sdf": "CNN-SDF(exp264)",
            "full249_geo": "full249(exp270)"}
    order = sorted(order, key=lambda k: -sa[k])
    vals = [sa[k] for k in order]
    cols = ["#e8590c" if k in ("u_beam", "physical_alone", "stride_2arm")
            else "#868e96" for k in order]
    bb = ax.barh([disp[k] for k in order], vals, color=cols)
    ax.axvline(out["exp275_base_rmse"], color="#2b8a3e", ls="--", lw=2)
    ax.set_xlim(6, max(vals) * 1.06)
    ax.set_xlabel("pooled RMSE (ft) — 全て同一 geo_kmeans 5fold")
    ax.set_title("④ 我々の既存アームとの比較", fontsize=11, fontweight="bold")
    for b2, v in zip(bb, vals):
        ax.text(v + 0.08, b2.get_y() + b2.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=9)

    ax = fig.add_subplot(gs[1, 1])
    cm = pd.DataFrame(out["residual_correlation"])
    keep = ["full249_geo", "warp_geo", "hmm", "sdf", "stride_2arm"]
    cm = cm.loc[keep, keep]
    short = {"full249_geo": "full249", "warp_geo": "WARP", "hmm": "HMM",
             "sdf": "SDF", "stride_2arm": "STRIDE2"}
    im = ax.imshow(cm.values, cmap="RdYlBu_r", vmin=0.2, vmax=1.0)
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels([short[k] for k in keep], rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([short[k] for k in keep], fontsize=9)
    for i in range(len(keep)):
        for j in range(len(keep)):
            v = cm.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.72 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("⑤ 残差相関(STRIDE 2アーム版)", fontsize=11, fontweight="bold")

    ax = fig.add_subplot(gs[1, 2])
    p = pd.DataFrame(out["fifth_arm_probe"])
    ax.plot(p["w"], p["rmse"], "o-", color="#e8590c", lw=2)
    ax.axhline(out["exp275_base_rmse"], color="#2b8a3e", ls="--", lw=1.8,
               label=f"exp275 土台 {out['exp275_base_rmse']:.4f}")
    best = p.loc[p["rmse"].idxmin()]
    ax.plot(best["w"], best["rmse"], "*", color="crimson", ms=20, zorder=5)
    ax.annotate(f"w={best['w']:.2f}  {best['rmse']:.4f}\n"
                f"Δ{best['rmse'] - out['exp275_base_rmse']:+.4f}",
                (best["w"], best["rmse"]), textcoords="offset points",
                xytext=(20, 30), fontsize=9.5, color="crimson", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2))
    ax.set_xlabel("STRIDE 2アームの重み")
    ax.set_ylabel("pooled RMSE (ft)")
    ax.set_title("⑥【参考】第5アーム probe\n※w は pooled truth 上で選択=楽観上限",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

    fig.suptitle(
        "exp281 STEP2 — fresh nested physical ヘッド + U-beam(2アーム, geo_kmeans 5fold)",
        fontsize=15, fontweight="bold", y=0.975)
    fig.savefig(EXP / "exp281_fresh_nested.png", dpi=130, bbox_inches="tight")
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("residual_correlation", "weights")},
                     indent=2, default=str))
    print("saved", EXP / "exp281_fresh_nested.png")


if __name__ == "__main__":
    main()

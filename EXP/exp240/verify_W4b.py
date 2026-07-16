"""
exp240 V2 W4 補助検証 — 「gap の正体は入力特徴でなく OUTPUT coherence(系列平滑)か」。

W4 の入力特徴梯子(V1..V4)は gap をほぼ埋めない(verify_W4.py)。
残る仮説: WARP の優位は「increment を積分 → 井内で滑らかな near-constant 曲線」を出す点。
point-wise HGB は同じ入力でも点ごとに jitter する delta を出すため、井内 level offset を
一貫して当てられない。→ HGB L0 の予測 delta を **井内で後処理平滑**(定数化/移動平均)すると
どれだけ WARP に迫るかを測る。これは予測のみを使う決定論後処理=honest(target 不使用)。

  ../exp008/.venv/bin/python verify_W4b.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp239"))
sys.path.insert(0, str(HERE.parent / "exp214"))
import probe_lib as PL                                    # noqa: E402
from hgb_ablation import build_matrix, honest_oof         # noqa: E402

WARP_TARGET = 11.5705
HGB_L0_REF = 14.7443


def pooled(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def gap_pct(cv):
    return 100.0 * (HGB_L0_REF - cv) / (HGB_L0_REF - WARP_TARGET)


def smooth_win(x, h):
    if h <= 0 or len(x) <= 1:
        return x.copy()
    n = len(x); size = 2 * h + 1
    xp = np.concatenate([np.full(h, x[0]), x, np.full(h, x[-1])])
    c = np.concatenate([[0.0], np.cumsum(xp)])
    return (c[size:size + n] - c[:n]) / size


def main():
    t0 = time.time()
    wells = PL.load_wells()
    X, y_delta, wid_row, fold_row, meta = build_matrix(wells)
    true = np.concatenate([m["true"] for m in meta])
    last = np.concatenate([np.full(m["n"], m["last_tvt"], np.float32) for m in meta])
    flat = pooled(last, true)
    print(f"[V4b] flat={flat:.4f}", flush=True)

    # L0 honest OOF delta (base15)
    oof = honest_oof(X, y_delta, fold_row, list(range(15)))
    cv_raw = pooled(oof + last, true)
    print(f"[V4b] L0 raw honest OOF = {cv_raw:.4f} (want 14.7443)", flush=True)

    res = {"flat": flat, "L0_raw": cv_raw, "warp": WARP_TARGET}

    # 井内平滑 sweep(予測 delta を井ごとに平滑/定数化)
    for tag, fn in [("wellmean", "mean"), ("s5", 5), ("s15", 15), ("s50", 50), ("s150", 150)]:
        pred = np.empty(len(oof))
        for m in meta:
            s = slice(m["start"], m["start"] + m["n"])
            d = oof[s].astype(np.float64)
            if fn == "mean":
                sm = np.full_like(d, d.mean())
            else:
                sm = smooth_win(d, fn)
            pred[s] = sm + m["last_tvt"]
        cv = pooled(pred, true)
        res[f"L0_{tag}"] = dict(cv=cv, gap_closed_pct=gap_pct(cv))
        print(f"[V4b] L0 + 井内平滑[{tag:9s}] = {cv:.4f}  gap-closed={gap_pct(cv):5.1f}%", flush=True)

    # 参考: WARP の予測も点ごとに jitter するか? WARP OOF の井内点間差の粗さと HGB を比較
    #   HGB L0 delta の井内 std(点間の粗さ)vs WARP。roughness = mean over wells of std(diff(pred within well))
    def roughness(vec):
        rs = []
        for m in meta:
            s = slice(m["start"], m["start"] + m["n"])
            if m["n"] > 2:
                rs.append(float(np.std(np.diff(vec[s]))))
        return float(np.mean(rs))
    rough_hgb = roughness(oof)
    # WARP honest OOF (delta = tvt - last)
    dev = PL.get_device()
    assets = PL.load_fold_assets(wells, device=dev)
    preds_warp, cv_warp = PL.honest_oof(wells, assets, dev)
    warp_delta = np.concatenate([preds_warp[m["wid"]] - m["last_tvt"] for m in meta])
    rough_warp = roughness(warp_delta)
    res["roughness"] = dict(hgb_L0=rough_hgb, warp=rough_warp, warp_cv=float(cv_warp))
    print(f"[V4b] 井内 roughness (mean std of step-diff of predicted delta): "
          f"HGB={rough_hgb:.4f}  WARP={rough_warp:.4f}  (WARP OOF cv={cv_warp:.4f})", flush=True)

    json.dump(res, open(HERE / "res_W4b_verify.json", "w"), indent=2, default=str)
    # fig
    plt = PL.setup_jp_font()
    tags = ["L0_raw", "L0_s5", "L0_s15", "L0_s50", "L0_s150", "L0_wellmean"]
    labs = ["raw", "±5", "±15", "±50", "±150", "井平均"]
    cvs = [res["L0_raw"]] + [res[t]["cv"] for t in tags[1:]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(tags)), cvs, color="#49c")
    ax.axhline(HGB_L0_REF, ls="--", c="gray", label=f"HGB L0={HGB_L0_REF:.2f}")
    ax.axhline(WARP_TARGET, ls="--", c="red", lw=1.4, label=f"WARP={WARP_TARGET:.2f}")
    ax.axhline(flat, ls=":", c="black", label=f"flat={flat:.2f}")
    for b, cv in zip(bars, cvs):
        ax.text(b.get_x() + b.get_width() / 2, cv + 0.03, f"{cv:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(tags))); ax.set_xticklabels(labs)
    ax.set_ylabel("honest 773 OOF RMSE (ft)"); ax.set_ylim(11, 16.2)
    ax.set_title("V4b: HGB L0 予測 delta を井内平滑 → WARP へ迫るか")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "figs" / "W4verify_smooth.png", dpi=120, bbox_inches="tight")
    print(f"[V4b] saved res_W4b_verify.json + fig ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

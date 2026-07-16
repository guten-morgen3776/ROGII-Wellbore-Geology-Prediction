"""
V1 adversarial re-verification of exp241 D1.

D1 主張(要旨): 情報律速。誤差の66%は in-sample でも ~8.19ft の offset(nugget=井IDを入力に持たず
構造的に予測不能)、残り shape も in-sample 5.73ft で頭打ち(val床6.61との差わずか0.89)。
→ capacity を上げても val 利得≈0。

このスクリプトは probe_D1.py を一切使わず、P3(probe_lib3)の基盤関数のみを独立に呼び、
D1_preds_cache.pkl も使わず **モデルから予測を再計算** して核心を再検証する:
  (1) 再現: VAL total 11.3089 / TRAIN(in-sample) ~10.0
  (2) 核心: in-sample shape ≈ val shape ≈ 床6.6 か? offset は in-sample でも nugget(~8)か?
  (3) 頑健性: train 予測を「別の訓練 fold」(offset 2,3,4)でも測り 1fold の癖でないか
  (4) 恒等式 offset²+shape²=total², offset SSE 比率, bootstrap gap CI(独立)
device は解析なので CPU。
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib3 as P3

torch.set_num_threads(8)


def per_well_sse(preds, wells):
    """各井の n, sse_total, sse_offset(=n*off^2), sse_shape, off, shape_i を返す(独立実装)。"""
    K = len(wells)
    n = np.empty(K); st = np.empty(K); so = np.empty(K); ss = np.empty(K)
    off = np.empty(K); shp = np.empty(K); flat = np.empty(K)
    for i, w in enumerate(wells):
        e = np.asarray(preds[w["wid"]], np.float64) - np.asarray(w["target_tvt"], np.float64)
        nn = len(e); o = float(e.mean())
        n[i] = nn; st[i] = float((e ** 2).sum()); so[i] = nn * o * o
        ss[i] = float(((e - o) ** 2).sum()); off[i] = o
        shp[i] = float(np.sqrt(((e - o) ** 2).mean()))
        fe = np.asarray(w["target_tvt"], np.float64) - float(w["last_tvt"])
        flat[i] = float(np.sqrt((fe ** 2).mean()))
    return dict(n=n, st=st, so=so, ss=ss, off=off, shape_i=shp, flat_i=flat)


def pool_from(c, idx=None):
    n, st, so, ss = c["n"], c["st"], c["so"], c["ss"]
    if idx is not None:
        n, st, so, ss = n[idx], st[idx], so[idx], ss[idx]
    N = n.sum()
    return dict(total=float(np.sqrt(st.sum() / N)), offset=float(np.sqrt(so.sum() / N)),
                shape=float(np.sqrt(ss.sum() / N)), n=int(N), n_wells=int(len(n)))


def main():
    t0 = time.time()
    dev = P3.PL.get_device()
    wells = P3.PL.load_wells()
    assets = P3.PL.load_fold_assets(wells, device=dev)
    flat = P3.PL.flat_cv(wells)
    print(f"[V1] wells={len(wells)} device={dev} flat_cv={flat:.4f} (expect 15.9099)", flush=True)

    # ---------- (1) 予測を独立に再計算(キャッシュ不使用) ----------
    val = P3.predict_valset(wells, assets, dev)
    print(f"[V1] val preds recomputed ({time.time()-t0:.0f}s)", flush=True)
    train = {}
    for off in (1, 2, 3, 4):
        train[off] = P3.predict_trainset(wells, assets, dev, use_fold_offset=off)
        print(f"[V1] train offset={off} recomputed ({time.time()-t0:.0f}s)", flush=True)

    dv = P3.decompose_offset_shape(val, wells)
    dt1 = P3.decompose_offset_shape(train[1], wells)
    print(f"[V1] VAL   total={dv['total']:.4f} offset={dv['offset']:.4f} shape={dv['shape']:.4f}  n={dv['n']}")
    print(f"[V1] TRAIN total={dt1['total']:.4f} offset={dt1['offset']:.4f} shape={dt1['shape']:.4f}  (offset=1)")

    # 恒等式 offset^2+shape^2=total^2
    hy_v = float(np.hypot(dv["offset"], dv["shape"]))
    hy_t = float(np.hypot(dt1["offset"], dt1["shape"]))
    # offset SSE 比率
    cv = per_well_sse(val, wells); ct1 = per_well_sse(train[1], wells)
    frac_v = float(cv["so"].sum() / cv["st"].sum())
    frac_t = float(ct1["so"].sum() / ct1["st"].sum())

    # ---------- (3) 頑健性: 4 train-fold ----------
    tr_all = {off: P3.decompose_offset_shape(train[off], wells) for off in (1, 2, 3, 4)}
    shape_list = [tr_all[o]["shape"] for o in (1, 2, 3, 4)]
    offset_list = [tr_all[o]["offset"] for o in (1, 2, 3, 4)]
    total_list = [tr_all[o]["total"] for o in (1, 2, 3, 4)]
    # 4fold ensemble(平均予測)
    ens = {w["wid"]: np.mean([train[o][w["wid"]] for o in (1, 2, 3, 4)], axis=0) for w in wells}
    d_ens = P3.decompose_offset_shape(ens, wells)

    # ---------- (2) 核心判定フラグ ----------
    core = dict(
        train_shape_ge_5=bool(dt1["shape"] >= 5.0),           # in-sample shape が 0 に程遠い
        train_shape_near_floor=bool(abs(dt1["shape"] - 6.61) < 1.5),  # 床近傍(≈val/床)
        val_shape_near_floor=bool(abs(dv["shape"] - 6.61) < 0.5),
        train_offset_still_nugget=bool(dt1["offset"] >= 7.0),  # in-sample でも offset ~8
        offset_dominates_val=bool(frac_v > 0.5),               # 誤差の過半が offset
        offset_dominates_train=bool(frac_t > 0.5),
        shape_gap=float(dv["shape"] - dt1["shape"]),
        offset_gap=float(dv["offset"] - dt1["offset"]),
        total_gap=float(dv["total"] - dt1["total"]),
    )

    # ---------- (4) bootstrap gap CI(井単位, 独立) ----------
    B = 2000; rng = np.random.default_rng(424242); K = len(wells)
    bg = {"total": [], "offset": [], "shape": []}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        Nn = (cnt * cv["n"]).sum()
        for k, key in (("total", "st"), ("offset", "so"), ("shape", "ss")):
            v = np.sqrt((cnt * cv[key]).sum() / Nn)
            t = np.sqrt((cnt * ct1[key]).sum() / Nn)
            bg[k].append(v - t)
    boot = {}
    for k in ("total", "offset", "shape"):
        a = np.array(bg[k])
        boot[k] = dict(mean=float(a.mean()), lo=float(np.percentile(a, 2.5)), hi=float(np.percentile(a, 97.5)))
        print(f"[V1] boot gap {k:>7}: {boot[k]['mean']:+.3f}  95%CI[{boot[k]['lo']:+.3f},{boot[k]['hi']:+.3f}]")

    # ---------- 帯別(flat_rmse で分割, D1 定義と同じ)----------
    edges = [0, 8, 12, 18, np.inf]; labels = ["<8", "8-12", "12-18", "18+"]
    band_idx = np.digitize(cv["flat_i"], edges[1:-1])
    bands = {}
    for b, lab in enumerate(labels):
        idx = np.where(band_idx == b)[0]
        if len(idx) == 0:
            continue
        pv = pool_from(cv, idx); pt = pool_from(ct1, idx)
        bands[lab] = dict(n_wells=int(len(idx)), val_shape=pv["shape"], train_shape=pt["shape"],
                          val_offset=pv["offset"], train_offset=pt["offset"],
                          shape_gap=pv["shape"] - pt["shape"], offset_gap=pv["offset"] - pt["offset"])
        print(f"[V1] band {lab:>5} nwell={len(idx):3d} | val shape={pv['shape']:.3f} off={pv['offset']:.3f} | "
              f"train shape={pt['shape']:.3f} off={pt['offset']:.3f} | shape_gap={pv['shape']-pt['shape']:+.3f}")

    # ---------- 図 ----------
    plt = P3.PL.setup_jp_font()
    figd = HERE / "figs"; figd.mkdir(exist_ok=True)

    # (a) val vs train 分解 + 4-fold train spread
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    cats = ["total", "offset\n(nugget)", "shape\n(登録)"]
    vv = [dv["total"], dv["offset"], dv["shape"]]; tv = [dt1["total"], dt1["offset"], dt1["shape"]]
    x = np.arange(3); wd = 0.36
    b1 = ax[0].bar(x - wd/2, vv, wd, label="VAL (honest OOF)", color="#c0392b")
    b2 = ax[0].bar(x + wd/2, tv, wd, label="TRAIN (in-sample)", color="#2e86de")
    ax[0].axhline(6.61, ls="--", c="gray", lw=1); ax[0].text(1.6, 6.72, "shape床6.61", color="gray", fontsize=8)
    for bs in (b1, b2):
        for r in bs:
            ax[0].text(r.get_x()+r.get_width()/2, r.get_height()+0.08, f"{r.get_height():.2f}", ha="center", fontsize=8)
    ax[0].set_xticks(x); ax[0].set_xticklabels(cats); ax[0].set_ylabel("pooled RMSE (ft)")
    ax[0].set_title("V1(a) VAL vs TRAIN 分解 (全773, 独立再計算)"); ax[0].legend(); ax[0].set_ylim(0, 13)

    # (b) 4 train-fold の shape/offset(1fold の癖でない)
    xo = np.arange(4)
    ax[1].plot(xo, shape_list, "o-", color="#2e86de", label="train shape")
    ax[1].plot(xo, offset_list, "s-", color="#8e44ad", label="train offset")
    ax[1].axhline(dv["shape"], ls="--", c="#c0392b", lw=1); ax[1].text(0, dv["shape"]+0.1, f"VAL shape {dv['shape']:.2f}", color="#c0392b", fontsize=8)
    ax[1].axhline(dv["offset"], ls="--", c="#c0392b", lw=1); ax[1].text(0, dv["offset"]+0.1, f"VAL offset {dv['offset']:.2f}", color="#c0392b", fontsize=8)
    ax[1].set_xticks(xo); ax[1].set_xticklabels([f"off={o}" for o in (1,2,3,4)])
    ax[1].set_ylabel("pooled RMSE (ft)"); ax[1].set_title("V1(b) 4 train-fold 頑健性(in-sample)")
    ax[1].legend(); ax[1].set_ylim(4.5, 10)
    fig.tight_layout(); fig.savefig(figd / "verify_D1_bars.png"); plt.close(fig)

    # ---------- 判定 ----------
    exp = dict(val_total=11.3089, val_offset=9.174, val_shape=6.613,
               train_total=9.997, train_offset=8.194, train_shape=5.727)
    got = dict(val_total=dv["total"], val_offset=dv["offset"], val_shape=dv["shape"],
               train_total=dt1["total"], train_offset=dt1["offset"], train_shape=dt1["shape"])
    max_abs_dev = max(abs(got[k] - exp[k]) for k in exp)
    reproduce = max_abs_dev < 0.01

    res = dict(
        probe="verify_D1", used_cache=False, used_probe_D1=False,
        n_wells=len(wells), n_pts=int(cv["n"].sum()), flat_cv=flat,
        val=dv, train_offset1=dt1,
        reproduce=dict(got=got, expect=exp, max_abs_dev=max_abs_dev, match=reproduce),
        hypot=dict(val=hy_v, val_total=dv["total"], train=hy_t, train_total=dt1["total"]),
        offset_sse_fraction=dict(val=frac_v, train=frac_t),
        train_4fold=dict(shape=shape_list, offset=offset_list, total=total_list,
                         shape_mean=float(np.mean(shape_list)), shape_std=float(np.std(shape_list)),
                         offset_mean=float(np.mean(offset_list)), offset_std=float(np.std(offset_list)),
                         ensemble=d_ens),
        core=core, gap=dict(total=core["total_gap"], offset=core["offset_gap"], shape=core["shape_gap"]),
        bootstrap=dict(B=B, gap_ci=boot),
        bands=bands,
        elapsed_s=time.time()-t0,
    )
    json.dump(res, open(HERE / "res_verify_D1.json", "w"), indent=2, default=float)
    print(f"[V1] reproduce match={reproduce} max_abs_dev={max_abs_dev:.5f}")
    print(f"[V1] hypot val={hy_v:.4f} vs total={dv['total']:.4f} | offset_frac val={frac_v:.3f} train={frac_t:.3f}")
    print(f"[V1] 4-fold train shape={[round(s,3) for s in shape_list]} std={np.std(shape_list):.4f}; "
          f"offset={[round(o,3) for o in offset_list]} std={np.std(offset_list):.4f}; ens shape={d_ens['shape']:.3f}")
    print(f"[V1] wrote res_verify_D1.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

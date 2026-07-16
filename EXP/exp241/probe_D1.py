"""
exp241 D1 — train/val の offset/shape 分解を形式化・深掘り(中核の安価診断)。

問い: WARP は「幾何条件付き波形登録」情報をフル活用できているか = capacity律速か情報律速か。
D1 の切り分け: 各 fold model を『自分の訓練井』でも予測(in-sample=TRAIN)し、honest OOF(=VAL)と
offset(井別レベルoffset=nugget)/ shape(登録残差)に分解して比較する。

  train_shape ≈ val_shape ≈ 床       → 登録は in-sample でも床まで学習済 = capacity 余地なし(情報律速)
  train_shape ≪ val_shape            → 過学習(capacity で shape の train は下がるが val は床で頭打ち)
  train_offset も高いまま(≈nugget)  → 井別 offset は入力から予測不能(訓練した井でも当てられない=情報限界)

出力: res_D1.json / figs/D1_*.png
device は解析なので CPU(P3.PL.get_device())。
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib3 as P3

torch.set_num_threads(8)
PRED_CACHE = HERE / "D1_preds_cache.pkl"


# ---------- per-well SSE 成分(pooling / bootstrap を高速化)----------
def per_well_components(preds, wells):
    """各井の (n, sse_total, sse_offset, sse_shape, off, shape_i, total_i) を返す。
    pooled: total=sqrt(Σsse_t/Σn), offset=sqrt(Σsse_o/Σn), shape=sqrt(Σsse_s/Σn)。"""
    n = np.empty(len(wells)); st = np.empty(len(wells)); so = np.empty(len(wells)); ss = np.empty(len(wells))
    off = np.empty(len(wells)); shp = np.empty(len(wells)); tot = np.empty(len(wells))
    for i, w in enumerate(wells):
        e = preds[w["wid"]] - w["target_tvt"]
        nn = len(e); o = float(np.mean(e))
        n[i] = nn; st[i] = float(np.sum(e ** 2)); so[i] = nn * o ** 2
        ss[i] = float(np.sum((e - o) ** 2)); off[i] = o
        shp[i] = float(np.sqrt(np.mean((e - o) ** 2))); tot[i] = float(np.sqrt(np.mean(e ** 2)))
    return dict(n=n, sse_t=st, sse_o=so, sse_s=ss, off=off, shape_i=shp, total_i=tot)


def pool(comp, idx=None):
    n = comp["n"]; st = comp["sse_t"]; so = comp["sse_o"]; ss = comp["sse_s"]
    if idx is not None:
        n = n[idx]; st = st[idx]; so = so[idx]; ss = ss[idx]
    N = n.sum()
    return dict(total=float(np.sqrt(st.sum() / N)), offset=float(np.sqrt(so.sum() / N)),
                shape=float(np.sqrt(ss.sum() / N)), n=int(N), n_wells=len(n))


def main():
    t0 = time.time()
    dev = P3.PL.get_device()
    wells = P3.PL.load_wells()
    assets = P3.PL.load_fold_assets(wells, device=dev)
    print(f"[D1] wells={len(wells)} device={dev}", flush=True)

    # ---------- 予測(val + 4 train-fold offset)。cache ----------
    if PRED_CACHE.exists():
        preds_all = joblib.load(PRED_CACHE)
        print("[D1] loaded pred cache", flush=True)
    else:
        preds_all = {}
        preds_all["val"] = P3.predict_valset(wells, assets, dev)
        print(f"[D1] val preds done ({time.time()-t0:.0f}s)", flush=True)
        for off in (1, 2, 3, 4):
            preds_all[f"train{off}"] = P3.predict_trainset(wells, assets, dev, use_fold_offset=off)
            print(f"[D1] train offset={off} preds done ({time.time()-t0:.0f}s)", flush=True)
        joblib.dump(preds_all, PRED_CACHE)

    val = preds_all["val"]
    tr1 = preds_all["train1"]  # canonical in-sample (README 予備値 = offset1)

    # ---------- 手順1: 再現確認 ----------
    dv = P3.decompose_offset_shape(val, wells)
    dt = P3.decompose_offset_shape(tr1, wells)
    print(f"[D1] VAL   total={dv['total']:.4f} offset={dv['offset']:.4f} shape={dv['shape']:.4f} (expect 11.3089/9.174/6.613)")
    print(f"[D1] TRAIN total={dt['total']:.4f} offset={dt['offset']:.4f} shape={dt['shape']:.4f} (expect 9.997/8.194/5.727)")
    flat = P3.PL.flat_cv(wells)

    comp_val = per_well_components(val, wells)
    comp_tr1 = per_well_components(tr1, wells)

    # ---------- 手順5: 4 train-fold 頑健性 ----------
    train_offsets = {}
    for off in (1, 2, 3, 4):
        train_offsets[off] = P3.decompose_offset_shape(preds_all[f"train{off}"], wells)
    # 4-fold 平均予測(ensemble)での分解 = 1fold の癖でないかの追加確認(ens は shape が下がりうる)
    ens = {}
    for w in wells:
        wid = w["wid"]
        ens[wid] = np.mean([preds_all[f"train{o}"][wid] for o in (1, 2, 3, 4)], axis=0)
    d_ens = P3.decompose_offset_shape(ens, wells)
    # 4 single-fold train 指標の平均・spread(頑健性=spread が小)
    tr_means = {k: float(np.mean([train_offsets[o][k] for o in (1, 2, 3, 4)])) for k in ("total", "offset", "shape")}
    tr_stds = {k: float(np.std([train_offsets[o][k] for o in (1, 2, 3, 4)])) for k in ("total", "offset", "shape")}

    # ---------- 手順3: 難易度帯別(flat_rmse: <8/8-12/12-18/18+)----------
    flat_i = np.array([float(np.sqrt(np.mean((w["target_tvt"] - w["last_tvt"]) ** 2))) for w in wells])
    edges = [0, 8, 12, 18, np.inf]
    labels = ["<8", "8-12", "12-18", "18+"]
    band_idx = np.digitize(flat_i, edges[1:-1])  # 0..3
    bands = {}
    for b, lab in enumerate(labels):
        idx = np.where(band_idx == b)[0]
        if len(idx) == 0:
            continue
        pv = pool(comp_val, idx); pt = pool(comp_tr1, idx)
        bands[lab] = dict(n_wells=int(len(idx)), n_pts=pv["n"],
                          val=pv, train=pt,
                          shape_gap=pv["shape"] - pt["shape"],
                          offset_gap=pv["offset"] - pt["offset"],
                          total_gap=pv["total"] - pt["total"])
        print(f"[D1] band {lab:>5} nwell={len(idx):3d} | val shape={pv['shape']:.3f} off={pv['offset']:.3f} "
              f"tot={pv['total']:.3f} | train shape={pt['shape']:.3f} off={pt['offset']:.3f} | shape_gap={pv['shape']-pt['shape']:+.3f}")

    # ---------- 手順4: bootstrap(井単位, B=2000)で total/shape/offset gap の CI ----------
    B = 2000
    rng = np.random.default_rng(20260715)
    N = len(wells)
    boot = {k: {"val": [], "train": [], "gap": []} for k in ("total", "offset", "shape")}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        Nn = (cnt * comp_val["n"]).sum()
        for k, sse_key in (("total", "sse_t"), ("offset", "sse_o"), ("shape", "sse_s")):
            v = np.sqrt((cnt * comp_val[sse_key]).sum() / Nn)
            t = np.sqrt((cnt * comp_tr1[sse_key]).sum() / Nn)
            boot[k]["val"].append(v); boot[k]["train"].append(t); boot[k]["gap"].append(v - t)
    boot_ci = {}
    for k in ("total", "offset", "shape"):
        d = {}
        for which in ("val", "train", "gap"):
            arr = np.array(boot[k][which])
            d[which] = dict(mean=float(arr.mean()),
                            lo=float(np.percentile(arr, 2.5)), hi=float(np.percentile(arr, 97.5)))
        boot_ci[k] = d
        g = d["gap"]
        print(f"[D1] boot gap {k:>7}: mean={g['mean']:+.3f} 95%CI[{g['lo']:+.3f},{g['hi']:+.3f}]")

    # ---------- 図 ----------
    plt = P3.PL.setup_jp_font()
    figdir = HERE / "figs"; figdir.mkdir(exist_ok=True)

    # (a) VAL/TRAIN の offset/shape/total 棒
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    cats = ["total", "offset\n(nugget)", "shape\n(登録)"]
    vv = [dv["total"], dv["offset"], dv["shape"]]
    tv = [dt["total"], dt["offset"], dt["shape"]]
    x = np.arange(3); wd = 0.36
    b1 = ax.bar(x - wd/2, vv, wd, label="VAL (honest OOF)", color="#c0392b")
    b2 = ax.bar(x + wd/2, tv, wd, label="TRAIN (in-sample)", color="#2e86de")
    ax.axhline(6.61, ls="--", c="gray", lw=1); ax.text(2.35, 6.75, "shape床6.61", color="gray", fontsize=8)
    ax.axhline(flat, ls=":", c="green", lw=1); ax.text(0.0, flat+0.1, f"flat持続 {flat:.2f}", color="green", fontsize=8)
    for bs in (b1, b2):
        for r in bs:
            ax.text(r.get_x()+r.get_width()/2, r.get_height()+0.08, f"{r.get_height():.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel("pooled RMSE (ft)")
    ax.set_title("D1 (a) VAL vs TRAIN の offset/shape/total 分解 (全773井)")
    ax.legend(); ax.set_ylim(0, max(vv)+2); fig.tight_layout()
    fig.savefig(figdir / "D1_a_val_train_bars.png"); plt.close(fig)

    # (b) 帯別 shape gap
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    labs = list(bands.keys()); xb = np.arange(len(labs))
    vs = [bands[l]["val"]["shape"] for l in labs]; ts = [bands[l]["train"]["shape"] for l in labs]
    b1 = ax.bar(xb - wd/2, vs, wd, label="VAL shape", color="#c0392b")
    b2 = ax.bar(xb + wd/2, ts, wd, label="TRAIN shape", color="#2e86de")
    for l, xi in zip(labs, xb):
        ax.text(xi, max(bands[l]["val"]["shape"], bands[l]["train"]["shape"])+0.2,
                f"gap {bands[l]['shape_gap']:+.2f}\nn={bands[l]['n_wells']}", ha="center", fontsize=8)
    ax.axhline(6.61, ls="--", c="gray", lw=1)
    ax.set_xticks(xb); ax.set_xticklabels([f"帯 {l}" for l in labs]); ax.set_ylabel("shape RMSE (ft)")
    ax.set_title("D1 (b) 難易度帯別(flat_rmse)の shape: VAL vs TRAIN")
    ax.legend(); fig.tight_layout(); fig.savefig(figdir / "D1_b_band_shape_gap.png"); plt.close(fig)

    # (c) 井別 val vs train shape 散布
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    colors = {"<8": "#27ae60", "8-12": "#2980b9", "12-18": "#e67e22", "18+": "#c0392b"}
    band_lab_i = np.array([labels[b] for b in band_idx])
    for lab in labels:
        m = band_lab_i == lab
        ax.scatter(comp_tr1["shape_i"][m], comp_val["shape_i"][m], s=10, alpha=0.5,
                   color=colors[lab], label=f"帯 {lab} (n={m.sum()})")
    mx = max(comp_val["shape_i"].max(), comp_tr1["shape_i"].max()) * 1.02
    ax.plot([0, mx], [0, mx], "k--", lw=1, label="y=x")
    ax.set_xlabel("TRAIN (in-sample) 井別 shape RMSE (ft)")
    ax.set_ylabel("VAL (honest OOF) 井別 shape RMSE (ft)")
    ax.set_title("D1 (c) 井別 shape: VAL vs TRAIN")
    ax.legend(fontsize=8); ax.set_xlim(0, mx); ax.set_ylim(0, mx); fig.tight_layout()
    fig.savefig(figdir / "D1_c_wellwise_shape_scatter.png"); plt.close(fig)

    # ---------- res_D1.json ----------
    res = dict(
        probe="D1",
        n_wells=len(wells), n_pts=int(comp_val["n"].sum()),
        flat_cv=flat,
        val=dv, train_offset1=dt,
        reproduce_check=dict(val_total=dv["total"], expect_val_total=11.3089,
                             train_total=dt["total"], expect_train_total=9.997,
                             val_shape=dv["shape"], expect_val_shape=6.613,
                             train_shape=dt["shape"], expect_train_shape=5.727,
                             val_offset=dv["offset"], expect_val_offset=9.174,
                             train_offset=dt["offset"], expect_train_offset=8.194,
                             hypot_val=float(np.hypot(dv["offset"], dv["shape"]))),
        gap=dict(total=dv["total"]-dt["total"], offset=dv["offset"]-dt["offset"], shape=dv["shape"]-dt["shape"]),
        train_4fold=dict(per_offset=train_offsets, mean=tr_means, std=tr_stds, ensemble=d_ens),
        bands=bands,
        bootstrap=dict(B=B, ci=boot_ci),
        shape_floor_ref=6.61, linear_floor_ref=6.70,
        elapsed_s=time.time()-t0,
    )
    json.dump(res, open(HERE / "res_D1.json", "w"), indent=2, default=float)
    print(f"[D1] wrote res_D1.json ({time.time()-t0:.0f}s)")
    print(f"[D1] robustness: 4 train-fold shape = {[round(train_offsets[o]['shape'],3) for o in (1,2,3,4)]} "
          f"(mean {tr_means['shape']:.3f} std {tr_stds['shape']:.3f}); ensemble shape {d_ens['shape']:.3f}")


if __name__ == "__main__":
    main()

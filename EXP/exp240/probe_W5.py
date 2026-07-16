"""
W5 — 計算トレース: 代表井で予測が「どう組み上がるか」を IG 分解で段階再構成する。
    flat(last_tvt) → +cumsum(inc_baseline) → +cumsum(ig_geom) → +cumsum(ig_gr) → +cumsum(ig_tw)=full
各段の真値への寄せ(RMSE 低下)を per-well で測り、GR駆動 cumsum を 真 dEGFDL(地層面うねり)/水平GR と重ねる。
当たり井: GR駆動が地層うねりを追う。大外し井: 急変位期に GR駆動が無反応(under-warp)。平坦井: GR駆動が架空ステップ。
出力: figs/W5_*.png, res_W5.json
"""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import probe_lib2 as P2

N_STEPS = 64                      # completeness_rel < ~0.011 を確保
HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figs")
os.makedirs(FIGDIR, exist_ok=True)

# 代表井(EXP/exp228/wells.csv): 当たり/大外し/平坦/断層/WARP>PF
WELLS_REP = [
    ("2c0c4a4e", "当たり(win)"),
    ("a959858c", "大外し(big-miss)"),
    ("ed6436d6", "平坦(flat)"),
    ("ccedb12b", "断層(fault)"),
    ("efe96181", "WARP>PF"),
]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def corr(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    dev = P2.PL.get_device()
    wells = P2.PL.load_wells()
    wd = {w["wid"]: w for w in wells}
    assets = P2.PL.load_fold_assets(wells, device=dev)

    # gate: honest OOF / flat 検算
    _, cv = P2.PL.honest_oof(wells, assets, dev)
    flatcv = P2.PL.flat_cv(wells)
    print(f"[W5] gate honest OOF={cv:.4f} (expect 11.3089) | flat={flatcv:.4f} (expect 15.9099)")

    results = {"gate": {"honest_oof": cv, "flat_cv": flatcv, "n_steps": N_STEPS}, "wells": {}}
    traces = {}   # 図用に per-well の系列を保持

    for wid, label in WELLS_REP:
        w = wd[wid]; a = assets[w["fold"]]
        true = w["target_tvt"].astype(np.float64)
        last = float(w["last_tvt"])
        md = w["features"][:, 11].astype(np.float64)          # md_since (ft, PS基準)
        hgr = w["features"][:, 0].astype(np.float64)          # 水平 GR(raw)

        ig = P2.grouped_ig_increment(a["model"], w["features"], w["tw_tokens"], a["norm"], dev, n_steps=N_STEPS)
        assert ig["completeness_rel"] < 0.05, f"{wid} comp_rel={ig['completeness_rel']}"

        # 段階再構成(cumsum で TVT に積み上げ)
        c_base = np.cumsum(ig["inc_baseline"])
        c_geom = np.cumsum(ig["ig_geom"])
        c_gr = np.cumsum(ig["ig_gr"])
        c_tw = np.cumsum(ig["ig_tw"])

        st_flat = np.full_like(true, last)
        st_base = last + c_base
        st_geom = st_base + c_geom
        st_gr = st_geom + c_gr
        st_full = st_gr + c_tw                                # = last + cumsum(inc_full)

        # honest predict と full の一致確認(IG 分解の忠実性)
        pred = P2.PL.predict_well(a["model"], w, a["norm"], dev).astype(np.float64)
        full_match = rmse(st_full, pred)

        # 段階別 RMSE
        r_flat = rmse(st_flat, true)
        r_base = rmse(st_base, true)
        r_geom = rmse(st_geom, true)
        r_gr = rmse(st_gr, true)
        r_full = rmse(st_full, true)

        # 物理: dEGFDL 累積(地層面うねり) と 幾何が担う -cumsum(dZ)
        deg = P2.compute_dEGFDL(w)                            # dEGFDL(s)=dTVT+dZ
        cdeg = np.cumsum(deg)                                 # 地層面うねり(相対, ft)
        z_rel = w["features"][:, 7].astype(np.float64)
        dz = np.concatenate([[0.0], np.diff(z_rel)])
        cdz = np.cumsum(dz)                                   # 坑井の縦移動(相対)
        true_delta = true - last                             # 真の TVT 変化
        # ★GRゲートが担う正味の補正量 = 幾何段まで積んだ後に残る真の残差
        resid_after_geom = true_delta - (c_base + c_geom)

        # GR駆動 が 担うべき残差を追えているか(★正しく符号付いた主指標)
        corr_gr_resid = corr(c_gr, resid_after_geom)
        # 参考: 幾何グループ(z_rel 含む)が地層面うねりの主部を吸収するため
        #        GR駆動 vs 生 dEGFDL は符号反転する
        corr_gr_deg = corr(c_gr, cdeg)
        corr_geom_deg = corr(c_geom, cdeg)
        corr_geom_negdz = corr(c_geom, -cdz)
        corr_full_true = corr(st_full - last, true_delta)

        results["wells"][wid] = dict(
            label=label, fold=int(w["fold"]), n_eval=int(w["n_eval"]),
            last_tvt=last, completeness_rel=float(ig["completeness_rel"]),
            full_vs_predict_rmse=full_match,
            stage_rmse=dict(flat=r_flat, base=r_base, geom=r_geom, gr=r_gr, full=r_full),
            stage_reduction=dict(  # 各段が真値へ寄せた量(RMSE低下, +で改善)
                base=r_flat - r_base, geom=r_base - r_geom, gr=r_geom - r_gr, tw=r_gr - r_full,
                total=r_flat - r_full),
            gr_driven=dict(
                rmse_reduction=r_geom - r_gr,             # GR段の真値寄せ(+で改善,-で悪化)
                cumsum_std=float(np.std(c_gr)),           # GR駆動の振幅
                corr_with_resid=corr_gr_resid,            # ★担うべき残差への追従(正符号=正しい向き)
                resid_std=float(np.std(resid_after_geom)),  # 残差の大きさ(GRが必要とされる量)
                corr_with_dEGFDL=corr_gr_deg,             # 参考(符号反転,下記注記)
                dEGFDL_cumsum_std=float(np.std(cdeg))),   # 地層面うねりの大きさ
            geom_driven=dict(
                cumsum_std=float(np.std(c_geom)),
                corr_with_dEGFDL=corr_geom_deg,           # 幾何が地層面うねり主部を吸収
                corr_with_negdZ=corr_geom_negdz),
            full=dict(corr_with_true_delta=corr_full_true,
                      net_displacement=float(true[-1] - last),
                      pred_displacement=float(st_full[-1] - last),
                      underwarp_ratio=float((st_full[-1] - last) / (true[-1] - last))
                      if abs(true[-1] - last) > 1e-6 else float("nan")),
        )
        traces[wid] = dict(md=md, hgr=hgr, true=true,
                           st_flat=st_flat, st_base=st_base, st_geom=st_geom, st_gr=st_gr, st_full=st_full,
                           c_gr=c_gr, cdeg=cdeg, c_geom=c_geom, cdz=cdz, resid=resid_after_geom)
        print(f"[W5] {wid} {label:16s} flat={r_flat:6.2f} base={r_base:6.2f} geom={r_geom:6.2f} "
              f"gr={r_gr:6.2f} full={r_full:6.2f} | GRred={r_geom - r_gr:+6.2f} "
              f"corr(gr,resid)={corr_gr_resid:+.2f} comp={ig['completeness_rel']:.4f}")

    # ---------- 図 ----------
    plt = P2.PL.setup_jp_font()

    # (a) 5井の段階組み上げ
    fig, axes = plt.subplots(len(WELLS_REP), 1, figsize=(11, 3.0 * len(WELLS_REP)))
    for ax, (wid, label) in zip(axes, WELLS_REP):
        t = traces[wid]; r = results["wells"][wid]["stage_rmse"]
        ax.plot(t["md"], t["true"], color="k", lw=2.2, label="真値 TVT", zorder=5)
        ax.plot(t["md"], t["st_flat"], color="#999999", lw=1.0, ls=":", label=f"flat ({r['flat']:.1f})")
        ax.plot(t["md"], t["st_base"], color="#8c6bb1", lw=1.0, ls="--", label=f"+baseline ({r['base']:.1f})")
        ax.plot(t["md"], t["st_geom"], color="#2c7fb8", lw=1.3, label=f"+幾何 ({r['geom']:.1f})")
        ax.plot(t["md"], t["st_gr"], color="#e6550d", lw=1.3, label=f"+GRゲート ({r['gr']:.1f})")
        ax.plot(t["md"], t["st_full"], color="#31a354", lw=1.6, label=f"full ({r['full']:.1f})")
        ax.set_title(f"{wid} — {label}", fontsize=11)
        ax.set_ylabel("TVT (ft)"); ax.legend(fontsize=7, ncol=3, loc="best")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("MD since PS (ft)")
    fig.suptitle("W5(a) 段階組み上げ: flat→+幾何→+GRゲート→full vs 真値(RMSE は括弧内)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(os.path.join(FIGDIR, "W5_a_stage_buildup.png"), dpi=120)
    plt.close(fig)

    # (b) GR駆動 cumsum vs「GRが担うべき残差(幾何段後)」/ 水平GR
    #     ★残差=true_delta-(base+geom)。GRがこれを追えれば当たり、無反応=under-warp、逆向き=架空。
    sub = ["2c0c4a4e", "efe96181", "a959858c", "ed6436d6"]
    fig, axes = plt.subplots(len(sub), 1, figsize=(11, 3.1 * len(sub)))
    for ax, wid in zip(axes, sub):
        t = traces[wid]; lab = dict(WELLS_REP)[wid]
        ax.plot(t["md"], t["resid"], color="k", lw=2.0, label="GRが担う真の残差 = 真Δ−(幾何段)")
        ax.plot(t["md"], t["c_gr"], color="#e6550d", lw=1.7, label="GR駆動 cumsum")
        gd = results["wells"][wid]["gr_driven"]
        fu = results["wells"][wid]["full"]
        ax.set_title(f"{wid} — {lab} | corr(GR駆動, 残差)={gd['corr_with_resid']:+.2f}  "
                     f"GR振幅={gd['cumsum_std']:.1f} / 残差={gd['resid_std']:.1f} ft  "
                     f"| net真={fu['net_displacement']:+.0f}→予測{fu['pred_displacement']:+.0f}ft", fontsize=9.5)
        ax.set_ylabel("累積変位 (ft)"); ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.25)
        ax.axhline(0, color="#cccccc", lw=0.6)
        ax2 = ax.twinx()
        ax2.plot(t["md"], t["hgr"], color="#bbbbbb", lw=0.6, alpha=0.7, zorder=0)
        ax2.set_ylabel("水平GR (API)", color="#999999", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="#999999", labelsize=7)
    axes[-1].set_xlabel("MD since PS (ft)")
    fig.suptitle("W5(b) GR駆動補正 vs GRが担うべき残差. 当たり/WARP>PF=追従(+0.9) / 大外し=向きは正だが過少(under-warp) / 平坦=逆向き(架空ステップ)", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(os.path.join(FIGDIR, "W5_b_gr_vs_resid.png"), dpi=120)
    plt.close(fig)

    # (c) 段階別 RMSE 低下(積み上げバー)
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{w}\n{dict(WELLS_REP)[w]}" for w, _ in WELLS_REP]
    x = np.arange(len(WELLS_REP)); wdt = 0.62
    stages = ["flat", "base", "geom", "gr", "full"]
    colors = {"flat": "#999999", "base": "#8c6bb1", "geom": "#2c7fb8", "gr": "#e6550d", "full": "#31a354"}
    for i, wid in enumerate([w for w, _ in WELLS_REP]):
        rr = results["wells"][wid]["stage_rmse"]
        vals = [rr[s] for s in stages]
        bx = np.linspace(-wdt / 2, wdt / 2, len(stages))
        for j, s in enumerate(stages):
            ax.bar(x[i] + bx[j], vals[j], width=wdt / len(stages) * 0.92, color=colors[s],
                   label=s if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("stage RMSE (ft, 低いほど真値に近い)")
    ax.set_title("W5(c) 段階別 RMSE(flat→+baseline→+幾何→+GRゲート→full)")
    ax.legend(fontsize=9); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "W5_c_stage_rmse.png"), dpi=120)
    plt.close(fig)

    # 保存
    with open(os.path.join(HERE, "res_W5.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=float)
    print("[W5] wrote res_W5.json + figs/W5_a/b/c")
    return results


if __name__ == "__main__":
    main()

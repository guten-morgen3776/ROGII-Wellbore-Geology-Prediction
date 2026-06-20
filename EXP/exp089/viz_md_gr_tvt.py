#!/usr/bin/env python
"""exp089 — MD–GR–TVT 関係の可視化(モデル化の前段)。

ユーザ要望:
  (1) MD 軸は物理制約(連続性・モメンタム・MD線形ドリフト)を組み込むのにあった方がよい
      → TVT(MD)/GR(MD) を MD 軸で並べ、坑井内の連続構造を見せる。
  (2) その上で TVT-GR がどう関係しているか
      → 相関分布・ΔTVT vs GR/dGR・向き一致・aliasing(縦GR profile)を可視化する。

train 773 井(TVT 全区間既知)を使い、評価ゾーン(TVT_input=NaN)を主対象に図化する。
図は .png、日本語は japanize_matplotlib(CLAUDE.md)。
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "input" / "train"
OUT = Path(__file__).resolve().parent
GEO_COLS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def smooth(a, win=11):
    a = pd.Series(a).interpolate().bfill().ffill().to_numpy()
    if len(a) > win:
        a = savgol_filter(a, win, 2)
    return a


def load_well(case):
    h = pd.read_csv(TRAIN / f"{case}__horizontal_well.csv")
    md = h["MD"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_in = h["TVT_input"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    known = ~np.isnan(tvt_in)
    if known.sum() < 2 or known.all() or np.isnan(tvt).all():
        return None
    ps = int(np.flatnonzero(known)[-1])
    ev = np.isnan(tvt_in)
    if ev.sum() < 5:
        return None
    return dict(case=case, md=md, tvt=tvt, gr=gr, ps=ps, ev=ev,
                tvt_ps=float(tvt[ps]), md_ps=float(md[ps]))


def per_well_stats(w):
    """評価ゾーンでの GR↔TVT 関係指標(corr / 向き一致 / MD線形性 / 連続性)。"""
    ev = w["ev"]
    md, tvt, gr = w["md"][ev], w["tvt"][ev], w["gr"][ev]
    ok = ~np.isnan(gr) & ~np.isnan(tvt)
    md, tvt, gr = md[ok], tvt[ok], gr[ok]
    if len(tvt) < 10:
        return None
    grs = smooth(gr)
    dtvt, dgr = np.diff(tvt), np.diff(grs)
    out = dict(
        case=w["case"], n=len(tvt),
        wander=float(np.ptp(tvt)),                         # 評価ゾーンの TVT 振れ幅
        corr_gr_tvt=float(np.corrcoef(grs, tvt)[0, 1]) if np.std(grs) > 0 else np.nan,
        corr_dgr_dtvt=(float(np.corrcoef(dgr, dtvt)[0, 1])
                       if np.std(dgr) > 0 and np.std(dtvt) > 0 else np.nan),
        sign_agree=float(np.mean(np.sign(dgr) == np.sign(dtvt))),  # 向き一致率(0.5=コイン)
    )
    # MD 線形性: TVT を MD で最小二乗 → 残差 RMS(小さいほど直線ドリフト)
    A = np.polyfit(md - md.mean(), tvt, 1)
    resid = tvt - np.polyval(A, md - md.mean())
    out["lin_resid_rms"] = float(np.sqrt(np.mean(resid ** 2)))
    out["slope_ft_per_kft"] = float(A[0] * 1000.0)         # 傾き(ft / 1000ft MD)
    # 連続性(モメンタム根拠): 2階差の RMS(MD 1ft 刻み前提)
    out["curv_rms"] = float(np.sqrt(np.nanmean(np.diff(tvt, 2) ** 2)))
    return out


def main(n_stat=300):
    cases = sorted(p.name.replace("__horizontal_well.csv", "")
                   for p in TRAIN.glob("*__horizontal_well.csv"))
    # 統計用サンプル(決定論: 先頭から等間隔)
    step = max(1, len(cases) // n_stat)
    sample = cases[::step]
    wells, stats = {}, []
    for c in sample:
        w = load_well(c)
        if w is None:
            continue
        wells[c] = w
        s = per_well_stats(w)
        if s is not None:
            stats.append(s)
    df = pd.DataFrame(stats)
    print(f"[load] sampled {len(sample)} cases, {len(df)} with valid eval-GR stats")

    # ===== 集計サマリ(図の見出しに使う) =====
    summary = dict(
        n_wells=int(len(df)),
        corr_gr_tvt_median=float(df["corr_gr_tvt"].median()),
        corr_gr_tvt_absmean=float(df["corr_gr_tvt"].abs().mean()),
        corr_dgr_dtvt_median=float(df["corr_dgr_dtvt"].median()),
        sign_agree_median=float(df["sign_agree"].median()),
        wander_median=float(df["wander"].median()),
        lin_resid_rms_median=float(df["lin_resid_rms"].median()),
        slope_abs_median=float(df["slope_ft_per_kft"].abs().median()),
        curv_rms_median=float(df["curv_rms"].median()),
    )
    (OUT / "viz_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # 例示井: wander の小/中/大を代表で選ぶ
    dvalid = df.dropna(subset=["wander"]).sort_values("wander")
    qs = [0.15, 0.45, 0.65, 0.8, 0.92, 0.98]
    ex_cases = [dvalid.iloc[int(q * (len(dvalid) - 1))]["case"] for q in qs]

    fig1_examples(ex_cases, wells)
    fig2_relationship(df, wells, ex_cases)
    fig3_md_structure(df, wells, ex_cases)
    print("[done] figures written to", OUT)


# ---------------------------------------------------------------------------
def fig1_examples(ex_cases, wells):
    """例示井: MD 軸で TVT(左) と GR(右) を重ね、PS と評価ゾーンを示す。"""
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))
    for ax, c in zip(axes.ravel(), ex_cases):
        w = wells[c]
        md, tvt, gr, ps = w["md"], w["tvt"], w["gr"], w["ps"]
        ev = w["ev"]
        # 評価ゾーン(+ PS手前 history 少し)にズーム。build の急降下で潰れないように。
        x0 = w["md_ps"] - 0.15 * (md.max() - w["md_ps"])     # PS手前 15% も表示
        win = (md >= x0)
        ev_tvt = tvt[ev]
        pad = max(4.0, 0.15 * np.ptp(ev_tvt))
        ylo, yhi = ev_tvt.min() - pad, ev_tvt.max() + pad
        # 左軸: TVT(既知=灰, 評価=赤)
        ax.plot(md[win & ~ev], tvt[win & ~ev], color="0.5", lw=1.6, label="TVT(既知)")
        ax.plot(md[ev], tvt[ev], color="C3", lw=2.0, label="TVT(評価ゾーン=真値)")
        ax.axhline(w["tvt_ps"], color="C3", ls=":", lw=1.2, alpha=.7, label="persistence(PS横引き)")
        ax.axvline(w["md_ps"], color="k", ls="--", lw=1.2, alpha=.8, label="PS点")
        ax.axvspan(w["md_ps"], md.max(), color="C3", alpha=.05)
        ax.set_xlim(x0, md.max())
        ax.set_ylim(yhi, ylo)              # invert: TVT 下方向が深い
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("TVT (ft)", color="C3")
        ax.tick_params(axis="y", colors="C3")
        # 右軸: GR(同じ MD 窓)
        ax2 = ax.twinx()
        ax2.plot(md[win], smooth(gr)[win], color="C0", lw=1.0, alpha=.75, label="GR(平滑)")
        ax2.set_ylabel("GR (API)", color="C0")
        ax2.tick_params(axis="y", colors="C0")
        ax.set_title(f"{c}  (評価ゾーン wander={np.ptp(ev_tvt):.1f}ft)", fontsize=10)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("図1: MD–GR–TVT(例示井, 評価ゾーンにズーム) — TVT(赤)は滑らかに数十ft ドリフト、GR(青)は激しく変動\n"
                 "(赤帯=評価ゾーン=TVT_input NaN。黒破線=PS。赤点線=persistence。GR の山谷と TVT の上下が対応して見えるか?)",
                 y=1.06, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_md_gr_tvt_examples.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig2_relationship(df, wells, ex_cases):
    """TVT-GR 関係の強さ: 相関分布・向き一致・ΔTVT vs GR 密度。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.hist(df["corr_gr_tvt"].dropna(), bins=30, color="C0", alpha=.8)
    m = df["corr_gr_tvt"].median()
    ax.axvline(m, color="C3", lw=2, label=f"中央値={m:+.3f}")
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_title("評価ゾーン 井別 corr(GR, TVT)\n0 付近に集中 = GR値は TVT絶対位置を語らない(WHICH≈0)")
    ax.set_xlabel("corr(GR, TVT)"); ax.set_ylabel("井数"); ax.legend()

    ax = axes[0, 1]
    ax.hist(df["corr_dgr_dtvt"].dropna(), bins=30, color="C2", alpha=.8)
    m = df["corr_dgr_dtvt"].median()
    ax.axvline(m, color="C3", lw=2, label=f"中央値={m:+.3f}")
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_title("井別 corr(ΔGR, ΔTVT)(変化どうし=向き)\nここに弱信号が残るか?(exp088 モメンタム向きcorr0.43)")
    ax.set_xlabel("corr(ΔGR, ΔTVT)"); ax.set_ylabel("井数"); ax.legend()

    # 向き一致率
    ax = axes[1, 0]
    ax.hist(df["sign_agree"].dropna(), bins=25, color="C4", alpha=.8)
    m = df["sign_agree"].median()
    ax.axvline(m, color="C3", lw=2, label=f"中央値={m:.3f}")
    ax.axvline(0.5, color="k", lw=1, ls="--", label="0.5=コイン")
    ax.set_title("sign(ΔGR)==sign(ΔTVT) 一致率\n0.5 から離れるほど GR が向きを語る")
    ax.set_xlabel("向き一致率"); ax.set_ylabel("井数"); ax.legend()

    # ΔTVT(PS基準) vs 井内zスコアGR の pooled 2D 密度
    ax = axes[1, 1]
    gx, dy = [], []
    for c, w in wells.items():
        ev = w["ev"]
        gr, tvt = w["gr"][ev], w["tvt"][ev]
        ok = ~np.isnan(gr) & ~np.isnan(tvt)
        gr, tvt = gr[ok], tvt[ok]
        if len(gr) < 10 or np.std(gr) == 0:
            continue
        gx.append((gr - gr.mean()) / (gr.std() + 1e-9))
        dy.append(tvt - w["tvt_ps"])
    gx, dy = np.concatenate(gx), np.concatenate(dy)
    hb = ax.hexbin(gx, dy, gridsize=40, cmap="viridis", bins="log",
                   extent=(-3, 3, -np.percentile(np.abs(dy), 99), np.percentile(np.abs(dy), 99)))
    fig.colorbar(hb, ax=ax, label="log 点数")
    ax.axhline(0, color="w", lw=1, ls="--")
    r = np.corrcoef(gx, dy)[0, 1]
    ax.set_title(f"pooled: 井内zGR vs ΔTVT(PS基準)  全体corr={r:+.3f}\n"
                 "縦に広がる=同じGRで様々なΔTVT(aliasing)")
    ax.set_xlabel("GR(井内 z スコア)"); ax.set_ylabel("ΔTVT from PS (ft)")

    fig.suptitle("図2: TVT-GR の関係の強さ — 絶対値(値↔TVT)は≈0、変化/向き(ΔGR↔ΔTVT)に弱信号が残るか",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "fig2_tvt_gr_relationship.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig3_md_structure(df, wells, ex_cases):
    """MD 軸の物理構造(連続性/直線ドリフト/aliasing)= 物理制約の根拠。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) ΔTVT vs MD-from-PS スパゲッティ(多数井)
    ax = axes[0, 0]
    for c, w in wells.items():
        ev = w["ev"]
        ax.plot(w["md"][ev] - w["md_ps"], w["tvt"][ev] - w["tvt_ps"],
                lw=0.5, alpha=.25, color="C0")
    ax.axhline(0, color="k", lw=1, ls="--")
    ax.set_title("(a) ΔTVT vs MD-from-PS(評価ゾーン, 多数井)\n"
                 "0近傍で滑らか=persistence強, ドリフトは概ね単調/直線")
    ax.set_xlabel("MD - MD_PS (ft)"); ax.set_ylabel("ΔTVT from PS (ft)")
    ax.set_ylim(-40, 40)

    # (b) MD線形性: 直線fit残差 RMS の分布
    ax = axes[0, 1]
    ax.hist(df["lin_resid_rms"].dropna(), bins=30, color="C1", alpha=.8)
    m = df["lin_resid_rms"].median()
    ax.axvline(m, color="C3", lw=2, label=f"中央値={m:.2f}ft")
    ax.set_title("(b) TVT を MD で直線fit した残差RMS\n"
                 "小さい=評価ゾーン TVT≈MDの線形(exp087)→ 等速/モメンタム制約が妥当")
    ax.set_xlabel("線形fit残差 RMS (ft)"); ax.set_ylabel("井数"); ax.legend()

    # (c) 連続性: 2階差RMS(モメンタム根拠)
    ax = axes[1, 0]
    ax.hist(np.log10(df["curv_rms"].dropna() + 1e-6), bins=30, color="C5", alpha=.8)
    m = np.log10(df["curv_rms"].median() + 1e-6)
    ax.axvline(m, color="C3", lw=2, label=f"中央値={df['curv_rms'].median():.4f} ft/ft²")
    ax.set_title("(c) |d²TVT/dMD²| RMS(対数軸)\n"
                 "極小=隣接1ftでTVTはほぼ直進→ 物理制約(連続/等速)を強く効かせられる")
    ax.set_xlabel("log10 曲率RMS"); ax.set_ylabel("井数"); ax.legend()

    # (d) typewell 縦GR profile(aliasing): GR(TVT) は非単調
    ax = axes[1, 1]
    for c in ex_cases:
        tw = pd.read_csv(TRAIN / f"{c}__typewell.csv").dropna(subset=["TVT", "GR"]).sort_values("TVT")
        if len(tw) < 5:
            continue
        ax.plot(tw["GR"].to_numpy(), tw["TVT"].to_numpy(), lw=1.0, alpha=.8, label=c[:6])
    ax.invert_yaxis()
    ax.set_title("(d) typewell 縦GR profile: GR(TVT)\n"
                 "1つのGR値に複数TVTが対応=非単射=aliasing(GR→縦位置は反転不能)")
    ax.set_xlabel("GR (API)"); ax.set_ylabel("TVT (ft)"); ax.legend(fontsize=7, ncol=2)

    fig.suptitle("図3: MD 軸の物理構造 — TVTはMDで滑らか/ほぼ直線(連続・等速制約の根拠)。一方 GR(TVT)は非単調=aliasing",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "fig3_md_structure.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""
exp122 追加3 — 全 773 坑井の地質断層を検出し、空間分布を可視化。出力は別フォルダ faults/。

断層の決定的署名(exp122 で 00bbac68 を解剖して発見):
  ある1 MD ステップで **6地層トップ(ANCC/ASTNU/ASTNL/EGFDU/EGFDL/BUDA)が同一量だけ一斉に変位**
  する一方、坑井の実位置 Z は滑らか。恒等式 TVT=地層トップ−Z+C([[exp116-tvt-egfdl-z-identity]])で
  TVT が throw ぶん瞬間ジャンプする。

検出ロジック(MD 連続=dmd≤1.5 のステップのみ; MD ギャップは dip×間隔で偽陽性になるため除外):
  - 各トップの 1 ステップ変位 jump_k を取り、有効トップ≥4 本
  - throw = median(jump_k),  uniformity = max_k|jump_k − throw| ≤ tol(剛体変位=一斉同量)
  - |throw| ≥ min_throw を断層ステップとし、隣接(≤merge_gap ft)を1イベントに統合

可視化:
  fault_map.png         … X-Y 平面に全坑井軌跡(灰)+断層交差点(色=|throw|) = 空間分布の主役
  fault_density.png     … 断層位置の hexbin 密度(断層帯/集積の有無)
  faults_per_well.png   … 坑井あたり断層数ヒスト + ≥1 本の割合
  throw_hist.png        … throw 大きさ分布(符号別)
  fault_position.png    … 坑井内の位置(heel→toe 正規化)と eval/既知ゾーン別
  faults_by_group.png   … typewell-group(フィールド/区画)別 断層数

使い方:
  EXP/exp008/.venv/bin/python EXP/exp122/analyze_faults.py --min-throw 2.0
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

IS_KAGGLE = os.path.exists("/kaggle")
DATA_DIR = ("/kaggle/input/competitions/rogii-wellbore-geology-prediction"
            if IS_KAGGLE else
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "input")))
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "faults")
GROUPS_CSV = os.path.abspath(os.path.join(HERE, "..", "..", "EDA", "typewell_groups.csv"))
TOPS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def detect_faults(df, min_throw, tol_abs=1.0, tol_rel=0.25, min_tops=4,
                  merge_gap=3.0):
    """1 坑井の断層イベントを返す: list of dict(md,x,y,z,tvt,throw,n_tops,frac,in_eval)。"""
    md = df["MD"].to_numpy(float)
    n = len(md)
    if n < 5:
        return []
    tops = [t for t in TOPS if t in df.columns]
    T = np.column_stack([df[t].to_numpy(float) for t in tops]) if tops else None
    if T is None or T.shape[1] < min_tops:
        return []
    dmd = np.diff(md)
    dT = np.diff(T, axis=0)                       # (n-1, ntops) 各トップの1ステップ変位
    valid_tops = np.isfinite(dT).sum(1)
    # 各ステップの代表 throw(有効トップの中央値)と一斉性
    throw = np.full(n - 1, np.nan)
    spread = np.full(n - 1, np.nan)
    for i in range(n - 1):
        v = dT[i][np.isfinite(dT[i])]
        if len(v) >= min_tops:
            m = np.median(v)
            throw[i] = m
            spread[i] = np.max(np.abs(v - m))
    tol = np.maximum(tol_abs, tol_rel * np.abs(throw))
    is_fault = (np.abs(throw) >= min_throw) & (spread <= tol) & \
               (dmd <= 1.5) & (valid_tops >= min_tops)
    idx = np.flatnonzero(is_fault)
    if len(idx) == 0:
        return []
    # 隣接ステップを1イベントに統合(同一断層の重複検出を防ぐ)
    events = []
    cur = [idx[0]]
    for i in idx[1:]:
        if md[i] - md[cur[-1]] <= merge_gap:
            cur.append(i)
        else:
            events.append(cur); cur = [i]
    events.append(cur)

    x = df["X"].to_numpy(float); y = df["Y"].to_numpy(float)
    z = df["Z"].to_numpy(float)
    tvt = df["TVT"].to_numpy(float) if "TVT" in df.columns else np.full(n, np.nan)
    tin = df["TVT_input"].to_numpy(float) if "TVT_input" in df.columns else np.full(n, np.nan)
    out = []
    for ev in events:
        # イベント内で |throw| 最大のステップを代表点に
        j = ev[int(np.argmax(np.abs(throw[ev])))]
        fr = float(md[j] - md[0]) / max(md[-1] - md[0], 1e-9)
        out.append(dict(
            md=float(md[j]), x=float(x[j]), y=float(y[j]), z=float(z[j]),
            tvt=float(tvt[j]) if np.isfinite(tvt[j]) else None,
            throw=float(throw[j]), n_tops=int(valid_tops[j]),
            frac=fr, in_eval=bool(np.isnan(tin[j])),
            edge=bool(fr < 0.02 or fr > 0.98),   # 坑井端=初期化アーティファクトの可能性
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-throw", type=float, default=2.0, help="検出する最小 throw(ft)")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    groups = {}
    if os.path.exists(GROUPS_CSV):
        g = pd.read_csv(GROUPS_CSV)
        groups = dict(zip(g["case"], g["typewell_group"]))

    files = sorted(glob.glob(os.path.join(DATA_DIR, "train", "*__horizontal_well.csv")))
    usecols = ["MD", "X", "Y", "Z", "TVT", "TVT_input"] + TOPS
    fault_rows, well_rows = [], []
    traj_x, traj_y = [], []          # 背景用の軌跡(間引き)
    for f in files:
        well = os.path.basename(f).split("__")[0]
        try:
            df = pd.read_csv(f, usecols=lambda c: c in usecols)
        except Exception:
            continue
        if "TVT" not in df.columns:   # test 形式は除外
            continue
        ev = detect_faults(df, args.min_throw)
        grp = groups.get(well, -1)
        for e in ev:
            e2 = dict(well=well, group=int(grp), **e)
            fault_rows.append(e2)
        xs = df["X"].to_numpy(float); ys = df["Y"].to_numpy(float)
        step = max(len(xs) // 150, 1)
        traj_x.append(xs[::step]); traj_y.append(ys[::step])
        well_rows.append(dict(
            well=well, group=int(grp),
            n_faults=len(ev), n_faults_eval=sum(e["in_eval"] for e in ev),
            max_throw=max((abs(e["throw"]) for e in ev), default=0.0),
            x_mid=float(np.nanmedian(xs)), y_mid=float(np.nanmedian(ys)),
        ))

    faults = pd.DataFrame(fault_rows)
    wells = pd.DataFrame(well_rows)
    faults.to_csv(os.path.join(args.out, "faults.csv"), index=False)
    wells.to_csv(os.path.join(args.out, "well_fault_counts.csv"), index=False)

    n_wells = len(wells)
    n_faults = len(faults)
    n_wells_with = int((wells["n_faults"] > 0).sum())
    summary = dict(
        min_throw=args.min_throw, n_wells=n_wells, n_faults=n_faults,
        n_wells_with_fault=n_wells_with,
        frac_wells_with_fault=round(n_wells_with / max(n_wells, 1), 3),
        mean_faults_per_well=round(n_faults / max(n_wells, 1), 3),
        n_faults_eval=int(faults["in_eval"].sum()) if n_faults else 0,
        throw_median=round(float(faults["throw"].abs().median()), 2) if n_faults else 0,
        throw_max=round(float(faults["throw"].abs().max()), 2) if n_faults else 0,
        counts_by_threshold={
            str(t): int((faults["throw"].abs() >= t).sum()) if n_faults else 0
            for t in [2, 3, 5, 10]},
        n_edge=int(faults["edge"].sum()) if n_faults else 0,
        n_mid=int((~faults["edge"]).sum()) if n_faults else 0,
    )
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("[faults] summary:", json.dumps(summary, ensure_ascii=False))

    # ---------------- 図 ----------------
    fx, fy, fthrow = faults["x"].values, faults["y"].values, faults["throw"].values
    fabs = np.abs(fthrow)

    # fig1: 空間分布マップ(主役)
    fig, ax = plt.subplots(figsize=(11, 10))
    for xs, ys in zip(traj_x, traj_y):
        ax.plot(xs, ys, color="0.85", lw=0.4, zorder=1)
    sc = ax.scatter(fx, fy, c=fabs, s=8 + np.minimum(fabs, 20) * 6, cmap="autumn_r",
                    vmin=args.min_throw, vmax=np.nanpercentile(fabs, 98) if n_faults else 10,
                    edgecolor="k", lw=0.25, zorder=3, alpha=0.9)
    cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02); cb.set_label("断層 |throw| (ft)")
    ax.set_aspect("equal"); ax.set_xlabel("X / Easting (ft)"); ax.set_ylabel("Y / Northing (ft)")
    ax.set_title(f"断層の空間分布  全{n_wells}坑井中 {n_faults}箇所  "
                 f"(|throw|>={args.min_throw}ft, {n_wells_with}井=約{summary['frac_wells_with_fault']*100:.0f}%が断層保有)")
    ax.ticklabel_format(style="plain", useOffset=False)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fault_map.png"), dpi=130)
    plt.close(fig)

    # fig2: hexbin 密度(断層帯の有無)
    fig, ax = plt.subplots(figsize=(11, 10))
    if n_faults:
        hb = ax.hexbin(fx, fy, gridsize=45, cmap="inferno", mincnt=1)
        cb = plt.colorbar(hb, ax=ax, fraction=0.04, pad=0.02); cb.set_label("断層数 / セル")
    ax.set_aspect("equal"); ax.set_xlabel("X / Easting (ft)"); ax.set_ylabel("Y / Northing (ft)")
    ax.set_title("断層交差点の空間密度(集積=断層帯の可能性)")
    ax.ticklabel_format(style="plain", useOffset=False)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fault_density.png"), dpi=130)
    plt.close(fig)

    # fig3: 坑井あたり断層数
    fig, ax = plt.subplots(figsize=(8, 5))
    vc = wells["n_faults"].value_counts().sort_index()
    ax.bar(vc.index, vc.values, color="steelblue", edgecolor="k")
    ax.set_xlabel("1 坑井あたり断層数"); ax.set_ylabel("坑井数")
    ax.set_title(f"坑井あたり断層数  (0本={int((wells['n_faults']==0).sum())}井 / "
                 f">=1本={n_wells_with}井={summary['frac_wells_with_fault']*100:.0f}%)")
    for i, v in zip(vc.index, vc.values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "faults_per_well.png"), dpi=120)
    plt.close(fig)

    # fig4: throw 分布(符号別)
    fig, ax = plt.subplots(figsize=(8, 5))
    if n_faults:
        lim = 20.0
        ax.hist(np.clip(fthrow, -lim, lim), bins=60, color="darkorange", edgecolor="k")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlim(-lim, lim)
        n_out = int((np.abs(fthrow) > lim).sum())
        if n_out:
            ax.text(0.98, 0.95, f"|throw|>{lim:.0f}ft の外れ値 {n_out}件\n(最大 {summary['throw_max']}ft, 坑井端)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    bbox=dict(boxstyle="round", fc="w", alpha=0.7))
    ax.set_xlabel("throw (ft)  正/負 = updip/downdip 変位"); ax.set_ylabel("断層数")
    ax.set_title(f"断層 throw 分布  中央|throw|={summary['throw_median']}ft  "
                 f"(>=2ft:{n_faults} / >=3ft:{summary['counts_by_threshold']['3']} / "
                 f">=5ft:{summary['counts_by_threshold']['5']} / >=10ft:{summary['counts_by_threshold']['10']})")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "throw_hist.png"), dpi=120)
    plt.close(fig)

    # fig5: 坑井内位置(heel→toe)と eval/既知
    fig, ax = plt.subplots(figsize=(8, 5))
    if n_faults:
        ax.hist(faults.loc[~faults["in_eval"], "frac"], bins=25, alpha=0.6,
                label=f"既知ゾーン (n={int((~faults['in_eval']).sum())})", color="gray", edgecolor="k")
        ax.hist(faults.loc[faults["in_eval"], "frac"], bins=25, alpha=0.6,
                label=f"評価ゾーン (n={int(faults['in_eval'].sum())})", color="crimson", edgecolor="k")
    ax.set_xlabel("坑井内の位置 (0=heel … 1=toe)"); ax.set_ylabel("断層数")
    ax.set_title("断層の坑井内位置(評価ゾーン内の断層=予測誤差に直結)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fault_position.png"), dpi=120)
    plt.close(fig)

    # fig6: typewell-group 別 断層数
    fig, ax = plt.subplots(figsize=(12, 5))
    if n_faults and "group" in faults.columns:
        gc = faults[faults["group"] >= 0].groupby("group").size().sort_values(ascending=False)
        ax.bar(np.arange(len(gc)), gc.values, color="teal", edgecolor="k")
        ax.set_xticks(np.arange(len(gc))); ax.set_xticklabels(gc.index, rotation=90, fontsize=7)
    ax.set_xlabel("typewell-group(フィールド/地質区画)"); ax.set_ylabel("断層数")
    ax.set_title("typewell-group 別 断層数(特定区画に集中するか)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "faults_by_group.png"), dpi=120)
    plt.close(fig)

    print(f"[faults] done. {n_faults} faults in {n_wells_with}/{n_wells} wells -> {args.out}")


if __name__ == "__main__":
    main()

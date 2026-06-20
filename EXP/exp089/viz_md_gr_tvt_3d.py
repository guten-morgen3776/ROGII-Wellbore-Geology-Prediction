#!/usr/bin/env python
"""exp089 — fig1(MD–GR–TVT 例示井)の 3D インタラクティブ版。

fig1_md_gr_tvt_examples.png は各井で MD(x)–TVT(赤,左軸)と MD–GR(青,右軸)を 2D で重ねた図。
本スクリプトはそれを **(MD, GR, TVT) の 3D 曲線** に起こし、ブラウザで回転/視点変更できる
HTML(plotly)として出力する。同じ 6 例示井(wander 分位で選択, fig1 と一致)。

各シーン:
  - 灰線 = TVT 既知区間(PS手前 history)の 3D 曲線
  - 赤線 = 評価ゾーン(TVT_input=NaN, 真TVT)の 3D 曲線 ← 予測対象
  - 黒◆ = PS 点
  - 壁の影(projection): GR壁に MD–TVT 影(=fig1 の赤曲線), TVT壁に MD–GR 影(=fig1 の青曲線)
    → 回転して壁を正面に向けると元の 2D 曲線が復元される。
  - 赤点線 = persistence(TVT=PS値一定)= 評価ゾーンで TVT が動かない仮定の面

軸: x=MD(ft) / y=GR(API,平滑) / z=TVT(ft, 下=深い=reversed)。aspectmode='cube' で各軸正規化。

使い方(絶対パス推奨):
  PY=/Users/.../EXP/exp042/.venv/bin/python
  $PY /Users/.../EXP/exp089/viz_md_gr_tvt_3d.py
出力: fig1_md_gr_tvt_3d.html(自己完結=オフラインで開ける)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import viz_md_gr_tvt as V   # load_well / per_well_stats / smooth を再利用(同一例示井)

OUT = Path(__file__).resolve().parent


def pick_example_cases(n_stat=300):
    """fig1 と同一の 6 例示井(wander 分位)を再現。"""
    cases = sorted(p.name.replace("__horizontal_well.csv", "")
                   for p in V.TRAIN.glob("*__horizontal_well.csv"))
    step = max(1, len(cases) // n_stat)
    sample = cases[::step]
    wells, stats = {}, []
    for c in sample:
        w = V.load_well(c)
        if w is None:
            continue
        wells[c] = w
        s = V.per_well_stats(w)
        if s is not None:
            stats.append(s)
    df = pd.DataFrame(stats).dropna(subset=["wander"]).sort_values("wander")
    qs = [0.15, 0.45, 0.65, 0.8, 0.92, 0.98]
    ex = [df.iloc[int(q * (len(df) - 1))]["case"] for q in qs]
    return ex, wells


def well_window(w):
    """fig1 と同じ窓(PS手前 15% + 評価ゾーン)で MD/TVT/GR(平滑) を返す。"""
    md, tvt, gr, ev = w["md"], w["tvt"], w["gr"], w["ev"]
    x0 = w["md_ps"] - 0.15 * (md.max() - w["md_ps"])
    win = md >= x0
    grs = V.smooth(gr)
    sel = win
    return dict(md=md[sel], tvt=tvt[sel], gr=grs[sel], ev=ev[sel],
                md_ps=w["md_ps"], tvt_ps=w["tvt_ps"])


def add_well(fig, w, row, col, showlegend):
    d = well_window(w)
    md, tvt, gr, ev = d["md"], d["tvt"], d["gr"], d["ev"]
    gr = np.nan_to_num(gr, nan=float(np.nanmedian(gr)) if np.isfinite(np.nanmedian(gr)) else 0.0)
    # 壁位置(影を貼る面)
    g_wall = float(np.nanmin(gr)) - 0.04 * (np.nanmax(gr) - np.nanmin(gr) + 1e-6)
    t_wall = float(np.nanmax(tvt)) + 0.06 * (np.ptp(tvt) + 1e-6)   # z reversed→ 深い側の床

    known = ~ev
    # --- 本体 3D 曲線 ---
    fig.add_trace(go.Scatter3d(
        x=md[known], y=gr[known], z=tvt[known], mode="lines",
        line=dict(color="gray", width=5), name="TVT既知(history)",
        legendgroup="known", showlegend=showlegend,
        hovertemplate="MD=%{x:.0f}<br>GR=%{y:.1f}<br>TVT=%{z:.1f}<extra>既知</extra>"),
        row=row, col=col)
    fig.add_trace(go.Scatter3d(
        x=md[ev], y=gr[ev], z=tvt[ev], mode="lines",
        line=dict(color="crimson", width=6), name="TVT評価ゾーン(真値)",
        legendgroup="eval", showlegend=showlegend,
        hovertemplate="MD=%{x:.0f}<br>GR=%{y:.1f}<br>TVT=%{z:.1f}<extra>評価</extra>"),
        row=row, col=col)
    # --- PS 点 ---
    ips = int(np.argmin(np.abs(md - d["md_ps"])))
    fig.add_trace(go.Scatter3d(
        x=[md[ips]], y=[gr[ips]], z=[tvt[ips]], mode="markers",
        marker=dict(size=5, color="black", symbol="diamond"),
        name="PS点", legendgroup="ps", showlegend=showlegend,
        hovertemplate="PS  MD=%{x:.0f}<extra></extra>"), row=row, col=col)
    # --- persistence 面(TVT=PS一定): 評価ゾーンの (MD,GR) に沿って z=tvt_ps ---
    fig.add_trace(go.Scatter3d(
        x=md[ev], y=gr[ev], z=np.full(ev.sum(), d["tvt_ps"]), mode="lines",
        line=dict(color="crimson", width=2, dash="dot"),
        name="persistence(TVT=PS一定)", legendgroup="pers", showlegend=showlegend,
        opacity=0.6, hoverinfo="skip"), row=row, col=col)
    # --- 影: GR壁に MD–TVT(=fig1 赤曲線) ---
    fig.add_trace(go.Scatter3d(
        x=md, y=np.full(len(md), g_wall), z=tvt, mode="lines",
        line=dict(color="crimson", width=2), opacity=0.35,
        name="影: MD–TVT (GR壁)", legendgroup="shtvt", showlegend=showlegend,
        hoverinfo="skip"), row=row, col=col)
    # --- 影: TVT壁(床)に MD–GR(=fig1 青曲線) ---
    fig.add_trace(go.Scatter3d(
        x=md, y=gr, z=np.full(len(md), t_wall), mode="lines",
        line=dict(color="royalblue", width=2), opacity=0.45,
        name="影: MD–GR (TVT壁)", legendgroup="shgr", showlegend=showlegend,
        hoverinfo="skip"), row=row, col=col)


def main():
    ex, wells = pick_example_cases()
    titles = [f"{c[:8]}  (wander={np.ptp(wells[c]['tvt'][wells[c]['ev']]):.1f}ft)" for c in ex]
    fig = make_subplots(rows=2, cols=3,
                        specs=[[{"type": "scene"}] * 3] * 2,
                        subplot_titles=titles, horizontal_spacing=0.02,
                        vertical_spacing=0.06)
    for k, c in enumerate(ex):
        row, col = k // 3 + 1, k % 3 + 1
        add_well(fig, wells[c], row, col, showlegend=(k == 0))

    # 各シーンの軸設定(z=TVT は反転=深いほど下)
    scene_kw = dict(
        xaxis_title="MD (ft)", yaxis_title="GR (API)", zaxis_title="TVT (ft)",
        zaxis=dict(autorange="reversed"), aspectmode="cube",
        camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)))
    fig.update_layout(
        **{f"scene{'' if i == 0 else i+1}": scene_kw for i in range(6)},
        title=dict(text="exp089 図1 の 3D 版 — (MD, GR, TVT) 曲線(回転可)<br>"
                        "<sup>灰=TVT既知 / 赤=評価ゾーン真TVT / 黒◆=PS / 赤点=persistence / "
                        "壁の影=MD–TVT(赤,GR壁)・MD–GR(青,TVT壁)。回転で壁正面=元の2D曲線</sup>",
                   x=0.5, xanchor="center"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.06, x=0.5, xanchor="center"),
        margin=dict(l=0, r=0, t=70, b=0), height=900, width=1500)

    out = OUT / "fig1_md_gr_tvt_3d.html"
    fig.write_html(str(out), include_plotlyjs=True, full_html=True)
    print("[fig] wrote", out, f"({out.stat().st_size/1e6:.1f} MB)")
    print("[open]", out)


if __name__ == "__main__":
    main()

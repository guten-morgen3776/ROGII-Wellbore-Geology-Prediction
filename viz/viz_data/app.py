"""
ROGII - Wellbore Geology Prediction : インタラクティブ・ビジュアライザ

起動:
    streamlit run viz/viz_data/app.py
(リポジトリ直下から実行。input/ を自動参照する)

タブ構成:
    1. 🪨 断面図        … 坑井軌道 + 座標 + 地層断面を1枚に重ねた鉛直断面
    2. 📊 TVT–GR        … 水平GRをTVT軸へ投影しTypewell GRと照合(+last200ft)
    3. 🗺️ 坑道マップ     … 全坑井の水平座標プロット・近傍井の可視化
    4. 📈 ログ vs MD    … TVT/Z/GR/傾斜 を MD 軸で(PS点・評価ゾーン)
    5. 🤝 近傍井比較    … 空間的に近い坑井の TVT 構造を重ねる(オフセット井の活用)
    6. 📐 データセット統計 … well長/評価点数/GR欠損/offset/方位 などの分布
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# 同フォルダの wellbore_data を確実に import できるよう、自分のディレクトリを path に追加
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import wellbore_data as wd

st.set_page_config(page_title="ROGII Wellbore Visualizer", layout="wide")

# ----- 色 -----
C_KNOWN = "#3fb950"   # 既知ゾーン
C_EVAL = "#f0883e"    # 評価ゾーン(予測対象)
C_PS = "#d62728"      # PS点
C_PATH = "#1f4fd6"    # 坑井軌道
C_TW = "#d62728"      # Typewell GR
C_HZ = "#222222"      # 水平 GR


# ======================================================================
# キャッシュ付きロード
# ======================================================================
@st.cache_data(show_spinner=False)
def cached_horizontal(well: str, split: str) -> pd.DataFrame:
    return wd.load_horizontal(well, split)


@st.cache_data(show_spinner=False)
def cached_typewell(well: str, split: str) -> pd.DataFrame:
    return wd.load_typewell(well, split)


@st.cache_data(show_spinner="全坑井インデックスを構築中(初回のみ)…")
def cached_index(split: str):
    return wd.build_index(split)


@st.cache_data(show_spinner=False)
def cached_wells(split: str):
    return wd.list_wells(split)


# ======================================================================
# 図: 1) 断面図(軌道+座標+地層)
# ======================================================================
def fig_cross_section(hw: pd.DataFrame, well: str, fill_layers: bool) -> go.Figure:
    md = hw["MD"].to_numpy(float)
    x = hw["X"].to_numpy(float)
    y = hw["Y"].to_numpy(float)
    z = hw["Z"].to_numpy(float)
    gr = hw["GR"].to_numpy(float) if "GR" in hw.columns else np.full_like(md, np.nan)
    tvt = hw["TVT"].to_numpy(float) if "TVT" in hw.columns else np.full_like(md, np.nan)
    az = wd.azimuth_rad(x, y)
    s = wd.along_azimuth(x, y, az)
    em = wd.eval_mask(hw)
    psi = wd.ps_index(hw)

    fig = go.Figure()

    # --- 地層バンド(あれば。浅い→深い順に塗る) ---
    have_fm = [f for f in wd.FORMATIONS if f in hw.columns]
    if fill_layers and have_fm:
        prev = None
        for f in have_fm:
            zf = hw[f].to_numpy(float)
            col = wd.FORMATION_COLORS.get(f, "#999999")
            rgba = _hex_to_rgba(col, 0.13)
            fig.add_trace(go.Scatter(
                x=s, y=zf, mode="lines", line=dict(width=0),
                fill=("tonexty" if prev is not None else None),
                fillcolor=rgba, name=f"層 {prev}–{f}" if prev else None,
                showlegend=False, hoverinfo="skip",
            ))
            prev = f

    # --- 地層トップ線 ---
    for f in have_fm:
        zf = hw[f].to_numpy(float)
        col = wd.FORMATION_COLORS.get(f, "#999999")
        fig.add_trace(go.Scatter(
            x=s, y=zf, mode="lines", name=f,
            line=dict(color=col, width=1.6),
            hovertemplate=f"{f}<br>s=%{{x:.0f}}ft<br>Z=%{{y:.1f}}ft<extra></extra>",
        ))

    # --- 坑井軌道(既知 / 評価で色分け) ---
    cust = np.column_stack([md, x, y, tvt, gr])
    ht = ("MD=%{customdata[0]:.0f}ft<br>X=%{customdata[1]:.1f} Y=%{customdata[2]:.1f}"
          "<br>Z=%{y:.1f}ft  s=%{x:.0f}ft<br>TVT=%{customdata[3]:.1f}  GR=%{customdata[4]:.1f}<extra></extra>")
    fig.add_trace(go.Scatter(
        x=s[~em], y=z[~em], mode="lines", name="軌道(既知)",
        line=dict(color=C_KNOWN, width=3.2), customdata=cust[~em], hovertemplate=ht,
    ))
    if em.any():
        fig.add_trace(go.Scatter(
            x=s[em], y=z[em], mode="lines", name="軌道(評価ゾーン)",
            line=dict(color=C_EVAL, width=3.2), customdata=cust[em], hovertemplate=ht,
        ))
    # --- PS点 ---
    if psi is not None:
        fig.add_trace(go.Scatter(
            x=[s[psi]], y=[z[psi]], mode="markers", name="PS点",
            marker=dict(color=C_PS, size=13, line=dict(color="white", width=1.5)),
            hovertemplate=f"PS点<br>MD={md[psi]:.0f}ft<extra></extra>",
        ))

    fig.update_layout(
        title=f"鉛直断面(方位 {np.degrees(az):.1f}° / 北基準)  well={well}",
        xaxis_title="沿軸水平距離 s (ft)", yaxis_title="Z = TVD (ft, 海面下)",
        height=620, hovermode="closest", legend=dict(orientation="v", x=1.01, y=1),
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def fig_trajectory_3d(hw: pd.DataFrame, well: str) -> go.Figure:
    em = wd.eval_mask(hw)
    x, y, z = hw["X"].to_numpy(float), hw["Y"].to_numpy(float), hw["Z"].to_numpy(float)
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=x[~em], y=y[~em], z=z[~em], mode="lines",
                               line=dict(color=C_KNOWN, width=5), name="既知"))
    if em.any():
        fig.add_trace(go.Scatter3d(x=x[em], y=y[em], z=z[em], mode="lines",
                                   line=dict(color=C_EVAL, width=5), name="評価ゾーン"))
    psi = wd.ps_index(hw)
    if psi is not None:
        fig.add_trace(go.Scatter3d(x=[x[psi]], y=[y[psi]], z=[z[psi]], mode="markers",
                                   marker=dict(color=C_PS, size=5), name="PS点"))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0),
                      title=f"3D 軌道  well={well}",
                      scene=dict(xaxis_title="X(東)", yaxis_title="Y(北)", zaxis_title="Z(TVD)"))
    return fig


# ======================================================================
# 図: 2) TVT–GR マッチング
# ======================================================================
def fig_gr_match(hw: pd.DataFrame, tw: pd.DataFrame, well: str, calibrate: bool) -> go.Figure:
    has_tvt = "TVT" in hw.columns and hw["TVT"].notna().any()
    tvt = hw["TVT"].to_numpy(float) if has_tvt else hw["TVT_input"].to_numpy(float)
    gr = hw["GR"].to_numpy(float)
    em = wd.eval_mask(hw)
    grid, twg = wd.typewell_interp(tw)
    bounds = wd.typewell_boundaries(tw)
    a, b, corr = wd.gr_calibration(hw, tw) if calibrate else (1.0, 0.0, np.nan)
    gr_cal = a * gr + b

    # zoom 範囲: TVT が深い側 last 200ft
    valid_tvt = tvt[np.isfinite(tvt)]
    if valid_tvt.size:
        tmax = valid_tvt.max()
        zoom = (tmax - 200, tmax)
    else:
        zoom = None

    fig = make_subplots(rows=1, cols=2, shared_yaxes=False,
                        subplot_titles=("全範囲", "toe 付近 (last 200 ft)"),
                        horizontal_spacing=0.08)

    def add_panel(col):
        if grid.size:
            fig.add_trace(go.Scatter(x=twg, y=grid, mode="lines", name="Typewell GR",
                                     line=dict(color=C_TW, width=1.3),
                                     legendgroup="tw", showlegend=(col == 1)), row=1, col=col)
        # 既知ゾーン
        mk = (~em) & np.isfinite(gr_cal) & np.isfinite(tvt)
        fig.add_trace(go.Scatter(x=gr_cal[mk], y=tvt[mk], mode="lines",
                                 name="水平GR(既知)", line=dict(color=C_KNOWN, width=1.1),
                                 legendgroup="hk", showlegend=(col == 1)), row=1, col=col)
        # 評価ゾーン(TVTがあれば真値で、なければ描かない)
        if has_tvt and em.any():
            me = em & np.isfinite(gr_cal) & np.isfinite(tvt)
            fig.add_trace(go.Scatter(x=gr_cal[me], y=tvt[me], mode="lines",
                                     name="水平GR(評価/真値)", line=dict(color=C_EVAL, width=1.1),
                                     legendgroup="he", showlegend=(col == 1)), row=1, col=col)
        # 地層境界の破線
        for name, t0 in bounds.items():
            c = wd.FORMATION_COLORS.get(name, "#888")
            fig.add_hline(y=t0, line=dict(color=c, dash="dash", width=1), row=1, col=col)
            if col == 1:
                fig.add_annotation(x=0, y=t0, text=name, showarrow=False, xref="x domain",
                                   xanchor="left", font=dict(color=c, size=9), row=1, col=col)

    add_panel(1)
    add_panel(2)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=2)
    if zoom:
        fig.update_yaxes(range=[zoom[1], zoom[0]], row=1, col=2)
    fig.update_xaxes(title_text="GR (API)", row=1, col=1)
    fig.update_xaxes(title_text="GR (API)", row=1, col=2)
    cal_txt = f" / キャリブ a={a:.2f} b={b:.1f} corr={corr:.2f}" if calibrate and np.isfinite(corr) else ""
    fig.update_layout(height=640, title=f"GR を TVT 軸へ投影し Typewell と照合  well={well}{cal_txt}",
                      hovermode="closest", margin=dict(l=60, r=20, t=70, b=50))
    return fig


def fig_gr_scatter(hw: pd.DataFrame, tw: pd.DataFrame) -> go.Figure | None:
    """既知ゾーンの 水平GR vs TypewellGR(真TVT) の一致散布図。"""
    if "TVT" not in hw.columns or hw["TVT"].isna().all():
        return None
    tvt = hw["TVT"].to_numpy(float)
    gr = hw["GR"].to_numpy(float)
    em = wd.eval_mask(hw)
    grid, twg = wd.typewell_interp(tw)
    if grid.size == 0:
        return None
    kt, kg = tvt[~em], gr[~em]
    tw_at = np.interp(kt, grid, twg, left=np.nan, right=np.nan)
    m = np.isfinite(kg) & np.isfinite(tw_at)
    if m.sum() < 10:
        return None
    a, b = np.polyfit(kg[m], tw_at[m], 1)
    corr = np.corrcoef(kg[m], tw_at[m])[0, 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a * kg[m] + b, y=tw_at[m], mode="markers",
                             marker=dict(size=4, color="#7b3fb0", opacity=0.4), name="既知点"))
    lim = [min((a * kg[m] + b).min(), tw_at[m].min()), max((a * kg[m] + b).max(), tw_at[m].max())]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="black", dash="dash"), name="y=x"))
    fig.update_layout(height=420, title=f"既知ゾーンの GR 一致 (corr={corr:.2f})",
                      xaxis_title="水平GR(キャリブ後)", yaxis_title="Typewell GR(真TVT)",
                      margin=dict(l=60, r=20, t=50, b=50))
    return fig


# ======================================================================
# 図: 3) 坑道マップ
# ======================================================================
def fig_map(index_df: pd.DataFrame, tracks_df: pd.DataFrame, well: str,
            neigh: pd.DataFrame, color_by: str) -> go.Figure:
    fig = go.Figure()
    # 全軌跡(薄い灰)
    for w, g in tracks_df.groupby("well"):
        if w == well or w in set(neigh["well"]):
            continue
        fig.add_trace(go.Scattergl(x=g["x"], y=g["y"], mode="lines",
                                   line=dict(color="rgba(150,150,150,0.35)", width=1),
                                   hoverinfo="skip", showlegend=False))
    # 重心の散布(色=指定指標)
    cvals = index_df[color_by] if color_by in index_df.columns else None
    if cvals is not None and cvals.notna().any():
        fig.add_trace(go.Scattergl(
            x=index_df["cx"], y=index_df["cy"], mode="markers",
            marker=dict(size=6, color=cvals, colorscale="Viridis",
                        colorbar=dict(title=color_by), showscale=True),
            text=index_df["well"], hovertemplate="%{text}<br>"+color_by+"=%{marker.color:.1f}<extra></extra>",
            name="評価ゾーン重心", showlegend=False))
    # 近傍井の軌跡(色付き)
    for _, r in neigh.iterrows():
        g = tracks_df[tracks_df["well"] == r["well"]]
        fig.add_trace(go.Scattergl(x=g["x"], y=g["y"], mode="lines",
                                   line=dict(color="#2c7fb8", width=2),
                                   name=f"近傍 {r['well']} ({r['dist']:.0f}ft)",
                                   hovertemplate=f"{r['well']}<br>dist={r['dist']:.0f}ft<extra></extra>"))
    # 選択井(強調)
    g = tracks_df[tracks_df["well"] == well]
    fig.add_trace(go.Scattergl(x=g["x"], y=g["y"], mode="lines+markers",
                               line=dict(color=C_PS, width=3.5), marker=dict(size=3),
                               name=f"選択 {well}"))
    fig.update_layout(height=720, title="全坑井 水平座標プロット(灰=全軌跡 / 赤=選択 / 青=近傍)",
                      xaxis_title="X = Easting (ft)", yaxis_title="Y = Northing (ft)",
                      legend=dict(orientation="v", x=0.01, y=0.99, xanchor="left", yanchor="top",
                                  bgcolor="rgba(255,255,255,0.7)", font=dict(size=10)),
                      margin=dict(l=60, r=20, t=50, b=50))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ======================================================================
# 図: 4) ログ vs MD
# ======================================================================
def fig_logs_md(hw: pd.DataFrame, well: str) -> go.Figure:
    md = hw["MD"].to_numpy(float)
    z = hw["Z"].to_numpy(float)
    gr = hw["GR"].to_numpy(float) if "GR" in hw.columns else np.full_like(md, np.nan)
    em = wd.eval_mask(hw)
    psi = wd.ps_index(hw)
    has_tvt = "TVT" in hw.columns and hw["TVT"].notna().any()
    incl = wd.inclination(hw)

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.3, 0.25, 0.25, 0.2],
                        subplot_titles=("TVT (ft)", "Z = TVD (ft)", "GR (API)", "|dZ/dMD| 傾斜"))
    if has_tvt:
        tvt = hw["TVT"].to_numpy(float)
        fig.add_trace(go.Scatter(x=md[~em], y=tvt[~em], mode="lines", line=dict(color=C_KNOWN, width=2),
                                 name="TVT 既知"), row=1, col=1)
        if em.any():
            fig.add_trace(go.Scatter(x=md[em], y=tvt[em], mode="lines", line=dict(color=C_EVAL, width=2),
                                     name="TVT 評価(真値)"), row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=1, col=1)
    else:
        tin = hw["TVT_input"].to_numpy(float)
        fig.add_trace(go.Scatter(x=md, y=tin, mode="lines", line=dict(color=C_KNOWN, width=2),
                                 name="TVT_input(既知のみ)"), row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=1, col=1)

    fig.add_trace(go.Scatter(x=md, y=z, mode="lines", line=dict(color="#8c564b", width=1.3),
                             name="Z"), row=2, col=1)
    fig.add_trace(go.Scatter(x=md, y=gr, mode="lines", line=dict(color="#555", width=0.7),
                             name="GR"), row=3, col=1)
    fig.add_trace(go.Scatter(x=md, y=incl, mode="lines", line=dict(color="#e377c2", width=1),
                             name="傾斜"), row=4, col=1)
    fig.add_hline(y=0.2, line=dict(color="black", dash="dot", width=1), row=4, col=1)

    # PS 点の縦線 + 評価ゾーン網掛け
    if psi is not None:
        ps_md = md[psi]
        for r in range(1, 5):
            fig.add_vline(x=ps_md, line=dict(color=C_PS, dash="dash", width=1.2), row=r, col=1)
        fig.add_vrect(x0=ps_md, x1=md[-1], fillcolor=C_EVAL, opacity=0.07, line_width=0, row="all", col=1)
    fig.update_xaxes(title_text="MD (ft)", row=4, col=1)
    fig.update_layout(height=820, title=f"ログ vs MD  well={well}(縦線=PS点 / 橙網=評価ゾーン)",
                      hovermode="x unified", margin=dict(l=60, r=20, t=60, b=40), showlegend=True)
    return fig


# ======================================================================
# 図: 5) 近傍井比較
# ======================================================================
def fig_neighbor_compare(well: str, split: str, neigh: pd.DataFrame) -> go.Figure:
    """選択井 + 近傍井の TVT を「沿軸水平距離 s」軸で重ねる。空間コヒーレンスの確認。"""
    fig = go.Figure()

    def add_well(w, color, width, name, dash=None):
        hw = cached_horizontal(w, split)
        if "TVT" not in hw.columns or hw["TVT"].isna().all():
            return
        x, y = hw["X"].to_numpy(float), hw["Y"].to_numpy(float)
        tvt = hw["TVT"].to_numpy(float)
        s = wd.along_azimuth(x, y)
        fig.add_trace(go.Scatter(x=s, y=tvt, mode="lines", name=name,
                                 line=dict(color=color, width=width, dash=dash)))

    palette = ["#2c7fb8", "#41ab5d", "#fe9929", "#756bb1", "#c51b8a", "#08519c"]
    for i, (_, r) in enumerate(neigh.iterrows()):
        lvl = r.get("tvt_level", np.nan)
        lbl = f"{r['well']} ({r['dist']:.0f}ft" + (f", lvl{lvl:.0f})" if np.isfinite(lvl) else ")")
        add_well(r["well"], palette[i % len(palette)], 1.4, lbl)
    add_well(well, C_PS, 3.2, f"★選択 {well}")

    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)")
    fig.update_layout(height=620, title="近傍井の TVT 構造を重ねる(沿軸水平距離 s 軸 / オフセット井の活用)",
                      xaxis_title="沿軸水平距離 s (ft)", hovermode="closest",
                      legend=dict(orientation="v", x=1.01, y=1), margin=dict(l=60, r=20, t=60, b=50))
    return fig


# ======================================================================
# 図: 6) データセット統計
# ======================================================================
def fig_dataset_stats(index_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=3, subplot_titles=(
        "well長 (MD範囲, ft)", "評価ゾーン点数 / well", "GR NaN率 / well",
        "offset = eval平均 − last_known (ft)", "方位 azimuth (deg)", "TVTレベル分布 (ft)"))
    df = index_df
    fig.add_trace(go.Histogram(x=df["well_len"], nbinsx=40, marker_color="#4c72b0"), row=1, col=1)
    fig.add_trace(go.Histogram(x=df["n_eval"], nbinsx=40, marker_color="#dd8452"), row=1, col=2)
    fig.add_trace(go.Histogram(x=df["gr_nan"], nbinsx=40, marker_color="#c44e52"), row=1, col=3)
    if df["offset"].notna().any():
        fig.add_trace(go.Histogram(x=df["offset"], nbinsx=60, marker_color="#9467bd"), row=2, col=1)
    fig.add_trace(go.Histogram(x=df["azimuth_deg"], nbinsx=48, marker_color="#55a868"), row=2, col=2)
    if df["tvt_level"].notna().any():
        fig.add_trace(go.Histogram(x=df["tvt_level"], nbinsx=40, marker_color="#8c564b"), row=2, col=3)
    fig.update_layout(height=680, showlegend=False, title="データセット統計(対象 split 全坑井)",
                      margin=dict(l=40, r=20, t=60, b=40), bargap=0.05)
    return fig


# ======================================================================
# ユーティリティ
# ======================================================================
def _hex_to_rgba(hexc: str, alpha: float) -> str:
    h = hexc.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ======================================================================
# サイドバー & メイン
# ======================================================================
def main():
    st.sidebar.title("🛢️ Wellbore Visualizer")
    splits = wd.available_splits()
    split = st.sidebar.selectbox("split", splits, index=0)
    wells = cached_wells(split)
    if not wells:
        st.error(f"{split}/ に坑井が見つかりません。")
        return
    well = st.sidebar.selectbox("坑井 (well)", wells, index=0,
                                help="8文字ハッシュ。型を入力で検索可")

    hw = cached_horizontal(well, split)
    tw = cached_typewell(well, split)
    index_df, tracks_df = cached_index(split)
    neigh_k = st.sidebar.slider("近傍井の数 k", 1, 12, 6)
    neigh = wd.nearest_wells(index_df, well, k=neigh_k)

    # --- サイドバー: 坑井サマリ ---
    psi = wd.ps_index(hw)
    md = hw["MD"].to_numpy(float)
    az = np.degrees(wd.azimuth_rad(hw["X"].to_numpy(float), hw["Y"].to_numpy(float)))
    st.sidebar.markdown("### この坑井")
    st.sidebar.write(pd.Series({
        "行数": len(hw),
        "MD範囲(ft)": f"{md.min():.0f}–{md.max():.0f}",
        "well長(ft)": f"{md.max()-md.min():.0f}",
        "評価点数": int(wd.eval_mask(hw).sum()),
        "PS MD(ft)": f"{md[psi]:.0f}" if psi is not None else "—",
        "方位(deg)": f"{az:.1f}",
        "GR欠損率": f"{hw['GR'].isna().mean():.0%}" if "GR" in hw.columns else "—",
        "地層トップ列": "有" if any(f in hw.columns for f in wd.FORMATIONS) else "無(test)",
    }).astype(str))

    st.title("ROGII – Wellbore Geology Prediction ビジュアライザ")
    st.caption(f"split=**{split}** / well=**{well}** / 全{len(wells)}坑井")

    tabs = st.tabs(["🪨 断面図", "📊 TVT–GR マッチング", "🗺️ 坑道マップ",
                    "📈 ログ vs MD", "🤝 近傍井比較", "📐 データセット統計"])

    # 1) 断面図
    with tabs[0]:
        c1, c2 = st.columns([3, 1])
        with c2:
            st.markdown("**表示オプション**")
            fill = st.checkbox("地層をバンド塗り", value=True)
            show3d = st.checkbox("3D 軌道も表示", value=False)
            st.markdown("**座標(始点→終点)**")
            st.write(pd.DataFrame({
                "始点(heel)": [f"{hw['X'].iloc[0]:.1f}", f"{hw['Y'].iloc[0]:.1f}", f"{hw['Z'].iloc[0]:.1f}"],
                "終点(toe)": [f"{hw['X'].iloc[-1]:.1f}", f"{hw['Y'].iloc[-1]:.1f}", f"{hw['Z'].iloc[-1]:.1f}"],
            }, index=["X(東)", "Y(北)", "Z(TVD)"]))
            if not any(f in hw.columns for f in wd.FORMATIONS):
                st.info("test 坑井は地層トップ列が無いため、軌道のみ表示します。")
        with c1:
            st.plotly_chart(fig_cross_section(hw, well, fill), width="stretch")
        if show3d:
            st.plotly_chart(fig_trajectory_3d(hw, well), width="stretch")

    # 2) TVT–GR マッチング
    with tabs[1]:
        calibrate = st.checkbox("水平GRを既知ゾーンでキャリブ(線形)", value=True,
                                help="水平GRとTypewellGRのスケール差を既知ゾーンで補正")
        st.plotly_chart(fig_gr_match(hw, tw, well, calibrate), width="stretch")
        sc = fig_gr_scatter(hw, tw)
        if sc is not None:
            st.plotly_chart(sc, width="stretch")
        else:
            st.info("評価ゾーンの真TVTが無い(test)ため、一致散布図は省略します。")

    # 3) 坑道マップ
    with tabs[2]:
        color_opts = [c for c in ["tvt_level", "offset", "azimuth_deg", "well_len", "n_eval", "gr_nan"]
                      if c in index_df.columns and index_df[c].notna().any()]
        color_by = st.selectbox("重心の色", color_opts, index=0)
        st.plotly_chart(fig_map(index_df, tracks_df, well, neigh, color_by), width="stretch")
        st.markdown(f"**最近傍 {len(neigh)} 坑井**(評価ゾーン重心間距離)")
        cols = [c for c in ["well", "dist", "tvt_level", "offset", "azimuth_deg", "well_len", "n_eval"]
                if c in neigh.columns]
        st.dataframe(neigh[cols].round(1), width="stretch", hide_index=True)

    # 4) ログ vs MD
    with tabs[3]:
        st.plotly_chart(fig_logs_md(hw, well), width="stretch")

    # 5) 近傍井比較
    with tabs[4]:
        if neigh["tvt_level"].notna().any() or ("TVT" in hw.columns and hw["TVT"].notna().any()):
            st.plotly_chart(fig_neighbor_compare(well, split, neigh), width="stretch")
            st.caption("空間的に近い坑井ほど TVT レベル・傾斜が似る傾向(オフセット井の活用)。"
                       "縦軸 TVT が揃っていれば persistence からの level 補正に使える。")
        else:
            st.info("TVT 真値が無い split のため、近傍井の TVT 重ねは表示できません(train で確認してください)。")

    # 6) データセット統計
    with tabs[5]:
        st.plotly_chart(fig_dataset_stats(index_df), width="stretch")
        st.markdown("**インデックス(全坑井サマリ)**")
        st.dataframe(index_df.round(2), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()

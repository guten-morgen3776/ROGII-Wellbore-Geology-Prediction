"""
ROGII - Wellbore Geology Prediction : オフセット井 空間構造の「過程」ビジュアライザ

exp004(EXP/exp004/exp004_offset_spatial.py)が 1 坑井について

    TVT = -Z + form_f(X,Y) + b_f

をどう組み立てているかを、**近傍探索 → ピックアップ → 平面フィット → ドリフト復元 →
地層統合 → 後処理** の順に 1 ステップずつ可視化する教育用アプリ。

起動:
    streamlit run viz/viz_offset/app.py
(リポジトリ直下から。input/ を自動参照。初回のみ train 全坑井で reference を構築しキャッシュ)

計算は offset_engine.predict_well_traced() が exp004 を忠実再現して返す trace を描くだけ。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# 同フォルダの offset_engine を確実に import できるよう、自分のディレクトリを path に追加
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import offset_engine as oe

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Offset-Spatial プロセス可視化", layout="wide")

# ----- 色 -----
C_KNOWN = "#3fb950"   # 既知ゾーン
C_EVAL = "#f0883e"    # 評価ゾーン(真値)
C_PS = "#d62728"      # PS点 / 対象井
C_FLAT = "#8a8a8a"    # flat persistence(anchor 横引き)
C_PRED = "#1f6feb"    # 空間予測
PALETTE = ["#2c7fb8", "#41ab5d", "#fe9929", "#756bb1", "#c51b8a",
           "#08519c", "#d95f0e", "#1b9e77", "#e7298a", "#66a61e",
           "#7570b3", "#a6761d"]


# ======================================================================
# データ(キャッシュ)
# ======================================================================
@st.cache_resource(show_spinner=False)
def get_reference():
    bar = st.progress(0.0, "train 全坑井から reference(地層トップ点群)を構築中…(初回のみ)")
    ref, cloud = oe.load_reference(use_cache=True, progress=lambda p, m: bar.progress(p, m))
    bar.empty()
    return ref, cloud


@st.cache_data(show_spinner=False)
def list_train_wells():
    return sorted(p.name.split("__")[0]
                  for p in (oe.INPUT / "train").glob("*__horizontal_well.csv"))


@st.cache_data(show_spinner=False)
def get_trace(well: str, k: int, blend_l: float, drift_cap: float) -> dict:
    ref, cloud = get_reference()
    df = pd.read_csv(oe.INPUT / "train" / f"{well}__horizontal_well.csv")
    df = df.dropna(subset=["TVT", "Z", "X", "Y"]).reset_index(drop=True)
    return oe.predict_well_traced(df, well, ref, cloud, k=k, blend_l=blend_l, drift_cap=drift_cap)


def _rgba(hexc: str, a: float) -> str:
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"


# ======================================================================
# ① 全体像
# ======================================================================
def fig_overview(tr: dict) -> go.Figure:
    md, kn, ev = tr["MD"], tr["kn"], tr["ev"]
    anchor, aidx = tr["anchor"], tr["aidx"]
    true = tr["TVT_true"]
    fig = go.Figure()
    if true is not None:
        fig.add_trace(go.Scatter(x=md[kn], y=true[kn], mode="lines",
                                 line=dict(color=C_KNOWN, width=2.4), name="TVT 既知(手がかり)"))
        fig.add_trace(go.Scatter(x=md[ev], y=true[ev], mode="lines",
                                 line=dict(color=C_EVAL, width=2.4), name="TVT 評価ゾーン(真値=当てたい)"))
    fig.add_trace(go.Scatter(x=[md[aidx], md[-1]], y=[anchor, anchor], mode="lines",
                             line=dict(color=C_FLAT, width=1.8, dash="dash"),
                             name=f"flat persistence(PS横引き={anchor:.1f})"))
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.4))
    fig.add_annotation(x=md[aidx], y=anchor, text="PS点", showarrow=True, arrowhead=2,
                       ax=-30, ay=-30, font=dict(color=C_PS))
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)")
    fig.update_layout(height=460, title="問題設定: 緑(既知)から橙(評価)を当てる。flat は PS の値を横引きするだけ",
                      xaxis_title="MD (ft)", hovermode="x unified",
                      margin=dict(l=60, r=20, t=50, b=40), legend=dict(orientation="h", y=1.12))
    return fig


# ======================================================================
# ② 近傍探索(K最近傍オフセット井)
# ======================================================================
def fig_neighbor_map(tr: dict) -> go.Figure:
    dt = tr["dist_table"]
    tx, ty = tr["tx"], tr["ty"]
    neighbors = tr["neighbors"]
    fig = go.Figure()
    # 全 train 坑井の median(灰)
    fig.add_trace(go.Scattergl(x=dt["mx"], y=dt["my"], mode="markers",
                               marker=dict(size=4, color="rgba(150,150,150,0.45)"),
                               text=dt["well"], name="他の train 坑井",
                               hovertemplate="%{text}<br>dist=%{customdata:.0f}ft<extra></extra>",
                               customdata=dt["dist"]))
    # 対象井の軌跡 + median
    fig.add_trace(go.Scattergl(x=tr["Xe"], y=tr["Ye"], mode="lines",
                               line=dict(color=C_PS, width=2), name="対象井 軌跡"))
    fig.add_trace(go.Scattergl(x=[tx], y=[ty], mode="markers", name="対象井 median(探索の基準点)",
                               marker=dict(size=16, color=C_PS, symbol="star",
                                           line=dict(color="white", width=1))))
    # K 近傍を強調 + 基準点から線
    for i, w in enumerate(neighbors):
        r = dt[dt["well"] == w].iloc[0]
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scattergl(x=[tx, r["mx"]], y=[ty, r["my"]], mode="lines",
                                   line=dict(color=col, width=1.2, dash="dot"),
                                   showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scattergl(x=[r["mx"]], y=[r["my"]], mode="markers+text",
                                   marker=dict(size=13, color=col, symbol="diamond",
                                               line=dict(color="white", width=1)),
                                   text=[f"  #{i+1}"], textposition="middle right",
                                   name=f"近傍#{i+1} {w} ({r['dist']:.0f}ft)"))
    fig.update_layout(height=620,
                      title="median (X,Y) のユークリッド距離で K 最近傍を選ぶ(自分は除外)",
                      xaxis_title="X = Easting (ft)", yaxis_title="Y = Northing (ft)",
                      hovermode="closest", margin=dict(l=60, r=20, t=50, b=40),
                      legend=dict(orientation="v", x=1.01, y=1, font=dict(size=10)))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ======================================================================
# ③ オフセット点群(なぜ K≥3 が要るか)
# ======================================================================
def fig_clouds(tr: dict, form: str) -> go.Figure:
    nX, nY, nW = tr["nX"], tr["nY"], tr["nW"]
    pw = tr["pw"]
    neighbors = tr["neighbors"]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("坑井ごと(各井の点は方位に沿いほぼ一直線)",
                                        "距離重み pw = exp(−r / std(r))(足跡に近い点ほど重い)"))
    # 左: 坑井で色分け
    for i, w in enumerate(neighbors):
        m = nW == w
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scattergl(x=nX[m], y=nY[m], mode="markers",
                                   marker=dict(size=5, color=col), name=w,
                                   legendgroup=w, showlegend=True), row=1, col=1)
    # 右: 重みで色分け
    fig.add_trace(go.Scattergl(x=nX, y=nY, mode="markers",
                               marker=dict(size=6, color=pw, colorscale="Inferno",
                                           colorbar=dict(title="pw", x=1.0),
                                           cmin=0, cmax=1),
                               showlegend=False,
                               hovertemplate="pw=%{marker.color:.2f}<extra></extra>"), row=1, col=2)
    # 両パネルに対象井の足跡(median)
    for c in (1, 2):
        fig.add_trace(go.Scattergl(x=tr["Xe"], y=tr["Ye"], mode="lines",
                                   line=dict(color=C_PS, width=1.5),
                                   name="対象井 軌跡", legendgroup="self",
                                   showlegend=(c == 1)), row=1, col=c)
        fig.add_trace(go.Scattergl(x=[tr["tx"]], y=[tr["ty"]], mode="markers",
                                   marker=dict(size=13, color=C_PS, symbol="star"),
                                   name="対象 median", legendgroup="selfm",
                                   showlegend=(c == 1)), row=1, col=c)
    fig.update_xaxes(title_text="X (ft)", row=1, col=1)
    fig.update_xaxes(title_text="X (ft)", row=1, col=2)
    fig.update_yaxes(title_text="Y (ft)", row=1, col=1, scaleanchor="x", scaleratio=1)
    fig.update_yaxes(title_text="Y (ft)", row=1, col=2, scaleanchor="x2", scaleratio=1)
    fig.update_layout(height=560, hovermode="closest", margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="v", x=-0.16, y=1, font=dict(size=10)),
                      title=f"近傍 {len(neighbors)} 井の地層 [{form}] トップ点群(平面図)")
    return fig


# ======================================================================
# ④ 平面フィット form_f(X,Y) = aX + bY + c
# ======================================================================
def fig_plane3d(tr: dict, form: str) -> go.Figure:
    nX, nY, nW = tr["nX"], tr["nY"], tr["nW"]
    fv = tr["cloud_forms"][form]
    coef = tr["coefs"][form]
    a, b, c = coef
    neighbors = tr["neighbors"]
    Xe, Ye = tr["Xe"], tr["Ye"]
    form_all = tr["form_all"][form]

    fig = go.Figure()
    # フィット平面(近傍点 ∪ 対象軌跡 の範囲)
    xs = np.concatenate([nX[np.isfinite(fv)], Xe])
    ys = np.concatenate([nY[np.isfinite(fv)], Ye])
    xx = np.linspace(np.nanmin(xs), np.nanmax(xs), 24)
    yy = np.linspace(np.nanmin(ys), np.nanmax(ys), 24)
    XX, YY = np.meshgrid(xx, yy)
    ZZ = a * XX + b * YY + c
    fig.add_trace(go.Surface(x=xx, y=yy, z=ZZ, opacity=0.45, showscale=False,
                             colorscale="Blues", name="フィット平面", hoverinfo="skip"))
    # 近傍点(坑井で色分け)
    for i, w in enumerate(neighbors):
        m = (nW == w) & np.isfinite(fv)
        fig.add_trace(go.Scatter3d(x=nX[m], y=nY[m], z=fv[m], mode="markers",
                                   marker=dict(size=2.6, color=PALETTE[i % len(PALETTE)]),
                                   name=w))
    # 対象軌跡上で評価した form_f(=平面上の線)
    fig.add_trace(go.Scatter3d(x=Xe, y=Ye, z=form_all, mode="lines",
                               line=dict(color=C_PS, width=5),
                               name=f"対象井で復元した {form} 面"))
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=40, b=0),
                      title=f"{form}: 近傍点群へ距離重み付き1次平面を WLS フィット  "
                            f"depth ≈ ({a:+.4g})X + ({b:+.4g})Y + ({c:+.1f})",
                      scene=dict(xaxis_title="X (東)", yaxis_title="Y (北)",
                                 zaxis_title=f"{form} 深度 (ft)",
                                 aspectmode="cube"),
                      legend=dict(font=dict(size=10)))
    return fig


# ======================================================================
# ⑤ 軌跡へ復元 → 構造ドリフト(平面 form_f が下流でどう効くかの分解つき)
# ======================================================================
def fig_reconstruct(tr: dict, form: str) -> go.Figure:
    """3段で『平面 → 予測』の流れを分解して見せる:
      ① 復元した TVT(p) vs 真値 vs flat
      ② ドリフトの内訳 = 既知の坑跡上下 Δ(−Z) と 平面④の寄与 Δform_f = a·ΔX+b·ΔY
      ③ ①②の合計 = 予測ドリフト と 真ドリフトの一致度
    """
    md, kn, ev = tr["MD"], tr["kn"], tr["ev"]
    anchor, aidx = tr["anchor"], tr["aidx"]
    Ze = tr["Ze"]
    p = tr["pred_per_form"][form]
    form_all = tr["form_all"][form]          # form_f(X,Y) を軌跡上で読んだ値
    true = tr["TVT_true"]

    # ドリフト分解(厳密に p−anchor = dnegZ + dform):
    dnegZ = (-Ze) - (-Ze[aidx])              # 既知の坑跡が PS から縦にどれだけ動いたか
    dform = form_all - form_all[aidx]        # = a·ΔX + b·ΔY … 平面④だけが供給する量
    pred_drift = dnegZ + dform               # ≡ p − anchor

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.40, 0.30, 0.30],
        subplot_titles=(
            f"① 復元した TVT: p = anchor + (−Z + form_f) − (−Z + form_f)|PS  [地層 {form}]",
            "② ドリフトの内訳:  既知の坑跡上下 Δ(−Z)  +  平面④の寄与 Δform_f = a·ΔX + b·ΔY",
            "③ ①②の合計 = 予測ドリフト  vs  真ドリフト(0 の線が flat)"))

    # ── ① TVT ──
    if true is not None:
        fig.add_trace(go.Scatter(x=md[kn], y=true[kn], mode="lines",
                                 line=dict(color=C_KNOWN, width=2), name="真 TVT(既知)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=md[ev], y=true[ev], mode="lines",
                                 line=dict(color=C_EVAL, width=2), name="真 TVT(評価)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[md[aidx], md[-1]], y=[anchor, anchor], mode="lines",
                             line=dict(color=C_FLAT, width=1.4, dash="dash"), name="flat"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=p, mode="lines",
                             line=dict(color=C_PRED, width=1.8), name=f"{form} 予測 p"), row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=1)

    # ── ② ドリフトの2成分(PS からの偏差) ──
    fig.add_trace(go.Scatter(x=md, y=dnegZ, mode="lines",
                             line=dict(color=C_FLAT, width=1.6),
                             name="Δ(−Z) 既知の坑跡(幾何)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=md, y=dform, mode="lines",
                             line=dict(color=C_PRED, width=1.8, dash="dot"),
                             name="Δform_f = a·ΔX+b·ΔY(平面④の寄与)"), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#cccccc", width=1), row=2, col=1)
    # 末尾に「平面が供給する量」と注記
    j = len(md) - 1
    fig.add_annotation(x=md[j], y=dform[j], text="←平面④だけが生む構造勾配",
                       showarrow=False, xanchor="right", yshift=12,
                       font=dict(color=C_PRED, size=10), row=2, col=1)
    fig.update_yaxes(title_text="PS からの偏差 (ft)", row=2, col=1)

    # ── ③ 合計 = 予測ドリフト vs 真 ──
    fig.add_trace(go.Scatter(x=md, y=pred_drift, mode="lines",
                             line=dict(color=C_PRED, width=2),
                             name="予測ドリフト(=②の和)"), row=3, col=1)
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true - anchor, mode="lines",
                                 line=dict(color=C_EVAL, width=1.6), name="真ドリフト"), row=3, col=1)
    fig.add_hline(y=0, line=dict(color=C_FLAT, dash="dash", width=1), row=3, col=1)
    fig.update_yaxes(title_text="ドリフト (ft)", row=3, col=1)

    for r in (1, 2, 3):
        fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=r, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=3, col=1)
    fig.update_layout(height=760, hovermode="x unified", margin=dict(l=60, r=20, t=70, b=40),
                      legend=dict(orientation="h", y=1.10, font=dict(size=10)))
    return fig


# ======================================================================
# ⑥-a 各地層の平面勾配ベクトル(平面④が地層ごとにどんな構造勾配を渡すか)
# ======================================================================
def fig_form_gradients(tr: dict) -> go.Figure:
    """左: 各地層の水平勾配 (a_f, b_f) を原点からの矢印で。軌跡の heel→toe 方向も重ねる。
    右: 軌跡方向に射影した勾配 g∥ = a·sinAz + b·cosAz(これがドリフトの大きさを決める)。"""
    forms = tr["forms_used"]
    coefs = tr["coefs"]
    az = oe.azimuth_rad(tr["Xe"], tr["Ye"])
    ux, uy = float(np.sin(az)), float(np.cos(az))   # 軌跡 heel→toe の (X,Y) 単位ベクトル

    grads = {f: (float(coefs[f][0]), float(coefs[f][1])) for f in forms}
    gmax = max((np.hypot(a, b) for a, b in grads.values()), default=1e-3) or 1e-3
    g_along = {f: a * ux + b * uy for f, (a, b) in grads.items()}

    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.52, 0.48], horizontal_spacing=0.12,
        subplot_titles=("各地層の水平勾配ベクトル (∂depth/∂X, ∂depth/∂Y)",
                        "軌跡方向の勾配  g∥ = a·sinAz + b·cosAz  (ドリフトを生む量)"))

    # 軌跡方向(灰の両矢印, 勾配の最大長にスケール)
    fig.add_trace(go.Scatter(x=[-ux * gmax, ux * gmax], y=[-uy * gmax, uy * gmax],
                             mode="lines", line=dict(color=C_FLAT, width=1.4, dash="dash"),
                             name="軌跡方向 (heel↔toe)"), row=1, col=1)
    # 各地層の勾配ベクトル(原点 → (a,b))
    for f in forms:
        a, b = grads[f]
        col = oe.FORM_COLORS.get(f, "#888")
        fig.add_trace(go.Scatter(x=[0, a], y=[0, b], mode="lines+markers",
                                 line=dict(color=col, width=2.4),
                                 marker=dict(size=[0, 9], color=col, symbol="arrow-up",
                                             angleref="previous"),
                                 name=f, legendgroup=f,
                                 hovertemplate=f"{f}<br>a=%{{x:.4f}}<br>b=%{{y:.4f}}<extra></extra>"),
                      row=1, col=1)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers",
                             marker=dict(size=6, color=C_PS, symbol="x"),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.update_xaxes(title_text="∂depth/∂X (ft/ft)", row=1, col=1, zeroline=True)
    fig.update_yaxes(title_text="∂depth/∂Y (ft/ft)", row=1, col=1, zeroline=True,
                     scaleanchor="x", scaleratio=1)

    # 右: 軌跡方向勾配の棒
    fig.add_trace(go.Bar(x=forms, y=[g_along[f] for f in forms],
                         marker_color=[oe.FORM_COLORS.get(f, "#888") for f in forms],
                         text=[f"{g_along[f]:+.4f}" for f in forms], textposition="outside",
                         showlegend=False,
                         hovertemplate="%{x}<br>g∥=%{y:.4f} ft/ft<extra></extra>"), row=1, col=2)
    fig.add_hline(y=0, line=dict(color="#cccccc", width=1), row=1, col=2)
    fig.update_yaxes(title_text="g∥ (ft/ft)", row=1, col=2)
    fig.update_layout(height=470, margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="v", x=1.02, y=1, font=dict(size=10)),
                      title=f"6地層の構造勾配(矢印が重なるほど『平行な地層』→ 予測が一致)  方位={np.degrees(az):+.0f}°")
    return fig


# ======================================================================
# ⑥-b アンカー b_f の役割(地層ごとの定数オフセットを PS で消す)
# ======================================================================
def fig_anchor_collapse(tr: dict) -> go.Figure:
    """左: アンカー前 base_f = −Z + form_f(地層ごとに c だけ縦にズレる)。
    右: アンカー後 p_f(PS で一致 = b_f を消去)。b_f が何を吸収しているかを可視化。"""
    md = tr["MD"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    forms = tr["forms_used"]
    base_d = tr["base"]
    p_d = tr["pred_per_form"]

    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.10,
        subplot_titles=("アンカー前: base_f = −Z + form_f(地層ごとに c だけ縦ズレ)",
                        "アンカー後: p_f = anchor + base_f − base_f|PS(PS で一致)"))
    for f in forms:
        col = oe.FORM_COLORS.get(f, "#888")
        fig.add_trace(go.Scatter(x=md, y=base_d[f], mode="lines",
                                 line=dict(color=col, width=1.2), name=f,
                                 legendgroup=f), row=1, col=1)
        fig.add_trace(go.Scatter(x=md, y=p_d[f], mode="lines",
                                 line=dict(color=col, width=1.2), name=f,
                                 legendgroup=f, showlegend=False), row=1, col=2)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=1, col=1)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=1, col=2)
    fig.add_hline(y=anchor, line=dict(color=C_FLAT, dash="dash", width=1), row=1, col=2)
    fig.add_annotation(x=md[aidx], y=anchor, text="PS=anchor",
                       showarrow=True, arrowhead=2, ax=30, ay=-25,
                       font=dict(color=C_PS, size=10), row=1, col=2)
    fig.update_yaxes(title_text="base_f (ft)", row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT p_f (ft)", row=1, col=2)
    fig.update_xaxes(title_text="MD (ft)", row=1, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=1, col=2)
    fig.update_layout(height=440, hovermode="x unified", margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="v", x=1.02, y=1, font=dict(size=10)))
    return fig


# ======================================================================
# ⑥ 6地層の統合 + アンカー b_f
# ======================================================================
def fig_combine(tr: dict) -> go.Figure:
    md = tr["MD"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    forms = tr["forms_used"]
    true = tr["TVT_true"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.09,
                        specs=[[{"type": "xy"}, {"type": "xy"}]],
                        subplot_titles=("各地層の予測 p_f と 加重平均(太線)",
                                        "重み wts ∝ 1/(knerr+1)"))
    # 左: 各地層 p + 加重平均
    for i, f in enumerate(forms):
        fig.add_trace(go.Scatter(x=md, y=tr["pred_per_form"][f], mode="lines",
                                 line=dict(color=oe.FORM_COLORS.get(f, "#888"), width=1.1),
                                 name=f), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_blend"], mode="lines",
                             line=dict(color="#111111", width=2.6), name="加重平均 pred"), row=1, col=1)
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true, mode="lines",
                                 line=dict(color=C_EVAL, width=1.2, dash="dot"), name="真 TVT"), row=1, col=1)
    fig.add_hline(y=anchor, line=dict(color=C_FLAT, dash="dash", width=1), row=1, col=1)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=1, col=1)
    # 右: 重み棒
    fig.add_trace(go.Bar(x=forms, y=[tr["wts"][f] for f in forms],
                         marker_color=[oe.FORM_COLORS.get(f, "#888") for f in forms],
                         text=[f"{tr['knerr'][f]:.1f}" for f in forms],
                         textposition="outside", name="wts",
                         hovertemplate="%{x}<br>wts=%{y:.3f}<br>knerr=%{text}<extra></extra>"),
                  row=1, col=2)
    fig.update_yaxes(title_text="重み(合計1)", row=1, col=2)
    fig.update_xaxes(title_text="棒上数字 = knerr(既知ゾーンRMSE)", row=1, col=2)
    fig.update_layout(height=560, hovermode="closest", margin=dict(l=60, r=20, t=60, b=40),
                      showlegend=True, legend=dict(orientation="v", x=-0.18, y=1, font=dict(size=10)))
    return fig


# ======================================================================
# ⑦ 後処理(drift cap / flat ブレンド / damp)
# ======================================================================
def fig_postprocess(tr: dict) -> go.Figure:
    md = tr["MD"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    cap = tr["drift_cap"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.34, 0.30, 0.36],
                        subplot_titles=(
                            f"① drift cap: 予測ドリフトを ±{cap:.0f}ft に制限",
                            "② ブレンド重み wgt = damp · exp(−dist/L)(1=空間, 0=flat)",
                            "③ 最終: pred_final = wgt·(cap後) + (1−wgt)·anchor"))
    # ① cap
    fig.add_trace(go.Scatter(x=md, y=tr["drift_raw"], mode="lines",
                             line=dict(color="#bbbbbb", width=1.2), name="cap前 drift"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["drift_capped"], mode="lines",
                             line=dict(color=C_PRED, width=1.8), name="cap後 drift"), row=1, col=1)
    fig.add_hline(y=cap, line=dict(color=C_PS, dash="dot", width=1), row=1, col=1)
    fig.add_hline(y=-cap, line=dict(color=C_PS, dash="dot", width=1), row=1, col=1)
    fig.update_yaxes(title_text="ドリフト(ft)", row=1, col=1)
    # ② wgt
    fig.add_trace(go.Scatter(x=md, y=tr["wgt"], mode="lines",
                             line=dict(color="#8957e5", width=1.8), name="wgt"), row=2, col=1)
    fig.add_hline(y=tr["damp"], line=dict(color=C_PS, dash="dash", width=1), row=2, col=1)
    fig.add_annotation(x=md[aidx], y=tr["damp"], text=f"damp={tr['damp']:.2f}",
                       showarrow=False, yshift=10, font=dict(color=C_PS, size=11), row=2, col=1)
    fig.update_yaxes(title_text="wgt", range=[0, 1.02], row=2, col=1)
    # ③ final
    true = tr["TVT_true"]
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true, mode="lines",
                                 line=dict(color=C_EVAL, width=1.2, dash="dot"), name="真 TVT"), row=3, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_capped"], mode="lines",
                             line=dict(color="#bbbbbb", width=1.2), name="cap後(ブレンド前)"), row=3, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_final"], mode="lines",
                             line=dict(color=C_PRED, width=2), name="pred_final"), row=3, col=1)
    fig.add_hline(y=anchor, line=dict(color=C_FLAT, dash="dash", width=1), row=3, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=3, col=1)
    for r in (1, 2, 3):
        fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.1), row=r, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=3, col=1)
    fig.update_layout(height=760, hovermode="x unified", margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="h", y=1.08))
    return fig


# ======================================================================
# ⑧ 結果
# ======================================================================
def fig_result(tr: dict) -> go.Figure:
    md, kn, ev = tr["MD"], tr["kn"], tr["ev"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    true, pred = tr["TVT_true"], tr["pred_final"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.6, 0.4],
                        subplot_titles=("最終予測 vs 真値 vs flat", "評価ゾーンの誤差(|pred−true|)"))
    if true is not None:
        fig.add_trace(go.Scatter(x=md[kn], y=true[kn], mode="lines",
                                 line=dict(color=C_KNOWN, width=2), name="真 TVT(既知)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=md[ev], y=true[ev], mode="lines",
                                 line=dict(color=C_EVAL, width=2), name="真 TVT(評価)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[md[aidx], md[-1]], y=[anchor, anchor], mode="lines",
                             line=dict(color=C_FLAT, width=1.6, dash="dash"), name="flat"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=pred, mode="lines",
                             line=dict(color=C_PRED, width=2.2), name="空間予測 pred_final"), row=1, col=1)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=1)
    # 誤差
    if true is not None:
        e_sp = np.where(ev, np.abs(pred - true), np.nan)
        e_fl = np.where(ev, np.abs(anchor - true), np.nan)
        fig.add_trace(go.Scatter(x=md, y=e_fl, mode="lines",
                                 line=dict(color=C_FLAT, width=1.2), name="flat 誤差"), row=2, col=1)
        fig.add_trace(go.Scatter(x=md, y=e_sp, mode="lines",
                                 line=dict(color=C_PRED, width=1.6), name="空間 誤差"), row=2, col=1)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=2, col=1)
    fig.update_yaxes(title_text="|誤差| (ft)", row=2, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=2, col=1)
    fig.update_layout(height=720, hovermode="x unified", margin=dict(l=60, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=1.08))
    return fig


# ======================================================================
# メイン
# ======================================================================
def main():
    st.sidebar.title("🧭 Offset-Spatial の過程")
    st.sidebar.caption("exp004 の `TVT = −Z + form_f(X,Y) + b_f` を1ステップずつ可視化")

    wells = list_train_wells()
    default = "0a57a29c" if "0a57a29c" in wells else wells[0]
    well = st.sidebar.selectbox("対象坑井 (train)", wells, index=wells.index(default))

    st.sidebar.markdown("### ハイパーパラメータ(exp004)")
    k = st.sidebar.slider("K(近傍オフセット井の数)", 1, 12, oe.K,
                          help="exp004 採用=3。K≤2 は平面が退化し悪化(③で確認)")
    blend_l = st.sidebar.slider("BLEND_L(flatへ戻すブレンド長 ft)", 1000, 100000,
                                int(oe.BLEND_L), step=1000)
    drift_cap = st.sidebar.slider("DRIFT_CAP(±ドリフト上限 ft)", 10, 300, int(oe.DRIFT_CAP), step=10)

    tr = get_trace(well, k, float(blend_l), float(drift_cap))

    st.title("オフセット井 空間構造で TVT を組み立てる過程")
    st.latex(r"\mathrm{TVT} \;=\; \underbrace{-Z}_{\text{既知}} \;+\; "
             r"\underbrace{\mathrm{form}_f(X,Y)}_{\text{近傍井の地層トップに当てた平面}} \;+\; "
             r"\underbrace{b_f}_{\text{PSで校正(既知ゾーン)}}")

    if not tr.get("ok"):
        st.error(f"この坑井は予測できません: {tr.get('reason')}")
        return

    # サマリ metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("評価点数", f"{int(tr['ev'].sum()):,}")
    c2.metric("近傍井 K", f"{len(tr['neighbors'])}")
    if "rmse_spatial" in tr:
        imp = 100 * (tr["rmse_flat"] - tr["rmse_spatial"]) / tr["rmse_flat"]
        c3.metric("空間予測 RMSE", f"{tr['rmse_spatial']:.3f}",
                  delta=f"{-imp:.1f}% vs flat", delta_color="inverse")
        c4.metric("flat RMSE", f"{tr['rmse_flat']:.3f}")
    st.caption(f"対象=**{well}** / 近傍={tr['neighbors']} / アンカー(PS の TVT_input)={tr['anchor']:.2f}")

    if tr.get("degenerate"):
        st.warning(f"このK設定では退化(理由: {tr.get('reason')})。全行 flat になります。K を増やしてください。")

    tabs = st.tabs(["① 全体像", "② 近傍探索", "③ オフセット点群", "④ 平面フィット form_f",
                    "⑤ 軌跡へ復元", "⑥ 6地層統合 + b_f", "⑦ 後処理", "⑧ 結果"])

    # ① 全体像
    with tabs[0]:
        st.markdown(
            "- 評価ゾーン(橙)でも **X, Y, Z は既知**。隠れているのは **TVT だけ**。\n"
            "- 物理関係 `TVT = −Z + form_f(X,Y) + b_f` で、`b_f` は坑井内ほぼ定数"
            "(std~0.007ft)なので、**地層トップ面 `form_f(X,Y)` さえ分かれば** TVT が復元できる。\n"
            "- `form_f` を横の井戸(オフセット井)の地層トップから空間補間するのがこの手法。\n"
            "- **flat persistence**(灰破線)は PS の値を横に引くだけ。これが取り逃す"
            "**構造ドリフト**(地層が横で上下すること)を ML 無しで拾うのが狙い。")
        st.plotly_chart(fig_overview(tr), width="stretch")
        st.info("以降の ②〜⑦ で、橙(評価ゾーン)の TVT を緑(既知)と近傍井からどう組み立てるかを追う。")

    # ② 近傍探索
    with tabs[1]:
        st.markdown(
            f"**手順1: 近傍探索。** 対象井の median (X,Y)=({tr['tx']:.0f}, {tr['ty']:.0f}) に近い"
            f" train 坑井を **K={k}** 本選ぶ(自分は除外)。距離はユークリッド距離。")
        st.plotly_chart(fig_neighbor_map(tr), width="stretch")
        st.markdown("**距離テーブル(近い順, 先頭 K 本が採用)**")
        dt = tr["dist_table"].head(max(12, k)).copy()
        dt["採用"] = ["✅" if w in tr["neighbors"] else "" for w in dt["well"]]
        st.dataframe(dt[["採用", "well", "dist", "mx", "my"]].round(1),
                     width="stretch", hide_index=True)

    # ③ オフセット点群
    with tabs[2]:
        st.markdown(
            "**手順2: 点群の抽出。** 選んだ近傍井の地層トップを `STEP=25` 行ごとに間引いた"
            "点群を使う。各点には対象井の足跡に近いほど大きい **距離重み `pw`** が付く。")
        form = st.selectbox("地層", oe.FORMS, index=0, key="cloud_form")
        st.plotly_chart(fig_clouds(tr, form), width="stretch")
        st.warning(
            "**なぜ K≥3 か(左図):** 1 本の坑井の点は方位に沿ってほぼ**一直線**に並ぶ。"
            "1〜2 本だけだと平面 `aX+bY+c` が坑井**直交方向の勾配で退化**(不定)し、"
            "横にずれた対象井への外挿が暴れる。K=3 で初めて 2 次元的な広がりが出て平面が安定する"
            "(exp004: K=1→13.99, K=2→12.50, **K=3→12.29**)。左の K スライダで K=1,2 にして③④の暴れを確認。")

    # ④ 平面フィット
    with tabs[3]:
        st.markdown(
            "**手順3: 平面フィット = `form_f(X,Y)`。** 近傍点群へ距離重み付き最小二乗(WLS)で"
            "**1次平面** `depth ≈ aX + bY + c` を当てる(2次曲面は長距離外挿で発散するため1次)。"
            "下の平面が地層トップ面、赤線が対象井の (X,Y) でその面を読んだ値 = 復元した `form_f`。")
        form4 = st.selectbox("地層", oe.FORMS, index=0, key="plane_form")
        st.plotly_chart(fig_plane3d(tr, form4), width="stretch")
        a, b, c = tr["coefs"][form4]
        grad = np.hypot(a, b)
        st.caption(f"{form4}: a(∂depth/∂X)={a:+.5g}, b(∂depth/∂Y)={b:+.5g}, c={c:+.1f} / "
                   f"水平勾配 |∇|={grad:.4f} ft/ft(地層面の傾き)/ フィット点数={tr['npts'][form4]}")
        st.info(
            "**この平面が次の過程(⑤⑥)へ渡すもの**は係数 `(a, b, c)` だけ。"
            "⑤ では対象井の (X,Y) を入れて `form_f` を読み取り、⑥ では地層ごとの `(a, b)` の違いが"
            "そのまま予測の違いになる。`a, b`(傾き)が**構造ドリフトを生み**、`c`(高さ)は次の"
            "アンカー `b_f` で消える — どう効くかを⑤⑥で分解して見せる。")

    # ⑤ 軌跡へ復元
    with tabs[4]:
        st.markdown(
            "**手順4: ④の平面を対象井の軌跡へ復元する。** ここが『平面フィットが下流でどう効くか』の心臓部。"
            "④で得た係数 `(a, b, c)` を、対象井が実際に通る各点の (X,Y) に入れて 1 本の曲線にし、"
            "既知の `−Z` と足し、PS でアンカーして予測 `p` を作る。下の流れ図がその受け渡し:")
        form5 = st.selectbox("地層", oe.FORMS, index=0, key="recon_form")
        a5, b5, _c5 = tr["coefs"][form5]
        st.graphviz_chart(f"""
        digraph G {{
          rankdir=LR; bgcolor="transparent";
          node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
          edge [fontname="Helvetica", fontsize=9, color="#666666"];
          plane  [label="④ 平面フィット\\nform_f(X,Y)=aX+bY+c\\na={a5:+.4f}, b={b5:+.4f}", fillcolor="#dbe9ff"];
          read   [label="軌跡 (X(s),Y(s)) で読む\\nform_f(s)  ← 1本の曲線", fillcolor="#eef5ff"];
          z      [label="−Z(s)\\n既知の坑跡(評価ゾーンも既知)", fillcolor="#e8f7e8"];
          base   [label="base(s) = −Z + form_f", fillcolor="#fff3e0"];
          anch   [label="PS でアンカー (b_f 校正)\\np = anchor + base − base|PS\\nanchor={tr['anchor']:.1f}", fillcolor="#ffe3e3"];
          pred   [label="p(s)\\n予測 TVT", fillcolor="#dbe9ff"];
          plane -> read [label="(a,b,c) を渡す"];
          read -> base;  z -> base;  base -> anch -> pred;
        }}
        """)
        st.markdown(
            "下の3段がその分解:\n"
            "- **① 復元 TVT**: 予測 `p`(青)が真値(橙)・flat(灰破線)とどう違うか。\n"
            "- **② ドリフトの内訳**: PS からのドリフトは厳密に `Δ(−Z)`(灰=既知の坑跡が縦に動いた分・幾何) と "
            "`Δform_f = a·ΔX + b·ΔY`(青点線=**④の平面だけが供給する構造勾配**)の **和**。"
            "つまり平面フィットの下流での唯一の仕事は、この `a·ΔX+b·ΔY` を作ること。\n"
            "- **③ 合計 = 予測ドリフト**(青)と **真ドリフト**(橙)。0 の線が flat。"
            "青が真値(橙)に寄り、flat(0)を超えて動けているほど空間構造の利得。")
        st.plotly_chart(fig_reconstruct(tr, form5), width="stretch")
        # 末端での「大きな2数が打ち消し合う」内訳を具体値で
        Ze = tr["Ze"]; aidx = tr["aidx"]
        fa = tr["form_all"][form5]; j = len(Ze) - 1
        dnegZ = (-Ze[j]) - (-Ze[aidx]); dform = fa[j] - fa[aidx]
        st.caption(
            f"PS 点: −Z={-Ze[aidx]:,.0f}ft, form_f={fa[aidx]:,.0f}ft → base={(-Ze[aidx]+fa[aidx]):,.0f}ft。"
            f"巨大な −Z と form_f が打ち消し合い、残差 base にドリフトが乗る。"
            f"末端(MD最大)では Δform_f={dform:+.1f}ft(平面④) と Δ(−Z)={dnegZ:+.1f}ft(幾何) の和="
            f"予測ドリフト{dform+dnegZ:+.1f}ft → 平面の傾きがズレると、この差し引きが直接ドリフト誤差になる。")

    # ⑥ 6地層統合
    with tabs[5]:
        spread = 0.0
        if len(tr["forms_used"]) > 1:
            arr = np.array([tr["pred_per_form"][f] for f in tr["forms_used"]])
            spread = float(np.max(arr.max(0) - arr.min(0)))
        st.markdown(
            "**手順5: ④の平面を 6 地層ぶん束ね、アンカー `b_f` で校正する。** "
            "④の平面フィットは ANCC〜BUDA の **6 地層それぞれに対して独立に** 行われている"
            "(=6 枚の平面 `form_f`)。⑥ ではこの 6 枚を 1 つの予測へまとめる。流れは 3 つ:")
        st.markdown(
            "**(1) 各地層の平面勾配 → 構造ドリフト。** 平面が下流に渡すのは係数 `(a, b)` の傾き。"
            "対象井の方位に射影した勾配 `g∥ = a·sinAz + b·cosAz` が、その地層のドリフトの強さそのもの。"
            "**矢印が重なる=地層が平行**なら、どの地層を使っても同じドリフトになる。")
        st.plotly_chart(fig_form_gradients(tr), width="stretch")
        st.markdown(
            "**(2) アンカー `b_f` の役割。** 6 地層は深さ `c` が違う(平面の高さオフセット)ので、"
            "アンカー前の `base_f = −Z + form_f` は地層ごとに**縦にズレた平行曲線**(左)。"
            "PS で `− base_f|PS + anchor` すると全地層が PS=anchor に**収束**(右)。"
            "これが `b_f` 校正の中身 — 平面の高さ `c` の不定性を消し、**傾き由来のドリフトだけ**を残す。")
        st.plotly_chart(fig_anchor_collapse(tr), width="stretch")
        st.markdown(
            "**(3) knerr で加重平均。** 各地層の予測 `p_f` を、**既知ゾーンの形状フィット品質** "
            "`knerr`(既知ゾーンの RMSE)が良いものほど重く `wts ∝ 1/(knerr+1)` で平均する"
            f"(アンカーは共通の **PS TVT_input={tr['anchor']:.2f}**)。")
        st.plotly_chart(fig_combine(tr), width="stretch")
        if spread < 1.0 and len(tr["forms_used"]) > 1:
            st.success(
                f"この坑井では 6 地層の予測がほぼ重なる(最大ばらつき {spread:.3f} ft)。"
                "→ (1) の矢印が完全に重なる=6 地層トップが**平行**で平面勾配 (a,b) が同一なため。"
                "つまり『どの地層を使うか』より『**共有の横方向勾配**』が効いている。"
                "対照例として `071d7b45` を選ぶと 6 地層が**非平行**(ばらつき ~9.6ft)で、"
                "(1) の矢印が開き knerr 重みが効くのが見える。")
        elif len(tr["forms_used"]) > 1:
            st.info(
                f"この坑井は 6 地層の予測が **{spread:.1f}ft** ばらつく(=平面勾配が地層ごとに異なる)。"
                "(1) の矢印の開きと、(3) の knerr 重みでどの地層が信頼されているかを見比べてほしい。")

    # ⑦ 後処理
    with tabs[6]:
        st.markdown(
            "**手順6: 頑健化の後処理。** 生の空間予測をそのまま使わず 3 段で守る:\n"
            f"1. **drift cap**: アンカーからのドリフトを ±{drift_cap}ft に制限(外れ値の暴れ止め)。\n"
            f"2. **flat ブレンド**: PS からの外挿距離 dist で `wgt = damp·exp(−dist/L)` を作り、"
            "遠いほど flat に戻す(L=ブレンド長)。\n"
            f"3. **damp**: 既知フィットが悪い坑井(best_knerr={tr['best_kn']:.1f})は "
            f"`damp={tr['damp']:.2f}` で全体を flat 寄りにする。")
        st.plotly_chart(fig_postprocess(tr), width="stretch")
        st.caption(
            f"この坑井: best_knerr={tr['best_kn']:.2f} → damp=clip(1−(best−3)/20, 0.2, 1)"
            f"={tr['damp']:.3f}。つまり空間予測を約 {tr['damp']*100:.0f}% 信頼し、残りは flat。"
            "左の BLEND_L / DRIFT_CAP を動かすと②③の重みと cap が変わる。")

    # ⑧ 結果
    with tabs[7]:
        if "rmse_spatial" in tr:
            imp = 100 * (tr["rmse_flat"] - tr["rmse_spatial"]) / tr["rmse_flat"]
            verdict = "✅ 空間予測が flat に**勝ち**" if tr["rmse_spatial"] < tr["rmse_flat"] \
                else "⚠️ この坑井では flat に**負け**"
            st.markdown(
                f"**結果。** 評価ゾーン RMSE: 空間予測 **{tr['rmse_spatial']:.3f}** vs "
                f"flat **{tr['rmse_flat']:.3f}** → **{imp:+.1f}%**。{verdict}。")
        st.plotly_chart(fig_result(tr), width="stretch")
        st.caption(
            "下段が評価ゾーンの絶対誤差。空間(青)が flat(灰)より下にあるほど勝っている。"
            "exp004 全773坑井では pooled 12.29 vs flat 15.91(−22.7%)、勝ち 602/773 本。")


if __name__ == "__main__":
    main()

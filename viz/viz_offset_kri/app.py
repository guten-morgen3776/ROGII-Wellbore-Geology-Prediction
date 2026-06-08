"""
ROGII - Wellbore Geology Prediction : オフセット井 **Universal Kriging**(exp021)の過程ビジュアライザ
— exp004(IDW 平面)との *差分* を徹底的に可視化する。

exp021(EXP/exp021/exp021_offset_uk.py)は exp004 の物理式

    TVT = -Z + form_f(X,Y) + b_f

の **form_f(X,Y) の推定器だけ** を「IDW 重み付き1次平面」→「Universal Kriging(UK)」へ置換したもの。
このアプリは 1 坑井について、近傍探索 → 点群キャップ → **バリオグラム → 平面 vs クリギング面 →
クリギング重み → form_f 復元/分解 → 6地層統合 → 後処理 → 結果** を、**exp004 平面と並べて**
1ステップずつ見せる。特に「クリギングが平面に対して何を足しているか」を厳密分解で可視化する。

起動:
    streamlit run viz/viz_offset_kri/app.py
(リポジトリ直下から。input/ と EXP/exp021/partA_variogram.json を自動参照。
 初回のみ train 全坑井で reference を構築しキャッシュ)

計算は kriging_engine.predict_well_traced() が exp021 を忠実再現し、同一点で exp004 平面も併走させた
trace を描くだけ(pred_final_uk は exp021.predict_well とビット一致・スモークテスト済)。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import kriging_engine as ke

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Offset Universal-Kriging プロセス可視化", layout="wide")

# ----- 色 -----
C_KNOWN = "#3fb950"   # 既知ゾーン
C_EVAL = "#f0883e"    # 評価ゾーン(真値)
C_PS = "#d62728"      # PS点 / 対象井
C_FLAT = "#8a8a8a"    # flat persistence
C_PLANE = "#9467bd"   # exp004 IDW 平面
C_UK = "#1f6feb"      # exp021 Universal Kriging
C_TREND = "#8a6d3b"   # UK のトレンド成分
C_RESID = "#17a2b8"   # UK の残差クリギング成分
PALETTE = ["#2c7fb8", "#41ab5d", "#fe9929", "#756bb1", "#c51b8a",
           "#08519c", "#d95f0e", "#1b9e77", "#e7298a", "#66a61e"]


# ======================================================================
# データ(キャッシュ)
# ======================================================================
@st.cache_resource(show_spinner=False)
def get_reference():
    bar = st.progress(0.0, "train 全坑井から reference(地層トップ点群)を構築中…(初回のみ)")
    ref, cloud = ke.load_reference(use_cache=True, progress=lambda p, m: bar.progress(p, m))
    bar.empty()
    return ref, cloud


@st.cache_resource(show_spinner=False)
def get_variograms():
    return ke.load_variograms()  # (vgm, meta)


@st.cache_data(show_spinner=False)
def list_train_wells():
    return sorted(p.name.split("__")[0]
                  for p in (ke.INPUT / "train").glob("*__horizontal_well.csv"))


@st.cache_data(show_spinner=False)
def get_trace(well: str, k: int, blend_l: float, drift_cap: float, n_cap: int) -> dict:
    ref, cloud = get_reference()
    vgm, _meta = get_variograms()
    df = pd.read_csv(ke.INPUT / "train" / f"{well}__horizontal_well.csv")
    df = df.dropna(subset=["TVT", "Z", "X", "Y"]).reset_index(drop=True)
    return ke.predict_well_traced(df, well, ref, cloud, vgm, k=k, blend_l=blend_l,
                                  drift_cap=drift_cap, n_cap=n_cap)


def _rgba(hexc: str, a: float) -> str:
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"


# ======================================================================
# ① 全体像(UK / plane / flat / 真値を同時に)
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
                                 line=dict(color=C_EVAL, width=2.4), name="TVT 評価ゾーン(真値)"))
    fig.add_trace(go.Scatter(x=[md[aidx], md[-1]], y=[anchor, anchor], mode="lines",
                             line=dict(color=C_FLAT, width=1.6, dash="dash"),
                             name=f"flat persistence ({anchor:.1f})"))
    if "pred_final_plane" in tr:
        fig.add_trace(go.Scatter(x=md, y=tr["pred_final_plane"], mode="lines",
                                 line=dict(color=C_PLANE, width=1.7, dash="dot"),
                                 name="exp004 平面 予測"))
    if "pred_final_uk" in tr:
        fig.add_trace(go.Scatter(x=md, y=tr["pred_final_uk"], mode="lines",
                                 line=dict(color=C_UK, width=2.2), name="exp021 UK 予測"))
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.4))
    fig.add_annotation(x=md[aidx], y=anchor, text="PS点", showarrow=True, arrowhead=2,
                       ax=-30, ay=-30, font=dict(color=C_PS))
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)")
    fig.update_layout(height=470, xaxis_title="MD (ft)", hovermode="x unified",
                      title="緑(既知)から橙(評価)を当てる。flat=横引き / 紫=exp004平面 / 青=exp021 UK",
                      margin=dict(l=60, r=20, t=50, b=40), legend=dict(orientation="h", y=1.13))
    return fig


# ======================================================================
# ② 近傍探索
# ======================================================================
def fig_neighbor_map(tr: dict) -> go.Figure:
    dt = tr["dist_table"]
    tx, ty = tr["tx"], tr["ty"]
    neighbors = tr["neighbors"]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=dt["mx"], y=dt["my"], mode="markers",
                               marker=dict(size=4, color="rgba(150,150,150,0.45)"),
                               text=dt["well"], name="他の train 坑井",
                               hovertemplate="%{text}<br>dist=%{customdata:.0f}ft<extra></extra>",
                               customdata=dt["dist"]))
    fig.add_trace(go.Scattergl(x=tr["Xe"], y=tr["Ye"], mode="lines",
                               line=dict(color=C_PS, width=2), name="対象井 軌跡"))
    fig.add_trace(go.Scattergl(x=[tx], y=[ty], mode="markers", name="対象井 median(基準点)",
                               marker=dict(size=16, color=C_PS, symbol="star",
                                           line=dict(color="white", width=1))))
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
    fig.update_layout(height=600,
                      title="median (X,Y) のユークリッド距離で K 最近傍を選ぶ(exp004 と同一機構)",
                      xaxis_title="X = Easting (ft)", yaxis_title="Y = Northing (ft)",
                      hovermode="closest", margin=dict(l=60, r=20, t=50, b=40),
                      legend=dict(orientation="v", x=1.01, y=1, font=dict(size=10)))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ======================================================================
# ③ オフセット点群 + N_CAP 間引き
# ======================================================================
def fig_clouds_cap(tr: dict, form: str) -> go.Figure:
    nXf, nYf, nWf = tr["nX_full"], tr["nY_full"], tr["nW_full"]
    nX, nY = tr["nX"], tr["nY"]
    pw = tr["pw"]
    neighbors = tr["neighbors"]
    # 採用された点(キャップ後)の集合(座標一致で判定)
    kept = set(zip(np.round(nX, 3), np.round(nY, 3)))
    is_kept = np.array([(round(x, 3), round(y, 3)) in kept for x, y in zip(nXf, nYf)])

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=(f"N_CAP={tr['n_cap']} 等間隔間引き(灰×=捨てた点)",
                                        "IDW 距離重み pw = exp(−r/std(r))(平面が使う重み)"))
    # 左: 採用/不採用
    fig.add_trace(go.Scattergl(x=nXf[~is_kept], y=nYf[~is_kept], mode="markers",
                               marker=dict(size=5, color="rgba(150,150,150,0.5)", symbol="x"),
                               name=f"間引きで除外 ({int((~is_kept).sum())})"), row=1, col=1)
    for i, w in enumerate(neighbors):
        m = (nWf == w) & is_kept
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scattergl(x=nXf[m], y=nYf[m], mode="markers",
                                   marker=dict(size=6, color=col), name=f"{w}(採用)",
                                   legendgroup=w), row=1, col=1)
    # 右: IDW 重み(キャップ後の点に対して)
    fig.add_trace(go.Scattergl(x=nX, y=nY, mode="markers",
                               marker=dict(size=6, color=pw, colorscale="Inferno",
                                           colorbar=dict(title="pw", x=1.0), cmin=0, cmax=1),
                               showlegend=False,
                               hovertemplate="pw=%{marker.color:.2f}<extra></extra>"), row=1, col=2)
    for c in (1, 2):
        fig.add_trace(go.Scattergl(x=tr["Xe"], y=tr["Ye"], mode="lines",
                                   line=dict(color=C_PS, width=1.5), name="対象井 軌跡",
                                   legendgroup="self", showlegend=(c == 1)), row=1, col=c)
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
                      title=f"近傍 {len(neighbors)} 井の点群 {tr['n_full_pts']}→{tr['n_cap_pts']} 点に間引き"
                            f"(A/B 共通。地層 [{form}] の有限点のみ推定に使用)")
    return fig


# ======================================================================
# ④ バリオグラム(UK の心臓)
# ======================================================================
def fig_variogram(tr: dict, meta: dict) -> go.Figure:
    forms = tr.get("forms_used", ke.FORMS)
    vgm = tr.get("vgm_used", {c: meta["forms"][c]["resid_fit"] for c in ke.FORMS})
    nn = meta["well_spacing_ft"]["nn_median"]
    k3 = meta["well_spacing_ft"]["k3_edge_median"]
    hmax = 4000.0
    hh = np.linspace(0.0, hmax, 220)

    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.11,
        subplot_titles=("UK が使う残差バリオグラム γ(h)(地層別)— 相関の効く距離",
                        "なぜ OK でなく UK か:生場 γ_raw は発散(トレンド支配)・残差はsill"))
    # 左: 残差バリオグラム(地層別)
    for c in forms:
        v = vgm[c]
        g = ke.vgm_curve(v, hh)
        col = ke.FORM_COLORS.get(c, "#888")
        sill = v["c0"] + v["c"]
        fig.add_trace(go.Scatter(x=hh, y=g, mode="lines", line=dict(color=col, width=2),
                                 name=f"{c} ({v['model']})",
                                 hovertemplate=f"{c}<br>h=%{{x:.0f}}ft<br>γ=%{{y:.1f}}<extra></extra>"),
                      row=1, col=1)
    # 代表 sill / nugget の帯(全地層ほぼ一定)
    c0m = float(np.mean([vgm[c]["c0"] for c in forms]))
    sillm = float(np.mean([vgm[c]["c0"] + vgm[c]["c"] for c in forms]))
    fig.add_hline(y=c0m, line=dict(color="#bbbbbb", width=1, dash="dot"), row=1, col=1)
    fig.add_hline(y=sillm, line=dict(color="#bbbbbb", width=1, dash="dash"), row=1, col=1)
    fig.add_annotation(x=hmax, y=c0m, text=f"nugget c0≈{c0m:.0f}(=測定/微細ばらつき)",
                       showarrow=False, xanchor="right", yshift=-10,
                       font=dict(size=10, color="#888"), row=1, col=1)
    fig.add_annotation(x=hmax, y=sillm, text=f"sill≈{sillm:.0f}",
                       showarrow=False, xanchor="right", yshift=10,
                       font=dict(size=10, color="#888"), row=1, col=1)
    # 坑井間隔の参照線
    for xx, lab in ((nn, f"最近接井間隔 {nn}ft"), (k3, f"K=3 端 {k3}ft")):
        fig.add_vline(x=xx, line=dict(color=C_PS, width=1, dash="dot"), row=1, col=1)
        fig.add_annotation(x=xx, y=sillm * 0.30, text=lab, showarrow=False, textangle=-90,
                           font=dict(size=9, color=C_PS), xshift=-7, row=1, col=1)
    fig.update_xaxes(title_text="ラグ距離 h (ft)", row=1, col=1)
    fig.update_yaxes(title_text="セミバリアンス γ(h)", row=1, col=1)

    # 右: raw vs resid の正規化成長(モデルを小ラグで規格化)
    h0 = 50.0
    rep = forms[0] if forms else "ANCC"
    raw = meta["forms"][rep]["raw_fit"]
    res = vgm[rep]
    g_raw = ke.vgm_curve(raw, hh) / max(ke.vgm_curve(raw, np.array([h0]))[0], 1e-9)
    g_res = ke.vgm_curve(res, hh) / max(ke.vgm_curve(res, np.array([h0]))[0], 1e-9)
    fig.add_trace(go.Scatter(x=hh, y=g_raw, mode="lines", line=dict(color="#d62728", width=2.4),
                             name=f"生場 OK γ_raw/γ({h0:.0f}) [{rep}]"), row=1, col=2)
    fig.add_trace(go.Scatter(x=hh, y=g_res, mode="lines", line=dict(color=C_UK, width=2.4),
                             name=f"残差 UK γ_res/γ({h0:.0f}) [{rep}]"), row=1, col=2)
    fig.add_hline(y=1, line=dict(color="#cccccc", width=1), row=1, col=2)
    fig.update_xaxes(title_text="ラグ距離 h (ft)", row=1, col=2)
    fig.update_yaxes(title_text=f"γ(h)/γ({h0:.0f})(規格化成長)", row=1, col=2)
    fig.update_layout(height=480, hovermode="closest", margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="h", y=-0.18, font=dict(size=10)),
                      title="残差は ~8500ft まで相関(坑井間隔を超える)→ 対象井でもクリギング補正が効く")
    return fig


# ======================================================================
# ⑤ 平面 → クリギング面(差分①: 推定器そのもの)
# ======================================================================
def _uk_surface(tr: dict, form: str, n_grid: int = 26):
    """選択地層について、近傍点に UK / IDW平面 を当て、共通グリッド上で両面を評価して返す。"""
    fv = tr["cloud_forms"][form]
    m = np.isfinite(fv)
    Xm, Ym, vm = tr["nX"][m], tr["nY"][m], fv[m]
    Xe, Ye = tr["Xe"], tr["Ye"]
    xs = np.concatenate([Xm, Xe]); ys = np.concatenate([Ym, Ye])
    xx = np.linspace(xs.min(), xs.max(), n_grid)
    yy = np.linspace(ys.min(), ys.max(), n_grid)
    XX, YY = np.meshgrid(xx, yy)
    flat = np.c_[XX.ravel(), YY.ravel()]
    # UK 面
    zz_uk = ke.krige_uk(Xm, Ym, vm, flat[:, 0], flat[:, 1], tr["vgm_used"][form]).reshape(XX.shape)
    # IDW 平面
    a, b, c = tr["coefs"][form]
    zz_pl = a * XX + b * YY + c
    return xx, yy, zz_pl, zz_uk, (Xm, Ym, vm)


def fig_surface3d(tr: dict, form: str) -> go.Figure:
    xx, yy, zz_pl, zz_uk, (Xm, Ym, vm) = _uk_surface(tr, form)
    Xe, Ye = tr["Xe"], tr["Ye"]
    fig = go.Figure()
    fig.add_trace(go.Surface(x=xx, y=yy, z=zz_pl, opacity=0.55, showscale=False,
                             colorscale="Purples", name="exp004 平面", hoverinfo="skip"))
    fig.add_trace(go.Surface(x=xx, y=yy, z=zz_uk, opacity=0.55, showscale=False,
                             colorscale="Blues", name="exp021 UK 面", hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=Xm, y=Ym, z=vm, mode="markers",
                               marker=dict(size=2.6, color="#222"), name=f"{form} 点群"))
    fig.add_trace(go.Scatter3d(x=Xe, y=Ye, z=tr["form_plane"][form], mode="lines",
                               line=dict(color=C_PLANE, width=5), name="対象井で読む 平面 form_f"))
    fig.add_trace(go.Scatter3d(x=Xe, y=Ye, z=tr["form_uk"][form], mode="lines",
                               line=dict(color=C_UK, width=5), name="対象井で読む UK form_f"))
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=44, b=0),
                      title=f"{form}: 紫=IDW 平面(剛直)/ 青=UK 面(点群へ寄る曲面)。"
                            "UK は近傍点に吸い付き、間で曲がる",
                      scene=dict(xaxis_title="X (東)", yaxis_title="Y (北)",
                                 zaxis_title=f"{form} 深度 (ft)", aspectmode="cube"),
                      legend=dict(font=dict(size=10), orientation="h", y=0.0))
    return fig


def fig_surface_diff(tr: dict, form: str) -> go.Figure:
    xx, yy, zz_pl, zz_uk, (Xm, Ym, vm) = _uk_surface(tr, form)
    dz = zz_uk - zz_pl
    Xe, Ye = tr["Xe"], tr["Ye"]
    amp = float(np.nanmax(np.abs(dz))) or 1.0
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=xx, y=yy, z=dz, colorscale="RdBu", zmid=0, zmin=-amp, zmax=amp,
                             colorbar=dict(title="UK−平面 (ft)"),
                             hovertemplate="X=%{x:.0f}<br>Y=%{y:.0f}<br>Δ=%{z:.1f}ft<extra></extra>"))
    fig.add_trace(go.Scatter(x=Xm, y=Ym, mode="markers",
                             marker=dict(size=4, color="rgba(20,20,20,0.55)"),
                             name=f"{form} 点群", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=Xe, y=Ye, mode="lines",
                             line=dict(color=C_PS, width=2.4), name="対象井 軌跡"))
    fig.add_trace(go.Scatter(x=[tr["ax"]], y=[tr["ay"]], mode="markers",
                             marker=dict(size=12, color=C_PS, symbol="star"), name="PS点"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title_text="Y (ft)")
    fig.update_xaxes(title_text="X (ft)")
    fig.update_layout(height=560, margin=dict(l=60, r=20, t=50, b=40), hovermode="closest",
                      title=f"{form}: UK 面 − 平面 の差(空間)。0(白)=平面と同じ / 色=クリギングが上乗せした構造",
                      legend=dict(orientation="h", y=1.08, font=dict(size=10)))
    return fig


# ======================================================================
# ⑥ クリギング重み vs IDW 重み(差分②: 重みの作り方)
# ======================================================================
def _plane_eff_weights(Xm, Ym, pw_m, x0, y0):
    """IDW 平面が target (x0,y0) を予測するときの各点の実効重み h:
       pred = f0ᵀ(AᵀWA)⁻¹AᵀW v = hᵀv,  h = W A (AᵀWA)⁻¹ f0。"""
    A = np.c_[Xm, Ym, np.ones(len(Xm))]
    W = pw_m
    AtWA = A.T @ (A * W[:, None])
    f0 = np.array([x0, y0, 1.0])
    try:
        sol = np.linalg.solve(AtWA, f0)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(AtWA, f0, rcond=None)[0]
    return W * (A @ sol)


def fig_weights(tr: dict, form: str, t: int) -> go.Figure:
    fv = tr["cloud_forms"][form]
    m = np.isfinite(fv)
    Xm, Ym = tr["nX"][m], tr["nY"][m]
    pw_m = tr["pw"][m]
    x0, y0 = float(tr["Xe"][t]), float(tr["Ye"][t])
    lam = tr["uk_lam"][form][:, t].astype(float)          # UK 重み(各点)
    hpl = _plane_eff_weights(Xm, Ym, pw_m, x0, y0)        # IDW 平面 実効重み

    amp = max(float(np.max(np.abs(lam))), float(np.max(np.abs(hpl))), 1e-9)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.10,
                        subplot_titles=(f"IDW 平面の実効重み(Σ={hpl.sum():.2f})",
                                        f"UK クリギング重み λ(Σ={lam.sum():.2f})"))
    for col, wgt, nm in ((1, hpl, "plane"), (2, lam, "UK")):
        fig.add_trace(go.Scatter(x=Xm, y=Ym, mode="markers",
                                 marker=dict(size=8, color=wgt, colorscale="RdBu", cmid=0,
                                             cmin=-amp, cmax=amp,
                                             colorbar=dict(title="重み", x=1.0) if col == 2 else None,
                                             line=dict(width=0.4, color="#444")),
                                 showlegend=False,
                                 hovertemplate=f"{nm} w=%{{marker.color:.3f}}<extra></extra>"),
                      row=1, col=col)
        fig.add_trace(go.Scatter(x=tr["Xe"], y=tr["Ye"], mode="lines",
                                 line=dict(color="rgba(120,120,120,0.7)", width=1.2),
                                 showlegend=False, hoverinfo="skip"), row=1, col=col)
        fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers",
                                 marker=dict(size=15, color=C_PS, symbol="star",
                                             line=dict(color="white", width=1)),
                                 showlegend=False, name="target",
                                 hovertemplate="target<extra></extra>"), row=1, col=col)
    fig.update_xaxes(title_text="X (ft)", row=1, col=1)
    fig.update_xaxes(title_text="X (ft)", row=1, col=2)
    fig.update_yaxes(title_text="Y (ft)", row=1, col=1, scaleanchor="x", scaleratio=1)
    fig.update_yaxes(title_text="Y (ft)", row=1, col=2, scaleanchor="x2", scaleratio=1)
    n_neg = int((lam < -1e-6).sum())
    fig.update_layout(height=520, hovermode="closest", margin=dict(l=60, r=20, t=56, b=40),
                      title=f"★ target 点(赤星)を予測する重み。IDW=全点正・距離のみ / "
                            f"UK=局所的・負あり(遮蔽 {n_neg}点)。両者 Σ=1(1次トレンド不偏)")
    return fig


# ======================================================================
# ⑦ form_f 復元と分解(差分③: UK = トレンド + 残差クリギング)
# ======================================================================
def fig_formf_decomp(tr: dict, form: str) -> go.Figure:
    md, kn, ev = tr["MD"], tr["kn"], tr["ev"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    fpl = tr["form_plane"][form]
    fuk = tr["form_uk"][form]
    trend = tr["uk_trend"][form]
    resid = tr["uk_resid"][form]
    true = tr["TVT_true"]

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.34, 0.34, 0.32],
        subplot_titles=(
            f"① 軌跡上の form_f:  紫=exp004 平面  vs  青=exp021 UK  [{form}]",
            "② UK の厳密分解:  UK = トレンド面 f·β̂(茶) + 残差クリギング γ₀ᵀΓ⁻¹r(水色=平面が捨てる分)",
            "③ 下流のドリフト p−anchor:  平面 vs UK vs 真(0=flat)"))
    # ① form_f
    fig.add_trace(go.Scatter(x=md, y=fpl, mode="lines", line=dict(color=C_PLANE, width=1.8),
                             name="平面 form_f"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=fuk, mode="lines", line=dict(color=C_UK, width=2),
                             name="UK form_f"), row=1, col=1)
    fig.update_yaxes(title_text=f"{form} 深度 (ft)", row=1, col=1)
    # ② 分解
    fig.add_trace(go.Scatter(x=md, y=trend, mode="lines", line=dict(color=C_TREND, width=1.6),
                             name="UK トレンド f·β̂(平面族)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=md, y=fuk, mode="lines", line=dict(color=C_UK, width=1.6),
                             name="UK form_f(=トレンド+残差)"), row=2, col=1)
    # 残差を トレンド からの帯で塗る
    fig.add_trace(go.Scatter(x=md, y=trend, mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=md, y=fuk, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=_rgba(C_RESID, 0.30),
                             name="残差クリギング(平面が捨てる分)",
                             hovertemplate="残差=%{customdata:+.1f}ft<extra></extra>",
                             customdata=resid), row=2, col=1)
    fig.update_yaxes(title_text=f"{form} 深度 (ft)", row=2, col=1)
    # ③ ドリフト
    ppl, puk = tr["pred_per_form_plane"][form], tr["pred_per_form_uk"][form]
    fig.add_trace(go.Scatter(x=md, y=ppl - anchor, mode="lines",
                             line=dict(color=C_PLANE, width=1.6), name="平面 ドリフト"), row=3, col=1)
    fig.add_trace(go.Scatter(x=md, y=puk - anchor, mode="lines",
                             line=dict(color=C_UK, width=2), name="UK ドリフト"), row=3, col=1)
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true - anchor, mode="lines",
                                 line=dict(color=C_EVAL, width=1.5, dash="dot"),
                                 name="真ドリフト"), row=3, col=1)
    fig.add_hline(y=0, line=dict(color=C_FLAT, dash="dash", width=1), row=3, col=1)
    fig.update_yaxes(title_text="ドリフト (ft)", row=3, col=1)
    for r in (1, 2, 3):
        fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.1), row=r, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=3, col=1)
    fig.update_layout(height=820, hovermode="x unified", margin=dict(l=60, r=20, t=64, b=40),
                      legend=dict(orientation="h", y=1.07, font=dict(size=10)))
    return fig


# ======================================================================
# ⑧ 6地層統合 + b_f(UK, plane 重ね)
# ======================================================================
def fig_combine(tr: dict) -> go.Figure:
    md = tr["MD"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    forms = tr["forms_used"]
    true = tr["TVT_true"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.09,
                        subplot_titles=("各地層の UK 予測 p_f と 加重平均(太線)。紫破線=平面の加重平均",
                                        "knerr(既知ゾーン RMSE)→ 重み: UK vs 平面"))
    for f in forms:
        fig.add_trace(go.Scatter(x=md, y=tr["pred_per_form_uk"][f], mode="lines",
                                 line=dict(color=ke.FORM_COLORS.get(f, "#888"), width=1.1),
                                 name=f), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_blend_uk"], mode="lines",
                             line=dict(color=C_UK, width=2.6), name="UK 加重平均"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_blend_plane"], mode="lines",
                             line=dict(color=C_PLANE, width=1.8, dash="dash"),
                             name="平面 加重平均"), row=1, col=1)
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true, mode="lines",
                                 line=dict(color=C_EVAL, width=1.2, dash="dot"), name="真 TVT"),
                      row=1, col=1)
    fig.add_hline(y=anchor, line=dict(color=C_FLAT, dash="dash", width=1), row=1, col=1)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=1, col=1)
    # 右: knerr 比較棒
    fig.add_trace(go.Bar(x=forms, y=[tr["knerr_uk"][f] for f in forms], name="knerr UK",
                         marker_color=C_UK), row=1, col=2)
    fig.add_trace(go.Bar(x=forms, y=[tr["knerr_plane"][f] for f in forms], name="knerr 平面",
                         marker_color=C_PLANE), row=1, col=2)
    fig.update_yaxes(title_text="knerr(小=既知ゾーンに合う)", row=1, col=2)
    fig.update_layout(height=560, hovermode="closest", barmode="group",
                      margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="v", x=-0.18, y=1, font=dict(size=10)))
    return fig


# ======================================================================
# ⑨ 後処理(UK)
# ======================================================================
def fig_postprocess(tr: dict) -> go.Figure:
    md = tr["MD"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    cap = tr["drift_cap"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.34, 0.30, 0.36],
                        subplot_titles=(
                            f"① drift cap: UK ドリフトを ±{cap:.0f}ft に制限",
                            "② ブレンド重み wgt = damp·exp(−dist/L)",
                            "③ 最終: pred = wgt·(cap後) + (1−wgt)·anchor"))
    fig.add_trace(go.Scatter(x=md, y=tr["drift_raw_uk"], mode="lines",
                             line=dict(color="#bbbbbb", width=1.2), name="cap前 drift"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["drift_capped_uk"], mode="lines",
                             line=dict(color=C_UK, width=1.8), name="cap後 drift"), row=1, col=1)
    fig.add_hline(y=cap, line=dict(color=C_PS, dash="dot", width=1), row=1, col=1)
    fig.add_hline(y=-cap, line=dict(color=C_PS, dash="dot", width=1), row=1, col=1)
    fig.update_yaxes(title_text="ドリフト(ft)", row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["wgt_uk"], mode="lines",
                             line=dict(color="#8957e5", width=1.8), name="wgt"), row=2, col=1)
    fig.add_hline(y=tr["damp_uk"], line=dict(color=C_PS, dash="dash", width=1), row=2, col=1)
    fig.add_annotation(x=md[aidx], y=tr["damp_uk"], text=f"damp={tr['damp_uk']:.2f}",
                       showarrow=False, yshift=10, font=dict(color=C_PS, size=11), row=2, col=1)
    fig.update_yaxes(title_text="wgt", range=[0, 1.02], row=2, col=1)
    true = tr["TVT_true"]
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true, mode="lines",
                                 line=dict(color=C_EVAL, width=1.2, dash="dot"), name="真 TVT"),
                      row=3, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_capped_uk"], mode="lines",
                             line=dict(color="#bbbbbb", width=1.2), name="cap後(ブレンド前)"), row=3, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_final_uk"], mode="lines",
                             line=dict(color=C_UK, width=2), name="pred_final UK"), row=3, col=1)
    fig.add_hline(y=anchor, line=dict(color=C_FLAT, dash="dash", width=1), row=3, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=3, col=1)
    for r in (1, 2, 3):
        fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.1), row=r, col=1)
    fig.update_xaxes(title_text="MD (ft)", row=3, col=1)
    fig.update_layout(height=760, hovermode="x unified", margin=dict(l=60, r=20, t=60, b=40),
                      legend=dict(orientation="h", y=1.08))
    return fig


# ======================================================================
# ⑩ 結果(UK vs 平面 vs flat)
# ======================================================================
def fig_result(tr: dict) -> go.Figure:
    md, kn, ev = tr["MD"], tr["kn"], tr["ev"]
    aidx, anchor = tr["aidx"], tr["anchor"]
    true = tr["TVT_true"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.6, 0.4],
                        subplot_titles=("最終予測: UK vs 平面 vs flat vs 真値",
                                        "評価ゾーンの誤差 |pred−true|"))
    if true is not None:
        fig.add_trace(go.Scatter(x=md[kn], y=true[kn], mode="lines",
                                 line=dict(color=C_KNOWN, width=2), name="真 TVT(既知)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=md[ev], y=true[ev], mode="lines",
                                 line=dict(color=C_EVAL, width=2), name="真 TVT(評価)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[md[aidx], md[-1]], y=[anchor, anchor], mode="lines",
                             line=dict(color=C_FLAT, width=1.6, dash="dash"), name="flat"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_final_plane"], mode="lines",
                             line=dict(color=C_PLANE, width=1.7, dash="dot"),
                             name="平面 (exp004)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=md, y=tr["pred_final_uk"], mode="lines",
                             line=dict(color=C_UK, width=2.2), name="UK (exp021)"), row=1, col=1)
    fig.add_vline(x=md[aidx], line=dict(color=C_PS, dash="dot", width=1.2), row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TVT (ft)", row=1, col=1)
    if true is not None:
        e_uk = np.where(ev, np.abs(tr["pred_final_uk"] - true), np.nan)
        e_pl = np.where(ev, np.abs(tr["pred_final_plane"] - true), np.nan)
        e_fl = np.where(ev, np.abs(anchor - true), np.nan)
        fig.add_trace(go.Scatter(x=md, y=e_fl, mode="lines",
                                 line=dict(color=C_FLAT, width=1.1), name="flat 誤差"), row=2, col=1)
        fig.add_trace(go.Scatter(x=md, y=e_pl, mode="lines",
                                 line=dict(color=C_PLANE, width=1.3, dash="dot"), name="平面 誤差"),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=md, y=e_uk, mode="lines",
                                 line=dict(color=C_UK, width=1.6), name="UK 誤差"), row=2, col=1)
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
    st.sidebar.title("🧭 Offset Universal-Kriging の過程")
    st.sidebar.caption("exp021 の UK を、exp004(IDW 平面)との **差分** を軸に1ステップずつ可視化")

    wells = list_train_wells()
    default = "d41beaf2" if "d41beaf2" in wells else wells[0]
    well = st.sidebar.selectbox("対象坑井 (train)", wells, index=wells.index(default))
    st.sidebar.markdown(
        "**おすすめ坑井**\n"
        "- `d41beaf2` / `a622ce4d` / `b5aa9634`: UK が平面に**大勝ち**\n"
        "- `0a57a29c` / `c6c96179`: 平面が既に良く UK が**僅かに負け**(対照)")

    st.sidebar.markdown("### ハイパーパラメータ(exp021)")
    k = st.sidebar.slider("K(近傍オフセット井の数)", 1, 12, ke.K,
                          help="exp021/exp004 採用=3。K≤2 はトレンドが退化")
    blend_l = st.sidebar.slider("BLEND_L(flatへ戻すブレンド長 ft)", 1000, 100000,
                                int(ke.BLEND_L), step=1000)
    drift_cap = st.sidebar.slider("DRIFT_CAP(±ドリフト上限 ft)", 10, 300, int(ke.DRIFT_CAP), step=10)
    n_cap = st.sidebar.slider("N_CAP(クリギング点群上限)", 50, 400, ke.N_CAP, step=10,
                              help="exp021 採用=200。A/B で plane/UK 共通に適用")

    _vgm, meta = get_variograms()
    tr = get_trace(well, k, float(blend_l), float(drift_cap), int(n_cap))

    st.title("オフセット井 Universal Kriging で TVT を組み立てる過程(exp004 平面との差分つき)")
    st.latex(r"\mathrm{TVT} \;=\; \underbrace{-Z}_{\text{既知}} \;+\; "
             r"\underbrace{\mathrm{form}_f(X,Y)}_{\substack{\text{exp004: IDW平面}\\ \text{exp021: }\textbf{Universal Kriging}}} \;+\; "
             r"\underbrace{b_f}_{\text{PSで校正}}")

    if not tr.get("ok"):
        st.error(f"この坑井は予測できません: {tr.get('reason')}")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("評価点数", f"{int(tr['ev'].sum()):,}")
    c2.metric("近傍井 K", f"{len(tr['neighbors'])}")
    if "rmse_uk" in tr:
        d_uk = 100 * (tr["rmse_flat"] - tr["rmse_uk"]) / tr["rmse_flat"]
        d_pl = 100 * (tr["rmse_flat"] - tr["rmse_plane"]) / tr["rmse_flat"]
        c3.metric("UK RMSE", f"{tr['rmse_uk']:.3f}", delta=f"{-d_uk:.1f}% vs flat",
                  delta_color="inverse")
        c4.metric("平面 RMSE", f"{tr['rmse_plane']:.3f}", delta=f"{-d_pl:.1f}% vs flat",
                  delta_color="inverse")
        better = "✅ UK 勝ち" if tr["rmse_uk"] < tr["rmse_plane"] else "⚠️ 平面 勝ち"
        c5.metric("UK − 平面", f"{tr['rmse_uk'] - tr['rmse_plane']:+.3f}", delta=better,
                  delta_color="off")
    st.caption(f"対象=**{well}** / 近傍={tr['neighbors']} / アンカー(PS TVT_input)={tr['anchor']:.2f} / "
               f"点群 {tr['n_full_pts']}→{tr['n_cap_pts']}(N_CAP={tr['n_cap']})")

    if tr.get("degenerate"):
        st.warning(f"このK設定では退化(理由: {tr.get('reason')})。全行 flat。")
        st.plotly_chart(fig_overview(tr), width="stretch")
        return

    tabs = st.tabs(["① 全体像", "② 近傍探索", "③ 点群+間引き", "④ バリオグラム★",
                    "⑤ 平面→UK面★", "⑥ クリギング重み★", "⑦ form_f 分解★",
                    "⑧ 6地層統合+b_f", "⑨ 後処理", "⑩ 結果"])

    # ① 全体像
    with tabs[0]:
        st.markdown(
            "- 物理式 `TVT = −Z + form_f(X,Y) + b_f` は exp004 と **完全に同一**。"
            "変えたのは `form_f(X,Y)` の**推定器だけ**:exp004=IDW重み付き1次平面 → exp021=**Universal Kriging**。\n"
            "- その他の機構(PS アンカー / 6地層 knerr 加重 / drift cap ±100 / flat ブレンド / damp / "
            "N_CAP=200 点群キャップ)は**据え置き** → これは「推定器だけが違う厳密な A/B」。\n"
            "- 下図で **紫(exp004 平面)・青(exp021 UK)・灰(flat)** を真値(橙)と比べる。"
            "全773井 honest CV では pooled **平面 12.29 → UK 10.86(−1.43ft)**。")
        st.plotly_chart(fig_overview(tr), width="stretch")
        st.info("★ の付いたタブ(④⑤⑥⑦)が exp004→exp021 の **差分の核心**。"
                "④で相関構造、⑤で面の形、⑥で重みの作り方、⑦で「平面が捨てる残差」を厳密分解で見せる。")

    # ② 近傍探索
    with tabs[1]:
        st.markdown(
            f"**近傍探索(exp004 と同一)。** 対象井の median (X,Y)=({tr['tx']:.0f}, {tr['ty']:.0f}) に"
            f"近い train 坑井を **K={k}** 本選ぶ(自分は除外)。**UK 化してもここは変わらない**。")
        st.plotly_chart(fig_neighbor_map(tr), width="stretch")
        dt = tr["dist_table"].head(max(12, k)).copy()
        dt["採用"] = ["✅" if w in tr["neighbors"] else "" for w in dt["well"]]
        st.dataframe(dt[["採用", "well", "dist", "mx", "my"]].round(1),
                     width="stretch", hide_index=True)

    # ③ 点群 + 間引き
    with tabs[2]:
        st.markdown(
            "**点群の抽出 + N_CAP 間引き。** 近傍井の地層トップを `STEP=25` 行ごとに間引いた点群を使う。"
            f"さらに **exp021 は N_CAP={tr['n_cap']} で等間隔に再間引き**(クリギング行列を解ける大きさに保つ)。"
            "**この間引きは plane/UK の両方に共通**に適用 → 推定器だけの差を測る公平な土俵。"
            "右の IDW 重み `pw` は **exp004 平面が使う**重み(UK はこれを使わず、④のバリオグラムで重みを作る)。")
        form3 = st.selectbox("地層", ke.FORMS, index=0, key="cloud_form")
        st.plotly_chart(fig_clouds_cap(tr, form3), width="stretch")
        st.caption(f"全 {tr['n_full_pts']} 点 → N_CAP で {tr['n_cap_pts']} 点に間引き。"
                   "N_CAP を左のスライダで変えると採用点が変わる(exp021 既定=200)。")

    # ④ バリオグラム
    with tabs[3]:
        st.markdown(
            "**差分の心臓①:バリオグラム。** IDW 平面は「足跡に近い点ほど重い」という*ヒューリスティック*重み。"
            "UK は代わりに、**点群の残差(局所1次平面を引いた後)がどれだけの距離まで相関するか**を"
            "経験バリオグラム `γ(h)=0.5·E[(r(x)−r(x+h))²]` で測り、その相関構造から**最適な重み**を導く。"
            "ここではその `γ(h)`(exp021 Part A が train 全体から global fit した resid_fit)を見る。")
        st.plotly_chart(fig_variogram(tr, meta), width="stretch")
        # 要約表
        rows = []
        for c in ke.FORMS:
            fm = meta["forms"][c]
            rows.append({
                "地層": c, "model": fm["resid_fit"]["model"],
                "nugget c0": round(fm["resid_fit"]["c0"], 1),
                "sill": round(fm["resid_sill"], 1),
                "nugget/sill": round(fm["nugget_ratio"], 3),
                "eff.range(ft)": round(fm["eff_range_ft"], 0),
                "生場 成長×": round(fm["raw_growth"], 1),
                "残差 成長×": round(fm["resid_growth"], 2),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.warning(
            "**なぜ Ordinary でなく Universal か(右図)。** 生の地層深度場のバリオグラムは lag とともに "
            "**×70 で発散**(sill が無い)= 強い空間トレンドの証拠。定常を仮定する OK はこの場で破綻し、"
            "外挿すると局所平均へ回帰してしまう。だから **トレンド `f=[1,X,Y]` を内蔵する UK** が正しい一般化。"
            "一方その**トレンドを引いた残差**は ~8500ft で sill に達する素直な相関場(成長×3.3)で、"
            "**最近接井間隔(468ft)を遥かに超えて相関** → 対象井の地点(オフセット点から≥468ft)でも"
            "残差相関 ~0.5 が残り、クリギングが軌跡を補正できる。実測 CV も UK 10.86 ≪ OK 12.11。")
        st.info(
            "**異方性は採用しない。** 見かけ ~2.3× の異方性は観測されるが、主軸が坑井方位(~120°)と一致する"
            "**サンプリング由来のアーティファクト**(坑井に沿う方向はペア5倍・低ナゲット)で、6地層で主軸が"
            "揃わない=地質的異方性ではない。クリギングに入れると CV は悪化(UKa 11.04 > UK 10.86)。→ **等方** UK。")

    # ⑤ 平面 → UK 面
    with tabs[4]:
        st.markdown(
            "**差分の心臓②:面の形。** 同じ近傍点群に対し、exp004 は**1枚の剛直な平面** `aX+bY+c` を当てる"
            "(点群の*平面からの残差は捨てる*)。exp021 UK は同じ点群へ**点に吸い付く曲面**を当てる"
            "— トレンド面に④の残差相関を上乗せして、近傍点の近くでは点へ寄り、間を滑らかに曲げる。")
        form5 = st.selectbox("地層", ke.FORMS, index=0, key="surf_form")
        st.plotly_chart(fig_surface3d(tr, form5), width="stretch")
        st.markdown("**面の差 UK−平面(平面図)。** 0(白)は平面と同じ、色は**クリギングが上乗せした構造**。"
                    "対象井の軌跡がこの差の上をどう通るかが、そのまま予測差につながる。")
        st.plotly_chart(fig_surface_diff(tr, form5), width="stretch")

    # ⑥ クリギング重み
    with tabs[5]:
        st.markdown(
            "**差分の心臓③:重みの作り方。** ある1点を予測するとき、各オフセット点へどんな重みが乗るか。"
            "**IDW 平面**(左)は全点が**正**で距離だけに依存(=なめらかで大域的)。"
            "**UK クリギング**(右)は④の相関に基づき**局所的**で、手前の点が奥の点を遮蔽するため"
            "**負の重み**(遮蔽効果)も現れる。両者とも重みの総和は 1(1次トレンドの不偏条件)。")
        ev_idx = np.where(tr["ev"])[0]
        default_t = int(ev_idx[len(ev_idx) // 2]) if len(ev_idx) else int(tr["aidx"])
        cform, ctgt = st.columns([1, 2])
        form6 = cform.selectbox("地層", ke.FORMS, index=0, key="w_form")
        t = ctgt.slider("target 点(予測する軌跡上の点 index)", 0, len(tr["MD"]) - 1, default_t,
                        help="評価ゾーン中央が既定。PS から遠い点ほど外挿で UK と平面が乖離しやすい")
        st.caption(f"target: MD={tr['MD'][t]:.0f}ft, PS からの水平距離={tr['dist_uk'][t]:.0f}ft "
                   f"({'評価ゾーン' if tr['ev'][t] else '既知ゾーン'})")
        st.plotly_chart(fig_weights(tr, form6, t), width="stretch")

    # ⑦ form_f 分解
    with tabs[6]:
        st.markdown(
            "**差分の心臓④:UK = トレンド + 残差(平面が捨てる分)。** UK は厳密に次へ分解できる:"
            r" $\mathrm{UK} = \underbrace{f\cdot\hat\beta}_{\text{GLSの1次トレンド面}} "
            r"+ \underbrace{\gamma_0^{\top}\Gamma^{-1} r}_{\text{残差クリギング補正}}$。"
            "第1項は exp004 と同じ**平面族**(係数の決め方が IDW→GLS なだけ)。"
            "**第2項=残差クリギングこそ exp004 が完全に捨てている量**で、UK の利得の源泉。"
            "②段の水色の帯がそれ。")
        form7 = st.selectbox("地層", ke.FORMS, index=0, key="decomp_form")
        st.plotly_chart(fig_formf_decomp(tr, form7), width="stretch")
        resid = tr["uk_resid"][form7]
        ev = tr["ev"]
        st.caption(
            f"[{form7}] 残差クリギング補正は評価ゾーンで平均 {np.nanmean(np.abs(resid[ev])):.1f}ft / "
            f"最大 {np.nanmax(np.abs(resid[ev])):.1f}ft の構造を form_f に上乗せしている。"
            "この量が大きく、かつ真ドリフト(③橙点線)の向きと合うほど UK が平面に勝つ。")

    # ⑧ 6地層統合
    with tabs[7]:
        st.markdown(
            "**6地層の統合 + b_f(機構は exp004 と同一)。** 6 地層それぞれの予測 `p_f` を、"
            "**既知ゾーンの形状フィット品質** `knerr` が良いものほど重く `wts ∝ 1/(knerr+1)` で加重平均する。"
            "右の棒で **UK の knerr が平面より小さい**(=既知ゾーンによく合う)ほど、UK が信頼できる証拠。")
        st.plotly_chart(fig_combine(tr), width="stretch")
        ku = np.mean([tr["knerr_uk"][f] for f in tr["forms_used"]])
        kp = np.mean([tr["knerr_plane"][f] for f in tr["forms_used"]])
        st.caption(f"平均 knerr: UK={ku:.2f} / 平面={kp:.2f}。"
                   "ただし knerr(既知ゾーン適合)が良くても評価ゾーンで勝つとは限らない"
                   "(⑩で per-well の実誤差を確認)。")

    # ⑨ 後処理
    with tabs[8]:
        st.markdown(
            "**頑健化の後処理(exp004 と同一)。** UK 予測も生では使わず 3 段で守る:"
            f"(1) drift cap ±{drift_cap}ft、(2) 外挿距離で flat へブレンド `wgt=damp·exp(−dist/L)`、"
            f"(3) 既知フィット悪→damp。best_knerr(UK)={tr['best_kn_uk']:.2f} → damp={tr['damp_uk']:.2f}。")
        st.plotly_chart(fig_postprocess(tr), width="stretch")

    # ⑩ 結果
    with tabs[9]:
        if "rmse_uk" in tr:
            d = tr["rmse_plane"] - tr["rmse_uk"]
            verdict = (f"✅ この坑井では UK が平面に **{d:+.2f}ft** 勝ち"
                       if d > 0 else f"⚠️ この坑井では UK が平面に **{d:+.2f}ft** 負け(平面が良い対照例)")
            st.markdown(
                f"**結果。** 評価ゾーン RMSE: UK **{tr['rmse_uk']:.3f}** / 平面 **{tr['rmse_plane']:.3f}** / "
                f"flat **{tr['rmse_flat']:.3f}**。{verdict}。")
        st.plotly_chart(fig_result(tr), width="stretch")
        st.caption(
            "下段=評価ゾーンの絶対誤差。青(UK)が紫(平面)・灰(flat)より下にあるほど勝ち。"
            "**全773井 honest CV**: pooled 平面 12.29 → **UK 10.86(−1.43ft, −11.6%)**、"
            "511/773 井で UK が平面に改善(per-well 中央値 −0.79ft)。"
            "500ft 以内にオフセット井が無い359井でも UK−平面=−1.12ft → 利得の大半はリーク非依存の本物の空間構造。"
            "(per-well では UK が負ける井も 262/773 ある — 上の対照坑井参照)")


if __name__ == "__main__":
    main()

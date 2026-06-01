"""
PF_viz — predict_min.py の予測ロジック「見える化」アプリ

起動(リポジトリ直下から):
    streamlit run viz/PF_viz/app.py

何が見えるか:
  - 「可視井=物理モデル / 隠れ井=パーティクルフィルタ(PF)」の振り分け
  - PF が GR を Typewell に合わせながら粒子群で TVT を追う様子(1ステップずつ)
  - 128(縮小版)seed の尤度加重アンサンブルが最終予測を作る仕組み
  - 物理モデルの幾何、各手法のスコア比較

わかりやすさ優先。粒子数などは既定を軽くしているが計算式は predict_min と同一。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pf_core as pf

st.set_page_config(page_title="PF_viz — TVT予測の見える化", layout="wide")

# 色の取り決め
C_PRED = "#e2231a"      # PF予測(赤)
C_TRUE = "#111111"      # 真値(黒)
C_PERS = "#999999"      # persistence(灰)
C_PHYS = "#2ca02c"      # 物理モデル(緑)
C_TW = "#ff8c1a"        # Typewell GR(橙)
C_BAND = "rgba(31,119,180,0.18)"
C_BAND2 = "rgba(31,119,180,0.32)"
C_PART = "#1f77b4"      # 粒子(青)


# ---------------------------------------------------------------- キャッシュ
@st.cache_data(show_spinner=False)
def cached_well(wid):
    return pf.load_well(wid, "train")


@st.cache_data(show_spinner=True)
def cached_pf(wid, n_particles, seed):
    hw, tw = pf.load_well(wid, "train")
    return pf.instrumented_pf(hw, tw, n_particles=n_particles, seed=seed)


@st.cache_data(show_spinner=True)
def cached_ensemble(wid, n_particles, n_seeds):
    hw, tw = pf.load_well(wid, "train")
    return pf.pf_ensemble_run(hw, tw, n_particles=n_particles, n_seeds=n_seeds)


@st.cache_data(show_spinner=False)
def cached_wells():
    return pf.list_train_wells()


# ---------------------------------------------------------------- サイドバー
st.sidebar.title("⚙️ 設定")
wells = cached_wells()
_default = next((w for w in ["230eaaa3", "000d7d20"] if w in wells), None)
default_ix = wells.index(_default) if _default else 0
wid = st.sidebar.selectbox("坑井(train から選択=真値あり)", wells, index=default_ix,
                           help="230eaaa3 は大きなdipをPFが追う好例。000d7d20 はGR欠損47%の難物。")
n_particles = st.sidebar.slider("粒子数 (PF)", 100, 500, 300, 50,
                                help="多いほど滑らかだが重い。提出は500。")
seed = st.sidebar.slider("seed(1粒子群タブ用)", 0, 31, 0, 1)
n_seeds = st.sidebar.slider("seed数(アンサンブルタブ用)", 4, 48, 16, 4,
                            help="提出は128。可視化用に縮小。")

st.sidebar.markdown("---")
st.sidebar.caption("計算式・ハイパラは `EXP/exp011/predict_min.py` と同一。"
                   "粒子数/seed数のみ可視化用に軽量化。")

hw, tw = cached_well(wid)
summ = pf.well_summary(hw)
phys = pf.physical_model(hw, tw)
visible = phys is not None

# ---------------------------------------------------------------- ヘッダ
st.title("🛰️ PF_viz — TVT予測はこう決まる")
c1, c2, c3, c4 = st.columns(4)
c1.metric("総行数", f"{summ['n_rows']:,}")
c2.metric("既知ゾーン", f"{summ['n_known']:,}")
c3.metric("評価ゾーン(予測対象)", f"{summ['n_eval']:,}")
c4.metric("評価帯のGR欠損率", f"{summ['gr_nan_frac_eval']*100:.0f}%")

if summ["n_eval"] == 0:
    st.warning("この坑井は評価ゾーンがありません。別の坑井を選んでください。")
    st.stop()

tab_ov, tab_pf, tab_ens, tab_phys, tab_score = st.tabs(
    ["🧭 概要", "🔬 PF(1粒子群を追う)", "🎲 アンサンブル", "📐 物理モデル", "🏁 スコア比較"]
)


# ================================================================ 概要タブ
with tab_ov:
    st.subheader("予測パイプライン:この坑井はどっち?")
    branch = ("**可視井**(well id が train に在る)→ 🟩 **物理モデル**で幾何再構成"
              if visible else
              "**隠れ井**(本物のテスト)→ 🟦 **PF アンサンブル**で逐次追跡")
    st.markdown(
        f"""
```
                 ┌─ well id が train にある？ ─┐
   各坑井  ───────┤                            ├──→ 提出値
                 │  YES: 物理モデル (tvt_phys) │
                 │  NO : PFアンサンブル(tvt_pf)│
                 └────────────────────────────┘
```
この坑井 **{wid}** は {branch}。

> 本物の隠しテストは **TVT も地層トップ列も無い**ので、物理モデルは発火しません。
> → **本番の提出は実質 100% PF**。このアプリの主役も PF です。
"""
    )
    st.subheader("坑井の軌道と「予測する区間」")
    ev_md = hw.loc[hw["TVT_input"].isna(), "MD"].values
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hw["MD"], y=hw["TVT_input"], mode="lines",
                             name="既知 TVT(手がかり)", line=dict(color=C_TRUE, width=2)))
    if "TVT" in hw.columns:
        fig.add_trace(go.Scatter(x=hw["MD"], y=hw["TVT"], mode="lines",
                                 name="真の TVT(答え)", line=dict(color=C_TRUE, width=1, dash="dot"),
                                 opacity=0.45))
    fig.add_vline(x=summ["ps_md"], line=dict(color="#cc0000", dash="dash"),
                  annotation_text="PS(予測開始)", annotation_position="top")
    fig.add_vrect(x0=ev_md.min(), x1=ev_md.max(), fillcolor="rgba(226,35,26,0.06)",
                  line_width=0, annotation_text="評価ゾーン", annotation_position="top left")
    fig.update_layout(height=380, xaxis_title="MD(測定深度, ft)", yaxis_title="TVT(地質縦位置, ft)",
                      legend=dict(orientation="h", y=1.12), margin=dict(t=40, b=40))
    st.plotly_chart(fig, width="stretch")
    st.info("PS 点までは TVT が分かっている(黒実線)。その先(赤帯)を、GR と Typewell を頼りに当てるのが課題。"
            "TVT は地層に沿うので**ほぼ一定だが緩くドリフト**する。これを PF が追う。")


# ================================================================ PFタブ
with tab_pf:
    st.subheader("パーティクルフィルタ(PF)を直感で")
    st.markdown("""
**たとえ話:濃霧の中の坑道。** あなたは坑井の先端にいるが、自分の地質的な高さ **TVT** が分からない。
手元にあるのは **GR センサー(今の岩石の自然放射線量)** だけ。一方
**Typewell(縦の参照井)= 地図** には「**どの TVT なら GR はいくつか**」が記録されている。

PF は「**自分の TVT はここかも**」という候補(=**粒子**)を何百個も持ち、**観測 GR と地図を照合**して
つじつまの合う候補を信じる。これを評価ゾーンの **1ft ずつ前進しながら**更新していく。
""")
    st.markdown("##### 🔁 各点で繰り返す 4 ステップ")
    st.markdown("""
| ステップ | やること | 直感 |
|---|---|---|
| **① 予測(動く)** | 各粒子を**直近の傾き(慣性)で前へ**少し動かす + ゆらぎ | 地層は急に飛ばない=滑らかに続く前提 |
| **② 照合(GR)** | 各粒子の TVT で**地図を引いた期待 GR** を **観測 GR** と比べる | 「その高さなら GR はこのはず」、合ってる? |
| **③ 重み付け(尤度)** | 観測 GR に近い粒子ほど**重く**、遠いほど**軽く** | ありえる候補を信じ、ありえない候補を捨てる |
| **④ 推定 / 再生成** | **重み付き平均**が予測。群れが痩せたら良い粒子を複製(リサンプル) | みんなの総意。崩れた群れを作り直す |
""")
    st.caption("以下、まず①〜④を通した『全体像(帯)』、次に1点を『完全分解』して②③を数値で確かめる。")
    res = cached_pf(wid, n_particles, seed)
    pers = pf.persistence_pred(hw)[hw["TVT_input"].isna().values]
    md = res["ev_md"]; true = res["tvt_true"]

    # --- 軌跡(帯)
    st.markdown("#### ① 粒子群の軌跡(帯)と予測")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["known_md"], y=res["known_tvt"], mode="lines",
                             name="既知 TVT", line=dict(color=C_TRUE, width=2)))
    fig.add_trace(go.Scatter(x=md, y=res["p95"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=md, y=res["p05"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=C_BAND, name="粒子 5–95%"))
    fig.add_trace(go.Scatter(x=md, y=res["p75"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=md, y=res["p25"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=C_BAND2, name="粒子 25–75%"))
    if true is not None:
        fig.add_trace(go.Scatter(x=md, y=true, mode="lines", name="真の TVT",
                                 line=dict(color=C_TRUE, width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=md, y=pers, mode="lines", name="persistence",
                             line=dict(color=C_PERS, width=1.5, dash="dash")))
    fig.add_trace(go.Scatter(x=md, y=res["pred"], mode="lines", name="PF 予測(重み付き平均)",
                             line=dict(color=C_PRED, width=2.5)))
    # y軸は真値/persistence/予測の本体スケールに固定(稀に1粒子群が発散しても見やすく)
    _ref = [res["pred"], pers, res["known_tvt"]] + ([true] if true is not None else [])
    _allv = np.concatenate([np.asarray(v, float) for v in _ref])
    _lo, _hi = np.nanpercentile(_allv, [1, 99])
    _pad = max(0.2 * (_hi - _lo), 25)
    fig.update_layout(height=420, xaxis_title="MD(ft)", yaxis_title="TVT(ft)",
                      yaxis_range=[_lo - _pad, _hi + _pad],
                      legend=dict(orientation="h", y=1.1), margin=dict(t=30, b=40))
    st.plotly_chart(fig, width="stretch")
    if true is not None and pf.rmse(res["pred"], true) > 3 * pf.rmse(pers, true) + 30:
        st.warning("⚠️ この粒子群(seed)は途中で発散しています。単体seedは時々こうなる — "
                   "**だから何個も回して尤度で選ぶ(アンサンブル)**。サイドバーでseedを変える/次タブを参照。")
    if true is not None:
        a, b = st.columns(2)
        a.metric("この seed の PF RMSE", f"{pf.rmse(res['pred'], true):.2f} ft")
        b.metric("persistence RMSE", f"{pf.rmse(pers, true):.2f} ft")
    st.caption("読み方:**帯=粒子のばらつき(不確かさ)**。GRがよく効くと帯は細く、効かないと太る。"
               "赤線(PF予測)は①の慣性で**直近の傾き(dip)を外挿**しつつ、②③のGR照合で軌道修正する。"
               "灰破線の persistence(横引き)は dip を取り逃すが、PFは追えているのが分かる。")

    # --- ② 1ステップを完全分解(②③④の中身)
    st.markdown("#### ② 1ステップを完全分解:なぜその TVT に粒子が集まるのか")
    st.caption("スライダーで評価ゾーン内の位置を選ぶ。下の【左】【右】【表】はすべて『同じ1点』を別角度で見たもの。")
    snaps = res["snaps"]
    si = st.slider("評価ゾーン内の位置(スナップショット)", 0, len(snaps) - 1, len(snaps) // 3)
    snp = snaps[si]
    tw_tvt, tw_gr, gs = res["tw_tvt"], res["tw_gr"], res["gs"]
    parts = snp["tvt_particles"]
    gr_part = np.interp(parts, tw_tvt, tw_gr)                        # 各粒子の期待GR(地図引き)
    lk = np.exp(-0.5 * np.minimum(((snp["gr_obs"] - gr_part) / gs) ** 2, 600.0))   # GR一致度=尤度(0〜1)
    lo, hi = np.percentile(parts, 1) - 25, np.percentile(parts, 99) + 25
    msk = (tw_tvt >= lo) & (tw_tvt <= hi)
    twt_w, twg_w = tw_tvt[msk], tw_gr[msk]
    # 観測GR と地図カーブが交わる TVT(= GR 的に「ありえる高さ」候補)
    dgr = twg_w - snp["gr_obs"]
    cross = []
    for i in np.where(np.diff(np.sign(dgr)) != 0)[0]:
        g0, g1 = dgr[i], dgr[i + 1]
        if g1 != g0:
            cross.append(twt_w[i] + (-g0) * (twt_w[i + 1] - twt_w[i]) / (g1 - g0))
    cross = sorted(cross, key=lambda t: abs(t - snp["pred"]))[:5]   # 予測に近い候補だけ表示

    colL, colR = st.columns(2)
    with colL:
        st.markdown("**【左】GR照合(②③)** — 地図と観測GRの交点(緑点線)=ありえる高さ。粒子は濃いほどGR一致。"
                    "GRは多義的で候補が複数出るが、**どれを選ぶかは①の慣性(直前の高さの続き)が決める**")
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=twg_w, y=twt_w, mode="lines",
                                name="Typewell GR=地図", line=dict(color=C_TW, width=2)))
        f2.add_vrect(x0=snp["gr_obs"] - gs, x1=snp["gr_obs"] + gs,
                     fillcolor="rgba(226,35,26,0.07)", line_width=0)
        f2.add_vline(x=snp["gr_obs"], line=dict(color=C_PRED, dash="dash"),
                     annotation_text="観測GR", annotation_position="top")
        for tc in cross:
            f2.add_hline(y=tc, line=dict(color="#2a9d8f", width=1, dash="dot"))
        f2.add_trace(go.Scatter(x=gr_part, y=parts, mode="markers", name="粒子(濃い=GR一致)",
                                marker=dict(size=7, color=lk, colorscale="Blues", cmin=0, cmax=1,
                                            line=dict(width=0.3, color="#36a"))))
        if snp["tvt_true"] is not None:
            f2.add_hline(y=snp["tvt_true"], line=dict(color=C_TRUE, dash="dot"),
                         annotation_text="真のTVT", annotation_position="right")
        f2.add_hline(y=snp["pred"], line=dict(color=C_PRED),
                     annotation_text="PF予測", annotation_position="left")
        f2.update_layout(height=430, xaxis_title="GR(API)", yaxis_title="TVT(ft)",
                         yaxis_range=[lo, hi], legend=dict(orientation="h", y=1.14),
                         margin=dict(t=30, b=40))
        st.plotly_chart(f2, width="stretch")
    with colR:
        st.markdown("**【右】高さの確からしさ(④)** — GR照合後の粒子分布。予測=この山の重み付き平均")
        edges = np.linspace(lo, hi, 41)
        centers = 0.5 * (edges[:-1] + edges[1:])
        wsum, _ = np.histogram(parts, bins=edges, weights=lk)
        fh = go.Figure(go.Bar(y=centers, x=wsum, orientation="h", marker_color=C_PART))
        if snp["tvt_true"] is not None:
            fh.add_hline(y=snp["tvt_true"], line=dict(color=C_TRUE, dash="dot"),
                         annotation_text="真", annotation_position="right")
        fh.add_hline(y=snp["pred"], line=dict(color=C_PRED),
                     annotation_text="予測", annotation_position="left")
        fh.update_layout(height=430, xaxis_title="重み(尤度)の合計", yaxis_title="TVT(ft)",
                         yaxis_range=[lo, hi], showlegend=False, margin=dict(t=30, b=40))
        st.plotly_chart(fh, width="stretch")

    # 【表】具体的な数値で「GRが近い→尤度大→重い」を確認
    st.markdown(f"**【表】粒子を高さ順に8つ抜粋** — この点の **観測GR = {snp['gr_obs']:.1f}**。"
                "ズレ ΔGR が小さい粒子ほど尤度・重みが大きいのが分かる:")
    order_t = np.argsort(parts)
    pick = order_t[np.linspace(0, len(parts) - 1, 8).astype(int)]
    lk_n = lk / lk.sum()
    tbl = pd.DataFrame({
        "粒子TVT(ft)": np.round(parts[pick], 1),
        "地図の期待GR": np.round(gr_part[pick], 1),
        "ΔGR=|観測−期待|": np.round(np.abs(snp["gr_obs"] - gr_part[pick]), 1),
        "尤度(0〜1)": np.round(lk[pick], 3),
        "重み(全粒子中)%": np.round(lk_n[pick] * 100, 2),
    })
    st.dataframe(tbl, width="stretch", hide_index=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("有効粒子数 n_eff", f"{snp['neff']:.0f} / {n_particles}")
    m2.metric("リサンプリング", "起きた 🔁" if snp["resampled"] else "無し")
    if snp["tvt_true"] is not None:
        m3.metric("この点の予測誤差", f"{abs(snp['pred'] - snp['tvt_true']):.1f} ft")
    st.markdown(
        f"**予測(④)の作り方**:予測 = Σ(重み × 粒子TVT) = **{snp['pred']:.1f} ft**。"
        f"予測位置で地図を引いた期待GR **{snp['gr_exp']:.1f}** が観測GR **{snp['gr_obs']:.1f}** に"
        "近いほど、その高さに確信が持てている、という読み方。")

    # --- GR追従 & n_eff
    st.markdown("#### ③ GR追従の良さ と リサンプリング")
    g1, g2 = st.columns(2)
    with g1:
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=md, y=res["ev_gr"], mode="lines", name="観測GR(補間後)",
                                line=dict(color=C_TW, width=1.5)))
        f3.add_trace(go.Scatter(x=md, y=res["gr_exp"], mode="lines", name="予測位置の期待GR",
                                line=dict(color=C_PRED, width=1.5)))
        f3.update_layout(height=300, xaxis_title="MD(ft)", yaxis_title="GR",
                         legend=dict(orientation="h", y=1.2), margin=dict(t=20, b=40),
                         title="観測GR と 期待GR が重なるほど追従◎")
        st.plotly_chart(f3, width="stretch")
    with g2:
        f4 = go.Figure()
        f4.add_trace(go.Scatter(x=md, y=res["neff"], mode="lines", name="n_eff",
                                line=dict(color=C_PART, width=1.5)))
        f4.add_hline(y=pf.RESAMP * n_particles, line=dict(color="#cc0000", dash="dash"),
                     annotation_text="リサンプル閾値")
        rs = res["resampled"]
        f4.add_trace(go.Scatter(x=md[rs], y=res["neff"][rs], mode="markers", name="リサンプル発生",
                                marker=dict(color="#cc0000", size=4)))
        f4.update_layout(height=300, xaxis_title="MD(ft)", yaxis_title="有効粒子数",
                         legend=dict(orientation="h", y=1.2), margin=dict(t=20, b=40),
                         title="n_eff が閾値を割ると粒子を作り直す")
        st.plotly_chart(f4, width="stretch")


# ================================================================ アンサンブルタブ
with tab_ens:
    st.subheader("128(縮小版)seed の尤度加重アンサンブル")
    st.markdown(
        "粒子群の初期ばら撒きは乱数なので、**seed を変えると別の軌跡**になる。"
        "そこで何回も試し、**GR が一番よく合った(対数尤度が高い)軌跡を重く**、softmax で平均する。"
        "→ たまたま外した軌跡は自動的に軽くなる。")
    ens = cached_ensemble(wid, n_particles, n_seeds)
    if ens.get("empty"):
        st.warning("評価ゾーンがありません。")
    else:
        md = ens["md"]; true = ens["tvt_true"]; W = ens["weights"]
        order = np.argsort(-W)
        f = go.Figure()
        for k, s in enumerate(order):
            wgt = W[s]
            f.add_trace(go.Scatter(x=md, y=ens["preds"][s], mode="lines",
                                   name=f"seed {s} (w={wgt:.2f})",
                                   line=dict(color=C_PRED if k == 0 else C_PERS,
                                             width=1 + 3 * wgt),
                                   opacity=float(0.25 + 0.75 * wgt / W.max()),
                                   showlegend=(k < 6)))
        if true is not None:
            f.add_trace(go.Scatter(x=md, y=true, mode="lines", name="真のTVT",
                                   line=dict(color=C_TRUE, width=2, dash="dot")))
        f.add_trace(go.Scatter(x=md, y=ens["ensemble"], mode="lines", name="★加重アンサンブル(提出値)",
                               line=dict(color="#6a0dad", width=3)))
        f.update_layout(height=440, xaxis_title="MD(ft)", yaxis_title="TVT(ft)",
                        legend=dict(orientation="h", y=1.08), margin=dict(t=30, b=40),
                        title="太く濃い=高尤度で重い軌跡。紫が最終予測")
        st.plotly_chart(f, width="stretch")

        cc1, cc2 = st.columns([2, 3])
        with cc1:
            fb = go.Figure(go.Bar(x=[f"s{ s}" for s in order], y=W[order],
                                  marker_color=C_PART))
            fb.update_layout(height=300, xaxis_title="seed(尤度順)", yaxis_title="重み",
                             margin=dict(t=30, b=40), title="重みの偏り(高尤度seedが支配)")
            st.plotly_chart(fb, width="stretch")
        with cc2:
            if true is not None:
                rows = [("加重アンサンブル", pf.rmse(ens["ensemble"], true)),
                        ("最良seed(最尤)", pf.rmse(ens["preds"][order[0]], true)),
                        ("単純平均(重み無視)", pf.rmse(ens["preds"].mean(0), true)),
                        ("最悪seed", pf.rmse(ens["preds"][order[-1]], true))]
                fr = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows],
                                      orientation="h", marker_color=["#6a0dad", C_PRED, C_PERS, "#bbb"]))
                fr.update_layout(height=300, xaxis_title="RMSE(ft)", margin=dict(t=30, b=40),
                                 title="尤度加重が単純平均・最悪seedより安定")
                st.plotly_chart(fr, width="stretch")
        st.info("ポイント:**重みの大半が上位数 seed に集中**する(左の偏り)。"
                "だから『たくさん試して尤度で選ぶ』だけで、外れ軌跡を踏まずに安定した予測になる。")


# ================================================================ 物理モデルタブ
with tab_phys:
    st.subheader("物理モデル(可視井のみ)")
    if not visible:
        st.warning("この坑井は地層トップ列/真TVTが無く、物理モデルは適用外です(=本番の隠れ井と同じ状況)。")
    else:
        st.markdown(
            f"幾何の恒等式:**TVT ≈ ref_tvt − (Z − {phys['ref_col']}面) + offset**  \n"
            f"- ref_tvt(基準コンタクト {phys['ref_col']} の TVT)= **{phys['ref_tvt']:.1f}**  \n"
            f"- offset(真TVTへ平均で合わせる)= **{phys['offset']:.2f}**  \n"
            "Z(掘削深度)と地層面の深度差から TVT を**幾何的に逆算**するだけ。"
            "地層面列は真TVTと整合するよう作られ、offsetも真TVTで合わせる**ほぼ恒等式**なので、"
            "可視井では必ず **RMSE≈0.005ft**(スコアタブの2桁丸めで '0.01' と出るのはこれ。バグではない)。"
            "**隠れ井ではこの列も真TVTも無く発火しない**。")
        ev = hw["TVT_input"].isna().values
        md_all = hw["MD"].values
        f = go.Figure()
        f.add_trace(go.Scatter(x=md_all, y=phys["z"], mode="lines", name="Z(掘削深度)",
                               line=dict(color="#888", width=1)))
        f.add_trace(go.Scatter(x=md_all, y=phys["surface"], mode="lines",
                               name=f"{phys['ref_col']} 面の深度", line=dict(color=C_TW, width=1)))
        f.update_layout(height=260, xaxis_title="MD(ft)", yaxis_title="深度(ft)",
                        legend=dict(orientation="h", y=1.2), margin=dict(t=20, b=30),
                        title="入力:Z と 地層面の深度")
        st.plotly_chart(f, width="stretch")
        f2 = go.Figure()
        if "TVT" in hw.columns:
            f2.add_trace(go.Scatter(x=md_all, y=hw["TVT"], mode="lines", name="真TVT",
                                    line=dict(color=C_TRUE, width=2, dash="dot")))
        f2.add_trace(go.Scatter(x=md_all, y=phys["pred"], mode="lines", name="物理モデル予測",
                                line=dict(color=C_PHYS, width=2)))
        f2.update_layout(height=300, xaxis_title="MD(ft)", yaxis_title="TVT(ft)",
                         legend=dict(orientation="h", y=1.2), margin=dict(t=20, b=40),
                         title="出力:幾何再構成したTVT(真値とほぼ重なる)")
        st.plotly_chart(f2, width="stretch")
        if "TVT" in hw.columns:
            st.metric("物理モデル RMSE(評価ゾーン)",
                      f"{pf.rmse(phys['pred'][ev], hw['TVT'].values[ev]):.4f} ft")


# ================================================================ スコアタブ
with tab_score:
    st.subheader("手法ごとのスコア(評価ゾーン RMSE)")
    if "TVT" not in hw.columns:
        st.warning("真TVTが無いので採点できません。")
    else:
        ev = hw["TVT_input"].isna().values
        true = hw["TVT"].values[ev]
        res = cached_pf(wid, n_particles, seed)
        ens = cached_ensemble(wid, n_particles, n_seeds)
        pers = pf.persistence_pred(hw)[ev]
        rows = [("persistence(横引き)", pf.rmse(pers, true), C_PERS),
                (f"PF 1粒子群(seed{seed})", pf.rmse(res["pred"], true), C_PART)]
        if not ens.get("empty"):
            rows.append(("PF アンサンブル", pf.rmse(ens["ensemble"], true), "#6a0dad"))
        if visible:
            rows.append(("物理モデル(可視井=リーク・参考)", pf.rmse(phys["pred"][ev], true), C_PHYS))
        rows.sort(key=lambda r: r[1])
        fb = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h",
                              marker_color=[r[2] for r in rows],
                              text=[f"{r[1]:.3f}" for r in rows], textposition="auto"))
        fb.update_layout(height=300, xaxis_title="RMSE(ft, 小さいほど良い)", margin=dict(t=20, b=40))
        st.plotly_chart(fb, width="stretch")
        if visible:
            st.warning("⚠️ **物理モデルの ~0.005ft はバグではなくリーク。** train限定列(EGFDU等)と真TVTで"
                       "offsetを合わせる**ほぼ恒等式**なので可視井では必ず極小になる(表示は2→3桁丸めの差)。"
                       "本物の隠れ井ではこれらの列が無く**発火しない** → 本番の実力は **PF**。")

        st.markdown("#### 全手法の予測を重ねて見る")
        md = res["ev_md"]
        f = go.Figure()
        f.add_trace(go.Scatter(x=md, y=true, mode="lines", name="真TVT",
                               line=dict(color=C_TRUE, width=2, dash="dot")))
        f.add_trace(go.Scatter(x=md, y=pers, mode="lines", name="persistence",
                               line=dict(color=C_PERS, width=1.5, dash="dash")))
        f.add_trace(go.Scatter(x=md, y=res["pred"], mode="lines", name="PF 1粒子群",
                               line=dict(color=C_PART, width=1.5)))
        if not ens.get("empty"):
            f.add_trace(go.Scatter(x=md, y=ens["ensemble"], mode="lines", name="PF アンサンブル",
                                   line=dict(color="#6a0dad", width=2.5)))
        if visible:
            f.add_trace(go.Scatter(x=md, y=phys["pred"][ev], mode="lines", name="物理モデル(リーク・参考)",
                                   line=dict(color=C_PHYS, width=1.5)))
        f.update_layout(height=420, xaxis_title="MD(ft)", yaxis_title="TVT(ft)",
                        legend=dict(orientation="h", y=1.08), margin=dict(t=20, b=40))
        st.plotly_chart(f, width="stretch")
        st.caption("この坑井は train サンプルなので可視井=物理モデルがほぼ正解(本番では不発火)。"
                   "本番相当の実力は PF。隠れ井の honest pooled CV はリポジトリ EXP/exp009 で 9.45ft と測定済。")

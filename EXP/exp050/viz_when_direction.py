"""
exp050 追補2 — TVT 予測に必要な2要素「いつ(WHEN)」「どっち(WHICH WAY)」を
GR から取り出せるかの検出力分析。

ユーザーの枠組み: TVT の予測で本質的に要るのは
  (1) WHEN  : いつ地層が動くか(タイミング)
  (2) WHICH : どっち向きに動くか(符号)
   ※ 変化幅は物理モデル(連続性・滑らかさ)で概ね制約できる。

そこで「typewell感度 A 高 かつ GR変化 B 高 → 地層移動 C 大」という性質が
**どの程度成立するか(検出のprecision/recall)**、逆に
**移動が大きいのに GR に現れない(invisible)ケースがどれだけあるか**を、
評価ゾーン(PS以降=実際に予測する区間)に限定して定量・可視化する。

定義(全て窓 W=8ft, 評価ゾーン両端):
  A = |GR'(TVT)|        typewell 感度(観測可・要TVT; ここでは真TVTで評価)
  B = |ΔGR|            観測される GR 変化(完全観測可)
  C = |ΔTVT|           本物の地層移動(=真値・予測対象)
  P = |ΔGR_tw|         連鎖律がフルカーブで予測する GR 応答 = |GR_tw(TVT₂)−GR_tw(TVT₁)|
  floor                移動≈0 の median|ΔGR|(横方向不均質ノイズ床)

  event   = 大きな移動 (|ΔTVT| が評価ゾーン上位 EVENT_Q)
  visible = GR が床を超えて応答 (|ΔGR| >= floor)
  blind   = フルカーブ予測応答すら床未満 (P < floor) … 物理的に見えない(GR平坦帯)
  anomalous = 予測は床以上なのに観測は床未満 (P>=floor & B<floor) … typewell不一致

出力: fig10(WHEN 検出力) / fig11(invisible の正体) / fig12(WHICH WAY + 総合解像力)
使い方: python3 EXP/exp050/viz_when_direction.py [--nwells N] [--scale W] [--event_q 0.90]
"""

import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from matplotlib.colors import LogNorm

import visualize_gr_change as V

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _light_slope_at(w, q):
    """軽平滑(1.5ft) typewell 感度。過平滑で P を潰さないため検出解析はこちらを使う。"""
    g=w["tw_grid"]
    s=np.interp(q, g, w["tw_slope_light"], left=np.nan, right=np.nan)
    return np.where((q<w["tw_tvt_min"])|(q>w["tw_tvt_max"]), np.nan, s)


def gather_eval(wells, W):
    """評価ゾーン(PS以降)のプール A,B,C,P と符号(sd,st,ss)。
    A=軽平滑感度, P=生 typewell の GR 差(過平滑artifactを避ける; 検証指摘)。"""
    A=[];B=[];C=[];P=[];sd=[];st=[];ss=[]
    for w in wells:
        md=w["md"]; tvt=w["tvt"]; gr=w["gr"]; pres=w["grpresent"]; after=~w["ps_mask"]
        if len(md)<=W:
            continue
        dgr=gr[W:]-gr[:-W]; dtvt=tvt[W:]-tvt[:-W]
        tmid=0.5*(tvt[W:]+tvt[:-W]); slope=_light_slope_at(w,tmid)
        g=w["tw_grid"]; gg=w["tw_gr_raw"]            # 生 typewell(P 用)
        pint=(np.interp(tvt[W:],g,gg,left=np.nan,right=np.nan)
              - np.interp(tvt[:-W],g,gg,left=np.nan,right=np.nan))
        ok=pres[W:]&pres[:-W]&np.isfinite(slope)&np.isfinite(pint)&after[W:]&after[:-W]
        A.append(np.abs(slope[ok])); B.append(np.abs(dgr[ok])); C.append(np.abs(dtvt[ok]))
        P.append(np.abs(pint[ok]))
        sd.append(np.sign(dgr[ok])); st.append(np.sign(dtvt[ok])); ss.append(np.sign(slope[ok]))
    cat=lambda L: np.concatenate(L)
    return cat(A),cat(B),cat(C),cat(P),cat(sd),cat(st),cat(ss)


def roc_pr(score, label):
    """sorted-cumsum で ROC/PR を返す。label: bool。"""
    order=np.argsort(-score, kind="stable")
    lab=label[order].astype(np.int64)
    tp=np.cumsum(lab); fp=np.cumsum(1-lab)
    P=tp[-1]; N=fp[-1]
    tpr=tp/P; fpr=fp/N
    prec=tp/(tp+fp); rec=tpr
    auc=float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2.0))  # 台形則(np.trapz は numpy2で廃止)
    return fpr, tpr, prec, rec, auc


# ════════════════════════════════════════════════════════════════════════
# Fig 10 — WHEN: GR変化は「いつ動くか」を検出できるか
# ════════════════════════════════════════════════════════════════════════
def fig10_when(A,B,C,event,floor,event_q):
    base=float(event.mean())
    detectors=[("B = |ΔGR|", B, "#1f77b4"),
               ("A = |GR'|", A, "#2ca02c"),
               ("A · B (感度×変化)", A*B, "#d62728")]
    fig, ax = plt.subplots(1,3, figsize=(17,5.6))

    # (a) ROC
    for name,score,col in detectors:
        fpr,tpr,_,_,auc=roc_pr(score, event)
        ds=max(1,len(fpr)//2000)
        ax[0].plot(fpr[::ds],tpr[::ds],color=col,lw=1.6,label=f"{name}  AUC={auc:.3f}")
    ax[0].plot([0,1],[0,1],"k:",lw=1,label="ランダム 0.50")
    ax[0].set_xlabel("誤検出率 FPR"); ax[0].set_ylabel("検出率 TPR(recall)")
    ax[0].set_title(f"(a) 移動検出の ROC\n大移動=評価ゾーン上位{(1-event_q)*100:.0f}%", fontsize=11)
    ax[0].legend(fontsize=8.5, loc="lower right")

    # (b) Precision-Recall
    for name,score,col in detectors:
        _,_,prec,rec,_=roc_pr(score, event)
        ds=max(1,len(rec)//2000)
        ax[1].plot(rec[::ds],prec[::ds],color=col,lw=1.6,label=name)
    ax[1].axhline(base,color="k",ls=":",lw=1,label=f"基準率(base) {base:.2f}")
    ax[1].set_xlabel("recall(移動を捕まえた割合)"); ax[1].set_ylabel("precision(発火が本物の割合)")
    ax[1].set_ylim(0, min(1.0, base*4))
    ax[1].set_title("(b) Precision-Recall\nGR変化はprecisionが基準率を僅かに超えるのみ", fontsize=11)
    ax[1].legend(fontsize=8.5)

    # (c) lift: P(移動 | B パーセンタイル)
    pct=np.clip(np.searchsorted(np.sort(B), B)/len(B),0,1)
    edges=np.linspace(0,1,21); idx=np.clip(np.digitize(pct,edges[1:-1]),0,len(edges)-2)
    xc,pmove=[],[]
    for b in range(len(edges)-1):
        sel=idx==b
        if sel.sum()>500:
            xc.append((edges[b]+edges[b+1])/2*100); pmove.append(event[sel].mean())
    ax[2].plot(xc,pmove,"o-",color="#1f77b4",label="P(大移動 | GR変化パーセンタイル)")
    ax[2].axhline(base,color="k",ls=":",lw=1,label=f"基準率 {base:.2f}")
    ax[2].set_xlabel("GR変化 |ΔGR| のパーセンタイル"); ax[2].set_ylabel("P(大移動)")
    ax[2].set_title("(c) GR変化が大きいほど移動確率は上がるが\n基準率の ~1.3倍止まり(弱い手掛かり)", fontsize=11)
    ax[2].legend(fontsize=8.5)

    fig.suptitle("WHEN(いつ動くか): GR変化は移動検出の弱い手掛かり — 評価ゾーン・全773井", fontsize=12.5)
    fig.tight_layout(rect=(0,0,1,0.96))
    p=os.path.join(OUT_DIR,"fig10_when_detection.png")
    fig.savefig(p,dpi=130,bbox_inches="tight"); plt.close(fig)
    aucB=roc_pr(B,event)[4]; aucAB=roc_pr(A*B,event)[4]
    print(f"  [fig10] base={base:.3f}  AUC(B)={aucB:.3f}  AUC(A·B)={aucAB:.3f} -> {p}")
    return dict(base_rate=base, auc_B=aucB, auc_AB=aucAB)


# ════════════════════════════════════════════════════════════════════════
# Fig 11 — invisible(移動が GR に現れない)の正体
# ════════════════════════════════════════════════════════════════════════
def fig11_invisible(A,B,C,P,floor,event_qs):
    fig, ax = plt.subplots(1,3, figsize=(17,5.6))

    # (a) movement events で 予測応答 P vs 観測 B(象限=visible/blind/anomalous)
    eq=event_qs[0]
    ev=C>=np.quantile(C,eq)
    x=np.clip(P[ev],1e-3,None); y=np.clip(B[ev],1e-3,None)
    hb=ax[0].hexbin(x,y,xscale="log",yscale="log",gridsize=55,cmap="magma",norm=LogNorm(),mincnt=1)
    ax[0].axhline(floor,color="cyan",lw=1.2,ls="--"); ax[0].axvline(floor,color="cyan",lw=1.2,ls="--")
    vis=float(np.mean((P[ev]>=floor)&(B[ev]>=floor)))
    blind=float(np.mean(P[ev]<floor))
    anom=float(np.mean((P[ev]>=floor)&(B[ev]<floor)))
    ax[0].text(0.03,0.95,f"visible {vis:.0%}",transform=ax[0].transAxes,color="w",fontsize=10,va="top")
    ax[0].text(0.03,0.06,f"blind-zone(予測<床) {blind:.0%}",transform=ax[0].transAxes,color="cyan",fontsize=10)
    ax[0].text(0.50,0.06,f"anomalous {anom:.0%}",transform=ax[0].transAxes,color="orange",fontsize=10)
    ax[0].set_xlabel("予測 GR応答 |ΔGR_tw|(フルカーブ連鎖律)")
    ax[0].set_ylabel("観測 |ΔGR|")
    ax[0].set_title(f"(a) 大移動(上位{(1-eq)*100:.0f}%)時の予測 vs 観測\n床(シアン)未満=GRに出ない", fontsize=11)
    fig.colorbar(hb,ax=ax[0],label="点数(log)")

    # (b) 検出可能率 P(予測GR応答>=床=SNR>=1) vs 移動の大きさ |ΔTVT| — 感度別
    edges=np.quantile(C,np.linspace(0,0.999,30)); edges=np.unique(edges)
    idx=np.clip(np.digitize(C,edges[1:-1]),0,len(edges)-2)
    Ahi=A>=np.quantile(A,0.75); Alo=A<=np.quantile(A,0.25)
    for sub,lab,col in [(np.ones(len(C),bool),"全感度","#1f77b4"),
                        (Ahi,"感度 高(上位25%)","#d62728"),(Alo,"感度 低(下位25%)","#2ca02c")]:
        xc,det=[],[]
        for b in range(len(edges)-1):
            sel=sub&(idx==b)
            if sel.sum()>300:
                xc.append(np.median(C[sel])); det.append(np.mean(P[sel]>=floor))
        ax[1].plot(xc,det,"o-",color=col,ms=3,label=lab)
    ax[1].axhline(0.5,color="k",ls=":",lw=1)
    ax[1].set_xlim(0,np.quantile(C,0.999)); ax[1].set_ylim(0,1.0)
    ax[1].set_xlabel("移動の大きさ |ΔTVT| [ft](窓8ft)"); ax[1].set_ylabel("検出可能率 P(予測応答>=床)")
    ax[1].set_title("(b) GR検出には移動×感度が床を超える必要\n感度高なら小移動も検出可・感度低は大移動でも不可", fontsize=11)
    ax[1].legend(fontsize=8.5, loc="lower right")

    # (c) precision 側: GR発火のうち本物の移動 vs 横ノイズ誤発火
    fire=B>=2*floor   # はっきりした GR 変化
    ev=C>=np.quantile(C,event_qs[0])
    tp=float(np.mean(ev&fire)/np.mean(fire))
    ax[2].pie([tp,1-tp], labels=[f"本物の移動\n{tp:.0%}", f"横ノイズ誤発火\n{1-tp:.0%}"],
              colors=["#2ca02c","#d62728"], autopct="", startangle=90,
              wedgeprops=dict(width=0.45))
    ax[2].set_title(f"(c) 『GRがはっきり変化(>=2×床)』した点の内訳\n大半は移動でなく横方向不均質ノイズ", fontsize=11)

    fig.suptitle("invisible/誤発火: 見えない移動は主に GR平坦帯(blind-zone)、GR発火の多くは横ノイズ — 評価ゾーン",
                 fontsize=12.5)
    fig.tight_layout(rect=(0,0,1,0.96))
    p=os.path.join(OUT_DIR,"fig11_invisible.png")
    fig.savefig(p,dpi=130,bbox_inches="tight"); plt.close(fig)
    print(f"  [fig11] (上位{(1-event_qs[0])*100:.0f}%) visible={vis:.3f} blind={blind:.3f} anom={anom:.3f}  fire本物率={tp:.3f} -> {p}")
    return dict(visible=vis, blind=blind, anomalous=anom, fire_precision=tp)


# ════════════════════════════════════════════════════════════════════════
# Fig 12 — WHICH WAY(向き)+ 総合解像力
# ════════════════════════════════════════════════════════════════════════
def fig12_direction(A,B,C,P,sd,st,ss,floor,event_q):
    ev=C>=np.quantile(C,event_q)
    correct=(sd*ss)==st     # 観測GR変化の符号×感度符号 == 真の移動符号
    fig, ax = plt.subplots(1,3, figsize=(17,5.6))

    # (a) 向き正答率 vs |ΔGR| パーセンタイル(移動イベントに限定, A高/全)
    pct=np.clip(np.searchsorted(np.sort(B),B)/len(B),0,1)
    edges=np.linspace(0,1,16); idx=np.clip(np.digitize(pct,edges[1:-1]),0,len(edges)-2)
    Ahi=A>=np.quantile(A,0.66)
    for sub,lab,col in [(ev,"移動イベント全て","#1f77b4"),(ev&Ahi,"移動イベント∩感度高","#d62728")]:
        xc,acc=[],[]
        for b in range(len(edges)-1):
            sel=sub&(idx==b)
            if sel.sum()>300:
                xc.append((edges[b]+edges[b+1])/2*100); acc.append(correct[sel].mean())
        ax[0].plot(xc,acc,"o-",color=col,ms=4,label=lab)
    ax[0].axhline(0.5,color="k",ls=":",lw=1,label="コイン 0.5")
    ax[0].set_xlabel("|ΔGR| パーセンタイル"); ax[0].set_ylabel("向き正答率")
    ax[0].set_ylim(0.4,0.85)
    ax[0].set_title("(a) GR がはっきり動くほど向きは読めるが\n頭打ち ~0.7(コイン50%超だが弱)", fontsize=11)
    ax[0].legend(fontsize=8.5)

    # (b) 向き正答率 vs 感度 A パーセンタイル
    pctA=np.clip(np.searchsorted(np.sort(A),A)/len(A),0,1)
    idxA=np.clip(np.digitize(pctA,edges[1:-1]),0,len(edges)-2)
    xc,acc=[],[]
    for b in range(len(edges)-1):
        sel=ev&(idxA==b)
        if sel.sum()>300:
            xc.append((edges[b]+edges[b+1])/2*100); acc.append(correct[sel].mean())
    ax[1].plot(xc,acc,"o-",color="#2ca02c")
    ax[1].axhline(0.5,color="k",ls=":",lw=1,label="コイン 0.5")
    ax[1].set_xlabel("感度 |GR'| パーセンタイル"); ax[1].set_ylabel("向き正答率(移動イベント)")
    ax[1].set_ylim(0.4,0.85)
    ax[1].set_title("(b) 感度が高いほど向きが読める\n(連鎖律の符号が信頼できる)", fontsize=11)
    ax[1].legend(fontsize=8.5)

    # (c) 解像可能率(検出∧向き正答) vs 移動の大きさ |ΔTVT|
    detok=P>=floor
    edges=np.quantile(C,np.linspace(0,0.999,30)); edges=np.unique(edges)
    idx=np.clip(np.digitize(C,edges[1:-1]),0,len(edges)-2)
    xc,det,res=[],[],[]
    for b in range(len(edges)-1):
        sel=idx==b
        if sel.sum()>300:
            xc.append(np.median(C[sel])); det.append(np.mean(detok[sel]))
            res.append(np.mean(detok[sel]&correct[sel]))
    ax[2].plot(xc,det,"o-",color="#2ca02c",ms=3,label="検出可能 P(GR応答>=床)")
    ax[2].plot(xc,res,"o-",color="#d62728",ms=3,label="完全解像(検出∧向き正答)")
    ax[2].axhline(0.5,color="k",ls=":",lw=1,alpha=0.5)
    ax[2].set_xlim(0,np.quantile(C,0.999)); ax[2].set_ylim(0,1.0)
    ax[2].set_xlabel("移動の大きさ |ΔTVT| [ft](窓8ft)"); ax[2].set_ylabel("割合")
    ax[2].set_title("(c) 『いつ&どっち』を解ける割合は移動が大きいほど上昇\n小移動(大多数)は不可視・大移動のみ解像", fontsize=11)
    ax[2].legend(fontsize=8.5, loc="upper left")

    # 参考値: event(大移動)に対する検出・解像率
    det_rate=float(np.mean(detok[ev]))
    dir_given_det=float(correct[ev&detok].mean()) if (ev&detok).sum()>50 else float("nan")
    resolved=float(np.mean((detok&correct)[ev]))

    fig.suptitle("WHICH WAY(どっち向き)+ 総合解像力 ※向き正答率は『真TVTを知る』前提=oracle上限"
                 "(運用のpersistence位置では全スケールでコインに崩壊→fig14) — 評価ゾーン",
                 fontsize=11.5)
    fig.tight_layout(rect=(0,0,1,0.96))
    p=os.path.join(OUT_DIR,"fig12_direction.png")
    fig.savefig(p,dpi=130,bbox_inches="tight"); plt.close(fig)
    print(f"  [fig12] event検出可能={det_rate:.3f} dir|検出={dir_given_det:.3f} 解像={resolved:.3f} -> {p}")
    return dict(event_detect_rate=det_rate, dir_given_detect=dir_given_det, event_resolved=resolved)


# ════════════════════════════════════════════════════════════════════════
# Fig 13 — スケール依存: per-step は不可視, 中距離(累積ドリフト)で検出/解像が改善
# ════════════════════════════════════════════════════════════════════════
def fig13_scale(wells, scales=(8,15,30,60,100,150,200)):
    aucB=[];aucAB=[];blind=[];resolved=[];movep90=[]
    for W in scales:
        A=[];B=[];C=[];P=[];sd=[];st=[];ss=[]
        for w in wells:
            md=w["md"];tvt=w["tvt"];gr=w["gr"];pres=w["grpresent"];after=~w["ps_mask"]
            if len(md)<=W: continue
            dgr=gr[W:]-gr[:-W];dtvt=tvt[W:]-tvt[:-W];tmid=0.5*(tvt[W:]+tvt[:-W])
            slope=_light_slope_at(w,tmid);g=w["tw_grid"];gg=w["tw_gr_raw"]
            pint=(np.interp(tvt[W:],g,gg,left=np.nan,right=np.nan)
                  - np.interp(tvt[:-W],g,gg,left=np.nan,right=np.nan))
            ok=pres[W:]&pres[:-W]&np.isfinite(slope)&np.isfinite(pint)&after[W:]&after[:-W]
            A.append(np.abs(slope[ok]));B.append(np.abs(dgr[ok]));C.append(np.abs(dtvt[ok]))
            P.append(np.abs(pint[ok]));sd.append(np.sign(dgr[ok]));st.append(np.sign(dtvt[ok]));ss.append(np.sign(slope[ok]))
        A=np.concatenate(A);B=np.concatenate(B);C=np.concatenate(C);P=np.concatenate(P)
        sd=np.concatenate(sd);st=np.concatenate(st);ss=np.concatenate(ss)
        floor=np.median(B[C<0.1*W/8])
        ev=C>=np.quantile(C,0.90)
        _,_,_,_,ab=roc_pr(B,ev); _,_,_,_,aab=roc_pr(A*B,ev)
        aucB.append(ab);aucAB.append(aab)
        blind.append(float(np.mean(P[ev]<floor)))
        correct=(sd*ss)==st
        resolved.append(float(np.mean(((P>=floor)&correct)[ev])))
        movep90.append(float(np.quantile(C,0.90)))
        print(f"    W={W:4d} move90={movep90[-1]:.2f}ft AUC(B)={ab:.3f} blind={blind[-1]:.2f} resolved={resolved[-1]:.2f}")

    fig, ax = plt.subplots(1,2, figsize=(14,5.6))
    ax[0].plot(scales,aucB,"o-",color="#1f77b4",label="AUC(|ΔGR|)")
    ax[0].plot(scales,aucAB,"s-",color="#d62728",label="AUC(感度×|ΔGR|)")
    ax[0].axhline(0.5,color="k",ls=":",lw=1,label="ランダム")
    ax[0].set_xlabel("変化スケール W [ft]"); ax[0].set_ylabel("移動検出 AUC(上位10%)")
    ax[0].set_title("(a) 移動検出力は中距離(W~30ft)で最大\nper-step(8ft)は弱・長すぎ(200ft)も符号相殺で低下", fontsize=11)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

    ax[1].plot(scales,blind,"o-",color="#7f7f7f",label="blind率(予測応答<床)")
    ax[1].plot(scales,resolved,"o-",color="#d62728",label="完全解像率(検出∧向き正答)")
    ax[1].set_xlabel("変化スケール W [ft]"); ax[1].set_ylabel("大移動(上位10%)に占める割合")
    ax[1].set_title("(b) 累積ドリフトが床を超える中距離で\n不可視↓・解像↑(per-step は殆ど不可視)", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)
    ax2=ax[1].twinx(); ax2.plot(scales,movep90,"^--",color="#2ca02c",alpha=0.6)
    ax2.set_ylabel("上位10%移動 |ΔTVT| [ft]", color="#2ca02c"); ax2.tick_params(axis="y",labelcolor="#2ca02c")

    fig.suptitle("スケール依存: 局所(per-step)の移動は GR に出ないが、中距離(~30-60ft)の累積ドリフトは検出/解像できる"
                 " ※解像率(赤)は真TVT前提=oracle上限(運用はfig14でコイン) — 評価ゾーン", fontsize=11)
    fig.tight_layout(rect=(0,0,1,0.96))
    p=os.path.join(OUT_DIR,"fig13_scale_detection.png")
    fig.savefig(p,dpi=130,bbox_inches="tight"); plt.close(fig)
    pd.DataFrame({"W":scales,"move_p90":movep90,"auc_B":aucB,"auc_AB":aucAB,
                  "blind_top10":blind,"resolved_top10":resolved}).to_csv(
        os.path.join(OUT_DIR,"metrics_scale_detection.csv"),index=False)
    print(f"  [fig13] -> {p}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    ap.add_argument("--scale", type=int, default=V.PRIMARY_W)
    ap.add_argument("--event_q", type=float, default=0.90, help="大移動の分位(評価ゾーン内)")
    args=ap.parse_args()
    W=args.scale
    print(f"=== exp050 WHEN/WHICH: GR変化で移動の timing/direction を取れるか (W={W}) ===")
    wells=V.load_all(args.nwells)
    A,B,C,P,sd,st,ss=gather_eval(wells,W)
    print(f"eval-zone pairs: {len(A)}")
    floor=float(np.median(B[C<0.1]))
    event=C>=np.quantile(C,args.event_q)
    print(f"floor={floor:.2f}  event=|ΔTVT|>={np.quantile(C,args.event_q):.2f}ft  base_rate={event.mean():.3f}")
    s10=fig10_when(A,B,C,event,floor,args.event_q)
    s11=fig11_invisible(A,B,C,P,floor,[0.80,0.90,0.95])
    s12=fig12_direction(A,B,C,P,sd,st,ss,floor,args.event_q)
    pd.DataFrame([{"n_eval_pairs":len(A),"W":W,"event_q":args.event_q,"floor":floor,
                   **s10,**s11,**s12}]).to_csv(os.path.join(OUT_DIR,"metrics_when_direction.csv"),index=False)
    print("[fig13] scale dependence …")
    fig13_scale(wells)
    print("done.")


if __name__=="__main__":
    main()

"""
exp050 追補3 — ★決定的訂正: 「感度ゲートで向きが読める」は *真TVTを知っている時だけ*。

検証(敵対クリティック)の指摘:
  これまでの「typewell感度 A=|GR'(TVT)| が高い所では移動の向きが 52→85% 読める」は、
  A と 向き符号 sign(GR'(TVT)) を **真の TVT** で評価していた。だが評価ゾーンで TVT は未知
  (=予測対象)。運用時に使えるのは persistence(最後の既知 TVT_input を横引き)だけ。

  連鎖律で向きを読むには「今いる層序位置」での感度 GR'(TVT) の符号が要る。位置が分からねば
  符号も分からない ⇒ **向きの回収は『位置を知ること』と同義**(=予測したい当の量)。

本スクリプトは、向きの正答率を
  (A) oracle      : TVT_est = 真TVT(各点)
  (B) operational : TVT_est = persistence(=PS時点の既知TVTを横引き, 運用で唯一使える)
  (C) graded      : TVT_est = α·真 + (1-α)·persistence  (位置知識の質を α で連続変化)
で比較し、(B) がコイン 0.50 に潰れること=回収可能性は位置推定の質に等しいことを可視化。

出力: fig14_oracle_gap.png / metrics_oracle_gap.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
import visualize_gr_change as V

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def slope_light_at(w, q):
    g=w["tw_grid"]
    s=np.interp(q,g,w["tw_slope_light"],left=np.nan,right=np.nan)
    return np.where((q<w["tw_tvt_min"])|(q>w["tw_tvt_max"]),np.nan,s)


def collect(wells, W, alphas):
    """各スケール W で、向き正答(oracle/operational/graded)と補助量を集計。"""
    out={"true_all":[0,0],"true_hi":[0,0],"ps_all":[0,0],"ps_hi":[0,0]}
    grad={a:[0,0] for a in alphas}
    drift=[]; corrAA=[]   # 真A vs psA の井内相関材料
    A_true_all=[]; A_ps_all=[]
    for w in wells:
        md=w["md"]; tvt=w["tvt"]; gr=w["gr"]; pres=w["grpresent"]
        after=~w["ps_mask"]; known=np.where(w["ps_mask"])[0]
        if len(md)<=W or len(known)==0 or after.sum()<30:
            continue
        tvt_ps=tvt[known[-1]]                      # persistence = 最後の既知 TVT
        dgr=gr[W:]-gr[:-W]; dtvt=tvt[W:]-tvt[:-W]; tmid=0.5*(tvt[W:]+tvt[:-W])
        ok=pres[W:]&pres[:-W]&after[W:]&after[:-W]
        if ok.sum()<30: continue
        d=dgr[ok]; dt=dtvt[ok]; tm=tmid[ok]
        ev=np.abs(dt)>=np.quantile(np.abs(dt),0.90)   # 大移動(井内上位10%)
        st=np.sign(dt)
        sl_true=slope_light_at(w,tm)
        sl_ps=slope_light_at(w,np.full_like(tm,tvt_ps))
        good=np.isfinite(sl_true)&np.isfinite(sl_ps)
        ev=ev&good
        if ev.sum()<5: continue
        # oracle
        ct=np.sign(d*sl_true)==st
        # operational(persistence位置の感度符号)
        cp=np.sign(d*np.where(sl_ps==0,1.0,sl_ps))==st
        At=np.abs(sl_true); Ap=np.abs(sl_ps)
        # 高感度ゲート(全井プールの上位1/3で後段判定するため値を貯める)
        out["true_all"][0]+=ct[ev].sum(); out["true_all"][1]+=ev.sum()
        out["ps_all"][0]+=cp[ev].sum();   out["ps_all"][1]+=ev.sum()
        A_true_all.append(At[ev]); A_ps_all.append(Ap[ev])
        # graded
        for a in alphas:
            te=a*tm+(1-a)*tvt_ps
            sl=slope_light_at(w,te)
            cg=np.sign(d*np.where(np.isfinite(sl)&(sl!=0),sl,1.0))==st
            m=ev&np.isfinite(sl)
            grad[a][0]+=cg[m].sum(); grad[a][1]+=m.sum()
        # drift と 井内 A 相関
        drift.append(np.abs(tvt[after]-tvt_ps))
        if np.ptp(At[ev])>0 and np.ptp(Ap[ev])>0:
            corrAA.append(np.corrcoef(At[ev],Ap[ev])[0,1])
        # ためた高感度判定用に符号正誤も保持
        out.setdefault("_ct",[]).append(ct[ev]); out.setdefault("_cp",[]).append(cp[ev])
    # 高感度ゲート(プール上位1/3)
    At=np.concatenate(A_true_all); Ap=np.concatenate(A_ps_all)
    ct=np.concatenate(out["_ct"]); cp=np.concatenate(out["_cp"])
    hit=At>=np.quantile(At,0.66); hip=Ap>=np.quantile(Ap,0.66)
    corr_pool=float(np.corrcoef(At,Ap)[0,1])   # プール(井跨ぎ): 真位置感度 vs persistence位置感度
    res={
        "true_all":out["true_all"][0]/out["true_all"][1],
        "true_hi":ct[hit].mean(),
        "ps_all":out["ps_all"][0]/out["ps_all"][1],
        "ps_hi":cp[hip].mean(),
        "grad":{a:grad[a][0]/grad[a][1] for a in alphas},
        "drift":np.concatenate(drift),
        "corrAA":corr_pool,
    }
    return res


def main():
    print("=== exp050 oracle gap: 向き回収は真TVTを知る時だけ ===")
    wells=V.load_all(None)
    scales=[8,16,32,64,100]
    alphas=[0.0,0.25,0.5,0.75,1.0]
    bys={s:collect(wells,s,alphas) for s in scales}
    s0=32
    r0=bys[s0]
    print(f"corr(A_true,A_ps) 井内平均={r0['corrAA']:.3f}  drift median={np.median(r0['drift']):.1f}ft p99={np.percentile(r0['drift'],99):.0f}ft")

    fig,ax=plt.subplots(1,3,figsize=(17,5.6))
    # (a) 向き正答率 vs スケール: oracle vs operational
    ax[0].plot(scales,[bys[s]["true_hi"] for s in scales],"o-",color="#d62728",label="oracle・感度高(真TVT)")
    ax[0].plot(scales,[bys[s]["true_all"] for s in scales],"o--",color="#d62728",alpha=0.6,label="oracle・全(真TVT)")
    ax[0].plot(scales,[bys[s]["ps_hi"] for s in scales],"s-",color="#1f77b4",label="operational・感度高(persistence)")
    ax[0].plot(scales,[bys[s]["ps_all"] for s in scales],"s--",color="#1f77b4",alpha=0.6,label="operational・全(persistence)")
    ax[0].axhline(0.5,color="k",ls=":",lw=1,label="コイン 0.5")
    ax[0].set_xlabel("変化スケール W [ft]"); ax[0].set_ylabel("移動の向き正答率(大移動)")
    ax[0].set_ylim(0.45,0.9)
    ax[0].set_title("(a) ★向きが読めるのは真TVT(oracle)を知る時だけ\n運用(persistence位置)では全スケールでコイン", fontsize=11)
    ax[0].legend(fontsize=8)

    # (b) 位置知識の質 α と 向き正答率(graded, W=32)
    al=alphas; gv=[r0["grad"][a] for a in al]
    ax[1].plot([a*100 for a in al],gv,"o-",color="#2ca02c")
    ax[1].axhline(0.5,color="k",ls=":",lw=1,label="コイン 0.5")
    ax[1].set_xlabel("位置推定の質 α [%](0=persistence, 100=真TVT)")
    ax[1].set_ylabel(f"向き正答率(W={s0})")
    ax[1].set_title("(b) 向きの回収可能性 = 位置推定の質に等しい\n位置を知らねば向きも分からない(連鎖律の循環)", fontsize=11)
    ax[1].legend(fontsize=8.5)

    # (c) なぜ崩れるか: 評価ゾーンでビットは PS アンカーから大きくドリフト
    dr=r0["drift"]
    ax[2].hist(dr[dr<np.percentile(dr,99)],bins=60,color="#7f7f7f")
    ax[2].axvline(np.median(dr),color="r",lw=1.5,label=f"中央値 {np.median(dr):.1f}ft")
    ax[2].set_xlabel("評価ゾーンの真TVT − persistence位置 |ft|")
    ax[2].set_ylabel("点数")
    ax[2].set_title(f"(c) ビットは PS から中央値{np.median(dr):.1f}ft(p99 {np.percentile(dr,99):.0f}ft)ドリフト\n→ persistence の感度/符号は別の層序のもの(corr={r0['corrAA']:.2f})", fontsize=11)
    ax[2].legend(fontsize=8.5)

    fig.suptitle("★決定的訂正: GR の連鎖律で『どっち向き』を読むには今いる層序位置(真TVT)が必要 — それは予測対象なので運用では回収不能(コイン)",
                 fontsize=12)
    fig.tight_layout(rect=(0,0,1,0.96))
    p=os.path.join(OUT_DIR,"fig14_oracle_gap.png")
    fig.savefig(p,dpi=130,bbox_inches="tight"); plt.close(fig)
    print(f"  [fig14] -> {p}")
    pd.DataFrame([{"W":s,**{k:bys[s][k] for k in ["true_all","true_hi","ps_all","ps_hi"]}} for s in scales]
                 ).to_csv(os.path.join(OUT_DIR,"metrics_oracle_gap.csv"),index=False)
    for s in scales:
        b=bys[s]
        print(f"  W={s:4d}  oracle_hi={b['true_hi']:.3f} oracle_all={b['true_all']:.3f}  ps_hi={b['ps_hi']:.3f} ps_all={b['ps_all']:.3f}")


if __name__=="__main__":
    main()

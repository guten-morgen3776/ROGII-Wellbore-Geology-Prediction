"""
exp237 — CRF 設計のための実測(4枚図)。

CRF を「HMM のポテンシャルを学習で置換したもの」として設計するにあたり、
どこにレバーがあり/無いかを 773 井フル + 既存 OOF から実測する。

1. 断層ステップの分布 vs HMM 位置カーネルの表現可能範囲(=遷移の構造的欠陥)
2. 断層帯別の SSE シェア(=断層レバーの大きさ)
3. easy/mid/hard 帯の HMM vs PF(=exp224 過平滑診断の再掲)
4. 同一モデルクラス内のラダー(exp088 CRF 15.35 → HMM 11.04)= ポテンシャル次第で 4.9ft 動く

出力: exp237_crf_levers.png / crf_levers.json
"""
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:                                    # py3.12 では japanize_matplotlib が distutils 依存で import 不能
    import japanize_matplotlib  # noqa: F401
except Exception:                       # → 同梱の IPAexGothic(同じフォント)を直接登録して同結果を得る
    import os
    import site
    from matplotlib import font_manager
    for sp in site.getsitepackages():
        ttf = os.path.join(sp, "japanize_matplotlib", "fonts", "ipaexg.ttf")
        if os.path.exists(ttf):
            font_manager.fontManager.addfont(ttf)
            matplotlib.rcParams["font.family"] = "IPAexGothic"
            break
    else:
        raise RuntimeError("ipaexg.ttf が見つからない(日本語が文字化けする)")


ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"

# HMM deploy config (exp223/224): step=0.20ft, 5-tap = +-2 cells, rate grid +-0.10..0.12 ft/ft
STEP = 0.20
TAP_FT = 2 * STEP           # 0.40 ft: 位置カーネルのハード打切り(mu の周り +-2 セル)
RATE_MAX = 0.12             # rates = linspace(-span, span, 41), span = max(0.10, |ir|+0.04)


def scan_wells():
    rows = []
    steps_all = []
    for f in sorted(glob.glob(f"{ROOT}/input/train/*__horizontal_well.csv")):
        wid = f.split("/")[-1].split("__")[0]
        d = pd.read_csv(f, usecols=["MD", "TVT", "TVT_input"])
        ev = d["TVT_input"].isna().values
        if ev.sum() < 10:
            continue
        dt = np.abs(np.diff(d["TVT"].values))
        m = ev[1:] & ev[:-1]
        s = dt[m]
        if len(s) == 0:
            continue
        steps_all.append(s)
        rows.append(dict(wid=wid, maxstep=float(s.max()), n_over_tap=int((s > TAP_FT).sum())))
    return pd.DataFrame(rows), np.concatenate(steps_all)


def main():
    wells, S = scan_wells()
    dg = pd.read_csv(f"{ROOT}/EXP/exp224/diag_wells.csv")   # wid,n,rmse_hmm,rmse_pf,sse_hmm,sse_pf
    m = dg.merge(wells, on="wid")
    tot_h, tot_p, tot_n = m.sse_hmm.sum(), m.sse_pf.sum(), m.n.sum()

    bands = [(0, 0.5, "断層なし\n(<0.5ft)"), (0.5, 2, "0.5-2ft"), (2, 5, "2-5ft"), (5, 99, "5ft 超")]
    bstat = []
    for lo, hi, name in bands:
        f_ = (m.maxstep >= lo) & (m.maxstep < hi)
        bstat.append(dict(name=name, n=int(f_.sum()), pw=100 * f_.mean(),
                          sh_h=100 * m.loc[f_, "sse_hmm"].sum() / tot_h,
                          sh_p=100 * m.loc[f_, "sse_pf"].sum() / tot_p,
                          rmse_h=float(np.sqrt(m.loc[f_, "sse_hmm"].sum() / m.loc[f_, "n"].sum())),
                          rmse_p=float(np.sqrt(m.loc[f_, "sse_pf"].sum() / m.loc[f_, "n"].sum()))))
    B = pd.DataFrame(bstat)

    # 断層井(>=2ft)を「断層なし井の水準」まで改善できた場合の pooled(=断層レバーの現実的天井)
    fw = m.maxstep >= 2
    rmse_nf = np.sqrt(m.loc[~fw, "sse_hmm"].sum() / m.loc[~fw, "n"].sum())
    rmse_fw = np.sqrt(m.loc[fw, "sse_hmm"].sum() / m.loc[fw, "n"].sum())
    sse_fixed = m.loc[~fw, "sse_hmm"].sum() + m.loc[fw, "sse_hmm"].sum() * (rmse_nf / rmse_fw) ** 2
    hmm_if_faults_fixed = float(np.sqrt(sse_fixed / tot_n))
    hmm_if_faults_zero = float(np.sqrt(m.loc[~fw, "sse_hmm"].sum() / tot_n))

    out = dict(
        n_wells=int(len(m)),
        step_median=float(np.median(S)), step_p99=float(np.percentile(S, 99)),
        step_p999=float(np.percentile(S, 99.9)), step_max=float(S.max()),
        frac_steps_over_tap=float((S > TAP_FT).mean()),
        wells_with_step_over_1ft=int((m.maxstep > 1).sum()),
        bands=bstat,
        hmm_base=float(np.sqrt(tot_h / tot_n)), pf_base=float(np.sqrt(tot_p / tot_n)),
        hmm_if_faults_fixed=hmm_if_faults_fixed, hmm_if_faults_zero=hmm_if_faults_zero,
    )
    json.dump(out, open(f"{ROOT}/EXP/exp237/crf_levers.json", "w"), indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    # (1) 断層ステップ分布 vs HMM 位置カーネルの表現可能域
    a = ax[0, 0]
    bins = np.logspace(-3, 1.3, 70)
    a.hist(S[S > 0], bins=bins, color="#4C78A8", alpha=.85)
    a.axvline(TAP_FT, color="crimson", lw=2)
    a.axvline(RATE_MAX + TAP_FT, color="darkorange", lw=2, ls="--")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("|ΔTVT| / 1 MD サンプル (ft, log)")
    a.set_ylabel("サンプル数 (log)")
    a.set_title(f"① 断層は HMM 遷移の表現域の外\n"
                f"5-tap 打切り {TAP_FT:.1f}ft(赤)/ rate 込み上限 ~{RATE_MAX+TAP_FT:.2f}ft(橙)を超える "
                f"ステップ = {100*(S>TAP_FT).mean():.3f}% / 最大 {S.max():.1f}ft")
    a.text(TAP_FT * 1.15, a.get_ylim()[1] * .2, "5-tap ハード打切り\n(この外は確率 0)",
           color="crimson", fontsize=9)

    # (2) 断層帯別 SSE シェア
    a = ax[0, 1]
    x = np.arange(len(B)); w = .27
    a.bar(x - w, B.pw, w, label="井の割合 %", color="#9ECAE9")
    a.bar(x, B.sh_h, w, label="HMM SSE シェア %", color="#4C78A8")
    a.bar(x + w, B.sh_p, w, label="PF SSE シェア %", color="#F58518")
    for i, r in B.iterrows():
        a.text(i, max(r.sh_h, r.sh_p) + 1.5, f"HMM {r.rmse_h:.1f}\nPF {r.rmse_p:.1f}",
               ha="center", fontsize=8)
    a.set_xticks(x); a.set_xticklabels(B.name)
    a.set_ylabel("%"); a.legend()
    a.set_title(f"② 断層井(2ft 以上)= {100*fw.mean():.1f}% の井が HMM SSE の "
                f"{100*m.loc[fw,'sse_hmm'].sum()/tot_h:.1f}%\n"
                f"断層井を「断層なし水準」に直せば HMM {out['hmm_base']:.2f} → {hmm_if_faults_fixed:.2f} "
                f"(−{out['hmm_base']-hmm_if_faults_fixed:.2f})")

    # (3) easy/mid/hard(exp224 診断)
    a = ax[1, 0]
    lbl = ["easy\n(PF<5, 335井)", "mid\n(5–15, 342井)", "hard\n(PF>15, 96井)"]
    hmm_b = [5.35, 11.43, 20.27]; pf_b = [3.36, 8.55, 25.02]
    x = np.arange(3); w = .35
    a.bar(x - w / 2, hmm_b, w, label="HMM", color="#4C78A8")
    a.bar(x + w / 2, pf_b, w, label="PF", color="#F58518")
    for i, (h, p) in enumerate(zip(hmm_b, pf_b)):
        a.text(i - w / 2, h + .3, f"{h:.2f}", ha="center", fontsize=9)
        a.text(i + w / 2, p + .3, f"{p:.2f}", ha="center", fontsize=9)
    a.set_xticks(x); a.set_xticklabels(lbl); a.set_ylabel("pooled RMSE (ft)"); a.legend()
    a.set_title("③ HMM は easy/mid で過平滑に負け、hard で大勝(exp224)\n"
                "= 「一律に締める」のでなく条件付きで締める余地(CRF の gate)")

    # (4) 同一モデルクラス内のラダー
    a = ax[1, 1]
    names = ["persistence", "cost-map mean\n(exp220 Stage0)", "exp088 CRF\nPhase0(手設定)",
             "★HMM\n(exp223 手設定)", "PF\n(exp160)", "HMM+PF\n50/50 blend"]
    vals = [15.9099, 15.93, 15.3464, 11.0444, 10.7248, 9.6757]
    cols = ["#BAB0AC", "#BAB0AC", "#E45756", "#4C78A8", "#F58518", "#54A24B"]
    a.barh(range(len(vals)), vals, color=cols)
    for i, v in enumerate(vals):
        a.text(v + .12, i, f"{v:.2f}", va="center", fontsize=9)
    a.set_yticks(range(len(vals))); a.set_yticklabels(names, fontsize=9)
    a.invert_yaxis(); a.set_xlabel("honest 773 pooled RMSE (ft)"); a.set_xlim(0, 18)
    a.set_title("④ 同じモデルクラス(pos×rate 格子 + GR emission + 運動 prior)で\n"
                "exp088 CRF 15.35 → HMM 11.04 = ポテンシャルの作り方だけで 4.9ft")

    plt.tight_layout()
    plt.savefig(f"{ROOT}/EXP/exp237/exp237_crf_levers.png", dpi=130)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

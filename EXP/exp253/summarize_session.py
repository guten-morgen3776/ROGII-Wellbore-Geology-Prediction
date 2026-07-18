"""
このセッションで回した WARP 施策の **fold 別 RMSE** を一覧化する(ユーザ依頼)。

  ../exp008/.venv/bin/python summarize_session.py

★施策は「測り方」が2群に分かれるので混ぜない:
  A群(5-fold × EMA 有り) … exp207 base と直接比較できる。判断はここ。
  B群(fold0 のみ・EMA 無し) … exp251 のアーキ4軸 ablation(ざっくり比較用)。
  C群(部分実行) … exp252 sincos(悪化が明白で fold0/1 で打ち切り)。

出力: session_warp_folds.png / session_warp_folds.md
"""
import re, json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
FLAT = {0: 14.2705, 1: 17.5858, 2: 13.5826, 3: 18.3906, 4: 16.8140}
FLAT_ALL = 15.9099


def setup_font():
    for p in glob.glob(str(EXP / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        return
    print("[warn] ipaexg.ttf 未検出")


def load_info(path, key):
    """res_*.json の info[fold][key] を fold 別 dict で返す。"""
    d = json.load(open(path))
    info = d["info"] if "info" in d else d
    return {int(f): info[str(f)][key] for f in range(5) if str(f) in info}


def pooled_from_oof(path):
    d = np.load(path, allow_pickle=True)
    return float(np.sqrt(np.mean((d["pred"] - d["true"]) ** 2)))


# ============ A群: 5-fold × EMA 有り ============
A = {}
A["base (exp207)"] = dict(
    raw=load_info(EXP / "exp207" / "res_ema.json", "best_raw"),
    ema=load_info(EXP / "exp207" / "res_ema.json", "best_ema"),
    oof_raw=11.30889892578125, oof_ema=11.456709861755371, exp="exp207", note="対照(全アームの基準)")
A["no_sam (SAM除去)"] = dict(
    raw=load_info(EXP / "exp251" / "res_5fold_no_sam.json", "best_raw"),
    ema=load_info(EXP / "exp251" / "res_5fold_no_sam.json", "best_ema"),
    oof_raw=pooled_from_oof(EXP / "exp251" / "oof_5fold_no_sam_raw_best.npz"),
    oof_ema=pooled_from_oof(EXP / "exp251" / "oof_5fold_no_sam_ema_best.npz"),
    exp="exp251", note="非レバー(除去は無料)")
A["curv (曲率3ch追加)"] = dict(
    raw=load_info(EXP / "exp252" / "res_curv.json", "best_raw"),
    ema=load_info(EXP / "exp252" / "res_curv.json", "best_ema"),
    oof_raw=pooled_from_oof(EXP / "exp252" / "oof_curv_raw_best.npz"),
    oof_ema=pooled_from_oof(EXP / "exp252" / "oof_curv_ema_best.npz"),
    exp="exp252", note="WASH(最適化の加速のみ)")
for arm, lab, note in [("gate_e1", "gate_e1 (e1:SAM→GeomGate)", "e1=迂回可能で薄い"),
                       ("film_e1", "film_e1 (e1:SAM→GeomFiLM)", "悪化"),
                       ("film_e6", "film_e6 (e6にGeomFiLM追加)", "★最強signal(有意未満)")]:
    A[lab] = dict(raw=load_info(EXP / "exp253" / f"res_{arm}.json", "best_raw"),
                  ema=load_info(EXP / "exp253" / f"res_{arm}.json", "best_ema"),
                  oof_raw=pooled_from_oof(EXP / "exp253" / f"oof_{arm}_raw_best.npz"),
                  oof_ema=pooled_from_oof(EXP / "exp253" / f"oof_{arm}_ema_best.npz"),
                  exp="exp253", note=note)

# ============ B群: fold0 のみ・EMA 無し(exp251 アーキ4軸) ============
b_all = json.load(open(EXP / "exp251" / "res_all.json"))
B = {}
for arm, lab in [("base", "base"), ("no_sam", "no_sam(SAM除去)"), ("no_cam", "no_cam(CAM除去)"),
                 ("q_gr", "q_gr(Query=GRのみ)"), ("q_geom", "q_geom(Query=幾何のみ)"),
                 ("flat_rsu", "flat_rsu(RSU入れ子→平坦)")]:
    c = np.array(b_all[arm]["curve"])
    B[lab] = dict(best=b_all[arm]["best"], last20=float(c[-20:].mean()), sd=float(c[-20:].std()))

# ============ C群: exp252 sincos(打ち切り) ============
C = {}
pat = re.compile(r"\[sincos fold(\d)\] bestEMA=([\d.]+) bestRAW=([\d.]+)")
for ln in open(EXP / "exp252" / "train_5fold_sincos_partial.log"):
    m = pat.search(ln)
    if m:
        C[int(m.group(1))] = dict(ema=float(m.group(2)), raw=float(m.group(3)))


def main():
    setup_font()
    lines = []
    P = lines.append
    P("# このセッションの WARP 施策 — fold 別 RMSE 一覧\n")
    P(f"全 773井 flat persistence = **{FLAT_ALL}**(exp001 と一致 = 集計健全)。")
    P("fold 別 flat: " + " / ".join(f"fold{f}={FLAT[f]:.4f}" for f in range(5)) + "\n")
    P("★**fold ごとに難易度が全く違う**(flat が 13.58〜18.39)ので、fold 間の絶対値比較は無意味。")
    P("見るべきは **同じ fold での base との差**。\n")

    for kind, kname in (("ema", "EMA(best) ★主指標"), ("raw", "raw(best)")):
        P(f"\n## A群: 5-fold × {kname}\n")
        P("| arm | exp | fold0 | fold1 | fold2 | fold3 | fold4 | **pooled OOF** | Δbase |")
        P("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        bref = A["base (exp207)"][kind]
        boof = A["base (exp207)"][f"oof_{kind}"]
        for lab, d in A.items():
            cells = []
            for f in range(5):
                v = d[kind][f]
                cells.append(f"{v:.3f}" if lab.startswith("base") else
                             f"{v:.3f}<br>({v-bref[f]:+.3f})")
            oof = d[f"oof_{kind}"]
            dd = "—" if lab.startswith("base") else f"**{oof-boof:+.3f}**"
            P(f"| {lab} | {d['exp']} | " + " | ".join(cells) + f" | **{oof:.4f}** | {dd} |")
        P("\n(括弧内 = 同じ fold の base との差。負=改善)")

    P("\n\n## B群: fold0 のみ・EMA 無し(exp251 アーキ4軸 ablation)\n")
    P("★measure が違う(EMA 無し・fold0 のみ)ので A群と直接比較しない。")
    P("`best` は振動曲線の min = 選択バイアスなので **last20avg が主指標**。\n")
    P("| arm | best(参考) | **last20avg**(主) | Δbase | epoch間sd |")
    P("|---|---:|---:|---:|---:|")
    bl = B["base"]["last20"]
    for lab, d in B.items():
        dd = "—" if lab == "base" else f"**{d['last20']-bl:+.3f}**"
        P(f"| {lab} | {d['best']:.3f} | **{d['last20']:.3f}** | {dd} | {d['sd']:.3f} |")

    P("\n\n## C群: exp252 sincos(azimuth→sin/cos)= fold0/1 で打ち切り\n")
    P("| fold | base raw | sincos raw | Δ | base EMA | sincos EMA | Δ |")
    P("|---|---:|---:|---:|---:|---:|---:|")
    for f in sorted(C):
        br = A["base (exp207)"]["raw"][f]; be = A["base (exp207)"]["ema"][f]
        P(f"| fold{f} | {br:.3f} | {C[f]['raw']:.3f} | **{C[f]['raw']-br:+.3f}** | "
          f"{be:.3f} | {C[f]['ema']:.3f} | **{C[f]['ema']-be:+.3f}** |")
    P("\n→ 4通り全て悪化(+0.4〜+1.5)で打ち切り。")

    (HERE / "session_warp_folds.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # ============ 図 ============
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.2))
    arms = [a for a in A if not a.startswith("base")]
    colors = ["#d62728", "#9467bd", "#ff7f0e", "#1f77b4", "#2ca02c"]
    for j, kind in enumerate(("ema", "raw")):
        bref = A["base (exp207)"][kind]
        w = 0.16
        for i, (lab, c) in enumerate(zip(arms, colors)):
            d = [A[lab][kind][f] - bref[f] for f in range(5)]
            ax[j].bar(np.arange(5) + (i - 2) * w, d, w, label=lab.split(" (")[0], color=c, alpha=0.85)
        ax[j].axhline(0, c="k", lw=1.4)
        ax[j].set_xticks(range(5))
        ax[j].set_xticklabels([f"fold{f}\n(flat {FLAT[f]:.1f})" for f in range(5)], fontsize=9)
        ax[j].set_ylabel("base との差 (ft)  ←改善 | 悪化→")
        ttl = "EMA(best) ★主指標" if kind == "ema" else "raw(best)"
        ax[j].set_title(f"{ttl}: fold 別 Δbase")
        ax[j].legend(fontsize=8.5); ax[j].grid(alpha=0.3, axis="y")
    fig.suptitle("このセッションの WARP 施策 — fold 別 RMSE の base 差\n"
                 "★どのアームも fold 間で符号がバラバラ = 5fold pooled でしか判断できない", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "session_warp_folds.png", dpi=140)
    print(f"\n[saved] {HERE/'session_warp_folds.png'} / session_warp_folds.md")


if __name__ == "__main__":
    main()

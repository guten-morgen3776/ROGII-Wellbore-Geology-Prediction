"""
exp252 補足 — ユーザ観察「exp207 に比べると収束が早くなっている気がする」の検証。

  ../exp008/.venv/bin/python plot_convergence.py

exp207(base)のログは3epごとの記録、curv は全ep記録 → **共通epのみ**で比較する。
fold間で難易度が違うので val は **その fold の flat persistence で正規化**して平均する。
出力: exp252_convergence.png / res_convergence.json
"""
import re, json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FLAT = {0: 14.2705, 1: 17.5858, 2: 13.5826, 3: 18.3906, 4: 16.8140}


def setup_font():
    for p in glob.glob(str(HERE.parent / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        return
    print("[warn] ipaexg.ttf 未検出")


def parse(path, tag):
    pat = re.compile(rf"\[{tag}\] fold(\d) ep(\d+) loss=([\d.]+) val_ema=([\d.]+) val_raw=([\d.]+)")
    out = {f: {} for f in range(5)}
    for ln in open(path):
        m = pat.search(ln)
        if m:
            out[int(m.group(1))][int(m.group(2))] = dict(
                loss=float(m.group(3)), ema=float(m.group(4)), raw=float(m.group(5)))
    return out


def main():
    setup_font()
    base = parse(HERE.parent / "exp207" / "train_ema100.log", "EMA")   # 密(76-96点/fold)
    curv = parse(HERE / "train_5fold_curv.log", "curv")                 # 疎(10epごと=11点/fold)
    curv_full = json.load(open(HERE / "res_curv.json"))["info"]         # ★val は全100ep を保存済

    # ★内挿の向きが重要: **疎な系列を内挿してはいけない**。
    #   curv の loss は 10ep ごとしか無く、急降下する序盤(ep1=151→ep10=69)を線形内挿すると
    #   loss を過大評価して差の符号が反転する(実際 -2.01 → +0.94 に化けた)。
    #   → **密な base 側だけを内挿**する。
    #   val: curv は res_curv.json に全100ep あるのでグリッド=1..100、base を内挿(密なので安全)。
    #   loss: curv は log の11点しか無いので **グリッド=curv の記録ep**、base をそこへ内挿。
    VG = list(range(1, 101))
    print(f"exp207 の記録点数/fold = {[len(base[f]) for f in range(5)]}(密) / "
          f"curv log = {[len(curv[f]) for f in range(5)]}(疎) → base 側のみ内挿")

    def interp_base(key, grid, norm):
        per = []
        for f in range(5):
            e = np.array(sorted(base[f])); v = np.array([base[f][x][key] for x in e], float)
            per.append(np.interp(grid, e, v) / (FLAT[f] if norm else 1.0))
        return np.mean(per, 0)

    # --- val(グリッド=1..100, curv は実測全点) ---
    bv = interp_base("ema", VG, True)
    cv = np.mean([np.array(curv_full[str(f)]["curve_ema"]) / FLAT[f] for f in range(5)], 0)
    ep = np.array(VG)

    # --- loss(グリッド=curv の実測ep のみ) ---
    LG = sorted(set.intersection(*[set(curv[f]) for f in range(5)]))
    bl = interp_base("loss", LG, False)
    cl = np.array([np.mean([curv[f][e]["loss"] for f in range(5)]) for e in LG])
    lep = np.array(LG)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))

    ax[0].plot(lep, bl, "o-", color="#111111", lw=2, ms=4, label="base (exp207, 内挿)")
    ax[0].plot(lep, cl, "o-", color="#9467bd", lw=2, ms=4, label="curv (18ch, 実測)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("訓練 loss(5fold平均)")
    ax[0].set_title("① 訓練 loss — curv が全域で低い\n= 曲率chは実際に使われている(fit できている)")
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

    ax[1].plot(ep, bv, "-", color="#111111", lw=2, label="base (exp207)")
    ax[1].plot(ep, cv, "-", color="#9467bd", lw=2, label="curv (18ch)")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val_ema / flat persistence(5fold平均)")
    ax[1].set_title("② 汎化(val) — 中盤は curv が先行、\n★終盤で追いつかれ同じ床に収束")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

    d = cv - bv
    ax[2].plot(ep, d, "-", color="#d62728", lw=2)
    ax[2].axhline(0, c="k", lw=1.2)
    ax[2].fill_between(ep, d, 0, where=(d < 0), color="#2ca02c", alpha=0.25, label="curv が先行")
    ax[2].fill_between(ep, d, 0, where=(d >= 0), color="#d62728", alpha=0.25, label="base が先行")
    i = int(np.argmin(d))
    ax[2].annotate(f"最大リード ep{ep[i]}\n{d[i]:+.4f}", (ep[i], d[i]), textcoords="offset points",
                   xytext=(10, -22), fontsize=9, arrowprops=dict(arrowstyle="->", lw=1))
    ax[2].annotate(f"ep{ep[-1]} で {d[-1]:+.4f}\n= ほぼ消滅", (ep[-1], d[-1]), textcoords="offset points",
                   xytext=(-95, -30), fontsize=9, arrowprops=dict(arrowstyle="->", lw=1))
    ax[2].set_xlabel("epoch"); ax[2].set_ylabel("val 差(curv − base, flat正規化)")
    ax[2].set_title("③ リードの推移 — ★中盤で稼ぎ、終盤で失う\n= 情報利得ではなく最適化の加速")
    ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

    fig.suptitle("exp252 補足 — ユーザ観察「収束が早い」は★正しい: curv は速く降りるが同じ床に着く"
                 "(= 最適化の加速であって情報利得ではない)", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "exp252_convergence.png", dpi=140)

    res = dict(val_eps=[int(e) for e in ep], loss_eps=[int(e) for e in lep],
               loss_base=bl.tolist(), loss_curv=cl.tolist(),
               val_base=bv.tolist(), val_curv=cv.tolist(),
               max_lead_ep=int(ep[i]), max_lead=float(d[i]), final_lead=float(d[-1]),
               loss_gap_mean=float(np.mean(cl - bl)))
    json.dump(res, open(HERE / "res_convergence.json", "w"), indent=2)
    print(f"訓練loss 差(curv−base) 平均 = {np.mean(cl-bl):+.3f}(全域で curv が低い)")
    print(f"val リード最大 = ep{ep[i]} で {d[i]:+.4f} → ep{ep[-1]} で {d[-1]:+.4f}")
    print(f"[exp252] saved -> {HERE/'exp252_convergence.png'}")


if __name__ == "__main__":
    main()

"""
exp253 — 各アーム vs base の 5-fold honest OOF 比較(井単位 対応ブートストラップ)+ 収束解析。

★train_5fold.py の docstring で **実行前に固定した判定規則**に従う:
  採用 = EMA の 95%CI が 0 を除外 **かつ** 5fold 中 4本以上が同符号。それ以外は WASH。
  加えて [[exp252]] の型で収束解析 → 中盤だけ勝って同じ床に着くなら「最適化の加速」で不採用。

base の per-well OOF は exp207 の oof_raw.npz / oof_ema.npz を流用
(verify_geom.py [1a][1b][4b] + base 再現ゲートで exp204/207 と forward/backward/学習 bit 一致を確認済)。

  ../exp008/.venv/bin/python compare.py
出力: exp253_result.png / exp253_convergence.png / res_compare.json
"""
import re, json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
B = 4000
ARMS = ["gate_e1", "film_e1", "film_e6"]
LABEL = {"gate_e1": "gate_e1(e1: SAM→GeomGate)",
         "film_e1": "film_e1(e1: SAM→GeomFiLM)",
         "film_e6": "film_e6(e6ボトルネックにFiLM追加)"}
COLOR = {"gate_e1": "#ff7f0e", "film_e1": "#1f77b4", "film_e6": "#2ca02c"}
FLAT = {0: 14.2705, 1: 17.5858, 2: 13.5826, 3: 18.3906, 4: 16.8140}
BASE_FOLD = dict(raw={0: 9.383370678485385, 1: 10.866821195972946, 2: 10.561577047172483,
                      3: 13.300607614282733, 4: 12.311379687826042},
                 ema={0: 9.593315061664013, 1: 11.388269779331909, 2: 10.233759613996487,
                      3: 13.405257000641962, 4: 12.788400875238784})


def setup_font():
    for p in glob.glob(str(HERE.parent / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        return
    print("[warn] ipaexg.ttf 未検出")


def load(p):
    d = np.load(p, allow_pickle=True)
    return list(d["wid"]), d["pred"], d["true"], d["n"]


def per_well_sse(n, pred, true):
    idx = np.concatenate([[0], np.cumsum(n)])
    return np.array([float(np.sum((pred[idx[i]:idx[i+1]] - true[idx[i]:idx[i+1]]) ** 2))
                     for i in range(len(n))])


def main():
    setup_font()
    rng = np.random.default_rng(0)
    res = {}

    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
    for col, arm in enumerate(ARMS):
        r5 = json.load(open(HERE / f"res_{arm}.json"))
        for row, kind in enumerate(("raw", "ema")):
            wb, pb, tb, nb = load(HERE.parent / "exp207" / f"oof_{kind}.npz")
            wn, pn, tn, nn = load(HERE / f"oof_{arm}_{kind}_best.npz")
            assert wb == wn and np.allclose(tb, tn) and np.array_equal(nb, nn)
            sb = per_well_sse(nb, pb, tb); sn = per_well_sse(nn, pn, tn)
            cvb = float(np.sqrt(sb.sum() / nb.sum())); cvn = float(np.sqrt(sn.sum() / nn.sum()))
            W = len(nb); d = np.empty(B)
            for b in range(B):
                k = rng.integers(0, W, W)
                d[b] = np.sqrt(sn[k].sum() / nn[k].sum()) - np.sqrt(sb[k].sum() / nb[k].sum())
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = float((d < 0).mean())
            df = [r5["info"][str(f)][f"best_{kind}"] - BASE_FOLD[kind][f] for f in range(5)]
            n_imp = sum(x < 0 for x in df)
            ci_excl = (hi < 0) or (lo > 0)
            verdict = "採用" if (kind == "ema" and ci_excl and n_imp >= 4) else "WASH"
            res.setdefault(arm, {})[kind] = dict(base=cvb, arm=cvn, delta=cvn - cvb,
                                                 ci=[float(lo), float(hi)], p_better=p,
                                                 per_fold=df, n_improved=n_imp,
                                                 ci_excludes_zero=bool(ci_excl))
            print(f"[{arm}/{kind}] base={cvb:.4f} → {cvn:.4f} Δ={cvn-cvb:+.4f} "
                  f"95%CI=[{lo:+.4f},{hi:+.4f}] P(better)={p:.3f} | fold改善={n_imp}/5 "
                  f"| CI excl 0={ci_excl}" + (f" → 事前規則の判定: {verdict}" if kind == "ema" else ""))

            a = ax[row, col]
            a.hist(d, bins=55, color=COLOR[arm], alpha=0.7)
            a.axvline(0, c="k", lw=1.5)
            a.axvline(cvn - cvb, c="#d62728", lw=2, label=f"実測 Δ={cvn-cvb:+.4f}")
            a.axvspan(lo, hi, color="orange", alpha=0.18, label=f"95%CI [{lo:+.3f},{hi:+.3f}]")
            a.set_title(f"{LABEL[arm]}\n{kind}: P(better)={p:.3f} / fold改善 {n_imp}/5", fontsize=10)
            a.set_xlabel(f"pooled RMSE 差 {arm} − base (ft) ←改善|悪化→", fontsize=8.5)
            a.set_ylabel("bootstrap 頻度", fontsize=8.5)
            a.legend(fontsize=7.5); a.grid(alpha=0.3)

    fig.suptitle("exp253 — GeomGate/GeomFiLM の 5-fold honest OOF(上段=raw / 下段=EMA=主指標)\n"
                 "★事前登録の採用条件: EMA の 95%CI が 0 を除外 かつ 5fold 中 4本以上が同符号", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "exp253_result.png", dpi=140)

    # ---- 収束解析([[exp252]] の型): 中盤で稼いで終盤に失うか ----
    pat = re.compile(r"\[EMA\] fold(\d) ep(\d+) loss=([\d.]+) val_ema=([\d.]+) val_raw=([\d.]+)")
    base_log = {f: {} for f in range(5)}
    for ln in open(HERE.parent / "exp207" / "train_ema100.log"):
        m = pat.search(ln)
        if m:
            base_log[int(m.group(1))][int(m.group(2))] = float(m.group(4))
    VG = list(range(1, 101))
    bv = np.mean([np.interp(VG, np.array(sorted(base_log[f])),
                            np.array([base_log[f][e] for e in sorted(base_log[f])])) / FLAT[f]
                  for f in range(5)], 0)   # 密な base 側のみ内挿(exp252 の教訓)

    fig2, ax2 = plt.subplots(1, 2, figsize=(14, 5.4))
    ax2[0].plot(VG, bv, "-", color="#111111", lw=2.2, label="base (exp207)")
    for arm in ARMS:
        r5 = json.load(open(HERE / f"res_{arm}.json"))
        cv = np.mean([np.array(r5["info"][str(f)]["curve_ema"]) / FLAT[f] for f in range(5)], 0)
        ax2[0].plot(VG, cv, "-", color=COLOR[arm], lw=1.7, label=LABEL[arm])
        dd = cv - bv
        ax2[1].plot(VG, dd, "-", color=COLOR[arm], lw=1.8, label=LABEL[arm])
        res[arm]["convergence"] = dict(max_lead_ep=int(np.argmin(dd) + 1), max_lead=float(dd.min()),
                                       final_lead=float(dd[-1]), last10_lead=float(dd[-10:].mean()))
        print(f"[{arm}] 収束: 最大リード ep{np.argmin(dd)+1} で {dd.min():+.4f} → "
              f"ep100 で {dd[-1]:+.4f}(終盤10ep平均 {dd[-10:].mean():+.4f})")
    ax2[0].set_xlabel("epoch"); ax2[0].set_ylabel("val_ema / flat(5fold平均)")
    ax2[0].set_title("学習曲線(5fold平均, flat 正規化)"); ax2[0].legend(fontsize=8); ax2[0].grid(alpha=0.3)
    ax2[1].axhline(0, c="k", lw=1.2)
    ax2[1].set_xlabel("epoch"); ax2[1].set_ylabel("val 差(arm − base)  ←改善|悪化→")
    ax2[1].set_title("★リードの推移 — 終盤も残るか(残らなければ「最適化の加速」= 不採用)")
    ax2[1].legend(fontsize=8); ax2[1].grid(alpha=0.3)
    fig2.suptitle("exp253 補足 — 収束解析([[exp252]] の型: 中盤だけ勝って同じ床に着くなら情報利得ではない)",
                  fontsize=12.5)
    fig2.tight_layout()
    fig2.savefig(HERE / "exp253_convergence.png", dpi=140)

    json.dump(res, open(HERE / "res_compare.json", "w"), indent=2)
    print(f"\n[exp253] saved -> exp253_result.png / exp253_convergence.png")


if __name__ == "__main__":
    main()

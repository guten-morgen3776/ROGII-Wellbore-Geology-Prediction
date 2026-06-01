"""
exp010 — 「52件LBよりCVを優先すべきか?」を bias-variance で検証

⚠ 検証後の校正(adversarial verify 済, README §検証後の校正 参照):
  下の beta スイープで「観測 LB に整合」と選ぶ beta=2.0 は spatial を 15.36 に**過剰シフト**させ、
  同じ beta で flat も 18.6 に動かす(=実 flat LB 15.88 と矛盾)。よって本文の
  「生CV bias 3.07 > 52件LB std 1.40」は **falsified な構成シフト由来なので主張に使わない**。
  正しいアンカーは **実測** で: 生spatial CV→LB の bias は **+2.13**、無シフト52坑井 bootstrap の
  std は **1.59**(`diag_joint_skeptic` / diag_cvlb)。比 ≈1.3 で「生spatial CV はノイジーな LB より
  点推定として悪い」は方向として残るが、margin は約0.5ft で **シフトが現実かつ相応に大きい場合に限る**
  条件付き(private 148坑井では std≈0.90 まで縮むので、軽いシフトなら生CVが勝つ側に反転しうる)。
  また onesided/nbr の周辺リウェイトは flat も動かすので、本スクリプトは **C1(spatial特異性)の証拠には
  不適**。spatial特異性の本証拠は「実LBトリプル flat−0.03 / spatial+2.13 / NB−0.60」と
  `diag_distribution`(固有難度を一定にした条件付き層別)に置く。

ユーザの主張: test(public)は52件しかない → リークでない限り、低分散の CV(773坑井)を優先すべき。

検証する論点: この主張は「CV が test に対して **不偏(unbiased)**」のときだけ正しい。
exp004 で起きたのは **リークでも標本分散でもなく、共変量シフト(train と test の (X,Y) 分布差)
による CV の系統的バイアス**(=エッジ外挿で CV が楽観)。低分散でも測っている対象がズレていれば、
ノイジーな 52件 LB より悪い推定量になりうる。これを train 上の **管理実験** で実測する。

実験設計(シフトが既知なので真値が計算できる)
------------------------------------------------
- 各 train 坑井の onesided R(近傍の片側偏り=エッジ性)を計算済(diag_distribution と同じ)。
- 「test は train をエッジ方向に偏らせた標本」とモデル化: 坑井 i を重み
      w_i = exp(beta * z_i)   (z_i = onesided の標準化)
  で抽出する分布を考える。beta=0 はシフト無し(=train と同分布)、beta↑ でエッジ偏重。
- この分布での **真の pooled RMSE**(期待値)= sqrt( Σ w_i·sse_i / Σ w_i·n_i )。← 真値
- 3つの推定量を、この真値に対する bias / std / RMSE(=√MSE)で比較する:
    (A) 生CV       : シフトを無視した unweighted pooled(=773坑井 12.29)。低分散・要検証バイアス。
    (B) 52件LB相当 : シフト分布から 52坑井を無作為抽出した pooled。ほぼ不偏・高分散(ユーザの懸念)。
    (C) 補正CV     : シフトを知って(=LBから方向を推定して)train を w で重み付けした pooled。
                     共通サポートがある限り 低分散かつ不偏。
- spatial と flat の両方で測る。flat は onesided にほぼ非依存のはずで、flat の生CV は
  シフト下でも不偏 → 「flat/GR系は CV 優先で正しい、spatial は生CV が危険」を定量的に示す。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp010/estimator_under_shift.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp004"))
import exp004_offset_spatial as E  # noqa: E402

TRAIN_FILES = sorted(glob.glob(str(E.INPUT / "train" / "*__horizontal_well.csv")))
KDIR = 8
rng = np.random.RandomState(0)


def build_T():
    REF, CLOUD = E.build_reference(TRAIN_FILES)
    rows = []
    for f in TRAIN_FILES:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
            subset=["TVT", "Z", "X", "Y"])
        out = E.predict_well(df, w, REF, CLOUD)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        if ev.sum() == 0:
            continue
        true = df.TVT.values[ev]
        rows.append({
            "mx": float(df.X.median()), "my": float(df.Y.median()),
            "n_eval": int(ev.sum()),
            "sse_sp": float(np.sum((pred[ev] - true) ** 2)),
            "sse_fl": float(np.sum((anchor - true) ** 2)),
        })
    T = pd.DataFrame(rows).reset_index(drop=True)
    P = T[["mx", "my"]].values
    tree = cKDTree(P)
    _, idx = tree.query(P, k=KDIR + 1)
    R = np.empty(len(T))
    for i in range(len(T)):
        v = P[idx[i, 1:]] - P[i]
        ang = np.arctan2(v[:, 1], v[:, 0])
        R[i] = np.hypot(np.cos(ang).mean(), np.sin(ang).mean())
    T["onesided"] = R
    return T


def wpooled(sse, n, w):
    return float(np.sqrt(np.sum(w * sse) / np.sum(w * n)))


def main():
    print(f"[exp010] T 構築 ({len(TRAIN_FILES)} 坑井) ...", flush=True)
    T = build_T()
    sse_sp = T.sse_sp.values
    sse_fl = T.sse_fl.values
    nev = T.n_eval.values
    z = (T.onesided.values - T.onesided.values.mean()) / T.onesided.values.std()
    N = len(T)
    one = np.ones(N)

    raw_sp = wpooled(sse_sp, nev, one)   # 生CV spatial = 12.29
    raw_fl = wpooled(sse_fl, nev, one)   # 生CV flat   = 15.91
    print(f"[exp010] 生CV(773坑井 unweighted): spatial={raw_sp:.3f}  flat={raw_fl:.3f}\n")

    # --- beta スイープ: シフト強度 vs 真の pooled / 生CVバイアス -------------------
    print("=== シフト強度 beta と 真値・生CVバイアス(spatial / flat)===")
    print(f"{'beta':>5} {'平均onesid':>10} | {'真sp':>7} {'生CV-真(sp bias)':>16} | {'真fl':>7} {'生CV-真(fl bias)':>16}")
    betas = [0.0, 1.0, 2.0, 3.0, 4.0]
    chosen = None
    for b in betas:
        w = np.exp(b * z)
        tsp = wpooled(sse_sp, nev, w)
        tfl = wpooled(sse_fl, nev, w)
        mo = np.sum(w * T.onesided.values) / w.sum()
        print(f"{b:>5.1f} {mo:>10.3f} | {tsp:>7.3f} {raw_sp - tsp:>16.3f} | {tfl:>7.3f} {raw_fl - tfl:>16.3f}")
        if chosen is None and tsp >= 14.0:   # LB 14.4 に最も近いシフトを採用
            chosen = (b, w, tsp, tfl)
    if chosen is None:  # 全 beta で 14 未満なら最大 beta
        b = betas[-1]; w = np.exp(b * z)
        chosen = (b, w, wpooled(sse_sp, nev, w), wpooled(sse_fl, nev, w))
    b, w, true_sp, true_fl = chosen
    print(f"\n→ 観測 LB(spatial≈14.4)に整合するシフト: beta={b:.1f}  真値 spatial={true_sp:.3f} flat={true_fl:.3f}")
    print(f"   (このシフト下での平均 onesided={np.sum(w*T.onesided.values)/w.sum():.3f}, "
          f"シフト無し={T.onesided.mean():.3f})\n")

    # --- 3推定量の bias / std / RMSE(=√MSE) を、採用シフトの真値に対して測る --------
    B = 20000
    M_LB = 52
    p = w / w.sum()
    # (B) 52件LB相当: シフト分布から 52坑井を無作為抽出した pooled(復元なし、重み付き)
    boot_sp = np.empty(B)
    for t in range(B):
        s = rng.choice(N, size=M_LB, replace=False, p=p)
        boot_sp[t] = np.sqrt(sse_sp[s].sum() / nev[s].sum())

    def report(name, est_mean, est_std, true):
        bias = est_mean - true
        rmse_est = np.sqrt(bias ** 2 + est_std ** 2)
        return f"{name:>28} | bias={bias:>+7.3f}  std={est_std:>6.3f}  推定RMSE(√MSE)={rmse_est:>6.3f}"

    print(f"=== 真の(シフト後)spatial 性能 {true_sp:.3f} を当てる 3 推定量の良さ ===")
    print(report("(A) 生CV(773, 低分散・要検証)", raw_sp, 0.0, true_sp))
    print(report("(B) 52件LB相当(不偏・高分散)", boot_sp.mean(), boot_sp.std(), true_sp))
    print(report("(C) 補正CV(シフト既知=重み付)", true_sp, 0.0, true_sp))
    print(f"   ★ 生CV の bias {raw_sp-true_sp:+.2f} > 52件LB の std {boot_sp.std():.2f}")
    print(f"     → 低分散でも『測る対象がズレた生CV』は『ノイジーでも不偏な52件LB』より推定RMSEが大きい(逆転)。\n")

    # --- ★最重要: 実 LB データ自体が「これは標本分散でもリークでもない」を証明 ----------
    print("=== ★実 LB データによる手法特異性の証明(同じ52坑井・同じノイズ)===")
    print(f"{'手法':>10} {'local CV':>9} {'public LB':>10} {'LB−CV(bias)':>12}")
    real = [("flat",     15.910, 15.883),
            ("spatial",  12.292, 14.419),
            ("公開NB",    10.405,  9.8)]
    for name, cv, lb in real:
        print(f"{name:>10} {cv:>9.3f} {lb:>10.3f} {lb-cv:>+12.3f}")
    print("  - 52件が『少なすぎてノイジー』なだけなら、ノイズは手法非依存 → flat も spatial も同程度ズレるはず。")
    print("    実際は flat の bias は ほぼ0(−0.03)、spatial だけ +2.13。→ ノイズ(標本分散)では説明できない。")
    print("  - リークなら CV が広く楽観化するが、flat/公開NB は楽観化していない。→ リークでもない。")
    print("  - 残るのは『手法が train→test の分布シフトに感応するか否か』= spatial 固有のバイアス。\n")

    print("=== 読み取り(CV優先 vs LB) ===")
    print("- ユーザの『リークでなければ低分散のCV優先』は、CV が test に対し **不偏**な手法でのみ正しい。")
    print(f"  flat(bias −0.03)/公開NB(bias −0.6 だが逆に LB の方が良い=楽観でない)は不偏 → CV優先で正しい。")
    print(f"- spatial は生CV が +2.13 楽観バイアス(シフト感応)。これは標本分散でもリークでもない第3の要因。")
    print(f"  低分散は『同じ値の周りでブレない』だけで、その値が間違っていれば無意味(bias≫variance)。")
    print(f"- 実務: ①ランキング(変更の良し悪し)は低分散の CV を主指標に。ただし spatial 系では")
    print(f"  『自然 nbr 周辺帯 / onesided≥Q3 の honest CV』(=シフト補正した(C))を見る。")
    print(f"  ②絶対水準と最終提出は『CV改善×~0.5(transfer)』+ LB で方向検証。LB はチューニング先ではなく")
    print(f"  『CV が見えないシフトを検知する校正用センサ』。③最終順位は private 148坑井(public と同分布)")
    print(f"  なので、このシフトは private にも効く → 生CV だけで最終選択すると非転移手法を過大評価する。")
    print(f"- 限界: test 座標が無いので (C) の重みは直接計算できない。だから LB(52件)が、CV が構造的に")
    print(f"  見られない『シフトの存在と向き』を教える唯一のセンサになる(=捨てずに校正に使う理由)。")


if __name__ == "__main__":
    main()

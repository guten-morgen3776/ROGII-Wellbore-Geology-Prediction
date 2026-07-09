"""
exp193 config 比較: cv773_<cfg>.csv 群を base と突き合わせ、
pooled 差 + per-well の diffuse/thin-tail を分類する。

  python analyze.py base mom0.99 mom0.95 mom0.90 dhoriz ...

thin-tail 判定(我々の鉄則): 改善(SSE 減)の大半が少数井に集中していれば thin-tail
(=52井public の favorable-draw に化けるが honest 転移しにくい)。
diffuse(多数井で一様に同符号)なら転移見込み。
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load(cfg):
    p = os.path.join(HERE, f"cv773_{cfg}.csv")
    if not os.path.isfile(p):
        return None
    return pd.read_csv(p).set_index("wid")


def pooled(df):
    return float(np.sqrt(df["pf_sse"].sum() / df["n"].sum()))


def main():
    cfgs = sys.argv[1:]
    if not cfgs or cfgs[0] != "base":
        cfgs = ["base"] + [c for c in cfgs if c != "base"]
    base = load("base")
    if base is None:
        raise SystemExit("cv773_base.csv がありません(先に base を実行)")
    ntot = base["n"].sum()
    pf_base = pooled(base)
    per = float(np.sqrt(base["per_sse"].sum() / ntot))
    print(f"persist pooled = {per:.4f}  (15.9099 と一致で集計健全)")
    print(f"{'cfg':<14} {'pooled':>8} {'Δpooled':>9} {'impr/wor':>10} "
          f"{'top5%SSEΔ share':>15} {'verdict':>10}")
    print(f"{'base':<14} {pf_base:>8.4f} {'—':>9}")

    for cfg in cfgs:
        if cfg == "base":
            continue
        df = load(cfg)
        if df is None:
            print(f"{cfg:<14} {'(missing)':>8}")
            continue
        j = base[["n", "pf_sse"]].join(df["pf_sse"], rsuffix="_c", how="inner")
        d_sse = (j["pf_sse_c"] - j["pf_sse"]).values     # <0 = 改善
        pf_c = float(np.sqrt(j["pf_sse_c"].sum() / j["n"].sum()))
        dpool = pf_c - pf_base
        nimpr = int((d_sse < 0).sum()); nwor = int((d_sse > 0).sum())
        # 総 SSE 変化(負=改善)。改善の集中度: 最も改善した 5% の井が総改善に占める割合
        total_gain = d_sse[d_sse < 0].sum()     # 負
        k = max(1, int(0.05 * len(d_sse)))
        top_gain = np.sort(d_sse)[:k].sum()      # 最も負(改善大)k井
        share = (top_gain / total_gain) if total_gain < 0 else float("nan")
        # thin-tail: net 改善だが top5%井が改善の >60% を占める
        net_impr = dpool < -0.005
        if net_impr and share > 0.6:
            verdict = "THIN-TAIL"
        elif net_impr:
            verdict = "DIFFUSE✓"
        elif dpool > 0.02:
            verdict = "WORSE"
        else:
            verdict = "flat"
        print(f"{cfg:<14} {pf_c:>8.4f} {dpool:>+9.4f} {nimpr:>4}/{nwor:<5} "
              f"{share:>14.2f} {verdict:>10}")


if __name__ == "__main__":
    main()

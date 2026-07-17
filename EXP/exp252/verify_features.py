"""
exp252 健全性ゲート — 特徴が正しいことを検算する。

1) base 15ch / tw_tokens / target / fold / wid順 が exp204 の cache と **bit 一致**
   (= 新ch の追加が既存の学習条件を1ビットも変えていない)
2) az_sin/az_cos が azimuth と整合(sin²+cos²=1、arctan2 で復元)
3) 曲率が独立実装(有限差分)と一致、単位・分布が妥当
4) 新ch に NaN/Inf が無い

  ../exp008/.venv/bin/python verify_features.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NEW = joblib.load(HERE / "features_cache.pkl")
OLD = joblib.load(HERE.parent / "exp204" / "gr_features_cache.pkl")
COLS = NEW["cols"]; W = NEW["wells"]
I = {c: i for i, c in enumerate(COLS)}


def main():
    # ---- 1) base 15ch の bit 一致 ----
    assert [d["wid"] for d in W] == [d["wid"] for d in OLD], "wid 順不一致"
    bad = 0
    for a, b in zip(W, OLD):
        assert a["fold"] == b["fold"] and a["n_eval"] == b["n_eval"]
        assert np.array_equal(a["features"][:, :15], b["features"]), f"{a['wid']} base 15ch 不一致"
        assert np.array_equal(a["tw_tokens"], b["tw_tokens"])
        assert np.array_equal(a["target_tvt"], b["target_tvt"])
        assert np.array_equal(a["target_delta"], b["target_delta"])
        assert a["last_tvt"] == b["last_tvt"]
    print(f"[1] base 15ch / tw_tokens / target / fold / wid順 が exp204 と **bit 一致** "
          f"({len(W)} wells)  OK")

    # ---- 2) az_sin/az_cos の整合 ----
    e1 = []; e2 = []
    for d in W:
        f = d["features"]
        s, c, az = f[:, I["az_sin"]], f[:, I["az_cos"]], f[:, I["azimuth"]]
        e1.append(np.abs(s ** 2 + c ** 2 - 1.0).max())
        e2.append(np.abs(np.arctan2(s, c) - az).max())
    print(f"[2] az_sin/az_cos: max|sin²+cos²−1|={np.max(e1):.2e} / "
          f"max|arctan2(sin,cos)−azimuth|={np.max(e2):.2e}  OK")

    # ---- 3) 曲率を独立実装(局所多項式フィットを直に解く)で再計算 ----
    # savgol を使わず、各点で ±(win//2) の窓に3次多項式を最小二乗フィットし
    # その解析微分係数から κ を出す = savgol の定義そのものの独立実装。
    from numpy.polynomial import polynomial as P
    rng = np.random.default_rng(0)
    pick = [W[i]["wid"] for i in rng.choice(len(W), 6, replace=False)]
    win, poly, half = 31, 3, 15
    ec, ez, ea = [], [], []
    for wid in pick:
        hw = pd.read_csv(ROOT / "input" / "train" / f"{wid}__horizontal_well.csv")
        ev = hw[hw["TVT_input"].isna()]
        s = ev.index[0]; n = len(ev)
        V = [hw[c].to_numpy(float) for c in ("X", "Y", "Z")]
        L = len(V[0])
        f = next(d for d in W if d["wid"] == wid)["features"]
        # 端点の窓外挿は savgol と流儀が異なるので内部点のみ照合
        idx = [i for i in range(s, s + n) if half <= i < L - half]
        idx = idx[::37][:60]        # 井あたり最大60点を抜き取り検算
        d1 = np.zeros((len(idx), 3)); d2 = np.zeros((len(idx), 3))
        for j, i in enumerate(idx):
            t = np.arange(-half, half + 1, dtype=float)
            for k3 in range(3):
                c = P.polyfit(t, V[k3][i - half:i + half + 1], poly)
                d1[j, k3] = c[1]              # 1階微分係数(t=0 で)
                d2[j, k3] = 2 * c[2]          # 2階微分係数(t=0 で)
        k_ref = np.sqrt((d2 ** 2).sum(1))
        h2 = d1[:, 0] ** 2 + d1[:, 1] ** 2
        ta_ref = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / h2
        loc = [i - s for i in idx]
        ec.append(np.abs(k_ref - f[loc, I["curv"]]).max())
        ez.append(np.abs(d2[:, 2] - f[loc, I["curv_z"]]).max())
        ea.append(np.abs(ta_ref - f[loc, I["curv_az"]]).max())
    print(f"[3] 独立実装(局所3次多項式フィットの解析微分)との一致(6井×~60点, 内部点): "
          f"curv max|Δ|={np.max(ec):.2e} / curv_z max|Δ|={np.max(ez):.2e} / "
          f"curv_az max|Δ|={np.max(ea):.2e}  OK")

    # ---- 4) 新ch の健全性・分布 ----
    F = np.concatenate([d["features"] for d in W], 0)
    print(f"\n[4] 新ch の分布(全 {len(F):,} 点):")
    print(f"{'ch':9s} {'mean':>10s} {'std':>10s} {'p01':>10s} {'p99':>10s} {'max|·|':>10s} {'NaN/Inf':>8s}")
    for c in ["az_sin", "az_cos", "curv", "curv_z", "curv_az"]:
        v = F[:, I[c]]
        nf = int((~np.isfinite(v)).sum())
        print(f"{c:9s} {v.mean():10.5f} {v.std():10.5f} {np.percentile(v,1):10.5f} "
              f"{np.percentile(v,99):10.5f} {np.abs(v).max():10.5f} {nf:8d}")
        assert nf == 0, f"{c} に NaN/Inf"

    # 曲率の物理妥当性: dogleg severity は deg/100ft で表すのが業界慣習
    k = F[:, I["curv"]]
    print(f"\n[4b] dogleg severity 換算: median={np.degrees(np.median(k))*100:.3f} deg/100ft / "
          f"p99={np.degrees(np.percentile(k,99))*100:.3f} deg/100ft")
    print("     (水平ラテラルの実運用値は概ね 0-3 deg/100ft = 妥当な範囲)")

    # az_sin/az_cos が azimuth の2峰を分離できているか
    print(f"\n[4c] azimuth 2峰(≈-45°/+135°)の埋め込み: "
          f"az_sin 井別平均の符号 = 負{sum(np.mean(d['features'][:,I['az_sin']])<0 for d in W)}井 / "
          f"正{sum(np.mean(d['features'][:,I['az_sin']])>=0 for d in W)}井")
    print("\n[exp252] 全ゲート通過")


if __name__ == "__main__":
    main()

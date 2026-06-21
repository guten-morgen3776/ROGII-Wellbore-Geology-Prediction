"""
exp097 — dip誤差の蓄積構造: 少数の大ジャンプ(spike)か、小さな誤差の持続蓄積(sustained bias)か。

位置誤差 E は各stepの motion_i=(rate_i-真dip_i)*ΔMD の和。GRオフなら E=Σmotion ちょうど。
分解: dip_err = sustained(移動平均, 低周波=速度の持続バイアス) + spike(残差, 高周波)。
   C_sus = Σ sustained*ΔMD, C_spike = Σ spike*ΔMD。 net E ≈ C_sus + C_spike(+pull).
指標:
   coherence = |Σmotion| / Σ|motion|   (1=一方向の持続ドリフト, 0=相殺するランダム揺れ)
   top1/5%share = |motion|上位ステップが Σ|motion| に占める割合 (大=少数の大ステップ支配)
   max1_over_E  = 最大単一|motion| / |E最終|   (1に近い=一発で決まる, ≪1=多数の蓄積)
   frac_sustained = |C_sus| / (|C_sus|+|C_spike|)  (1=持続バイアス支配, 0=spike支配)
GRオン/オフ両方で、発散/良好/過剰移動群を測る。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/motion_structure.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.ndimage import uniform_filter1d

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp097")); sys.path.insert(0, str(ROOT / "viz/PF_viz"))
import pf_core as pf  # noqa
from micro import setup  # noqa
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def traced_motion(S, seed, N, use_gr):
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    true = S["tvt_true"]; n = len(md_v); pos_true = true + z_v
    rng = np.random.default_rng(seed)
    pos = (S["last_tvt"] + S["last_Z"]) + 2.0 * rng.standard_normal(N)
    rate = S["ir"] + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    motion = np.empty(n); pull = np.empty(n); diperr = np.empty(n); dmsa = np.empty(n)
    E = np.empty(n); resamp = np.zeros(n, bool); prev = S["last_MD"]; pt_prev = S["last_tvt"] + S["last_Z"]
    for i in range(n):
        dms = max(md_v[i] - prev, 1.0); dmsa[i] = dms
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dms + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100); pos = tvt_p + z_v[i]
        prop = float(np.dot(w, tvt_p)); rate_m = float(np.dot(w, rate))
        if use_gr:
            d = (gr_v[i] - np.interp(tvt_p, tw_tvt, tw_gr)) / gs
            lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
            w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
            if 1.0 / (w ** 2).sum() < RESAMP * N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
                w = np.ones(N) / N; resamp[i] = True
        pred = float(np.dot(w, pos - z_v[i]))
        dip_true = (pos_true[i] - pt_prev) / dms
        diperr[i] = rate_m - dip_true; motion[i] = diperr[i] * dms; pull[i] = pred - prop
        E[i] = pred - true[i]; pt_prev = pos_true[i]; prev = md_v[i]
    return dict(motion=motion, pull=pull, diperr=diperr, dms=dmsa, E=E, resamp=resamp,
                rmse=float(np.sqrt(np.mean(E ** 2))))


def metrics(r):
    mot = r["motion"]; am = np.abs(mot); tot = am.sum()
    net = mot.sum(); Efin = r["E"][-1]
    sus = uniform_filter1d(r["diperr"], size=51, mode="nearest")
    spike = r["diperr"] - sus
    C_sus = float(np.sum(sus * r["dms"])); C_spike = float(np.sum(spike * r["dms"]))
    sv = np.sort(am)[::-1]
    return dict(
        rmse=r["rmse"], final_absE=float(abs(Efin)),
        coherence=float(abs(net) / (tot + 1e-9)),
        top1=float(sv[:max(1, len(sv) // 100)].sum() / (tot + 1e-9)),
        top5=float(sv[:max(1, len(sv) // 20)].sum() / (tot + 1e-9)),
        max1_over_E=float(sv[0] / (abs(Efin) + 1e-9)),
        frac_sustained=float(abs(C_sus) / (abs(C_sus) + abs(C_spike) + 1e-9)),
        n_resamp=int(r["resamp"].sum()), n=len(mot),
        med_abs_motion=float(np.median(am)), max_abs_motion=float(sv[0]),
    )


def process(args):
    wid, mode = args
    try:
        S = setup(wid)
    except Exception:
        return None
    true = S["tvt_true"]
    if mode == "diverge":
        seed = max(range(6), key=lambda s: traced_motion(S, s, 400, True)["rmse"])
    else:
        seed = 0
    on = metrics(traced_motion(S, seed, 400, True)); on["mode"] = mode; on["gr"] = "on"; on["wid"] = wid
    off = metrics(traced_motion(S, seed, 400, False)); off["mode"] = mode; off["gr"] = "off"; off["wid"] = wid
    return on, off, (wid, mode, seed)


def main():
    m = pd.read_csv(ROOT / "EXP/exp096/well_metrics.csv")
    ez = pd.read_csv(ROOT / "EXP/exp097/easy_overmove.csv")
    div = m[m.frac_seed_div > 0.3].nlargest(40, "pf_rmse").wid.tolist()
    good = m[(m.frac_seed_div == 0) & (m.pf_rmse < 5)].sample(40, random_state=2).wid.tolist()
    easy = ez[(ez.grp == "easy") & (ez.overmove > 1.8)].nlargest(35, "rmse_base").wid.tolist()
    args = [(w, "diverge") for w in div] + [(w, "good") for w in good] + [(w, "easy_over") for w in easy]
    print(f"tracing {len(args)} wells (GRon+off) ...")
    with Pool(8) as p:
        res = [x for x in p.map(process, args) if x is not None]
    rows = [a for a, _, _ in res] + [b for _, b, _ in res]
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "EXP/exp097/motion_structure.csv", index=False)

    print("\n=== group×GR 別(中央値): 蓄積構造 ===")
    print(f"{'mode':10s} {'gr':>3} {'rmse':>6} {'coherence':>9} {'top5%share':>10} {'max1/E':>7} {'frac_sust':>9} {'med|mot|':>9} {'max|mot|':>9}")
    for mode in ["good", "easy_over", "diverge"]:
        for gr in ["off", "on"]:
            s = D[(D["mode"] == mode) & (D["gr"] == gr)]
            print(f"{mode:10s} {gr:>3} {s.rmse.median():>6.1f} {s.coherence.median():>9.3f} {s.top5.median():>10.3f} "
                  f"{s.max1_over_E.median():>7.3f} {s.frac_sustained.median():>9.3f} {s.med_abs_motion.median():>9.4f} {s.max_abs_motion.median():>9.3f}")
    print("\n解釈: coherence~1=一方向の持続ドリフト / top5%share≈0.05かつmax1/E≪1=多数の小ステップ蓄積(spikeでない) / frac_sustained~1=持続バイアス支配")

    # ============ 図 ============
    # 例: 発散1井 GRoff の E と sustained/spike 分解
    exwid = D[(D["mode"] == "diverge") & (D["gr"] == "off")].sort_values("final_absE").iloc[-1]["wid"]
    S = setup(exwid)
    seed = max(range(6), key=lambda s: traced_motion(S, s, 400, True)["rmse"])
    r = traced_motion(S, seed, 400, False)
    sus = uniform_filter1d(r["diperr"], size=51, mode="nearest"); spike = r["diperr"] - sus
    Es = np.cumsum(sus * r["dms"]); Esp = np.cumsum(spike * r["dms"])
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.0))
    ax = axs[0]
    ax.plot(r["E"], color="#111", lw=1.8, label="E(GRoff)=Σmotion")
    ax.plot(Es, color="#c0504d", lw=1.5, label="持続バイアスの寄与 ΣC_sus")
    ax.plot(Esp, color="#1f77b4", lw=1.2, alpha=0.8, label="spikeの寄与 ΣC_spike")
    ax.set_title(f"① 例 {exwid}(GRoff): 誤差はほぼ『持続バイアス』の積分\n(spikeはほぼ寄与せず)", fontweight="bold")
    ax.set_xlabel("eval step"); ax.set_ylabel("pos誤差 [ft]"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # Lorenz: |motion|集中度
    ax = axs[1]
    for mode, c in [("good", "#4caf50"), ("easy_over", "#ff9800"), ("diverge", "#c0504d")]:
        s = D[(D["mode"] == mode) & (D["gr"] == "off")]
        ax.bar(mode, s.top5.median(), color=c, alpha=0.85)
    ax.axhline(0.05, color="k", ls="--", lw=1, label="一様なら0.05")
    ax.set_ylabel("上位5%ステップが Σ|motion| に占める割合")
    ax.set_title("② |motion|の集中度(GRoff)\n0.05近傍=少数大ステップでなく多数で分散", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")
    # coherence vs rmse
    ax = axs[2]
    s = D[D["gr"] == "off"]
    cols = {"good": "#4caf50", "easy_over": "#ff9800", "diverge": "#c0504d"}
    for mode in ["good", "easy_over", "diverge"]:
        ss = s[s["mode"] == mode]
        ax.scatter(ss.coherence, ss.rmse, c=cols[mode], s=22, alpha=0.7, label=mode)
    ax.set_xlabel("coherence=|Σmotion|/Σ|motion| (1=一方向持続)"); ax.set_ylabel("GRoff RMSE")
    ax.set_title("③ 大誤差井ほど coherence高=一方向の持続バイアス", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(ROOT / "EXP/exp097/fig9_motion_structure.png", dpi=120); plt.close(fig)
    print("\nsaved motion_structure.csv, fig9_motion_structure.png")


if __name__ == "__main__":
    main()

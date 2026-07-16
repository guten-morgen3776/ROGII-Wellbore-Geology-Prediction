"""
exp241 D3 — ★代表容量テスト(直接): 小 N 井を過学習させ、1× と 2×(3×)の達成可能 train_shape を比較。
representational capacity が律速かの直接判定。

- 1× が小 N を shape≈床(6.6)以下まで暗記できれば「capacity 十分」→ full の頭打ちは多井の
  label-noise / nugget = 情報律速(INFO_LIMITED)。
- 2×/3× が 1× より顕著に低い train_shape に到達すれば CAPACITY_LIMITED。
- N=8 で 1× が容易に暗記 → capacity 余地なしの傍証。

train_capacity.py の overfit モード(val 無しで N 井を過学習, wd=0)を subprocess で逐次実行(MPS)。
各 config は overfit_TAG.json を生成。全 config 終了後に図と res_D3.json を作る。

★注意: overfit の train_shape は「offset を除いた登録誤差」を暗記できるか。offset は well-const なので
暗記容易(train_total は offset 込みで下がる)。**shape の低下が capacity の指標**。
★限定: 単一 overfit(fold0 の cache 順先頭 N 井)ゆえ「特定 N 井」の限定。絶対判定は C1 収束掃引(Kaggle)に委ねる。
"""
import os, sys, json, time, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent / "exp008" / ".venv" / "bin" / "python")
TRAIN = str(HERE / "train_capacity.py")
FLOOR = 6.6  # exp228 shape 床 6.61 ≈ 線形床 6.70

# (tag, overfit_N, epochs, mid_ch, out_ch, ctx_ch, attn_d, label, cap_mult)
CONFIGS = [
    ("of1x_n20", 20, 200, 16, 64, 8, 64, "1x N=20", "1x"),
    ("of2x_n20", 20, 200, 32, 128, 16, 128, "2x N=20", "2x"),
    ("of3x_n20", 20, 200, 48, 192, 24, 192, "3x N=20", "3x"),
    ("of1x_n8", 8, 250, 16, 64, 8, 64, "1x N=8", "1x"),
]


def run_config(tag, n, ep, mid, out, ctx, attn, label, cap):
    outjson = HERE / f"overfit_{tag}.json"
    if outjson.exists():
        print(f"[D3] SKIP {tag} (overfit_{tag}.json exists)", flush=True)
        return json.load(open(outjson))
    cmd = [PY, TRAIN, "--tag", tag, "--overfit", str(n), "--epochs", str(ep),
           "--mid-ch", str(mid), "--out-ch", str(out), "--ctx-ch", str(ctx), "--attn-d", str(attn)]
    print(f"[D3] RUN  {tag} ({label}) : {' '.join(cmd[2:])}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"[D3] !! {tag} FAILED rc={r.returncode}\nSTDOUT:\n{r.stdout[-2000:]}\nSTDERR:\n{r.stderr[-2000:]}", flush=True)
        raise RuntimeError(f"{tag} failed")
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no stdout)", flush=True)
    print(f"[D3] OK   {tag} in {dt:.0f}s", flush=True)
    d = json.load(open(outjson))
    d["time_s"] = dt
    return d


def main():
    t_all = time.time()
    results = {}
    for cfg in CONFIGS:
        d = run_config(*cfg)
        results[cfg[0]] = dict(d, label=cfg[7], cap=cfg[8], n_wells=cfg[1], epochs=cfg[2])

    # ---- 解析 ----
    def final_shape(tag): return results[tag]["final_train_shape"]
    def final_total(tag): return results[tag]["final_train_total"]
    def traj(tag): return results[tag]["traj"]
    def min_shape(tag): return float(min(p["train_shape"] for p in results[tag]["traj"]))  # 達成可能(best over traj)
    def offset(tag):  # offset = sqrt(total^2 - shape^2), overfit の nugget 残り
        t, s = final_total(tag), final_shape(tag); return float(np.sqrt(max(t * t - s * s, 0.0)))

    s1x20, s2x20, s3x20 = final_shape("of1x_n20"), final_shape("of2x_n20"), final_shape("of3x_n20")
    s1x8 = final_shape("of1x_n8")
    # 達成可能(min over trajectory) — constant-lr overfit は末尾が不安定(N=8 で ep200:4.99→ep250:7.34)なので併記
    m1x20, m2x20, m3x20, m1x8 = min_shape("of1x_n20"), min_shape("of2x_n20"), min_shape("of3x_n20"), min_shape("of1x_n8")

    # capacity 律速の指標: 2×/3× が 1× より "顕著に低い" 達成可能 train_shape(min over traj)に到達したか
    # ★min を主指標にする: constant-lr overfit は末尾が不安定。3× は traj が降下せず=undertraining(exp207)なので
    #   min でも "converge しきれていない" ことを示す。
    d_2x = m1x20 - m2x20   # >0: 2× が改善(達成可能 shape)
    d_3x = m1x20 - m3x20   # >0: 3× が改善
    # 1× が N=20 を床以下まで暗記できたか(達成可能)
    below_floor_1x20 = m1x20 < FLOOR
    below_floor_1x8 = m1x8 < FLOOR
    # 顕著改善のしきい: 床6.6 に対し >1ft を「capacity 律速」とみなす
    SIG = 1.0
    cap_gain = max(d_2x, d_3x)
    verdict_cap = ("CAPACITY_LIMITED" if cap_gain >= SIG else
                   ("INFO_LIMITED" if below_floor_1x20 else "MIXED"))
    # N=8 で更に容易に暗記(達成可能 shape が N=20 と同等以下)→ capacity 余地なしの傍証
    n8_easier = m1x8 <= m1x20 + 0.5
    # 3× が降下しない(undertraining)= 有効データでない旨のフラグ
    three_x_undertrained = m3x20 > m1x20

    summary = dict(
        configs={t: dict(final_train_total=final_total(t), final_train_shape=final_shape(t),
                         n_params=results[t]["n_params"], n_wells=results[t]["n_wells"],
                         epochs=results[t]["epochs"], time_s=results[t].get("time_s"),
                         label=results[t]["label"], cap=results[t]["cap"]) for t in results},
        floor=FLOOR,
        final_train_shape=dict(_1x_n20=s1x20, _2x_n20=s2x20, _3x_n20=s3x20, _1x_n8=s1x8),
        min_train_shape=dict(_1x_n20=m1x20, _2x_n20=m2x20, _3x_n20=m3x20, _1x_n8=m1x8),
        final_train_total=dict(_1x_n20=final_total("of1x_n20"), _2x_n20=final_total("of2x_n20"),
                               _3x_n20=final_total("of3x_n20"), _1x_n8=final_total("of1x_n8")),
        overfit_offset=dict(_1x_n20=offset("of1x_n20"), _2x_n20=offset("of2x_n20"),
                            _3x_n20=offset("of3x_n20"), _1x_n8=offset("of1x_n8")),
        capacity_gain_shape=dict(_2x_over_1x=d_2x, _3x_over_1x=d_3x, max_gain=cap_gain,
                                 sig_threshold=SIG, metric="min_over_traj"),
        one_x_below_floor_n20=bool(below_floor_1x20),
        one_x_below_floor_n8=bool(below_floor_1x8),
        n8_easier_than_n20=bool(n8_easier),
        three_x_undertrained=bool(three_x_undertrained),
        verdict_capacity=verdict_cap,
        total_time_s=time.time() - t_all,
        note=("単一 overfit(fold0 cache 順先頭 N 井)。指標=min over traj(constant-lr overfit の末尾不安定を吸収)。"
              "3× は traj が降下せず undertraining=capacity データとして無効(exp207: lever は epochs)。"
              "絶対判定は C1 収束掃引(Kaggle)に委ねる。"),
    )
    json.dump(dict(summary=summary, raw=results), open(HERE / "res_D3.json", "w"), indent=2)
    print("\n[D3] ==== SUMMARY ====", flush=True)
    print(f"  final train_shape:  1x/N20={s1x20:.3f}  2x/N20={s2x20:.3f}  3x/N20={s3x20:.3f}  1x/N8={s1x8:.3f}  (floor={FLOOR})", flush=True)
    print(f"  MIN   train_shape:  1x/N20={m1x20:.3f}  2x/N20={m2x20:.3f}  3x/N20={m3x20:.3f}  1x/N8={m1x8:.3f}  (=達成可能)", flush=True)
    print(f"  final train_total:  1x/N20={final_total('of1x_n20'):.3f}  2x={final_total('of2x_n20'):.3f}  3x={final_total('of3x_n20'):.3f}  1x/N8={final_total('of1x_n8'):.3f}", flush=True)
    print(f"  overfit offset:     1x/N20={offset('of1x_n20'):.3f}  2x={offset('of2x_n20'):.3f}  3x={offset('of3x_n20'):.3f}  1x/N8={offset('of1x_n8'):.3f}  (=nugget 残り)", flush=True)
    print(f"  capacity gain(min)  (1x-2x)={d_2x:+.3f}  (1x-3x)={d_3x:+.3f}  sig>={SIG}", flush=True)
    print(f"  1x below floor N20={below_floor_1x20}  N8={below_floor_1x8}  n8_easier={n8_easier}  3x_undertrained={three_x_undertrained}", flush=True)
    print(f"  VERDICT: {verdict_cap}", flush=True)
    print(f"  total time {summary['total_time_s']:.0f}s", flush=True)
    make_figs(results)
    print("[D3] figures written to figs/", flush=True)


def make_figs(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE.parent / "exp239"))
    import probe_lib as PL
    PL.setup_jp_font()
    figdir = HERE / "figs"; figdir.mkdir(exist_ok=True)
    colors = {"1x": "#1f77b4", "2x": "#d62728", "3x": "#2ca02c"}

    # (a) train_shape vs epoch (1x/2x/3x 重ね, N=20)
    fig, ax = plt.subplots(figsize=(7, 5))
    for tag in ("of1x_n20", "of2x_n20", "of3x_n20"):
        tj = results[tag]["traj"]; eps = [p["ep"] for p in tj]; sh = [p["train_shape"] for p in tj]
        ax.plot(eps, sh, marker="o", ms=3, color=colors[results[tag]["cap"]],
                label=f"{results[tag]['label']} ({results[tag]['n_params']/1e6:.1f}M)")
    ax.axhline(6.6, ls="--", c="gray", label="shape 床 6.6ft (exp228)")
    ax.set_xlabel("epoch"); ax.set_ylabel("train_shape (in-sample 登録残差 RMSE, ft)")
    ax.set_title("(a) N=20 過学習: train_shape vs epoch (capacity 別)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(figdir / "D3_a_shape_vs_epoch.png", dpi=130); plt.close(fig)

    # (b) 1x N=8 vs N=20 の到達 shape 曲線
    fig, ax = plt.subplots(figsize=(7, 5))
    for tag, c, lab in (("of1x_n8", "#9467bd", "1x N=8"), ("of1x_n20", "#1f77b4", "1x N=20")):
        tj = results[tag]["traj"]; ax.plot([p["ep"] for p in tj], [p["train_shape"] for p in tj],
                                            marker="o", ms=3, color=c, label=lab)
    ax.axhline(6.6, ls="--", c="gray", label="shape 床 6.6ft")
    ax.set_xlabel("epoch"); ax.set_ylabel("train_shape (ft)")
    ax.set_title("(b) 1× 容量: N=8 vs N=20 の暗記到達 shape")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(figdir / "D3_b_n8_vs_n20.png", dpi=130); plt.close(fig)

    # (c) final train_shape / train_total バー(capacity 別, N=20 + 1x N=8)
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["of1x_n20", "of2x_n20", "of3x_n20", "of1x_n8"]
    labs = [results[t]["label"] for t in order]
    x = np.arange(len(order)); w = 0.38
    sh = [results[t]["final_train_shape"] for t in order]
    to = [results[t]["final_train_total"] for t in order]
    b1 = ax.bar(x - w/2, sh, w, label="final train_shape", color="#1f77b4")
    b2 = ax.bar(x + w/2, to, w, label="final train_total", color="#ff7f0e")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.axhline(6.6, ls="--", c="gray", label="shape 床 6.6ft")
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("RMSE (ft)")
    ax.set_title("(c) 過学習到達 final train_shape / train_total (capacity 別)")
    ax.legend(); ax.grid(alpha=0.3, axis="y"); fig.tight_layout()
    fig.savefig(figdir / "D3_c_final_bars.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()

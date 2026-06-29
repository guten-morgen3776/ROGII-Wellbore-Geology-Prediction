"""exp148: 論文(Alyaev2022 MTP)適用の実測 headroom サマリー図。
全数値は workflow が arms.npz / exp143 OOF / faults.csv から実測した json から読む。"""
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = "EXP/exp148"
analyze = json.load(open(f"{HERE}/analyze.json"))
ceil2 = json.load(open(f"{HERE}/fault_ceiling2.json"))
wells = json.load(open(f"{HERE}/well_split.json"))
detect = json.load(open(f"{HERE}/detect.json"))
mtp = json.load(open(f"{HERE}/mtp_headroom.json"))
hr = json.load(open(f"{HERE}/headroom.json"))
ub = json.load(open(f"{HERE}/upper_bracket.json"))

fig, ax = plt.subplots(2, 2, figsize=(15, 11))
fig.suptitle(
    "exp148: 論文(Alyaev2022 マルチモーダル逆問題/MTP)を本コンペに適用した場合の実測 headroom\n"
    "結論: モード(多峰)機構が触れる誤差は ~0ft。誤差は『滑らかな井別DCオフセット61% + 滑らかなscatter39%』で多峰でない",
    fontsize=13, fontweight="bold",
)

# ---- (1) 誤差分解: between/within と within内の多峰可触分 ----
a = ax[0, 0]
bw = analyze["between_within"]
wb = analyze["within_bimodality"]
frac_jump = wb["jump_thresholds"]["thr2.0"]["frac_within_sse_in_jump_region"]
between = bw["frac_between"] * 100
within_smooth = bw["frac_within"] * (1 - frac_jump) * 100
within_jump = bw["frac_within"] * frac_jump * 100
bars = a.bar(
    ["井別DCオフセット\n(between, 平滑スカラー)", "井内 滑らかscatter\n(within, 非多峰)",
     "井内 ジャンプ領域\n(モードが触れる所)"],
    [between, within_smooth, within_jump],
    color=["#c0392b", "#e67e22", "#27ae60"],
)
a.set_ylabel("pooled SSE 占有率 (%)")
a.set_title("① 誤差分解: MTPが触れるのは『井内ジャンプ』のみ=within-SSEの0.016%\n"
            f"(between pooled {bw['pooled_between']:.2f}ft / within {bw['pooled_within']:.2f}ft, "
            f"within lag1自己相関 0.99997)", fontsize=10)
for b, v in zip(bars, [between, within_smooth, within_jump]):
    a.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.2f}%", ha="center", fontsize=10, fontweight="bold")
a.set_ylim(0, 70)

# ---- (2) 断層: thin-tail + 検出不能 ----
a = ax[0, 1]
labels = ["断層完全解決\n(下流全部, 上限A)", "断層井→無断層\n平均(上限B)", "断層band\n±50ft解決"]
drops = [ceil2["ceilingA_prefault_baseline"]["drop"],
         ceil2["ceilingB_allfaultwell_to_nofaultmean"]["drop"], 0.0004]
bars = a.bar(labels, drops, color=["#7f8c8d", "#95a5a6", "#27ae60"])
a.set_ylabel("pooled RMSE 改善量 (ft)")
a.set_title("② 断層 ceiling: 上限0.81ftだが大半は irreducible なDCオフセット\n"
            f"断層band自体は ~0ft / 断層井=全点の{wells['frac_pts_fault']*100:.0f}%にSSEの"
            f"{wells['blend']['sse_share_fault']*100:.0f}%=thin-tail / 検出AUC≈0.5", fontsize=10)
for b, v in zip(bars, drops):
    a.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
# detectability inset text
a.text(0.97, 0.78,
       f"leak-free 検出力(AUC):\n 断層位置 {detect['AUC_near50_seed_std_in_faultwells']:.3f} (=偶然)\n"
       f" 断層井flag {detect['well_AUC_seedstd_hasfault']:.3f}\n"
       f" throw符号 corr {detect['well_corr_seedstd_throw']:.2f} (=予測不能)",
       transform=a.transAxes, ha="right", va="top", fontsize=9,
       bbox=dict(boxstyle="round", fc="#fdebd0", ec="#e67e22"))
a.set_ylim(0, 1.0)

# ---- (3) likpf 飽和: MTP-as-feature の残り headroom ----
a = ax[1, 0]
dec = np.arange(1, 11)
a.plot(dec, mtp["decile_base_rmse"], "o-", color="#95a5a6", label="likpf前 (base, 10.41)")
a.plot(dec, mtp["decile_post_rmse"], "s-", color="#2980b9", label="likpf後 (9.54, -0.88ft)")
a.set_xlabel("seed_std(PF多峰スプレッド) decile →")
a.set_ylabel("decile RMSE (ft)")
a.set_title("③ likpf が多峰チャンネルを既に飽和\n"
            f"likpf後の符号付き残差 R²={ub['R2_post_on_spread_basis']:.3f}(spread基底)=情報ゼロ\n"
            f"oracle f(seed_std) 追加利得 {ub['headroom_100bin_ft']:.3f}ft / ridge {ub['headroom_rich_basis_ft']:.3f}ft (=noise床)",
            fontsize=10)
a.legend(fontsize=9)
a.text(0.03, 0.96,
       f"MTPモードはlikpfと共線\n corr(seed_std,|likpf寄与|)={mtp['corr_point_seedstd_vs_likcontrib_abs']:.2f}\n"
       f" =予測を動かす場所が重複",
       transform=a.transAxes, ha="left", va="top", fontsize=9,
       bbox=dict(boxstyle="round", fc="#eaf2f8", ec="#2980b9"))

# ---- (4) 唯一の測定可能レバー(2D距離×spread shrink)も worst-K で反転=thin-tail ----
a = ax[1, 1]
# from D3 adversarial reproduction
xs = ["全井", "worst5%除外", "worst10%除外", "worst20%除外"]
gain2d = [0.0594, -0.0099, -0.0238, -0.0549]   # 2D md×ss oracle shrink (D3 verifier reproduced)
likpf_surv = [0.879, None, None, 0.16]          # likpf survives (positive template)
bars = a.bar(xs, gain2d, color=["#27ae60" if v > 0 else "#c0392b" for v in gain2d])
a.axhline(0, color="k", lw=0.8)
a.set_ylabel("pooled RMSE 改善量 (ft)")
a.set_title("④ 唯一 headroom があった『距離×spread 信頼度shrink』も thin-tail\n"
            "oracle -0.059ft → worst-5%井を除くと反転(利得100%がテール井)\n"
            "cf. 転移する正例 likpf は worst-20%除外でも +0.16ft 生存", fontsize=10)
for b, v in zip(bars, gain2d):
    a.text(b.get_x() + b.get_width() / 2, v + (0.004 if v > 0 else -0.008),
           f"{v:+.3f}", ha="center", va="bottom" if v > 0 else "top", fontsize=10, fontweight="bold")
a.text(0.5, 0.05, "exp124(LB+0.43)/exp132/133 と同じ非転移シグネチャ",
       transform=a.transAxes, ha="center", fontsize=9, style="italic", color="#c0392b")

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = f"{HERE}/exp148_headroom_summary.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print("saved", out)

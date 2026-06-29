"""
exp146 — figures for the effective receptive field measurement.
Reads erf_raw.pkl + erf_numbers.json (produced by measure_erf.py), writes 6 PNGs.
Run: EXP/exp008/.venv/bin/python EXP/exp146/make_figs.py
"""
import json
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = Path(__file__).resolve().parent
R = joblib.load(HERE / "erf_raw.pkl")
NUM = json.load(open(HERE / "erf_numbers.json"))
POS_MAGS = np.asarray(R["POS_MAGS"]); DENSE = np.asarray(R["DENSE"]); K0 = R["K0"]
NAMES = R["NAMES"]; GROUPS = R["GROUPS"]; TRUNC_R = R["TRUNC_R"]
full_rmse = R["full_rmse_tgt"]

GROUP_COLORS = {"LOCAL": "#d62728", "LOCAL_GR": "#ff7f0e", "LOCAL_GEOM": "#8c564b",
                "MATCH": "#2ca02c", "PRECOMP_STRUCT": "#1f77b4", "PRECOMP_PF": "#9467bd",
                "POS_META": "#7f7f7f"}


def occ_sym(grp):
    """two-sided averaged occlusion magnitude profile on POS_MAGS (raw, not floor-subbed)."""
    profs = R["occ_perwell"][grp]
    up = np.array([np.mean([pf[0 if m == 0 else -m] for pf in profs]) for m in POS_MAGS])
    dn = np.array([np.mean([pf[0 if m == 0 else m] for pf in profs]) for m in POS_MAGS])
    return 0.5 * (up + dn)


def grad_sym(grp):
    P = np.mean(R["grad_perwell"][grp], axis=0)  # [513]
    return 0.5 * (P[K0:K0 + 257] + P[K0 - 256:K0 + 1][::-1])  # m=0..256


# ===== fig1: decay vs signed lag (occlusion solid, gradient dashed), log-y =====
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
for grp in ("LOCAL", "MATCH", "PRECOMP_STRUCT", "PRECOMP_PF", "POS_META"):
    c = GROUP_COLORS[grp]
    ax[0].plot(POS_MAGS, occ_sym(grp) + 1e-6, "o-", color=c, label=grp, ms=4)
ax[0].set_yscale("log"); ax[0].set_xlabel("|lag| k (ft, 中心点からの距離)")
ax[0].set_ylabel("オクルージョン感度 |Δfuse| (ft)")
ax[0].set_title("(a) 因果オクルージョン感度の減衰（主指標）")
ax[0].axvline(150, ls=":", color="gray"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
for grp in ("LOCAL", "MATCH", "PRECOMP_STRUCT"):
    c = GROUP_COLORS[grp]
    gs = grad_sym(grp); gs = gs / gs[1:].max()
    ax[1].plot(DENSE, gs + 1e-5, "--", color=c, label=f"{grp} (grad)")
    os_ = occ_sym(grp); os_ = os_ / os_[1:].max()
    ax[1].plot(POS_MAGS, os_ + 1e-5, "o-", color=c, label=f"{grp} (occ)", ms=3, alpha=0.7)
ax[1].set_yscale("log"); ax[1].set_xlabel("|lag| k (ft)"); ax[1].set_ylabel("正規化感度")
ax[1].set_title("(b) 勾配↔オクルージョンの一致（各々max=1正規化）")
ax[1].axvline(150, ls=":", color="gray"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
fig.suptitle("exp146 fig1 — 実効受容野: ラグ別感度の減衰（理論RF=512ft）", fontweight="bold")
fig.tight_layout(); fig.savefig(HERE / "fig1_erf_decay.png", dpi=110); plt.close(fig)


# ===== fig2: cumulative sensitivity-mass fraction vs symmetric radius =====
fig, ax = plt.subplots(figsize=(8.5, 6))
for grp in ("LOCAL", "MATCH", "PRECOMP_STRUCT", "PRECOMP_PF", "POS_META"):
    c = GROUP_COLORS[grp]
    v = np.interp(DENSE, POS_MAGS, occ_sym(grp))
    fl = np.median(v[(DENSE >= 192) & (DENSE <= 256)]); v = np.clip(v - fl, 0, None)
    cum = np.cumsum(v) / max(v.sum(), 1e-9)
    ax.plot(DENSE, cum, color=c, label=grp, lw=2)
    r90 = NUM["groups"][grp]["occlusion"]["r90_mass"]
    if np.isfinite(r90):
        ax.plot([r90], [0.9], "v", color=c, ms=9)
ax.axhline(0.9, ls="--", color="k", alpha=0.5, label="90%質量")
ax.axvline(512 / 2, ls=":", color="red", alpha=0.6)
ax.text(257, 0.05, "窓半幅256ft\n(=片側最大)", color="red", fontsize=8, ha="right")
ax.set_xlabel("対称半径 R (ft)"); ax.set_ylabel("累積感度質量の割合")
ax.set_title("exp146 fig2 — 累積感度質量 vs 半径（▽=各群のr90, 理論RF半幅=256ft）", fontweight="bold")
ax.set_xlim(0, 256); ax.set_ylim(0, 1.02); ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "fig2_cumulative_mass.png", dpi=110); plt.close(fig)


# ===== fig3: truncation falsification =====
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for gs, c in (("LOCAL", "#d62728"), ("MATCH", "#2ca02c"), ("ALL", "#1f77b4")):
    cf = R["trunc"][gs]
    ax[0].plot(TRUNC_R, [cf[r] for r in TRUNC_R], "o-", color=c, label=gs, lw=2)
ax[0].set_xlabel("切り詰め半径 R (ft) — |k|>R を中立化")
ax[0].set_ylabel("予測のRMSE変化 vs フル窓 (ft)")
ax[0].set_title("(a) 切り詰めfalsification: 遠方を消すと予測はどれだけ動くか")
ax[0].axhline(0.10 * full_rmse, ls=":", color="gray")
ax[0].text(20, 0.10 * full_rmse * 1.05, f"フル誤差の10% ({0.10*full_rmse:.2f}ft)", fontsize=8, color="gray")
ax[0].legend(); ax[0].grid(alpha=0.3)
for gs, c in (("LOCAL", "#d62728"), ("MATCH", "#2ca02c"), ("ALL", "#1f77b4")):
    cf = R["trunc"][gs]
    ax[1].plot(TRUNC_R, [cf[r] / full_rmse for r in TRUNC_R], "o-", color=c, label=gs, lw=2)
ax[1].set_xlabel("切り詰め半径 R (ft)"); ax[1].set_ylabel("RMSE変化 / フル窓誤差")
ax[1].set_title(f"(b) フル窓誤差({full_rmse:.2f}ft)に対する相対")
ax[1].axhline(0.10, ls=":", color="gray"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.suptitle("exp146 fig3 — 遠方入力を中立化したときの予測劣化（LOCAL=生GR/幾何 のみ消す）", fontweight="bold")
fig.tight_layout(); fig.savefig(HERE / "fig3_truncation_falsification.png", dpi=110); plt.close(fig)


# ===== fig4: per-channel heatmap (64 ch x lag) =====
cs = R["chan_sum"]; cc = R["chan_cnt"]
prof = cs / np.maximum(cc, 1)  # [64,513]
sym = 0.5 * (prof[:, K0:K0 + 257] + prof[:, K0 - 256:K0 + 1][:, ::-1])  # [64, 257]
sym = sym / np.maximum(sym.max(axis=1, keepdims=True), 1e-12)  # row-normalize
order = sum([GROUPS[g] for g in ("LOCAL", "MATCH", "POS_META", "PRECOMP_STRUCT", "PRECOMP_PF")], [])
fig, ax = plt.subplots(figsize=(11, 13))
im = ax.imshow(sym[order], aspect="auto", cmap="magma", extent=[0, 256, 64, 0], interpolation="nearest")
ax.set_yticks(np.arange(len(order)) + 0.5); ax.set_yticklabels([NAMES[i] for i in order], fontsize=6)
ax.set_xlabel("|lag| k (ft)"); ax.set_title("exp146 fig4 — チャンネル別 平均|勾配| (行正規化)", fontweight="bold")
ax.axvline(150, ls=":", color="cyan")
fig.colorbar(im, ax=ax, label="正規化 |勾配|", shrink=0.5)
fig.tight_layout(); fig.savefig(HERE / "fig4_channel_heatmap.png", dpi=110); plt.close(fig)


# ===== fig5: grad vs occ agreement (per-well r90 scatter) + attention bars =====
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
DENSE_ = DENSE


def perwell_r90_occ(grp):
    out = []
    for pf in R["occ_perwell"][grp]:
        up = np.array([pf[0 if m == 0 else -m] for m in POS_MAGS])
        dn = np.array([pf[0 if m == 0 else m] for m in POS_MAGS])
        v = np.interp(DENSE_, POS_MAGS, 0.5 * (up + dn))
        fl = np.median(v[(DENSE_ >= 192)]); v = np.clip(v - fl, 0, None)
        tot = v.sum()
        out.append(DENSE_[np.searchsorted(np.cumsum(v), 0.9 * tot)] if tot > 0 else np.nan)
    return np.array(out, float)


def perwell_r90_grad(grp):
    out = []
    for P in R["grad_perwell"][grp]:
        sym = 0.5 * (P[K0:K0 + 257] + P[K0 - 256:K0 + 1][::-1])
        fl = np.median(sym[192:]); v = np.clip(sym - fl, 0, None); tot = v.sum()
        out.append(DENSE_[np.searchsorted(np.cumsum(v), 0.9 * tot)] if tot > 0 else np.nan)
    return np.array(out, float)


ro = perwell_r90_occ("LOCAL"); rg = perwell_r90_grad("LOCAL")
ok = np.isfinite(ro) & np.isfinite(rg)
ax[0].scatter(ro[ok], rg[ok], alpha=0.5, s=20, color="#d62728")
lim = 280; ax[0].plot([0, lim], [0, lim], "k--", alpha=0.5)
ax[0].set_xlabel("オクルージョン r90 (ft)"); ax[0].set_ylabel("勾配 r90 (ft)")
ax[0].set_title("(a) 手法一致: 井別r90 (LOCAL)"); ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim); ax[0].grid(alpha=0.3)
af = NUM["attention_freeze"]; grps = list(af.keys())
x = np.arange(len(grps)); wid = 0.35
ax[1].bar(x - wid / 2, [af[g]["r90_responsive"] for g in grps], wid, label="通常(attention応答)", color="#1f77b4")
ax[1].bar(x + wid / 2, [af[g]["r90_frozen"] for g in grps], wid, label="attention凍結(detach)", color="#ff7f0e")
ax[1].set_xticks(x); ax[1].set_xticklabels(grps, fontsize=8)
ax[1].set_ylabel("勾配 r90 (ft)"); ax[1].set_title("(b) attention凍結対照: 到達距離はconv深さ由来か")
ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
fig.suptitle("exp146 fig5 — 勾配↔オクルージョン一致 & attention媒介の検定", fontweight="bold")
fig.tight_layout(); fig.savefig(HERE / "fig5_grad_vs_occ_agreement.png", dpi=110); plt.close(fig)


# ===== fig6: RF by difficulty tertile =====
fig, ax = plt.subplots(figsize=(7.5, 5.5))
bt = NUM.get("by_tertile_LOCAL_occ_r90", {})
names = [n for n in ("easy", "mid", "hard") if n in bt]
ax.bar(names, [bt[n] for n in names], color=["#2ca02c", "#ff7f0e", "#d62728"])
ax.axhline(NUM["groups"]["LOCAL"]["occlusion"]["r90_mass"], ls="--", color="k", label="全体 r90")
ax.set_ylabel("LOCAL オクルージョン r90 (ft)")
ax.set_title("exp146 fig6 — 難易度別 実効受容野 (難しい井ほど遠方を使うか)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(HERE / "fig6_rf_by_difficulty.png", dpi=110); plt.close(fig)

print("wrote fig1..fig6 to", HERE)

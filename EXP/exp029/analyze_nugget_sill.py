"""
exp029 partA_variogram.json の残差バリオグラムについて、各地層の
  c0 (ナゲット) と c (パーシャルシル) の比 → 「残差にどれだけ構造があるか」
を定量化する。

定義 (geostat.py: gamma(h)=c0 + c*(1-exp(-h/a)) for h>0):
  c0           = ナゲット (空間相関のない=測位スケール以下の分散)
  c            = パーシャルシル (空間的に構造化された分散)
  total sill   = c0 + c
  nugget_ratio = c0/(c0+c)            … 標準的な「ナゲット効果」割合
  structured   = c/(c0+c)=1-nugget_ratio … クリギングが利用できる構造割合
  c0/c         = ナゲット / パーシャルシル … ユーザ依頼の比
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
J = json.loads((HERE / "partA_variogram.json").read_text())

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

print("=" * 96)
print("残差バリオグラム (resid_fit): ナゲット c0 vs パーシャルシル c   [omnidirectional]")
print("=" * 96)
print(f"{'form':6} {'c0(nug)':>9} {'c(psill)':>9} {'sill':>9} "
      f"{'c0/c':>7} {'nug/sill':>9} {'structured%':>11} {'eff_range_ft':>13}")
rows = []
for f in FORMS:
    r = J["forms"][f]["resid_fit"]
    c0, c, a = r["c0"], r["c"], r["a"]
    sill = c0 + c
    c0_over_c = c0 / c
    nug_ratio = c0 / sill
    structured = c / sill
    eff = J["forms"][f]["eff_range_ft"]
    rows.append((f, c0, c, sill, c0_over_c, nug_ratio, structured, eff))
    print(f"{f:6} {c0:9.2f} {c:9.2f} {sill:9.2f} "
          f"{c0_over_c:7.3f} {nug_ratio:9.3f} {structured*100:10.1f}% {eff:13.0f}")

arr = np.array([(x[1], x[2], x[3], x[4], x[5], x[6]) for x in rows])
mean = arr.mean(0)
print("-" * 96)
print(f"{'MEAN':6} {mean[0]:9.2f} {mean[1]:9.2f} {mean[2]:9.2f} "
      f"{mean[3]:7.3f} {mean[4]:9.3f} {mean[5]*100:10.1f}%")

print("\n解釈: omnidirectional では nug/sill≈0.26 → 残差分散の ~74% は空間構造 (c)。")
print("      c0/c≈0.36 = ナゲットはパーシャルシルの約1/3。")

print("\n" + "=" * 96)
print("方向別 (anisotropy): nugget_ratio から c0/c を復元   c0/c = nr/(1-nr)")
print("  az 30/165 ≈ クロスウェル(井間),  az 120 ≈ アロングウェル(井内・密)")
print("=" * 96)
AZS = ["30.0", "75.0", "120.0", "165.0"]
print(f"{'form':6}" + "".join(f" az{a.split('.')[0]:>5}(nr|c0/c)" for a in AZS))
dir_rows = {}
for f in FORMS:
    rng = J["anisotropy"][f]["ranges"]
    cells = []
    dir_rows[f] = {}
    for a in AZS:
        if a in rng:
            nr = rng[a]["nugget_ratio"]
            c0c = nr / (1 - nr)
            dir_rows[f][a] = (nr, c0c, rng[a]["npairs"])
            cells.append(f"  {nr:.2f}|{c0c:4.2f}")
        else:
            cells.append("      n/a")
    print(f"{f:6}" + "".join(cells))

# 方向別平均
print("-" * 96)
for a in AZS:
    nrs = [dir_rows[f][a][0] for f in FORMS if a in dir_rows[f]]
    npairs = [dir_rows[f][a][2] for f in FORMS if a in dir_rows[f]]
    nr_m = np.mean(nrs)
    print(f"  az {a:>5}: mean nug/sill={nr_m:.3f}  c0/c={nr_m/(1-nr_m):.2f}  "
          f"(井数{len(nrs)}, median npairs={int(np.median(npairs)):,})")

print("\n解釈: クロスウェル方向(az30/165)では nug/sill≈0.56-0.72 (c0/c≈1.3-2.6) =")
print("      井間スケールでは残差分散の半分以上がナゲット(構造でない)。")
print("      omnidirectional の 0.26 は密なアロングウェル点(az120, nug≈0.13)に引っ張られた値。")

# ============ 図 ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 左: 地層別 nugget vs partial sill (積み上げ) + structured%
ax = axes[0]
c0s = [r[1] for r in rows]
cs = [r[2] for r in rows]
struct = [r[6] * 100 for r in rows]
x = np.arange(len(FORMS))
ax.bar(x, c0s, label="c0 ナゲット(構造なし)", color="#d9534f")
ax.bar(x, cs, bottom=c0s, label="c パーシャルシル(構造あり)", color="#5cb85c")
for i, (c0, c) in enumerate(zip(c0s, cs)):
    ax.text(i, c0 + c + 5, f"構造{struct[i]:.0f}%\nc0/c={c0/c:.2f}",
            ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(FORMS)
ax.set_ylabel("半バリオグラム分散 (ft²)")
ax.set_title("地層別 残差バリオグラム (omnidirectional)\nナゲット c0 vs パーシャルシル c")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(0, 290)

# 右: 方向別 nugget/sill (構造の弱さは方向で激変)
ax = axes[1]
az_labels = {"30.0": "az30\nクロス", "75.0": "az75", "120.0": "az120\nアロング", "165.0": "az165\nクロス"}
width = 0.13
for j, f in enumerate(FORMS):
    vals = [dir_rows[f].get(a, (np.nan,))[0] for a in AZS]
    ax.bar(x_pos := (np.arange(len(AZS)) + j * width), vals, width, label=f)
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.text(3.0, 0.51, "nug/sill=0.5\n(構造とナゲット半々)", fontsize=8, color="gray", va="bottom")
omni = mean[4]
ax.axhline(omni, color="black", ls=":", lw=1.5)
ax.text(0.0, omni + 0.01, f"omnidir平均 {omni:.2f}", fontsize=8)
ax.set_xticks(np.arange(len(AZS)) + width * 2.5)
ax.set_xticklabels([az_labels[a] for a in AZS])
ax.set_ylabel("nugget / sill = c0/(c0+c)")
ax.set_title("方向別 ナゲット比 (高い=構造が弱い)\nクロスウェル方向で構造は激減")
ax.legend(fontsize=7, ncol=2)
ax.set_ylim(0, 0.8)

plt.tight_layout()
out = HERE / "nugget_sill_ratio.png"
plt.savefig(out, dpi=130)
print(f"\nwrote {out}")

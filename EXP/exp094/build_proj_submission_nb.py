"""
exp094 提出NB生成器 — exp075 blend 提出NB(submission_blend_top50_nb.ipynb)に
**projection 後処理セル**を1つ追加して `submission_blend_proj_nb.ipynb` を出力する。

projection = dU=(tvt+Z)-anchor 空間の robust deg-4 多項式射影(公開NB lb7295 cell20 と同型,
deg=4 / raw_w=0.45 = 我々の honest 最適)。honest 773 CV: 8.2582 → 8.182(−0.076ft, P(gain)=1.00,
CI厳密負, exp094 で多エージェント敵対監査済=leak-free・絶対/Δ空間一致)。

usage: python EXP/exp094/build_proj_submission_nb.py
"""
import json, os, copy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "EXP", "exp075", "submission_blend_top50_nb.ipynb")
DST = os.path.join(HERE, "submission_blend_proj_nb.ipynb")


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


PROJ_MD = md(
    "---\n",
    "## ④ projection 後処理(exp094)— exp075 blend に dU空間 robust deg-4 射影\n",
    "\n",
    "直前セルが書いた **exp075 blend submission.csv**(`0.85·exp041 + 0.15·sub_1`)を、\n",
    "**井別に `dU=(tvt+Z)−anchor`(地層に沿う幾何残差・PS点で0アンカー)空間の robust deg-4 多項式**で\n",
    "なめらかに当て直して上書きする(= モデル予測を幾何的に妥当な低次 dip/curvature へ射影し、\n",
    "GRマッチ非一意による *wrong-branch* 外れ点を IRLS(Cauchy重み)でダウンウェイト)。\n",
    "\n",
    "- **公開NB lb7295 の cell20 と同型**。`deg=4`(NBの patched degree=4)、`raw_w=0.45`(我々の honest 最適; 0.25–0.50 は平坦プラトー)。\n",
    "- **honest 773井 CV: 8.2582 → 8.182(−0.076ft, P(gain)=1.00, CI[−0.096,−0.054])**(exp094)。\n",
    "  多エージェント敵対監査で **leak-free**(eval点の予測と幾何 MD/Z のみ使用; 真値 TVT は不参照)・\n",
    "  絶対TVT空間とΔ空間の一致(max差 4.6e-12)を確認済。\n",
    "- **後処理のみ・再学習不要・CPUで一瞬**。井別 try/except + 完全性フォールバックで 9h ランを壊さない。\n",
)

PROJ_CODE = code(
    '''# ============================================================================
# exp094 projection 後処理 — exp075 blend(submission.csv)に dU空間 robust deg-4 射影
#   honest 773 CV: 8.2582 -> 8.182 (-0.076ft, P(gain)=1.00, CI strict-negative)。leak-free・後処理のみ。
#   公開NB(lb7295) cell20 と同型。deg=4(NB patched degree=4)、raw_w=0.45(honest最適; 0.25-0.50 平坦)。
# ============================================================================
PROJ_DEG = 4
PROJ_RAW_W = 0.45          # 生blend残し割合。0.25(NB既定)〜0.50 のプラトー内、honest最適≈0.45。
PROJ_IRLS_ITERS = 4

def _proj_robfit(s, y, deg=PROJ_DEG, iters=PROJ_IRLS_ITERS):
    """正規化MD s に対し dU を robust 多項式回帰(IRLS, Cauchy重み)。点不足は恒等(射影なし)。"""
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(iters):
        r = y - np.polyval(c, s)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-6      # robust scale (MAD->sigma)
        w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)        # Cauchy/Lorentz 重み: 外れをダウンウェイト
        c = np.polyfit(s, y, deg, w=w)
    return np.polyval(c, s)

_blend = pd.read_csv("submission.csv")                  # 直前セルが書いた exp075 blend
assert {"id", "tvt"}.issubset(_blend.columns), "blend submission must have id,tvt"
_blend["well"] = _blend["id"].str[:8]
_blend["row_idx"] = _blend["id"].str[9:].astype(int)
_out = dict(zip(_blend["id"].values, _blend["tvt"].astype(float).values))
_n_ok = 0
for _wid, _g in _blend.groupby("well", sort=False):
    try:
        _hw = pd.read_csv(CFG.dataset_path / "test" / (_wid + "__horizontal_well.csv"))
        _kn = _hw[_hw["TVT_input"].notna()]
        if len(_kn) < 5:                                 # 既知prefix が極端に短い -> raw 維持
            continue
        _last = _kn.iloc[-1]
        _anchor = float(_last["TVT_input"]) + float(_last["Z"])   # PS点の幾何縦位置 tvt+Z
        _ps = float(_last["MD"]); _end = float(_hw["MD"].iloc[-1])
        _gi = _g.sort_values("row_idx")
        _ri = _gi["row_idx"].values                      # id 末尾 = CSV の 0始まり行index
        _Z = _hw["Z"].values[_ri].astype(float)
        _md = _hw["MD"].values[_ri].astype(float)
        _s = (_md - _ps) / max(_end - _ps, 1e-6)         # 正規化MD(全坑井長基準, cell20 と同一)
        _tvt = _gi["tvt"].values.astype(float)
        _fit = _proj_robfit(_s, (_tvt + _Z) - _anchor, PROJ_DEG)
        _tvt_fit_full = (_anchor + _fit) - _Z
        _final = PROJ_RAW_W * _tvt + (1.0 - PROJ_RAW_W) * _tvt_fit_full
        if not np.all(np.isfinite(_final)):              # 非有限 -> raw 維持
            continue
        for _rid, _val in zip(_gi["id"].values, _final):
            _out[_rid] = float(_val)
        _n_ok += 1
    except Exception as _e:
        print("proj fallback", _wid, _e)                 # 1井失敗でも blend を保持
print("projection applied to", _n_ok, "wells")

# sample_submission の id 順・完全性を保証して上書き
_sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")[["id"]]
_proj = pd.DataFrame({"id": list(_out.keys()), "tvt": list(_out.values())})
submission = _sample.merge(_proj, on="id", how="left")
_n_missing = int(submission["tvt"].isna().sum())
if _n_missing:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(list(_out.values()))))
submission.to_csv("submission.csv", index=False)
_mean_move = float((submission.set_index("id")["tvt"] - _blend.set_index("id")["tvt"]).abs().mean())
print(f"wrote projected submission.csv {submission.shape} | proj_wells={_n_ok} "
      f"sample_filled={_n_missing} | mean|proj-blend|={_mean_move:.3f} "
      f"| tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f}")
assert len(submission) == len(_sample) and submission["tvt"].notna().all(), "projected submission incomplete!"
submission.head()
''')


def main():
    nb = json.load(open(SRC))
    # タイトル(cell0)に projection を明記
    c0 = "".join(nb["cells"][0]["source"])
    nb["cells"][0]["source"] = (
        c0.rstrip()
        + "\n\n> **+ exp094 projection 後処理**(dU空間 robust deg-4, raw_w=0.45)を末尾に追加: "
        "honest CV 8.2582 → **8.182**(−0.076ft, leak-free・後処理のみ)。\n"
    ).splitlines(keepends=True)
    # 末尾に projection セルを追加
    nb["cells"].append(PROJ_MD)
    nb["cells"].append(PROJ_CODE)
    json.dump(nb, open(DST, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {DST}  ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

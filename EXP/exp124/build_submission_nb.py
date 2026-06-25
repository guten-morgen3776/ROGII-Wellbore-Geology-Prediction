"""Build the exp124 submission NB = exp119 refit NB with the combiner replaced by the
3-arm JOINT shallow gate {pf, uk, hgb} (the exp124 winner). Edits:
  (A) cell 13: harvest raw per-well arms (d_sel=pf, d_uk=uk, seed_std, last) into RAW_ARMS
      during the existing exp041 run (single compute); record PHYS_WELLS (visible wells).
  (B) cell 16: replace 0.85/0.15 blend with the 3-arm joint shallow gate (trains on
      exp124_train_table.csv, predicts per-well weights from leak-free CONSIST-3 features).
  cell 18 (exp094 projection) is unchanged. All anchored replacements assert-checked.
"""
import json, os

SRC = "../exp119/submission_blend_proj_augUK_refit_nb.ipynb"
OUT = "submission_exp124_joint_gate_nb.ipynb"
GLOBAL_ABC = [0.510329, 0.557945, 0.276562]  # full-train LS weights [pf,uk,hgb] (exp124)

nb = json.load(open(SRC))
cells = nb["cells"]

def get(i): return "".join(cells[i]["source"])
def setsrc(i, s): cells[i]["source"] = s

def replace_once(s, old, new, tag):
    assert s.count(old) == 1, f"anchor not unique/found for {tag}: count={s.count(old)}"
    return s.replace(old, new)

# ---------------- (A) cell 13 patches ----------------
c13 = get(13)
# A1: globals after GBDT_KW block
c13 = replace_once(
    c13,
    "               l2_regularization=1.0, min_samples_leaf=25, random_state=0)\n",
    "               l2_regularization=1.0, min_samples_leaf=25, random_state=0)\n"
    "\n# exp124: harvest raw per-well arms during the existing exp041 run (single compute)\n"
    "RAW_ARMS = {}\nPHYS_WELLS = set()\n",
    "A1 globals")
# A2: stash raw arms in gated_blend
c13 = replace_once(
    c13,
    "    out[ev] = last_val + a * d_sel[ev] + b * d_uk[ev]\n    return out, (a, b)",
    "    out[ev] = last_val + a * d_sel[ev] + b * d_uk[ev]\n"
    "    RAW_ARMS[wid] = dict(d_sel=np.asarray(d_sel, float), d_uk=np.asarray(d_uk, float),\n"
    "                         seed_std=np.asarray(seed_std, float), last=float(last_val))\n"
    "    return out, (a, b)",
    "A2 stash")
# A3: record physical (visible) wells
c13 = replace_once(
    c13,
    "                tvt_phys = tvt_from_contacts(hw_tr, tw_tr); tw_ref = tw_tr",
    "                tvt_phys = tvt_from_contacts(hw_tr, tw_tr); tw_ref = tw_tr\n"
    "                PHYS_WELLS.add(wid)",
    "A3 phys")
setsrc(13, c13)

# ---------------- (B) cell 16 -> 3-arm joint shallow gate ----------------
cell16 = '''# ===== exp124: 3-arm JOINT shallow gate {pf, uk, hgb} (winner) -> submission.csv =====
# Replaces 0.85*exp041 + 0.15*sub_1. HGB gets a per-well weight (jointly gated with pf,uk)
# instead of a fixed 0.15; the gate GBDT is shallow (depth2/leaf7) for regularization.
# Leak-free: features are arm-derived per-well stats + PF seed_std; the gate is trained on
# train wells only (exp124_train_table.csv) and applied to test per-well features.
from sklearn.ensemble import HistGradientBoostingRegressor

E124_FEATS = ["pf_mean", "pf_absmean", "pf_std", "uk_mean", "uk_absmean", "uk_std",
              "hgb_mean", "hgb_absmean", "hgb_std",
              "pf_uk_disagree", "pf_hgb_disagree", "uk_hgb_disagree",
              "pf_uk_corr", "pf_hgb_corr", "uk_hgb_corr",
              "seedstd_mean", "seedstd_max", "seedstd_p90"]
E124_GBDT = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250,
                 l2_regularization=1.0, min_samples_leaf=40, random_state=0)
E124_LAMBDA = 0.5
E124_GLOBAL = np.array(__GLOBAL_ABC__)   # full-train LS weights [pf,uk,hgb] (exp124)
E124_WCLIP = (-0.5, 2.0)


def _e124_find_table():
    cands = ["exp124_train_table.csv", os.path.join(os.getcwd(), "exp124_train_table.csv")]
    cands += glob.glob("/kaggle/input/**/exp124_train_table.csv", recursive=True)
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("exp124_train_table.csv not found (attach it)")


def _e124_consist(s, u, h, ss):
    """per-well 3-arm CONSIST features (ddof=1, identical to make_train_table.feats3)."""
    s = np.asarray(s, float); u = np.asarray(u, float); h = np.asarray(h, float); ss = np.asarray(ss, float)
    n = len(s); d = {}
    for nm, x in [("pf", s), ("uk", u), ("hgb", h)]:
        d[nm + "_mean"] = x.mean(); d[nm + "_absmean"] = np.abs(x).mean()
        d[nm + "_std"] = x.std(ddof=1) if n > 1 else 0.0
    for ai, aj, xi, xj in [("pf", "uk", s, u), ("pf", "hgb", s, h), ("uk", "hgb", u, h)]:
        d[ai + "_" + aj + "_disagree"] = float(np.sqrt(np.mean((xi - xj) ** 2)))
        cov = np.mean(xi * xj) - xi.mean() * xj.mean()
        d[ai + "_" + aj + "_corr"] = float(cov / (xi.std(ddof=1) * xj.std(ddof=1) + 1e-9)) if n > 1 else 0.0
    d["seedstd_mean"] = ss.mean(); d["seedstd_max"] = ss.max(); d["seedstd_p90"] = float(np.percentile(ss, 90))
    return d


# train 3 shallow gates on all train wells (no fold; production)
_tbl = pd.read_csv(_e124_find_table())
_Xtr = _tbl[E124_FEATS].values.astype(float)
_e124_med = np.nanmedian(_Xtr, axis=0)
_Xtr = np.where(np.isfinite(_Xtr), _Xtr, _e124_med)
_e124_gates = [HistGradientBoostingRegressor(**E124_GBDT).fit(_Xtr, _tbl[col].values, sample_weight=_tbl["n"].values)
               for col in ["a_star", "b_star", "c_star"]]
print(f"[exp124] 3-arm shallow gate trained on {len(_tbl)} train wells (depth2/leaf7, lam={E124_LAMBDA})", flush=True)

# hgb absolute TVT per id (from sub_1)
_hgb_map = dict(zip(sub1_df["id"].values, sub1_df["tvt"].astype(float).values))
_e041 = dict(zip(exp041_df["id"].values, exp041_df["tvt"].astype(float).values))

_sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")[["id"]].copy()
_sample["well"] = _sample["id"].str[:8]
_sample["row_idx"] = _sample["id"].str[9:].astype(int)

_out = {}; _n3 = 0; _nfb = 0
for _wid, _g in _sample.groupby("well", sort=False):
    _ra = RAW_ARMS.get(_wid)
    if (_ra is None) or (_wid in PHYS_WELLS):
        # visible (physical) or gate-failed -> exp041_df (phys for visible, gated for hidden)
        for _id in _g["id"].values:
            _out[_id] = _e041.get(_id, np.nan)
        _nfb += 1
        continue
    _ri = _g["row_idx"].values
    _last = _ra["last"]
    _pf = _ra["d_sel"][_ri]; _uk = _ra["d_uk"][_ri]; _ss = _ra["seed_std"][_ri]
    _hg = np.array([_hgb_map.get(i, np.nan) for i in _g["id"].values], float) - _last
    _hg = np.where(np.isfinite(_hg), _hg, 0.0)   # missing hgb -> 0 delta (degenerate to pf,uk gate)
    _feat = _e124_consist(_pf, _uk, _hg, _ss)
    _xx = np.array([[_feat[f] for f in E124_FEATS]], float)
    _xx = np.where(np.isfinite(_xx), _xx, _e124_med)
    _w = np.array([E124_GLOBAL[j] + E124_LAMBDA * (float(_e124_gates[j].predict(_xx)[0]) - E124_GLOBAL[j])
                   for j in range(3)])
    _w = np.clip(_w, *E124_WCLIP)
    _pred = _last + _w[0] * _pf + _w[1] * _uk + _w[2] * _hg
    for _id, _v in zip(_g["id"].values, _pred):
        _out[_id] = float(_v) if np.isfinite(_v) else _e041.get(_id, float(_last))
    _n3 += 1

submission = _sample[["id"]].merge(
    pd.DataFrame({"id": list(_out.keys()), "tvt": list(_out.values())}), on="id", how="left")
_nmiss = int(submission["tvt"].isna().sum())
if _nmiss:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(list(_out.values()))))
submission.to_csv("submission.csv", index=False)
print(f"[exp124] wrote submission.csv {submission.shape} | 3arm_wells={_n3} fallback_wells={_nfb} "
      f"sample_filled={_nmiss} | tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f}", flush=True)
assert len(submission) == len(_sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
'''.replace("__GLOBAL_ABC__", repr(GLOBAL_ABC))
setsrc(16, cell16)

# ---------------- cell 15 markdown ----------------
setsrc(15, "---\n# Part C · exp124 — **3腕 joint shallow gate {pf, uk, hgb}** → submission.csv\n\n"
           "HGB を固定0.15 でなく **per-well 重み**で gate(pf,uk と同時に)。gate GBDT は **shallow(depth2/leaf7/min_leaf40)/λ0.5**。\n"
           "honest 773 CV: production 8.2364 → **8.056(tw)/~8.10(wf平均)**。**leak-free**(腕由来 CONSIST 特徴 + PF seed_std のみ、gate は train 学習)。")

# ---------------- cell 0 markdown: title + attach exp124_train_table.csv ----------------
c0 = get(0)
c0 = c0.replace(
    "# 🛢️ ROGII — exp075 提出: `0.85 · exp041(gated) + 0.15 · combined_top50 単一HGB sub_1`",
    "# 🛢️ ROGII — exp124 提出: **3腕 joint shallow gate {pf, uk, hgb}**(exp124 winner, honest CV ~8.06)\n\n"
    "> ⚠ **アタッチに `exp124_train_table.csv` を追加**(3腕ゲート学習テーブル)。"
    "exp041_train_table/exp119_train_table も従来どおり(2腕ゲートが raw 腕を計算するため)。\n\n"
    "_(以下は土台 exp119 NB の説明; combiner だけ 3腕 joint shallow gate に差し替え済み)_\n\n"
    "# 🛢️ (土台) exp075 提出: `0.85 · exp041(gated) + 0.15 · combined_top50 単一HGB sub_1`")
setsrc(0, c0)

json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}  ({len(cells)} cells)")
# sanity: every code cell compiles
import py_compile, tempfile
nbad = 0
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    try:
        compile(src, f"<cell{i}>", "exec")
    except SyntaxError as e:
        print(f"  SYNTAX ERROR cell {i}: {e}"); nbad += 1
print("all code cells compile" if nbad == 0 else f"{nbad} cells failed to compile")

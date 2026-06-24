"""
exp119 / build_submission_nb.py
exp94 提出NB(submission_blend_proj_nb.ipynb = exp075 blend + projection)を出発点に、
exp041 gated combiner の **UK 片腕のみ** を exp117 augment-UK(距離K=4 + 同typewell-group最近傍1本追加)
へ差し替えた提出NB を生成する。

★faithful 設計(exp119 結論):
  - gate(GBDT)モデルは exp94 のまま(exp041_train_table.csv = 旧UK で学習)。
  - 推論時に各井で整合性特徴を再計算するので、UK を augment にすると **同group最近傍が距離top4外**に
    なる境界井(~19/773)だけ UK・特徴・weight・予測が変わり、残り 754 井は exp94 と byte 一致。
  - gate を新UKで再学習する版は honest CV 8.1512 だが placebo/fold で churn と判明 → 不採用。
  - test の typewell→group は exp117 と同じ GR best-lag 照合(未照合 grp=-1 は exp029=距離K4 と完全一致)。

honest CV(773 typewell 5-fold): exp94 proj 8.1824 → exp119 proj 8.1731(−0.0093, 19井の本物利得, leak-free)。

usage: python EXP/exp119/build_submission_nb.py
"""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "EXP", "exp094", "submission_blend_proj_nb.ipynb")
DST = os.path.join(HERE, "submission_blend_proj_augUK_nb.ipynb")
GATE_CELL = 13   # 埋め込み predict_gated モジュール


# ---- 埋め込み train grouping(EDA/typewell_groups.csv の train 773井 / 54 group)----
g = pd.read_csv(os.path.join(ROOT, "EDA", "typewell_groups.csv"))
g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"].astype(int)
TRAIN_GROUPS = g.to_dict()


def dict_literal(d, per_line=8):
    items = [f'"{k}":{v}' for k, v in d.items()]
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return "{\n  " + ",\n  ".join(lines) + ",\n}"


# ===== 挿入1: group 定数 + TRAIN_GROUPS =====
INS_GROUPS = f'''\
# ===== exp119: typewell-group augment-UK (exp117) の定数 + train grouping(埋め込み)=====
N_AUG = 1                  # augment: 距離K=4 + 同group最近傍 1 本追加(exp117 最良 augment_k4_a1)
MATCH_THRESH = 2.0         # test typewell↔train group 照合RMSE上限(超=未照合=exp029 fallback)
MATCH_MIN_OVERLAP = 400    # 0.5ft × 400 = 200ft 以上の重なりが必要
GRP_RES = 0.5              # group profile の TVT ビン幅
TRAIN_GROUPS = {dict_literal(TRAIN_GROUPS)}
print(f"[exp119] train grouping: {{len(TRAIN_GROUPS)}} wells, {{len(set(TRAIN_GROUPS.values()))}} groups", flush=True)


'''

# ===== 挿入2: group 照合 + augment 近傍選択 + predict_uk_augment =====
INS_FUNCS = '''\
# =============================================================================
# exp119: typewell-group 照合(test の group 未知への保守設計)+ augment-UK
#   - test typewell を train group 統合プロファイルへ best-lag 照合。RMSE<2.0 なら group 確定。
#   - 未照合(grp=-1)は同group井を一切追加しない = exp029(距離K=4)と完全一致。
# =============================================================================
def _grp_profile(tvt, gr):
    b = np.round(np.asarray(tvt, float) / GRP_RES) * GRP_RES
    s = pd.Series(np.asarray(gr, float)).groupby(b).mean()
    return s.index.values.astype(float), s.values.astype(float)


def build_group_profiles(train_files):
    """train の各 typewell-group につき (TVT,GR) 統合プロファイルを作る。"""
    by_grp = {}
    for fpath in train_files:
        w = os.path.basename(fpath).split("__")[0]
        grp = TRAIN_GROUPS.get(w, -1)
        if grp < 0:
            continue
        twp = fpath.replace("horizontal_well", "typewell")
        if not os.path.exists(twp):
            continue
        try:
            tw = pd.read_csv(twp, usecols=["TVT", "GR"]).dropna()
        except Exception:
            continue
        by_grp.setdefault(grp, []).append(tw)
    gprof = {}
    for grp, recs in by_grp.items():
        a = pd.concat(recs)
        gprof[grp] = _grp_profile(a.TVT.values, a.GR.values)
    return gprof


def assign_test_group(tw_path, gprof, lag_max=400.0):
    """test typewell → best matching train group。RMSE<MATCH_THRESH かつ overlap十分なら group, 否なら -1。"""
    if not os.path.exists(tw_path):
        return -1, np.nan
    try:
        tw = pd.read_csv(tw_path, usecols=["TVT", "GR"]).dropna()
    except Exception:
        return -1, np.nan
    if len(tw) < MATCH_MIN_OVERLAP:
        return -1, np.nan
    tvt, gr = _grp_profile(tw.TVT.values, tw.GR.values)
    best = (1e18, -1)
    for grp, (gt, gg) in gprof.items():
        loc = (1e18, None)
        for lag in np.arange(-lag_max, lag_max + GRP_RES, GRP_RES):
            y = np.interp(tvt + lag, gt, gg, left=np.nan, right=np.nan)
            m = ~np.isnan(y)
            if m.sum() < MATCH_MIN_OVERLAP:
                continue
            r = np.sqrt(np.mean((gr[m] - y[m]) ** 2))
            if r < loc[0]:
                loc = (r, lag)
        if loc[0] < best[0]:
            best = (loc[0], grp)
    rmse_best, grp_best = best
    return (grp_best, rmse_best) if rmse_best < MATCH_THRESH else (-1, rmse_best)


def select_neighbors_augment(oth_names, d, same, k=K, n_aug=N_AUG):
    """距離top-k(=exp029)+ 同group最近傍 n_aug 本を和集合で追加。同group無し→exp029 と一致。"""
    order = np.argsort(d)
    chosen = list(order[:k])
    si = np.where(same)[0]
    si = si[np.argsort(d[si])]
    for ix in si[:n_aug]:
        if int(ix) not in chosen:
            chosen.append(int(ix))
    return set(oth_names[chosen])


def predict_uk_augment(df, w, ref, cloud, tg, k=K, blend_l=BLEND_L):
    """predict_uk と同一(exp029 数値同型)だが近傍選択のみ augment 化(tg=test の group, -1=距離のみ)。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    same = (oth.grp.values == tg) if tg is not None and tg >= 0 else np.zeros(len(oth), bool)
    nbw = select_neighbors_augment(oth.index.values, d, same)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, VGM[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


'''


def apply_replacements(src):
    reps = []

    # R1: insert group constants block before selector-PF section
    a1 = "# ---- selector-PF (rogii-ridge-sp45-proj 隠れ井エンジン) ----\n"
    reps.append((a1, INS_GROUPS + a1))

    # R2: build_reference adds grp
    a2 = ('    ref = pd.DataFrame(recs).set_index("w")\n'
          '    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}\n')
    b2 = ('    ref = pd.DataFrame(recs).set_index("w")\n'
          '    ref["grp"] = ref.index.map(lambda w: TRAIN_GROUPS.get(w, -1))\n'
          '    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}\n')
    reps.append((a2, b2))

    # R3: insert group-match + augment functions before selector-PF block header
    a3 = ("# =============================================================================\n"
          "# selector-PF (sp45)\n")
    reps.append((a3, INS_FUNCS + a3))

    # R4: gated_blend signature + use augment UK
    a4 = ("def gated_blend(hw, tw, wid, ref, cloud, ma, mb, med):\n")
    b4 = ("def gated_blend(hw, tw, wid, ref, cloud, ma, mb, med, tg=-1):\n")
    reps.append((a4, b4))
    a4b = ("    sel_full, seed_std = selector_with_seedstd(hw, tw)\n"
           "    uk_out = predict_uk(hw, wid, ref, cloud)\n")
    b4b = ("    sel_full, seed_std = selector_with_seedstd(hw, tw)\n"
           "    uk_out = predict_uk_augment(hw, wid, ref, cloud, tg)\n")
    reps.append((a4b, b4b))

    # R5a: run_predictions build group profiles
    a5 = ("    ref, cloud = build_reference(train_files)\n\n"
          '    test_files = sorted(glob.glob(os.path.join(test_dir, "*__horizontal_well.csv")))\n')
    b5 = ("    ref, cloud = build_reference(train_files)\n"
          "    gprof = build_group_profiles(train_files)\n"
          "    if verbose:\n"
          '        print(f"[exp119] group profiles built: {len(gprof)} groups", flush=True)\n'
          "    _grp_cnt = [0, 0]  # [matched, unmatched(exp029 fallback)]\n\n"
          '    test_files = sorted(glob.glob(os.path.join(test_dir, "*__horizontal_well.csv")))\n')
    reps.append((a5, b5))

    # R5b: compute tg + pass to gated_blend
    a6 = ("        try:\n"
          "            tvt_pred, ab = gated_blend(hw_te, tw_ref, wid, ref, cloud, ma, mb, med)\n"
          "        except Exception as e:\n")
    b6 = ("        try:\n"
          '            _twp = os.path.join(test_dir, f"{wid}__typewell.csv")\n'
          "            _tg, _mr = assign_test_group(_twp, gprof)\n"
          "            _grp_cnt[0 if _tg >= 0 else 1] += 1\n"
          "            tvt_pred, ab = gated_blend(hw_te, tw_ref, wid, ref, cloud, ma, mb, med, tg=_tg)\n"
          "        except Exception as e:\n")
    reps.append((a6, b6))

    # R5c: print matched/fallback summary
    a7 = ("    if verbose and nfb:\n"
          '        print(f"[fallback] {nfb} wells used lin2 fallback")\n'
          "    return pd.DataFrame(rows)\n")
    b7 = ("    if verbose and nfb:\n"
          '        print(f"[fallback] {nfb} wells used lin2 fallback")\n'
          "    if verbose:\n"
          '        print(f"[exp119 group-augment] matched={_grp_cnt[0]} unmatched(exp029)={_grp_cnt[1]}", flush=True)\n'
          "    return pd.DataFrame(rows)\n")
    reps.append((a7, b7))

    out = src
    for i, (a, b) in enumerate(reps):
        cnt = out.count(a)
        assert cnt == 1, f"replacement R{i} anchor count = {cnt} (expected 1)\n--- anchor ---\n{a}"
        out = out.replace(a, b)
    return out


def main():
    nb = json.load(open(SRC))
    cell = nb["cells"][GATE_CELL]
    assert cell["cell_type"] == "code", "GATE_CELL is not code"
    src = "".join(cell["source"])
    assert "def gated_blend" in src and "def predict_uk(" in src, "GATE_CELL is not the predict_gated module"
    new_src = apply_replacements(src)
    cell["source"] = new_src.splitlines(keepends=True)

    # title cell
    c0 = "".join(nb["cells"][0]["source"]).rstrip()
    nb["cells"][0]["source"] = (
        c0
        + "\n\n> **+ exp119: offset-UK 片腕を exp117 augment-UK(距離K4 + 同typewell-group最近傍1本追加)へ差し替え**。\n"
        "> gate モデルは exp94 のまま(再学習せず=churn 回避)、UK が変わる境界井(~19/773)だけ更新。\n"
        "> test の group は GR best-lag 照合(未照合は exp029=距離K4 と完全一致)。\n"
        "> honest 773 CV: exp94 proj 8.1824 → **8.1731**(−0.0093, leak-free, 754井は exp94 と byte一致)。\n"
    ).splitlines(keepends=True)

    json.dump(nb, open(DST, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {DST}  ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

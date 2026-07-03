"""
exp174 — 提出 NB を生成: **aug+online training 版**(exp170 aug_top50 単一HGB + lateral cal-zone augmentation + online training)。

honest CV(RUN2, lateral n_splits=1): base 8.4275 → +aug+online **8.4192**(−0.008, online 効果 −0.069 P=0.911)。
= exp170 の提出パイプ(build_well+e70+exp160 PF+exp117 UK+単一HGB)に、追加学習を足しただけ:
  学習集合 = base(exp170 実eval, 773井) + train-aug(lateral, 事前計算 parquet を attach) + test-online-aug(提出時ライブ計算)
  → 単一HGB を全プールで学習 → test 実eval を予測 → apply_pp → submission.csv。

★lateral augmentation の要点(exp174 で確立): 素朴な k=min_known 打ち切りは cal zone の**垂直/ビルド区間**を掴み
  合成 eval の target が 50倍(546ft vs 実eval 11ft)に汚染される。**incl≥85° の水平ラテラル部分のみで打ち切る**ことで
  合成サンプルが実 eval と同レジーム(target ~5ft)になり online training が機能する。

構成(検証済み submission_aug50_nb.ipynb のセルを verbatim 再利用 + 追加3セル):
  [reuse] ENV / build_well(cell10) / e70_infer / exp160 PF engine / exp117 UK / cfg(base parquet) / test特徴 / 予測
  [new]   train-aug parquet ロード / test-online-aug 生成(lateral 打切り) / HGB を base+train-aug+online-aug で学習

★アタッチ:
  1. コンペデータ(train/ test/ sample_submission.csv)
  2. exp170_train_aug50.parquet(base train 特徴, ~490MB, 必須)
  3. aug_lat_si0_ns1_mk20.parquet(train-aug lateral, ~75MB, 必須)
  → koolbox/LGB/CB/torch/ネット 不要。CPU。Accelerator=CPU。
  ⚠ コスト: 隠し井あたり (real-eval 特徴 + online-aug 特徴) = exp170 提出の ~2倍。9h 逼迫時は N_SEEDS を 64 へ。

出力: EXP/exp174/submission_online_nb.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "EXP", "exp170", "submission_aug50_nb.ipynb")   # 検証済み土台(cell を verbatim 再利用)
OUT = os.path.join(HERE, "submission_online_nb.ipynb")


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ---- 検証済み submission_aug50_nb.ipynb のセルを取り出す ----
src = json.load(open(SRC_NB))
C = src["cells"]
# cell 割当(build_aug50_submission_nb.py の並び): 1=ENV 3=build_well 5=e70 7=engine 9=UK 10=cfg 11=hgb 13=test 15=predict
ENV      = "".join(C[1]["source"])
CELL10   = "".join(C[3]["source"])
E70SRC   = "".join(C[5]["source"])
ENGINE   = "".join(C[7]["source"])
UK_CELL  = "".join(C[9]["source"])
CFG_BASE = "".join(C[10]["source"])   # AUG50/NEW/PAR/E70C/HGB_KW/PP/apply_pp + base parquet ロード
TEST_FE  = "".join(C[13]["source"])   # REF/CLOUD/GPROF/cloud/test_paths/test/Xte/new_df を作る
PREDICT  = "".join(C[15]["source"])   # model + Xte + test + apply_pp → submission.csv
assert "AUG50" in CFG_BASE and "apply_pp" in CFG_BASE and "train_df" in CFG_BASE
assert "REF, CLOUD" in TEST_FE and "Xte" in TEST_FE and "build_dataset" in TEST_FE
assert "model.predict(Xte)" in PREDICT


# ======================= intro (attach table) =======================
INTRO = md("""# 🛢️ ROGII — exp174 提出: aug_top50 単一HGB + **lateral aug + online training**

exp170 の単一HGB(aug_top50)に **追加学習(cal-zone augmentation + online training)** を足した版。
honest CV(RUN2 lateral, n_splits=1): base 8.4275 → **+aug+online 8.4192**(−0.008、online 効果 −0.069 / bootstrap P(改善)=0.911)。

**追加学習の中身**:
- **train-aug**(事前計算・attach): 各 train 井の cal zone を**水平ラテラル部分**で打ち切り、打ち切り末尾を合成 eval(target=既知TVT)にした水増しサンプル(348k行)。
- **test-online-aug**(提出時ライブ): 各 **test 井**の cal zone(既知 TVT_input)を同様に水平ラテラルで打ち切り、合成サンプルを学習集合に追加=**leak-free な domain adaptation**(隠しゾーン真値は不使用)。
- 学習集合 = base(773井 実eval) + train-aug + test-online-aug → 単一HGB を全プール学習 → test 実eval 予測。

★**lateral が肝**: 素朴な k=20 打ち切りは cal zone の垂直/ビルド区間を掴み target が 50倍(546ft)汚染される。
incl≥85° の水平ラテラルのみで打ち切ると合成 eval が実 eval と同レジーム(~5ft)になり online が機能する。

## ★アタッチするデータセット(パスは自動検出)
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(train/ test/ sample_submission.csv) | **必須**(自動マウント) |
| exp170_train_aug50.parquet | `/kaggle/input/**/exp170_train_aug50.parquet`(~490MB) | **必須**(base train 特徴 = CV 厳密一致) |
| aug_lat_si0_ns1_mk20.parquet | `/kaggle/input/**/aug_lat_si0_ns1_mk20.parquet`(~75MB) | **必須**(train-aug lateral 特徴) |
| 外部モデル/コード | — | **不要**(build_well=numba/scipy・PF=numba・UK=verbatim・HGB=sklearn) |

- **Accelerator**: **CPU** ・ **Internet**: Off 可 ・ **出力**: `submission.csv`
- ⚠ **コスト**: 隠し井あたり (real-eval 特徴 + online-aug 特徴) = exp170 提出の **~2倍**(PF を2回)。
  9h 逼迫時は **`N_SEEDS` を 64 へ**(CV 定数は 128、精度は概ね維持)。online-aug は水平ラテラルのみなので real-eval より軽め。
""")


# ======================= new cell: load train-aug parquet =======================
LOAD_AUG = code(r'''# ===== train-aug(lateral, 事前計算)parquet をロード =====
_lat = (glob.glob("/kaggle/input/**/aug_lat_si0_ns1_mk20.parquet", recursive=True)
        + glob.glob("input/**/aug_lat_si0_ns1_mk20.parquet", recursive=True)
        + ([os.path.join("EXP", "exp174", "wf_aug", "aug_lat_si0_ns1_mk20.parquet")]
           if os.path.exists(os.path.join("EXP", "exp174", "wf_aug", "aug_lat_si0_ns1_mk20.parquet")) else []))
if _lat:
    train_aug_df = pd.read_parquet(_lat[0])
    miss = [c for c in AUG50 if c not in train_aug_df.columns]
    assert not miss, f"train-aug missing cols: {miss}"
    train_aug_df = train_aug_df[train_aug_df["target"].notna()].reset_index(drop=True)
    print(f"[TRAIN-AUG] {_lat[0]}  {train_aug_df.shape}  |target| mean={train_aug_df['target'].abs().mean():.2f} (lateral=水平, ~5期待)")
else:
    train_aug_df = pd.DataFrame(columns=["well", "target", "last_known_tvt"] + AUG50)
    print("[TRAIN-AUG] ★見つからず → train-aug 無しで継続(online のみ)。aug_lat_si0_ns1_mk20.parquet を attach 推奨")
''')


# ======================= new cell: test-online-aug =======================
ONLINE = code(r'''# ===== test-online-aug: 各テスト井の cal zone を **水平ラテラル**で打ち切り 50特徴+target を生成 =====
import shutil
TMP_AUG = os.path.join(os.getcwd(), "_tmp_online_aug")
MIN_KNOWN_AUG = 20

def _cal_idx(hw):
    return np.where(hw["TVT_input"].notna().values)[0]

def _lateral_k(hw, cal, n_cal):
    """build_aug_feats.lateral_split_ks(n_splits=1) と同一: incl>=85 の水平ラテラル内の打ち切り位置。"""
    if n_cal < MIN_KNOWN_AUG + 5:
        return None
    incl = incl_deg(hw).values                       # CELL_ENGINE 定義(~0°=垂直, ~90°=水平)
    hor = incl >= 85.0
    il = int(np.argmax(hor)) if hor.any() else n_cal
    lat_start = int(np.searchsorted(cal, il)); lat_len = n_cal - lat_start
    if lat_len < 40:
        return None
    lo = max(MIN_KNOWN_AUG, lat_start + max(20, lat_len // 3)); hi = n_cal - 2
    return int(lo) if lo <= hi else None

t0 = time.time()
shutil.rmtree(TMP_AUG, ignore_errors=True); os.makedirs(TMP_AUG, exist_ok=True)
trunc = {}; hp_list = []
for p in test_paths:
    wid = p.name.split("__")[0]; twp = p.parent / f"{wid}__typewell.csv"
    if not twp.exists():
        continue
    hw = pd.read_csv(p); cal = _cal_idx(hw); n_cal = len(cal); k = _lateral_k(hw, cal, n_cal)
    if k is None:
        continue
    orig_ti = hw["TVT_input"].copy(); hw_t = hw.copy()
    hw_t.loc[hw_t.index.isin(cal[k:]), "TVT_input"] = np.nan     # 偽PS を lateral 内 k に
    hw_t["TVT"] = orig_ti                                        # build_well is_train=True の target(cal-tail=既知TVT_input)
    hp = os.path.join(TMP_AUG, f"{wid}__horizontal_well.csv"); hw_t.to_csv(hp, index=False)
    tp = os.path.join(TMP_AUG, f"{wid}__typewell.csv")
    if not os.path.exists(tp):
        shutil.copy(str(twp), tp)                                   # copy(symlink は相対 target で壊れるため)
    hp_list.append(Path(hp)); trunc[wid] = (hw_t, n_cal, k)
print(f"[ONLINE] {len(trunc)}/{len(test_paths)} test 井で lateral aug を生成 ...")

if trunc:
    # PAR(build_well is_train=True → target 込み。test wid は train 雲に無いので self 除外は no-op=正しい)
    par = []
    for wid in trunc:
        r = build_well(os.path.join(TMP_AUG, f"{wid}__horizontal_well.csv"),
                       os.path.join(TMP_AUG, f"{wid}__typewell.csv"), True)
        if r is not None:
            par.append(r)
    par = pd.concat(par, ignore_index=True)
    par = par[[c for c in (["well", "id", "last_known_tvt", "target"] + PAR) if c in par.columns]]
    # e70(query=打切り test 井, cloud=train)
    q = load_wells_e70(hp_list, is_train=False)
    oe70 = build_e70(q, cloud) if q else pd.DataFrame(columns=["id"] + E70C)
    oe70 = oe70[["id"] + [c for c in E70C if c in oe70.columns]]
    # NEW(exp160 PF base/combined + exp117 UK)per well
    orows = []
    for wi, wid in enumerate(trunc):
        hw_t, n_cal, k = trunc[wid]
        try:
            tw = pd.read_csv(os.path.join(TMP_AUG, f"{wid}__typewell.csv"))
        except Exception:
            continue
        S = prep_well(hw_t, tw)
        if S is None:
            continue
        ev = S["ev_index"]; last = float(S["last_tvt"])
        pb, lb = run_store(S, "base", n_seeds=N_SEEDS, init_spread=SPREAD); seedstd = pb.std(axis=0)
        bs = build_setup(hw_t)
        pc, lc = run_store(S, "combined", n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
        pf_comb = combine(pc, lc, SCALE) - last
        uk = np.full(len(ev), np.nan)
        try:
            u = uk_eval(hw_t, tw, wid, ev, REF, CLOUD, GPROF)
            if u is not None:
                uk = np.asarray(u, float) - last
        except Exception:
            pass
        for j, ridx in enumerate(ev):
            orows.append({"id": f"{wid}_{int(ridx)}", "uk117_d": uk[j],
                          "pf_combined_d": pf_comb[j], "pf_seedstd": seedstd[j]})
        if (wi + 1) % 20 == 0:
            print(f"  online-aug {wi+1}/{len(trunc)} 井  {time.time()-t0:.0f}s")
    onew = pd.DataFrame(orows)
    online_df = par.merge(oe70, on="id", how="left").merge(onew, on="id", how="left")
    # cal-tail 抽出: rowidx in [k, n_cal)(= 打ち切った lateral の末尾のみ、隠しゾーンは捨てる)
    ridx = online_df["id"].str.split("_").str[1].astype(int).values
    widv = online_df["id"].str.slice(0, 8).values
    lo = np.array([trunc[w][2] for w in widv]); hi = np.array([trunc[w][1] for w in widv])
    online_df = online_df[(ridx >= lo) & (ridx < hi)].reset_index(drop=True)
    # 欠損は train 中央値で(base/test と同じ扱い)
    for c in NEW + E70C:
        if c in online_df.columns:
            online_df[c] = online_df[c].fillna(float(train_df[c].median()))
    online_df = online_df[online_df["target"].notna()].reset_index(drop=True)
    _miss = [c for c in AUG50 if c not in online_df.columns]
    assert not _miss, f"online_df missing cols: {_miss}"
    print(f"[ONLINE] rows={len(online_df):,}  wells={online_df['well'].nunique()}  "
          f"|target| mean={online_df['target'].abs().mean():.2f} (水平=~5期待, 実eval~11)  ({time.time()-t0:.0f}s)")
else:
    online_df = pd.DataFrame(columns=["well", "target", "last_known_tvt"] + AUG50)
    print("[ONLINE] lateral 打ち切り可能な test 井なし → online-aug 無し(=+aug のみ)")
shutil.rmtree(TMP_AUG, ignore_errors=True)
''')


# ======================= new cell: HGB fit on base + train-aug + online-aug =======================
HGB = code(r'''# ===== 単一HGB を (base + train-aug + test-online-aug) 全プールで学習 =====
ES_STEP, ES_PATIENCE, ES_MAXCAP = 50, 3, 1500
t0 = time.time()

def _pool(df):
    if len(df) == 0:
        return (np.empty((0, len(AUG50)), np.float32), np.empty(0, np.float64), np.empty(0, "<U16"))
    return (df[AUG50].to_numpy(np.float32), df["target"].to_numpy(np.float64), df["well"].to_numpy().astype(str))

Xb, yb, wb = _pool(train_df)          # base(773 実eval)
Xa, ya, wa = _pool(train_aug_df)      # train-aug(lateral)
Xo, yo, wo = _pool(online_df)         # test-online-aug(lateral)
print(f"[POOL] base={len(yb):,}  train-aug={len(ya):,}  online-aug={len(yo):,}  total={len(yb)+len(ya)+len(yo):,}")

# 早停止 holdout = base 井の 10%(base rows のみ、CV と同一)。es 井の aug も fit から除外して holdout をクリーンに
rng = np.random.default_rng(0)
uw = np.unique(wb); es_wells = np.array(list(rng.choice(uw, max(1, len(uw) // 10), replace=False)))
es_b = np.isin(wb, es_wells)
fb = ~es_b
fa = ~np.isin(wa, es_wells) if len(wa) else np.zeros(0, bool)
parts_X = [Xb[fb]] + ([Xa[fa]] if len(wa) else []) + ([Xo] if len(yo) else [])
parts_y = [yb[fb]] + ([ya[fa]] if len(wa) else []) + ([yo] if len(yo) else [])
Xf = np.vstack(parts_X); yf = np.concatenate(parts_y)
Xe, ye = Xb[es_b], yb[es_b]

m = HistGradientBoostingRegressor(warm_start=True, max_iter=ES_STEP, early_stopping=False, **HGB_KW)
best_rmse, best_it, bad, it = np.inf, ES_STEP, 0, ES_STEP
while it <= ES_MAXCAP:
    m.max_iter = it; m.fit(Xf, yf)
    r = float(np.sqrt(np.mean((m.predict(Xe) - ye) ** 2)))
    if r < best_rmse - 1e-4:
        best_rmse, best_it, bad = r, it, 0
    else:
        bad += 1
        if bad >= ES_PATIENCE:
            break
    it += ES_STEP
print(f"[FIT] best_iter={best_it}  base-holdout raw-delta RMSE={best_rmse:.4f}  (RUN2 CV: +aug+online=8.4192)")

# 最終モデル = 全プール(base+train-aug+online-aug)で best_it 再fit
Xall = np.vstack([Xb] + ([Xa] if len(wa) else []) + ([Xo] if len(yo) else []))
yall = np.concatenate([yb] + ([ya] if len(wa) else []) + ([yo] if len(yo) else []))
model = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xall, yall)
print(f"[FIT] refit on full pool n={len(yall):,} (n_iter={model.n_iter_})  ({time.time()-t0:.0f}s)")
''')


HDR = lambda t: md("---\n## " + t)

cells = [INTRO,
         code(ENV),
         HDR("Cell · build_well(公開NB dual-pipeline cell10)"), code(CELL10),
         HDR("Cell · e70_infer"), code(E70SRC),
         HDR("Cell · exp160/exp166 PF エンジン(numba_grid)"), code(ENGINE),
         HDR("Cell · exp117 offset-UK(augment_k4_a1)"), code(UK_CELL),
         HDR("Cell · config + apply_pp + base train 特徴ロード"), code(CFG_BASE),
         HDR("Cell · train-aug(lateral)parquet ロード"), LOAD_AUG,
         HDR("Cell · TEST 実eval 特徴(予測用)= build_well + e70 + per-well{uk117_d,pf_combined_d,pf_seedstd}"), code(TEST_FE),
         HDR("Cell · TEST online-aug 特徴(追加学習用, 水平ラテラル打切り)"), ONLINE,
         HDR("Cell · 単一HGB を base+train-aug+online-aug で学習"), HGB,
         HDR("Cell · 予測 → apply_pp → submission.csv"), code(PREDICT)]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "accelerator": "none"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells))

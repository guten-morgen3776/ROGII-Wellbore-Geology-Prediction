"""
exp229 案1-A — クロップ再アンカー整合修正の honest CV(exp207 raw との clean A/B)。

土台は exp207 `train_ema.py` を **そのまま import**(損失=RMSE / seed=49+1000f / fold /
100ep / batch8 / lmax2560 / lr1e-3 / decay0.999 / EMA harness すべて exp207 と同一)。
**唯一の差 = `WARPDataset` を `ReanchorWARPDataset` に差し替える**(=クロップ時に level 系
2ch をアンカー基準へ再相対化)。推論経路 `predict_well` は Dataset を使わない(=s=0 相当)ので
**bit 恒等** → 単一差分 A/B が厳密に成立する。

modes:
  verify … ①MODE=off で exp204 原版と bit 一致(RNG stream/正規化のパリティ)
           ②train=False(推論相当)で MODE=both でも bit 恒等
           ③再アンカーの数式(z_rel/ruler)が定義どおり
           ④汚染量(|true[s-1]-last_tvt|)と ⑤再アンカー後の range OOD リスクを実測
           ⑥flat persistence = 15.9099(集計健全性)
  smoke  … fold0 を 2ep 回して配線確認
  full   … 5-fold 100ep → oof_reanchor_{raw,ema}.npz → exp216 analyze(standalone/corr_PF/blend Δ/帯別)
           + exp228 分解(offset/shape, warp_amt 傾き 0.27, worst10% bias −5.27)
  dropin … ★決定軸: 本線6アーム(exp226)の deploy 重み固定で warp だけ差替([[exp229 idea5]] の教訓)

  ../../../exp008/.venv/bin/python run_idea1.py --mode verify
  ../../../exp008/.venv/bin/python run_idea1.py --mode full --reanchor both
"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
EXP204 = ROOT / "EXP" / "exp204"
EXP207 = ROOT / "EXP" / "exp207"
EXP216 = ROOT / "EXP" / "exp216"
EXP228 = ROOT / "EXP" / "exp228"
CACHE = EXP204 / "gr_features_cache.pkl"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP207))
sys.path.insert(0, str(EXP216))
sys.path.insert(0, str(EXP204))

import train_ema as te                                  # exp207 学習コード(=同一枠組み)
import run216                                            # analyze ハーネス(既知値 bit 再現済)
from train_warp import WARPDataset as OrigWARPDataset, compute_norm, pooled_rmse  # exp204 原版
from reanchor import ReanchorWARPDataset, set_mode, Z_REL, TW_TVT_REL

te.HERE = HERE      # ★重み保存先を idea1 に振り替え(exp207 非汚染)

L_MAX = 2560


def make_args(epochs=100, lr=1e-3, decay=0.999, patience=10):
    """exp207 が 11.3089 を出した設定と同一(exp228 run228.make_args と一致)。"""
    return SimpleNamespace(lr=lr, epochs=epochs, batch=8, lmax=L_MAX,
                           decay=decay, patience=patience, no_typewell=False)


# ══════════════════════════════════════════════════════════════════════════════
#  verify
# ══════════════════════════════════════════════════════════════════════════════
def verify():
    wells = joblib.load(CACHE)
    tr = [w for w in wells if w["fold"] != 0]
    norm = compute_norm(tr)
    n_eval = sum(w["n_eval"] for w in wells)
    ok = []

    print(f"[verify] wells={len(wells)} in_ch={wells[0]['features'].shape[1]} "
          f"tw_T={wells[0]['tw_tokens'].shape[0]} eval_pts={n_eval:,}\n")

    # ---- ⑥ 集計健全性: flat persistence == 15.9099 ----------------------------
    flat = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    ok.append(("⑥ flat persistence = 15.9099", abs(flat - 15.9099) < 0.01, f"{flat:.4f}"))

    # ---- ① MODE=off が exp204 原版と bit 一致(RNG stream・正規化のパリティ)-------
    set_mode("off")
    ds_o = OrigWARPDataset(tr, norm, L_max=L_MAX, train=True)
    ds_r = ReanchorWARPDataset(tr, norm, L_max=L_MAX, train=True)
    maxd = 0.0
    for i in range(len(tr)):
        np.random.seed(1000 + i); a = ds_o[i]
        np.random.seed(1000 + i); b = ds_r[i]
        for x, y in zip(a, b):
            assert x.shape == y.shape, f"shape mismatch well{i}"
            maxd = max(maxd, float((x - y).abs().max()))
    ok.append(("① MODE=off ≡ exp204 原版(全773井, bit一致)", maxd == 0.0, f"maxΔ={maxd:g}"))

    # ---- ② 推論経路(train=False)は MODE=both でも bit 恒等 --------------------
    set_mode("both")
    ds_o_inf = OrigWARPDataset(wells, norm, L_max=L_MAX, train=False)
    ds_r_inf = ReanchorWARPDataset(wells, norm, L_max=L_MAX, train=False)
    maxd_inf = 0.0
    for i in range(len(wells)):
        for x, y in zip(ds_o_inf[i], ds_r_inf[i]):
            maxd_inf = max(maxd_inf, float((x - y).abs().max()))
    ok.append(("② 推論(s=0)は MODE=both でも bit 恒等", maxd_inf == 0.0, f"maxΔ={maxd_inf:g}"))

    # ---- ③ 再アンカーの数式が定義どおり ---------------------------------------
    rng = np.random.RandomState(7)
    errs_z, errs_t, n_chk = [], [], 0
    for w in wells:
        nh = w["n_eval"]
        if nh <= L_MAX:
            continue
        s = int(rng.randint(1, nh - L_MAX + 1)); e = s + L_MAX     # s>=1 を強制
        true = w["target_tvt"]; last = w["last_tvt"]; anchor = float(true[s - 1])
        f0 = w["features"]; t0 = w["tw_tokens"]
        # 期待値: z_rel_re[k] = z_rel[s+k] - z_rel[s-1] = Z[s+k] - Z[s-1]
        exp_z = f0[s:e, Z_REL] - f0[s - 1, Z_REL]
        exp_t = t0[:, TW_TVT_REL] - np.float32(anchor - last)      # = tgrid - true[s-1]
        # 実際に Dataset が返す値(正規化を逆算して生に戻す)
        set_mode("both")
        dsx = ReanchorWARPDataset([w], norm, L_max=L_MAX, train=True)
        np.random.seed(0)
        # 決め打ちの s を再現するため、randint をスタブ
        _orig_ri = np.random.randint
        np.random.randint = lambda lo, hi=None, **kw: s
        try:
            fa, ta, tg = dsx[0]
        finally:
            np.random.randint = _orig_ri
        got_z = fa.numpy()[:, Z_REL] * norm["fstd"][Z_REL] + norm["fmean"][Z_REL]
        got_t = ta.numpy()[:, TW_TVT_REL] * norm["tstd"][TW_TVT_REL] + norm["tmean"][TW_TVT_REL]
        errs_z.append(float(np.abs(got_z - exp_z).max()))
        errs_t.append(float(np.abs(got_t - exp_t).max()))
        # target の 0点 == anchor(原版と不変)
        assert abs(float(tg[0]) - (float(true[s]) - anchor)) < 1e-3
        n_chk += 1
        if n_chk >= 40:
            break
    ok.append(("③ z_rel 再アンカー = Z[i]-Z[s-1]", max(errs_z) < 2e-2, f"maxΔ={max(errs_z):.2e} (40井)"))
    ok.append(("③ ruler 再アンカー = tgrid-TVT[s-1]", max(errs_t) < 2e-2, f"maxΔ={max(errs_t):.2e} (40井)"))

    # ---- ④ 汚染量: |true[s-1] - last_tvt| = ruler 0点のズレ ---------------------
    rng = np.random.RandomState(229)
    off_t, off_z, n_crop = [], [], 0
    for w in wells:
        nh = w["n_eval"]
        if nh <= L_MAX:
            continue
        n_crop += 1
        for _ in range(20):                                        # 井あたり 20 draw
            s = int(rng.randint(0, nh - L_MAX + 1))
            if s == 0:
                continue
            off_t.append(abs(float(w["target_tvt"][s - 1]) - w["last_tvt"]))
            off_z.append(abs(float(w["features"][s - 1, Z_REL])))
    off_t = np.array(off_t); off_z = np.array(off_z)
    p_s0 = float(np.mean([1.0 / (w["n_eval"] - L_MAX + 1) for w in wells if w["n_eval"] > L_MAX]))
    print(f"── ④ クロップ汚染の実測 ───────────────────────────────────")
    print(f"  クロップされる井 : {n_crop}/{len(wells)} ({100*n_crop/len(wells):.1f}%)  "
          f"| eval点の {100*sum(w['n_eval'] for w in wells if w['n_eval']>L_MAX)/n_eval:.1f}%")
    print(f"  s=0(実PSアンカー)が引かれる確率 ≈ {100*p_s0:.3f}%  → 学習は実質ほぼ全部 擬似アンカー")
    print(f"  ruler 0点のズレ |true[s-1]-last_tvt| : 中央 {np.median(off_t):.2f}ft / "
          f"p90 {np.percentile(off_t,90):.2f} / max {off_t.max():.2f}ft  (>5ft が {100*(off_t>5).mean():.1f}%)")
    print(f"  z_rel 0点のズレ |Z[s-1]-last_Z|      : 中央 {np.median(off_z):.2f}ft / "
          f"p90 {np.percentile(off_z,90):.2f} / max {off_z.max():.2f}ft")

    # ---- ⑤ 再アンカー後の range OOD リスク(自分で挙げた反対リスクの定量)---------
    tr_z, inf_z = [], []
    rng = np.random.RandomState(31)
    for w in wells:
        nh = w["n_eval"]; f0 = w["features"]
        inf_z.append(np.abs(f0[:, Z_REL]).max())                   # 推論(s=0, 全長)
        if nh > L_MAX:
            s = int(rng.randint(1, nh - L_MAX + 1))
            tr_z.append(np.abs(f0[s:s + L_MAX, Z_REL] - f0[s - 1, Z_REL]).max())
        else:
            tr_z.append(np.abs(f0[:, Z_REL]).max())
    tr_z = np.array(tr_z); inf_z = np.array(inf_z)
    print(f"\n── ⑤ 再アンカー後の range OOD(自己申告リスク)───────────────")
    print(f"  |z_rel| 最大値の井別分布   学習(再アンカー・crop内): 中央 {np.median(tr_z):.1f} / "
          f"p90 {np.percentile(tr_z,90):.1f} / max {tr_z.max():.1f} ft")
    print(f"                            推論(PS基準・全長)     : 中央 {np.median(inf_z):.1f} / "
          f"p90 {np.percentile(inf_z,90):.1f} / max {inf_z.max():.1f} ft")
    print(f"  → p90 比 = {np.percentile(inf_z,90)/max(np.percentile(tr_z,90),1e-9):.2f}x "
          f"(>2x なら遠方で外挿。ReLU 網は区分線形なので TVT=EGFDL−Z 恒等式(exp116)上は整合外挿の公算)")

    # ---- 物理チェック: 再アンカー z_rel は target delta の −1 係数パートナー ------
    #  exp116: ΔTVT = ΔEGFDL − ΔZ → delta(i) = −(Z[i]−Z[s-1]) + (EGFDL[i]−EGFDL[s-1])
    rho_re, rho_ps = [], []
    rng = np.random.RandomState(11)
    for w in wells:
        nh = w["n_eval"]
        if nh <= L_MAX:
            continue
        s = int(rng.randint(1, nh - L_MAX + 1)); e = s + L_MAX
        true = w["target_tvt"]; anchor = float(true[s - 1])
        d = true[s:e] - anchor
        z_ps = w["features"][s:e, Z_REL]
        z_re = z_ps - w["features"][s - 1, Z_REL]
        if d.std() < 1e-6:
            continue
        if z_re.std() > 1e-6:
            rho_re.append(float(np.corrcoef(d, -z_re)[0, 1]))
        if z_ps.std() > 1e-6:
            rho_ps.append(float(np.corrcoef(d, -z_ps)[0, 1]))
    print(f"\n── 物理チェック(exp116 恒等式 ΔTVT = ΔEGFDL − ΔZ)──────────")
    print(f"  corr(delta, −z_rel) 井別平均  再アンカー後 = {np.mean(rho_re):+.4f}   "
          f"PS基準のまま = {np.mean(rho_ps):+.4f}")
    print(f"  (相関そのものは井内の形なので大差なくてよい。効くのは cross-attn の 0点整合の方)")

    print("\n" + "=" * 74)
    allok = True
    for name, good, det in ok:
        print(f"  {'✅' if good else '❌'} {name:44s} {det}")
        allok &= good
    print("=" * 74)
    print("★ 全ゲート通過 → full を回してよい" if allok else "❌ ゲート失敗 → full を回さないこと")
    json.dump(dict(gates=[[n, bool(g), d] for n, g, d in ok],
                   contamination=dict(n_crop=n_crop, p_s0=p_s0,
                                      ruler_off_med=float(np.median(off_t)),
                                      ruler_off_p90=float(np.percentile(off_t, 90)),
                                      ruler_off_max=float(off_t.max()),
                                      ruler_off_gt5_pct=float(100 * (off_t > 5).mean()),
                                      zrel_off_med=float(np.median(off_z)),
                                      zrel_off_p90=float(np.percentile(off_z, 90))),
                   ood=dict(train_p90=float(np.percentile(tr_z, 90)), infer_p90=float(np.percentile(inf_z, 90)),
                            ratio=float(np.percentile(inf_z, 90) / np.percentile(tr_z, 90)))),
              open(HERE / "verify.json", "w"), indent=2, ensure_ascii=False)
    return allok


# ══════════════════════════════════════════════════════════════════════════════
#  train
# ══════════════════════════════════════════════════════════════════════════════
def _patch(mode):
    set_mode(mode)
    te.WARPDataset = ReanchorWARPDataset          # ★唯一の差分(train_fold の module global を差替)
    print(f"[patch] train_ema.WARPDataset ← ReanchorWARPDataset(MODE={mode})", flush=True)


def smoke(mode):
    wells = joblib.load(CACHE)
    _patch(mode)
    t0 = time.time()
    oe, orw, best, best_raw, flat = te.train_fold(0, wells, make_args(epochs=2))
    n_val = len([w for w in wells if w["fold"] == 0])
    print(f"[smoke] 2ep OK: best_raw={best_raw:.3f} best_ema={best:.3f} flat={flat:.3f} "
          f"oof_wells={len(orw)}(==val {n_val}) in {time.time()-t0:.0f}s")


def full(mode, epochs=100):
    wells = joblib.load(CACHE)
    _patch(mode)
    tag = f"reanchor_{mode}"
    print(f"[exp229 idea1 full] {len(wells)} wells | device={te.DEVICE} | epochs={epochs} "
          f"| MODE={mode} | 他は exp207 と完全同一", flush=True)
    wid_order = [w["wid"] for w in wells]
    oof_raw, oof_ema, info = {}, {}, {}
    t0 = time.time()
    for f in range(5):
        oe, orw, best, best_raw, flat = te.train_fold(f, wells, make_args(epochs=epochs))
        oof_ema.update(oe); oof_raw.update(orw)
        info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[idea1] fold{f} best_raw={best_raw:.4f} best_ema={best:.4f} flat={flat:.4f} "
              f"Δflat={best_raw-flat:+.4f} ({(time.time()-t0)/60:.1f}min cum)", flush=True)
    true = np.concatenate([w["target_tvt"] for w in wells])
    n = np.array([w["n_eval"] for w in wells])
    for t, oof in (("raw", oof_raw), ("ema", oof_ema)):
        pred = np.concatenate([oof[w] for w in wid_order])
        np.savez_compressed(HERE / f"oof_{tag}_{t}.npz",
                            wid=np.array(wid_order), pred=pred, true=true, n=n)
    json.dump(info, open(HERE / f"info_{tag}.json", "w"), indent=2)
    print(f"[idea1] full done in {(time.time()-t0)/60:.1f}min", flush=True)
    analyze(mode)


# ══════════════════════════════════════════════════════════════════════════════
#  analyze
# ══════════════════════════════════════════════════════════════════════════════
def analyze(mode):
    tag = f"reanchor_{mode}"
    print("\n" + "=" * 74)
    for t in ("raw", "ema"):
        p = HERE / f"oof_{tag}_{t}.npz"
        if p.exists():
            run216.analyze(p, tag=f"{tag}_{t}", out_dir=HERE, make_figs=True)

    # exp228 の offset/shape 分解 & under-warp 傾き(kill 指標: 傾き 0.27 / worst10% bias −5.27)
    raw = HERE / f"oof_{tag}_raw.npz"
    if raw.exists():
        sys.path.insert(0, str(EXP228))
        import analyze_raw_warp as ARW
        ARW.OOF = raw
        ARW.HERE = HERE
        print("\n" + "=" * 74)
        print(f"[exp228 分解] {tag}_raw に対して offset/shape・under-warp 傾きを再測定")
        ARW.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "smoke", "full", "analyze"], default="verify")
    ap.add_argument("--reanchor", choices=["both", "zrel", "ruler", "off"], default="both")
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    if a.mode == "verify":
        sys.exit(0 if verify() else 1)
    elif a.mode == "smoke":
        smoke(a.reanchor)
    elif a.mode == "full":
        full(a.reanchor, a.epochs)
    else:
        analyze(a.reanchor)


if __name__ == "__main__":
    main()

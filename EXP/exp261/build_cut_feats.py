"""exp261: 打ち切り井の WARP 15ch 特徴を生成する。

★ビルダの選択(重要): exp204/build_gr_features.py の `build_one(wid)` は **井IDしか受け取らず**、
  ハードコードされた input/train から CSV を読み、真値 TVT 列を要求する → 打ち切り井には使えない。
  正しいのは **exp207/deploy_warp.py の `build_gr_features_one(hw, tw)`** で、DataFrame を直接受け取り
  PS 依存量を「最後の非NaN TVT_input」から再導出するので打ち切りに対して安全。
  base が exp207 raw なのでアームとの整合も取れる。
  ★G0 ゲート: 元の 773 井でこのビルダが exp204 キャッシュと **bit 一致**することを先に実証する。

生成物: gr_features_cut.pkl  — exp204 キャッシュと同じスキーマ
        (features(n,15) / tw_tokens(192,2) / target_tvt / target_delta / target_dtvt /
         last_tvt / n_eval / wid / fold) + parent_wid

★注意: PF/HMM は一切不要。WARP の 15ch には PF 系チャネルが無い(exp204 docstring:
  「PF/地層/likpf/beam/dtw は一切使わない」)。exp260 の cache_pf_cut.npz 等を混ぜないこと。
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP207 = os.path.join(ROOT, "EXP", "exp207")
EXP204 = os.path.join(ROOT, "EXP", "exp204")
EXP160 = os.path.join(ROOT, "EXP", "exp160")
for p in (EXP207, EXP160, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import deploy_warp as DW  # noqa: E402
import pf_common  # noqa: E402

CACHE204 = os.path.join(EXP204, "gr_features_cache.pkl")


def targets_from(hw, ev_mask, last_tvt):
    """exp204 build_gr_features.py:102-109 と **bit 一致**するターゲット3種。

    ★キャスト順序が効く(G0 ゲートが検出した実害): 本家は `ev["TVT"].to_numpy(np.float32)` で
      **先に float32 化してから** last_tvt を引く。float64 で引いてから落とすと、
      TVT≈11700ft では float32 分解能 ~0.001 がそのまま差になり max|Δ|≈5e-4 が出る。
      dtvt も `dtvt[0]=true32[0]-last_tvt; dtvt[1:]=np.diff(true32)` の順序を守ること。
    """
    true32 = hw["TVT"].to_numpy(np.float32)[ev_mask]
    nh = len(true32)
    dtvt = np.empty(nh, np.float32)
    dtvt[0] = true32[0] - last_tvt
    dtvt[1:] = np.diff(true32)
    return true32, (true32 - last_tvt).astype(np.float32), dtvt


def build_from_frames(wid, hw, tw, fold, parent_wid=None):
    r = DW.build_gr_features_one(hw, tw)
    if r is None:
        return None
    feats = r["features"] if isinstance(r, dict) else r[0]
    tw_tok = r["tw_tokens"] if isinstance(r, dict) else r[1]
    ev = hw["TVT_input"].isna().to_numpy()
    kn = hw[hw["TVT_input"].notna()]
    if len(kn) < 10 or ev.sum() == 0 or "TVT" not in hw.columns:
        return None
    last_tvt = float(kn["TVT_input"].iloc[-1])
    t_tvt, t_del, t_dtvt = targets_from(hw, ev, last_tvt)
    assert len(t_tvt) == feats.shape[0], f"{wid}: target {len(t_tvt)} vs feat {feats.shape[0]}"
    return dict(wid=wid, parent_wid=parent_wid or wid, fold=int(fold),
                features=feats.astype(np.float32), tw_tokens=tw_tok.astype(np.float32),
                target_tvt=t_tvt, target_delta=t_del, target_dtvt=t_dtvt,
                last_tvt=last_tvt, n_eval=int(ev.sum()))


# ------------------------------------------------------------------ G0 ゲート
def gate_g0(base, cache, n=None):
    """★元の井でビルダが exp204 キャッシュと bit 一致するか。tol は厳密に 0。
    これが通らなければ「aug の効果」と「ビルダ差」を区別できない。"""
    items = cache if n is None else cache[:n]
    bad = []
    for w in items:
        hw, tw = pf_common.load_well(w["wid"], base)
        r = build_from_frames(w["wid"], hw, tw, w["fold"])
        if r is None:
            bad.append((w["wid"], "None")); continue
        for k in ("features", "tw_tokens", "target_tvt", "target_delta", "target_dtvt"):
            if not np.array_equal(r[k], w[k]):
                d = float(np.max(np.abs(r[k].astype(float) - np.asarray(w[k], float))))
                bad.append((w["wid"], f"{k} max|Δ|={d}")); break
        else:
            if r["last_tvt"] != w["last_tvt"] or r["n_eval"] != w["n_eval"]:
                bad.append((w["wid"], "scalar"))
    print(f"[G0] ビルダ bit 一致: {len(items)-len(bad)}/{len(items)} 井 "
          f"{'✅' if not bad else '*** ' + str(bad[:3])}")
    assert not bad, f"G0 不通過: {bad[:5]}"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="A")
    ap.add_argument("--g0", type=int, default=0, help="0=全773井でG0, N>0 で先頭N井のみ")
    ap.add_argument("--n-splits", dest="n_splits", type=int, default=1)
    a = ap.parse_args()

    base = pf_common.train_dir()
    cache = joblib.load(CACHE204)
    fold_by_wid = {w["wid"]: int(w["fold"]) for w in cache}
    print(f"exp204 cache: {len(cache)} 井")

    # ---- G0: 元の井で bit 一致を実証してから打ち切りに進む -------------------
    gate_g0(base, cache, n=(a.g0 or None))

    suffix = f"_n{a.n_splits}" if a.n_splits > 1 else ""
    z = np.load(os.path.join(HERE, f"cuts_{a.rule}{suffix}.npz"), allow_pickle=True)
    if a.n_splits > 1:
        # multi-cut: cid = f"{wid}#c{j}"、親は wids 列
        items = [(str(c), str(w), int(r)) for c, w, r in zip(z["cid"], z["wids"], z["cut_row"])]
    else:
        items = [(str(w), str(w), int(r)) for w, r in zip(z["wids"], z["cut_row"])]
    print(f"cuts_{a.rule}{suffix}: {len(items)} カット / {len({p for _,p,_ in items})} 井")

    out, skipped = [], []
    for i, (cid, wid, cut_row) in enumerate(sorted(items)):
        if wid not in fold_by_wid:
            skipped.append((cid, "fold なし")); continue
        hw, tw = pf_common.load_well(wid, base)
        hw_t = hw.copy()
        hw_t.loc[hw_t.index >= cut_row, "TVT_input"] = np.nan
        # ★deploy ビルダの前提: 0始まり RangeIndex かつ TVT_input の NaN が末尾で連続
        assert hw_t.index[0] == 0 and hw_t.index[-1] == len(hw_t) - 1, f"{wid}: index"
        nan = hw_t["TVT_input"].isna().to_numpy()
        assert nan[cut_row:].all() and not nan[:cut_row].any(), f"{wid}: NaN 不連続"
        # ★id は cid(multi-cut では wid#cJ)、親は wid。fold は親から継承
        r = build_from_frames(cid, hw_t, tw, fold_by_wid[wid], parent_wid=wid)
        if r is None:
            skipped.append((cid, "build None")); continue
        out.append(r)
        if (i + 1) % 300 == 0:
            print(f"  {i+1}/{len(items)}", flush=True)

    # ---- 健全性 ----
    n_orig = {w["wid"]: w["n_eval"] for w in cache}
    grew = sum(1 for r in out if r["n_eval"] > n_orig[r["parent_wid"]])
    # ★敵対検証の指摘: multi-cut で id を suffix すると fold 参照が silently 落ちうる
    #   → 親の fold と一致することを明示的に assert する
    bad_fold = [r["wid"] for r in out if r["fold"] != fold_by_wid[r["parent_wid"]]]
    orphan = [r["wid"] for r in out if r["parent_wid"] not in n_orig]
    print(f"\n[cut feats] {len(out)} カット / {len({r['parent_wid'] for r in out})} 井 (skip {len(skipped)})")
    print(f"  合成尾が元より長い: {grew}/{len(out)}  (全件であるべき)")
    print(f"  ★fold が親と不一致: {len(bad_fold)} 件 {'✅' if not bad_fold else bad_fold[:5]}")
    print(f"  ★親が存在しない: {len(orphan)} 件 {'✅' if not orphan else orphan[:5]}")
    assert not bad_fold and not orphan and grew == len(out)
    ch = {r["features"].shape[1] for r in out}
    assert ch == {15}, f"チャネル数が 15 でない: {ch}"
    nan = sum(int(np.isnan(r["features"]).sum()) for r in out)
    print(f"  15ch 確認 ✅  NaN={nan}")

    p = os.path.join(HERE, f"gr_features_cut_{a.rule}{suffix}.pkl")
    joblib.dump(out, p, compress=3)
    print(f"wrote {p} ({os.path.getsize(p)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()

"""
exp176 (修正版) — 特徴量 = exp137 の base56 + PF診断5本 = 61ch。
full64 から UK/cross-well 3本(uk_dist_d/tvt116_dip_d/exp116_bnb=LB11.673の原因)を除去。
PF系(likpf 4 + 診断 5 = 9列)を exp160 正準PF に置換した treatment と、旧PFのままの control を両方作る。

列(full64 index → 61ch):
  keep [0..55] (exp137 base56) + [59,60,61,62,63] (PF診断5本)。drop {56,57,58}(UK系)。
  61ch内: likpf = 32-35(旧位置のまま), 診断 = 56-60(旧59-63)。

- control_cache (61ch): 上記スライスのみ = base56(旧likpf) + 旧診断(exp144 16seed)。
- treatment_cache(61ch): likpf(32-35)を exp160 delta、診断(56-60)を exp160(128seed)に上書き。
  → control と treatment は PF系9列のみ差 = クリーンな PF-swap A/B(base56の非PF列は完全同一)。

Sanity: persistence=15.9099 / base56非PF列が control≡treatment bit一致 / likpf delta corr回復。
Out: features_cache_176_ctrl.pkl, features_cache_176_pf160.pkl, feature_names_176.json
Run: EXP/exp008/.venv/bin/python EXP/exp176/build_cache176.py
"""
import json, time
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DROP = [56, 57, 58]                 # uk_dist_d, tvt116_dip_d, exp116_bnb (UK/cross-well)
KEEP = [c for c in range(64) if c not in DROP]   # 61 cols: 0..55 + 59..63
# 61ch内の位置
LIKPF_NEW = [32, 33, 34, 35]                       # likpf_s3/5/8/12_d (KEEP内で位置不変)
DIAG_NEW = {56: "disagree", 57: "width", 58: "neff", 59: "loglik", 60: "C"}  # 旧59-63 → 新56-60
LIKPF_KEY = {32: "likpf_s3", 33: "likpf_s5", 34: "likpf_s8", 35: "likpf_s12"}
EXPECT61 = {32: "likpf_s3_d", 33: "likpf_s5_d", 34: "likpf_s8_d", 35: "likpf_s12_d",
            56: "pf_disagree", 57: "pf_width", 58: "pf_neff", 59: "pf_loglik", 60: "pf_conf_C"}


def _align(src_ms, dst_ms):
    if len(src_ms) == len(dst_ms) and np.allclose(src_ms, dst_ms, atol=1e-2):
        return np.arange(len(dst_ms)), np.ones(len(dst_ms), bool)
    pos = np.clip(np.searchsorted(src_ms, dst_ms), 0, len(src_ms) - 1)
    ok = np.abs(src_ms[pos] - dst_ms) < 1.0
    return pos, ok


def main():
    t0 = time.time()
    names64 = json.load(open(ROOT / "EXP" / "exp144" / "feature_names_aug.json"))
    names61 = [names64[c] for c in KEEP]
    for idx, nm in EXPECT61.items():
        assert names61[idx] == nm, f"61ch col {idx} expected {nm}, got {names61[idx]}"
    print(f"[cache176] dropped UK系: {[names64[c] for c in DROP]}", flush=True)
    print(f"[cache176] 61ch names[56:]={names61[56:]}", flush=True)

    full = joblib.load(ROOT / "EXP" / "exp144" / "features_cache_aug.pkl")
    pf = joblib.load(HERE / "pf160_feats.pkl")

    ctrl, treat = [], []
    target_all, persist_all, tgt_stack = [], [], []
    old_lik, new_lik = {c: [] for c in LIKPF_NEW}, {c: [] for c in LIKPF_NEW}
    old_dg, new_dg = {c: [] for c in DIAG_NEW}, {c: [] for c in DIAG_NEW}
    nonpf_cols = [c for c in range(61) if c not in LIKPF_NEW and c not in DIAG_NEW]
    max_nonpf_diff = 0.0
    n_align_ok = 0

    for d in full:
        wid = d["wid"]; n = d["n_eval"]
        ms = np.asarray(d["md_since"], np.float64)
        f64 = d["features"]
        base = {k: d[k] for k in ("wid", "n_eval", "md_since", "last_tvt")}
        if "target" in d:
            base["target"] = d["target"]

        f61 = f64[:, KEEP].astype(np.float32).copy()   # control (旧PF)
        dc = dict(base); dc["features"] = f61.copy(); ctrl.append(dc)

        f61t = f61.copy()                               # treatment (exp160 PF)
        last_tvt = np.float32(d["last_tvt"])
        if wid in pf:
            p = pf[wid]; src_ms = np.asarray(p["md_since"], np.float64)
            align, ok = _align(src_ms, ms)
            if ok.all():
                n_align_ok += 1
            for c in LIKPF_NEW:
                col = np.asarray(p[LIKPF_KEY[c]], np.float32)[align] - last_tvt  # delta
                f61t[:, c] = np.where(ok, np.nan_to_num(col), f61t[:, c]).astype(np.float32)
            for c, key in DIAG_NEW.items():
                col = np.asarray(p[key], np.float32)[align]
                f61t[:, c] = np.where(ok, np.nan_to_num(col), f61t[:, c]).astype(np.float32)
        dt = dict(base); dt["features"] = f61t; treat.append(dt)

        # 検算収集
        max_nonpf_diff = max(max_nonpf_diff, float(np.max(np.abs(f61[:, nonpf_cols] - f61t[:, nonpf_cols]))))
        for c in LIKPF_NEW:
            old_lik[c].append(f61[:, c].astype(np.float64)); new_lik[c].append(f61t[:, c].astype(np.float64))
        for c in DIAG_NEW:
            old_dg[c].append(f61[:, c].astype(np.float64)); new_dg[c].append(f61t[:, c].astype(np.float64))
        if "target" in d:
            last = d["last_tvt"]
            target_all.append(d["target"] + last); persist_all.append(np.full(n, last, np.float32))
            tgt_stack.append(d["target"].astype(np.float64))

    # 非PF列は control≡treatment(base56の非likpf + 診断以外)で bit一致のはず
    print(f"[cache176] 非PF列 control vs treatment max|Δ| = {max_nonpf_diff:.3e} "
          f"({'OK(PF系9列のみ差)' if max_nonpf_diff==0.0 else 'CHANGED!'})", flush=True)
    print(f"[cache176] align_ok wells = {n_align_ok}/{len(full)}", flush=True)

    tt = np.concatenate(target_all); pe = np.concatenate(persist_all)
    pers = float(np.sqrt(np.mean((tt - pe) ** 2)))
    print(f"[cache176] persistence pooled = {pers:.4f} (expect 15.9099)", flush=True)
    assert abs(pers - 15.9099) < 1e-3

    tgt = np.concatenate(tgt_stack)
    print("[cache176] col            旧corr    新corr", flush=True)
    for c in LIKPF_NEW:
        o = np.concatenate(old_lik[c]); nn = np.concatenate(new_lik[c])
        print(f"    {names61[c]:12s}  {np.corrcoef(o,tgt)[0,1]:+.4f}  {np.corrcoef(nn,tgt)[0,1]:+.4f}", flush=True)
    for c in DIAG_NEW:
        o = np.concatenate(old_dg[c]); nn = np.concatenate(new_dg[c])
        print(f"    {names61[c]:12s}  {np.corrcoef(o,tgt)[0,1]:+.4f}  {np.corrcoef(nn,tgt)[0,1]:+.4f}", flush=True)

    joblib.dump(ctrl, HERE / "features_cache_176_ctrl.pkl")
    joblib.dump(treat, HERE / "features_cache_176_pf160.pkl")
    json.dump(names61, open(HERE / "feature_names_176.json", "w"), indent=2)
    print(f"[cache176] saved ctrl+pf160 caches (61ch) + feature_names_176.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

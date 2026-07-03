"""
exp176 (refined31版) — 正しい土台。
exp137 refined31(dImp>=0 の31特徴, 厳選版, honest CV 9.3045 / LB9.158) を土台に、
その中の likpf_s3/5/8/12 だけを exp160 正準PF(delta) に置換。診断もUK系も足さない。

- control_r31 : refined31(31ch, 旧likpf spread4.5)
- treat_r31   : refined31(31ch, likpf を exp160 spread2.0/grid/128seed に置換)
非likpf 28列は control≡treatment bit一致 → likpf 4列のみが差 = クリーンA/B。

Out: features_cache_r31_ctrl.pkl, features_cache_r31_pf160.pkl, feature_names_r31.json
Run: EXP/exp008/.venv/bin/python EXP/exp176/build_cache_r31.py
"""
import sys, json, time
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137"))
import u2net_core as U   # noqa: E402

LIKPF_SRC = {32: "likpf_s3", 33: "likpf_s5", 34: "likpf_s8", 35: "likpf_s12"}


def _align(src_ms, dst_ms):
    if len(src_ms) == len(dst_ms) and np.allclose(src_ms, dst_ms, atol=1e-2):
        return np.arange(len(dst_ms)), np.ones(len(dst_ms), bool)
    pos = np.clip(np.searchsorted(src_ms, dst_ms), 0, len(src_ms) - 1)
    ok = np.abs(src_ms[pos] - dst_ms) < 1.0
    return pos, ok


def main():
    t0 = time.time()
    imp = np.load(HERE.parent / "exp137" / "feat_importance.npy")
    keep = [i for i in range(56) if imp[i] >= 0.0]           # refined31 (31 feats)
    assert len(keep) == 31
    names31 = [U.FEATURE_NAMES[i] for i in keep]
    # likpf original col(32-35) の 31ch内位置
    likpf_pos = {c: keep.index(c) for c in LIKPF_SRC}         # {32:17,33:18,34:19,35:20}
    print(f"[r31] keep {len(keep)} feats; likpf 31ch-positions={list(likpf_pos.values())}", flush=True)
    print(f"[r31] names31={names31}", flush=True)

    wd = joblib.load(HERE.parent / "exp137" / "features_cache.pkl")
    pf = joblib.load(HERE / "pf160_feats.pkl")

    ctrl, treat = [], []
    target_all, persist_all, tgt_stack = [], [], []
    old_lik = {c: [] for c in LIKPF_SRC}; new_lik = {c: [] for c in LIKPF_SRC}
    nonlik = [p for p in range(31) if p not in likpf_pos.values()]
    max_nonlik_diff = 0.0; n_ok = 0

    for d in wd:
        wid = d["wid"]; n = d["n_eval"]; ms = np.asarray(d["md_since"], np.float64)
        f31 = d["features"][:, keep].astype(np.float32).copy()
        base = {k: d[k] for k in ("wid", "n_eval", "md_since", "last_tvt")}
        if "target" in d:
            base["target"] = d["target"]
        dc = dict(base); dc["features"] = f31.copy(); ctrl.append(dc)

        f31t = f31.copy(); last_tvt = np.float32(d["last_tvt"])
        if wid in pf:
            p = pf[wid]; align, ok = _align(np.asarray(p["md_since"], np.float64), ms)
            if ok.all():
                n_ok += 1
            for c, pos in likpf_pos.items():
                col = np.asarray(p[LIKPF_SRC[c]], np.float32)[align] - last_tvt   # delta
                f31t[:, pos] = np.where(ok, np.nan_to_num(col), f31t[:, pos]).astype(np.float32)
        dt = dict(base); dt["features"] = f31t; treat.append(dt)

        max_nonlik_diff = max(max_nonlik_diff, float(np.max(np.abs(f31[:, nonlik] - f31t[:, nonlik]))))
        for c in LIKPF_SRC:
            old_lik[c].append(f31[:, likpf_pos[c]].astype(np.float64))
            new_lik[c].append(f31t[:, likpf_pos[c]].astype(np.float64))
        if "target" in d:
            last = d["last_tvt"]; target_all.append(d["target"] + last)
            persist_all.append(np.full(n, last, np.float32)); tgt_stack.append(d["target"].astype(np.float64))

    print(f"[r31] 非likpf 27列 control vs treatment max|Δ|={max_nonlik_diff:.3e} "
          f"({'OK(likpf4列のみ差)' if max_nonlik_diff==0.0 else 'CHANGED!'})", flush=True)
    print(f"[r31] align_ok={n_ok}/{len(wd)}", flush=True)
    tt = np.concatenate(target_all); pe = np.concatenate(persist_all)
    pers = float(np.sqrt(np.mean((tt - pe) ** 2)))
    print(f"[r31] persistence={pers:.4f} (expect 15.9099)", flush=True)
    assert abs(pers - 15.9099) < 1e-3
    tgt = np.concatenate(tgt_stack)
    for c in LIKPF_SRC:
        o = np.concatenate(old_lik[c]); nn = np.concatenate(new_lik[c])
        print(f"    {U.FEATURE_NAMES[c]:12s} 旧corr={np.corrcoef(o,tgt)[0,1]:+.4f} 新corr={np.corrcoef(nn,tgt)[0,1]:+.4f}", flush=True)

    joblib.dump(ctrl, HERE / "features_cache_r31_ctrl.pkl")
    joblib.dump(treat, HERE / "features_cache_r31_pf160.pkl")
    json.dump(names31, open(HERE / "feature_names_r31.json", "w"), indent=2)
    print(f"[r31] saved r31 ctrl+pf160 (31ch) ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

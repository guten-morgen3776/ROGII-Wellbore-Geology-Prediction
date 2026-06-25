"""Build exp124_train_table.csv = per-well 3-arm CONSIST features (NB-consistent ddof=1)
+ oracle joint weights (a*,b*,c*) for {pf,uk,hgb}, and VERIFY the gate reproduces ~8.056 with it.
This table is what a submission NB's 3-arm shallow gate trains on (train==test feature defs)."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

NAMES = ["pf", "uk", "hgb"]


def feats3(s, u, h, sd):
    """NB-consistent (ddof=1) per-well 3-arm CONSIST features."""
    n = len(s)
    d = {}
    for nm, x in [("pf", s), ("uk", u), ("hgb", h)]:
        d[f"{nm}_mean"] = x.mean(); d[f"{nm}_absmean"] = np.abs(x).mean()
        d[f"{nm}_std"] = x.std(ddof=1) if n > 1 else 0.0
    for ai, aj, xi, xj in [("pf","uk",s,u), ("pf","hgb",s,h), ("uk","hgb",u,h)]:
        d[f"{ai}_{aj}_disagree"] = float(np.sqrt(np.mean((xi - xj) ** 2)))
        cov = np.mean(xi * xj) - xi.mean() * xj.mean()
        d[f"{ai}_{aj}_corr"] = float(cov / (xi.std(ddof=1) * xj.std(ddof=1) + 1e-9)) if n > 1 else 0.0
    d["seedstd_mean"] = sd.mean(); d["seedstd_max"] = sd.max(); d["seedstd_p90"] = float(np.percentile(sd, 90))
    return d

def oracle_abc(s, u, h, y, ridge=1e-3):
    X = np.c_[s, u, h]
    M = X.T @ X; M = M + ridge * (np.trace(M) / 3 + 1e-9) * np.eye(3)
    w = np.linalg.solve(M, X.T @ y)
    return np.clip(w, -0.5, 2.0)

FEAT_COLS = [f"{nm}_{k}" for nm in NAMES for k in ["mean", "absmean", "std"]] + \
            [f"{p}_disagree" for p in ["pf_uk","pf_hgb","uk_hgb"]] + \
            [f"{p}_corr" for p in ["pf_uk","pf_hgb","uk_hgb"]] + \
            ["seedstd_mean","seedstd_max","seedstd_p90"]

def build_and_verify():
    import harness as H
    a = H.load_arms()
    t = a["target"]; well = a["well"]; fold = a["fold"]; md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]
    PF, UK, HG = a["pf"], a["uk"], a["hgb"]
    uniq, first = np.unique(well, return_index=True)
    order = np.argsort(first); uniq = uniq[order]
    rank = {w: i for i, w in enumerate(uniq)}
    inv = np.fromiter((rank[w] for w in well), int, len(well))
    nW = len(uniq)
    order2 = np.argsort(inv, kind="stable")
    bnd = np.searchsorted(inv[order2], np.arange(nW + 1))

    rows = []
    for wi in range(nW):
        idx = order2[bnd[wi]:bnd[wi + 1]]
        s, u, h, y, sd = PF[idx], UK[idx], HG[idx], t[idx], ss[idx]
        f = feats3(s, u, h, sd)
        aw, bw, cw = oracle_abc(s, u, h, y)
        f.update(wid=uniq[wi], n=len(idx), a_star=aw, b_star=bw, c_star=cw, fold=int(fold[idx][0]))
        rows.append(f)
    tbl = pd.DataFrame(rows)
    tbl.to_csv("exp124_train_table.csv", index=False)
    print(f"wrote exp124_train_table.csv  ({len(tbl)} wells, {len(FEAT_COLS)} feats)")

    # ---------- VERIFY: OOF shallow gate from this table reproduces ~8.056 ----------
    GBDT_SHALLOW = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250,
                        l2_regularization=1.0, min_samples_leaf=40, random_state=0)
    LAM = 0.5
    X = tbl[FEAT_COLS].values.astype(float)
    med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med)
    A = tbl[["a_star", "b_star", "c_star"]].values; nw = tbl["n"].values; foldw = tbl["fold"].values

    def global_ls(mask_idx):
        Xa = np.c_[PF, UK, HG]
        mask = np.isin(inv, np.where(mask_idx)[0])
        Xm = Xa[mask]; ym = t[mask]
        return np.linalg.solve(Xm.T @ Xm + 1e-6 * np.eye(3), Xm.T @ ym)

    Wpred2 = np.zeros((nW, 3))
    for fo in sorted(set(foldw)):
        tr = foldw != fo; te = foldw == fo
        gg = global_ls(tr)
        for j in range(3):
            m = HistGradientBoostingRegressor(**GBDT_SHALLOW).fit(X[tr], A[tr, j], sample_weight=nw[tr])
            Wpred2[te, j] = gg[j] + LAM * (m.predict(X[te]) - gg[j])
    pred2 = (Wpred2[inv][:, 0] * PF + Wpred2[inv][:, 1] * UK + Wpred2[inv][:, 2] * HG)
    print(f"3-arm gate from TABLE (global=per-fold LS, matches combine.py): +proj = "
          f"{H.rmse(H.project(pred2, well, md, dz), t):.4f}")
    print("  (expect ~8.04-8.06 == combine.py winner; confirms ddof=1 table is NB-ready)")


if __name__ == "__main__":
    build_and_verify()

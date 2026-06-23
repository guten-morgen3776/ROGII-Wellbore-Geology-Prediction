#!/usr/bin/env python3
"""exp116: cluster wells by space (+b_full) and compare to typewell group (grp).

Feature sets:
  A: (x_mid, y_mid, z_mid)            -> "xyz"
  B: (x_mid, y_mid, z_mid, b_full)    -> "xyzb", b weight in {0.5,1,2}

Methods: KMeans (k=2..12, silhouette best), GMM (BIC best comp), Agglomerative
(ward, k=2..12 silhouette best), DBSCAN (eps from kNN distances).

Metrics vs grp: ARI, AMI. Plus silhouette of the clustering itself.
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, adjusted_mutual_info_score)
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "well_features.csv")
RNG = 0

df = pd.read_csv(SRC)
print(f"loaded {len(df)} wells, grp unique = {df['grp'].nunique()}")

grp = df["grp"].to_numpy()
n_grp = df["grp"].nunique()

# ---- build standardized feature spaces ----
xyz_raw = df[["x_mid", "y_mid", "z_mid"]].to_numpy(dtype=float)
b_raw = df[["b_full"]].to_numpy(dtype=float)

sc_xyz = StandardScaler().fit(xyz_raw)
Xxyz = sc_xyz.transform(xyz_raw)

sc_b = StandardScaler().fit(b_raw)
Bz = sc_b.transform(b_raw)  # standardized b, weight 1.0

def feat_xyzb(w):
    return np.hstack([Xxyz, Bz * w])

FEATS = {
    "xyz": Xxyz,
    "xyzb_w0.5": feat_xyzb(0.5),
    "xyzb_w1": feat_xyzb(1.0),
    "xyzb_w2": feat_xyzb(2.0),
}

rows = []  # metrics rows
assign = {"case": df["case"].to_numpy()}  # cluster-label columns to persist

def record(feature_set, method, k, labels, X):
    # silhouette needs >=2 clusters and not all-singletons
    uniq = np.unique(labels[labels >= 0]) if method == "dbscan" else np.unique(labels)
    sil = np.nan
    try:
        if method == "dbscan":
            mask = labels >= 0
            if len(np.unique(labels[mask])) >= 2 and mask.sum() > len(uniq):
                sil = silhouette_score(X[mask], labels[mask])
        else:
            if len(uniq) >= 2:
                sil = silhouette_score(X, labels)
    except Exception:
        sil = np.nan
    ari = adjusted_rand_score(grp, labels)
    ami = adjusted_mutual_info_score(grp, labels)
    n_clusters = len(uniq)
    n_noise = int((labels < 0).sum()) if method == "dbscan" else 0
    rows.append(dict(feature_set=feature_set, method=method, k=k,
                     n_clusters=n_clusters, n_noise=n_noise,
                     silhouette=sil, ari_vs_grp=ari, ami_vs_grp=ami))
    return sil, ari, ami

KRANGE = list(range(2, 13))

# track best representative columns
best = {}  # feature_set -> dict per method

for fname, X in FEATS.items():
    # ---- KMeans sweep ----
    km_results = []
    for k in KRANGE:
        labels = KMeans(n_clusters=k, n_init=10, random_state=RNG).fit_predict(X)
        sil, ari, ami = record(fname, "kmeans", k, labels, X)
        km_results.append((k, sil, ari, ami, labels))
    # best k by silhouette
    bk = max(km_results, key=lambda t: (t[1] if not np.isnan(t[1]) else -np.inf))
    best.setdefault(fname, {})["kmeans"] = dict(
        k=bk[0], silhouette=bk[1], ari=bk[2], ami=bk[3], labels=bk[4])

    # ---- GMM sweep by BIC ----
    gmm_results = []
    for k in KRANGE:
        gm = GaussianMixture(n_components=k, covariance_type="full",
                             n_init=3, random_state=RNG)
        gm.fit(X)
        labels = gm.predict(X)
        bic = gm.bic(X)
        sil, ari, ami = record(fname, "gmm", k, labels, X)
        gmm_results.append((k, bic, sil, ari, ami, labels))
    bg = min(gmm_results, key=lambda t: t[1])  # min BIC
    best[fname]["gmm"] = dict(k=bg[0], bic=bg[1], silhouette=bg[2],
                              ari=bg[3], ami=bg[4], labels=bg[5])

    # ---- Agglomerative (ward) sweep ----
    agg_results = []
    for k in KRANGE:
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        sil, ari, ami = record(fname, "agglomerative", k, labels, X)
        agg_results.append((k, sil, ari, ami, labels))
    ba = max(agg_results, key=lambda t: (t[1] if not np.isnan(t[1]) else -np.inf))
    best[fname]["agglomerative"] = dict(
        k=ba[0], silhouette=ba[1], ari=ba[2], ami=ba[3], labels=ba[4])

    # ---- DBSCAN: eps from kNN(min_samples) distances ----
    min_samples = 5
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    kdist = np.sort(nn.kneighbors(X)[0][:, -1])
    # pick eps candidates from percentiles of the kth-NN distance curve
    eps_cands = np.percentile(kdist, [50, 70, 80, 90, 95])
    for eps in eps_cands:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        record(fname, "dbscan", float(round(eps, 4)), labels, X)

metrics = pd.DataFrame(rows)
metrics.to_csv(os.path.join(HERE, "cluster_metrics.csv"), index=False)
print("\n== metrics head (sorted by ari) ==")
print(metrics.sort_values("ari_vs_grp", ascending=False).head(20).to_string(index=False))

# ---------------------------------------------------------------
# Build cluster_assignments.csv with representative columns
# ---------------------------------------------------------------
# best KMeans k for xyz and xyzb_w1 ; gmm xyzb_w1
km_xyz = best["xyz"]["kmeans"]
km_xyzb = best["xyzb_w1"]["kmeans"]
gmm_xyzb = best["xyzb_w1"]["gmm"]
agg_xyz = best["xyz"]["agglomerative"]
agg_xyzb = best["xyzb_w1"]["agglomerative"]

# Also produce a clustering at k == n_grp (54) for a fairer "recover grp" view
def fit_k(X, k, method="kmeans"):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=RNG).fit_predict(X)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)

km_xyz_k54 = fit_k(Xxyz, n_grp, "kmeans")
km_xyzb_k54 = fit_k(FEATS["xyzb_w1"], n_grp, "kmeans")
agg_xyz_k54 = fit_k(Xxyz, n_grp, "agglomerative")
agg_xyzb_k54 = fit_k(FEATS["xyzb_w1"], n_grp, "agglomerative")

assign[f"km_xyz_kBEST{km_xyz['k']}"] = km_xyz["labels"]
assign[f"km_xyzb_kBEST{km_xyzb['k']}"] = km_xyzb["labels"]
assign[f"gmm_xyzb_k{gmm_xyzb['k']}"] = gmm_xyzb["labels"]
assign[f"agg_xyz_kBEST{agg_xyz['k']}"] = agg_xyz["labels"]
assign[f"agg_xyzb_kBEST{agg_xyzb['k']}"] = agg_xyzb["labels"]
assign["km_xyz_k54"] = km_xyz_k54
assign["km_xyzb_k54"] = km_xyzb_k54
assign["agg_xyz_k54"] = agg_xyz_k54
assign["agg_xyzb_k54"] = agg_xyzb_k54
assign["grp"] = grp
assign["b_full"] = df["b_full"].to_numpy()

adf = pd.DataFrame(assign)
adf.to_csv(os.path.join(HERE, "cluster_assignments.csv"), index=False)

# ---------------------------------------------------------------
# Summary JSON for the structured output
# ---------------------------------------------------------------
# pick overall best method by ari_vs_grp among non-dbscan with >=2 clusters
m2 = metrics[metrics["method"] != "dbscan"].copy()
best_row = m2.sort_values("ari_vs_grp", ascending=False).iloc[0]

# at k=54 comparisons
ari_xyz_k54 = adjusted_rand_score(grp, km_xyz_k54)
ari_xyzb_k54 = adjusted_rand_score(grp, km_xyzb_k54)
ari_agg_xyz_k54 = adjusted_rand_score(grp, agg_xyz_k54)
ari_agg_xyzb_k54 = adjusted_rand_score(grp, agg_xyzb_k54)

summary = dict(
    n_wells=len(df),
    n_grp=int(n_grp),
    best_overall=dict(
        feature_set=best_row["feature_set"], method=best_row["method"],
        k=best_row["k"], silhouette=best_row["silhouette"],
        ari=best_row["ari_vs_grp"], ami=best_row["ami_vs_grp"]),
    best_silhouette_xyz_kmeans=best["xyz"]["kmeans"],
    best_silhouette_xyzb_kmeans=best["xyzb_w1"]["kmeans"],
    k54=dict(km_xyz=ari_xyz_k54, km_xyzb=ari_xyzb_k54,
             agg_xyz=ari_agg_xyz_k54, agg_xyzb=ari_agg_xyzb_k54),
)
# strip labels arrays from nested dicts for json
for kk in ("best_silhouette_xyz_kmeans", "best_silhouette_xyzb_kmeans"):
    summary[kk] = {x: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                   for x, v in summary[kk].items() if x != "labels"}

with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)

print("\n== summary ==")
print(json.dumps(summary, indent=2, default=float))

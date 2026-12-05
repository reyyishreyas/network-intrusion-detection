# %% [markdown]
# # 02 — K-Means Clustering
#
# **Idea:** if network traffic splits into a handful of natural groups, then
# the groups that don't look like "ordinary browsing" are intrusions. K-Means
# partitions the standardised 121-dimensional feature space into `k`
# spherical clusters of minimum variance.
#
# **Why it fits the problem:** the dataset has strong structural signatures
# (ICMP ⟺ attack, `S0` flag ⟺ attack, huge byte counts ⟺ DoS), so a
# distance-based partitioner should rediscover them without ever seeing a
# label.
#
# **Pipeline**
# 1. Standardised features from `prepare()` (notebook 01)
# 2. Choose `k` with the elbow curve + silhouette on a sample
# 3. Fit `k = 2` (the binary normal/attack question) and `k = 5`
# 4. Post-hoc *name* each cluster by its majority class — labels are used
#    **only for naming, never for fitting**
# 5. Score on train, then generalise to the held-out test split with
#    `KMeans.predict`

# %%
from __future__ import annotations

import sys
import time
from pathlib import Path

for _p in [Path.cwd(), *Path.cwd().parents]:
    if (_p / "src" / "nslkdd.py").exists():
        sys.path.insert(0, str(_p))
        break

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.nslkdd import (
    CATEGORY_NAMES,
    add_labels,
    detection_by_category,
    evaluate,
    load_split,
    map_clusters,
    prepare,
    results_table,
    save_results,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (9, 5)})
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Prepare the data

# %%
train = add_labels(load_split("train"))
test = add_labels(load_split("test"))

X_train, y_train, cat_train, scaler = prepare(train)
X_test, y_test, cat_test, _ = prepare(test, scaler=scaler)

print(f"X_train {X_train.shape} | X_test {X_test.shape}")
print(f"attack rate train={y_train.mean():.3f} test={y_test.mean():.3f}")

# %% [markdown]
# ## 2. Choosing `k`
#
# K-Means needs `k` up front, so we scan `k = 2..10`. Silhouette is `O(n²)`,
# so it is computed on a 5,000-row sample while inertia runs on all rows.

# %%
sample_idx = np.random.choice(len(X_train), size=5000, replace=False)
X_sample = X_train.iloc[sample_idx]

ks = range(2, 11)
inertia, silhouettes = [], []

t0 = time.perf_counter()
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE, max_iter=300)
    labels = km.fit_predict(X_train)
    inertia.append(km.inertia_)
    silhouettes.append(silhouette_score(X_sample, km.predict(X_sample)))
    print(f"k={k:2d}  inertia={km.inertia_:>12,.0f}  silhouette={silhouettes[-1]:.4f}")
print(f"\nscan took {time.perf_counter() - t0:.1f}s")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(ks, inertia, "o-", color="#4c72b0")
axes[0].set_xlabel("k")
axes[0].set_ylabel("inertia (within-cluster sum of squares)")
axes[0].set_title("Elbow method")
axes[0].axvline(2, ls="--", color="grey", lw=1)

axes[1].plot(ks, silhouettes, "o-", color="#c44e52")
axes[1].set_xlabel("k")
axes[1].set_ylabel("silhouette (sample of 5,000)")
axes[1].set_title("Silhouette score")
axes[1].axvline(2, ls="--", color="grey", lw=1)

plt.tight_layout()
plt.show()

# %% [markdown]
# The elbow is gentle — the data has no crisp spherical structure, which is
# expected for real network traffic. `k = 2` is the natural choice for the
# binary normal/attack question, and it also has a respectable silhouette.

# %% [markdown]
# ## 3. Fit `k = 2`

# %%
t0 = time.perf_counter()
kmeans2 = KMeans(n_clusters=2, n_init=25, random_state=RANDOM_STATE)
clusters2 = kmeans2.fit_predict(X_train)
fit_seconds = time.perf_counter() - t0
print(f"fitted in {fit_seconds:.1f}s | inertia={kmeans2.inertia_:,.0f}")

cluster_sizes = np.bincount(clusters2)
print("cluster sizes:", cluster_sizes)

# %%
pred_train, mapping = map_clusters(clusters2, y_train, n_clusters=2)
print("cluster -> class mapping:", mapping)


def anomaly_score(km, X, mapping, n_clusters):
    """Distance to the centroid of the cluster named ``normal``.

    We deliberately do **not** use distance-to-nearest-centroid: here the
    attacks are numerous and self-similar, so they form the *tightest*
    cluster and end up closest to a centroid — which makes that score
    anti-correlated with malice (AUC < 0.5).  Scoring against the benign
    centroid gives the intended semantics: "how far is this from normal?".
    """
    D = km.transform(X)
    normal_clusters = [c for c, m in mapping.items() if m == 0]
    return D[:, normal_clusters].min(axis=1) if normal_clusters else D.min(axis=1)


score_train = anomaly_score(kmeans2, X_train, mapping, 2)
res_train = evaluate(y_train, pred_train, scores=score_train,
                     name="KMeans (k=2)")
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res_train.items()})

# %%
# Cluster profiles: what does each cluster actually look like?
profile = (train.assign(cluster=clusters2)
           .groupby("cluster")[["duration", "src_bytes", "dst_bytes",
                                "count", "same_srv_rate", "serror_rate"]]
           .median())
profile["is_attack_%"] = (train.assign(cluster=clusters2)
                          .groupby("cluster")["is_attack"].mean() * 100).round(1)
profile["top_protocol"] = (train.assign(cluster=clusters2)
                           .groupby("cluster")["protocol_type"]
                           .agg(lambda s: s.value_counts().index[0]))
profile["top_flag"] = (train.assign(cluster=clusters2)
                       .groupby("cluster")["flag"]
                       .agg(lambda s: s.value_counts().index[0]))
display(profile.round(3))

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.heatmap(profile.drop(columns=["top_protocol", "top_flag"]).T,
            cmap="viridis", annot=True, fmt=".2g", ax=ax)
ax.set_title("Median feature values per K-Means cluster")
plt.tight_layout()
plt.show()

# %% [markdown]
# The two clusters separate cleanly along traffic-volume lines: one holds the
# low-byte-count / high-`serror_rate` probes, the other the high-volume floods
# and normal transfers.

# %% [markdown]
# ## 4. Visualise the partition
#
# 121 dimensions cannot be plotted, so we project to 2 PCA components purely
# for display (the clustering itself used all 121).

# %%
pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca2.fit_transform(X_train)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=train["category"],
                palette="Set2", s=6, alpha=0.35, ax=axes[0], legend="brief")
axes[0].set_title("Ground truth category")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=clusters2,
                palette="coolwarm", s=6, alpha=0.35, ax=axes[1], legend="full")
axes[1].set_title("K-Means cluster assignment")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=np.where(y_train, "attack", "normal"),
                palette=["#4c72b0", "#c44e52"], s=6, alpha=0.35,
                ax=axes[2], legend="full")
axes[2].set_title("Binary ground truth")

for ax in axes:
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]:.1%})")
    ax.legend(markerscale=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# K-Means does carve out a distinct region for attacks, but the boundary is a
# straight cut through a curved manifold — part of why recall is limited.

# %% [markdown]
# ## 5. Per-family detection

# %%
det = detection_by_category(cat_train, pred_train)
display(det)

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(data=det, x="category", y="recall", hue="category",
            palette="Set2", legend=False, ax=ax)
ax.axhline(0.5, ls="--", color="grey", lw=1)
ax.set_ylim(0, 1.05)
ax.set_title("K-Means (k=2) recall per attack family")
ax.set_xlabel("")
plt.tight_layout()
plt.show()

# %% [markdown]
# DoS is easy (it dominates the volume statistics) while R2L and U2R — which
# hide inside otherwise-normal-looking connections — are much harder.

# %% [markdown]
# ## 6. Generalisation to the test split
#
# `KMeans.predict` assigns unseen connections to their nearest centroid, so
# this is a genuine out-of-sample evaluation.

# %%
t0 = time.perf_counter()
clusters_test = kmeans2.predict(X_test)
pred_test = np.array([mapping[c] for c in clusters_test])   # reuse train naming
res_test = evaluate(y_test, pred_test,
                    scores=anomaly_score(kmeans2, X_test, mapping, 2),
                    name="KMeans (k=2)")
res_test["predict_seconds"] = time.perf_counter() - t0
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res_test.items()})

# %%
display(results_table([res_train, res_test]).round(4))
display(detection_by_category(cat_test, pred_test))

# %% [markdown]
# Test performance drops as expected — the test split contains 17 attack types
# never seen in training.

# %% [markdown]
# ## 7. Does `k = 5` help?
#
# `k = 5` lets K-Means separate DoS / Probe / normal / R2L / U2R-ish groups
# instead of forcing everything into two blobs.

# %%
kmeans5 = KMeans(n_clusters=5, n_init=25, random_state=RANDOM_STATE).fit(X_train)
pred5_train, mapping5 = map_clusters(kmeans5.labels_, y_train, n_clusters=5)
res5_train = evaluate(y_train, pred5_train,
                      scores=anomaly_score(kmeans5, X_train, mapping5, 5),
                      name="KMeans (k=5)")

clusters5_test = kmeans5.predict(X_test)
pred5_test = np.array([mapping5[c] for c in clusters5_test])
res5_test = evaluate(y_test, pred5_test,
                     scores=anomaly_score(kmeans5, X_test, mapping5, 5),
                     name="KMeans (k=5)")

print("k=5 cluster sizes:", np.bincount(kmeans5.labels_))
print("k=5 mapping:", mapping5)
display(results_table([res_train, res5_train, res_test, res5_test]).round(4))

# %%
# What did the 5 clusters actually capture?
assign = pd.DataFrame({
    "cluster": kmeans5.labels_,
    "category": train["category"],
})
ct = pd.crosstab(assign["cluster"], assign["category"]).reindex(columns=CATEGORY_NAMES)
display(ct)

fig, ax = plt.subplots(figsize=(9, 4.5))
(ct.div(ct.sum(axis=1), axis=0)).plot(kind="bar", stacked=True,
                                      colormap="Set2", ax=ax)
ax.set_title("Composition of each k=5 cluster")
ax.set_xlabel("cluster")
ax.set_ylabel("share")
ax.legend(title="family", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# The extra clusters mostly carve DoS sub-types (`smurf` vs `neptune`) out of
# one another rather than isolating the rare R2L/U2R families — those attacks
# look statistically like normal traffic in these features, which is the
# central difficulty of this dataset.

# %% [markdown]
# ## 8. Persist results for notebook 09

# %%
save_results("02_kmeans", {
    "method": "K-Means",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(len(X_train)),
    "notes": "Standardised 121 features; k=2 (k=5 also tested); "
             "clusters post-hoc named via Hungarian assignment.",
    "best_k": 2,
    "inertia_curve": dict(zip(map(str, ks), [round(v, 1) for v in inertia])),
    "silhouette_curve": dict(zip(map(str, ks),
                                 [round(v, 4) for v in silhouettes])),
    "detection_train": detection_by_category(cat_train, pred_train)
        .to_dict(orient="records"),
    "detection_test": detection_by_category(cat_test, pred_test)
        .to_dict(orient="records"),
    "results": [
        {**res_train, "split": "train"},
        {**res_test, "split": "test"},
        {**res5_train, "split": "train"},
        {**res5_test, "split": "test"},
    ],
})

# %% [markdown]
# ## Conclusions
#
# | | |
# |---|---|
# | **Strengths** | Fast, scalable, `predict` works out of the box, cluster profiles are easy to interpret |
# | **Weaknesses** | Assumes spherical equal-variance clusters; forces every point into a cluster (no "unknown" bucket); sensitive to scaling |
# | **Best for** | A quick first pass and for rediscovering the coarse DoS / probe / normal split |
#
# **Next:** [03 — DBSCAN Clustering](03_DBSCAN_Clustering.ipynb) — density
# based, so it can label genuinely rare connections as noise instead of
# forcing them into a cluster.

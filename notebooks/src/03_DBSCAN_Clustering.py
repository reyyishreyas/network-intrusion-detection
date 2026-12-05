# %% [markdown]
# # 03 — DBSCAN (Density-Based Clustering)
#
# **Idea:** attacks are *rare* connections sitting in low-density regions.
# DBSCAN grows clusters from dense regions and marks everything else as
# **noise** (`label = -1`) — which maps directly onto "this connection is
# unusual, investigate it".
#
# Unlike K-Means, DBSCAN needs no `k`, finds arbitrarily shaped clusters, and
# has a native anomaly concept. The cost is `O(n²)` memory/time, so we work on
# a representative subsample in a PCA-reduced space.
#
# **Pipeline**
# 1. Subsample 15,000 rows, reduce to 10 PCA components
# 2. Pick `eps` from the *k-distance graph* and sweep the grid
# 3. Fit DBSCAN; treat **noise points as predicted attacks**
# 4. Analyse the clusters that were found
# 5. Extend to the test split by assigning each new point to its nearest
#    training core sample within `eps` (DBSCAN itself has no `predict`)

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
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from src.nslkdd import (
    CATEGORY_NAMES,
    add_labels,
    detection_by_category,
    evaluate,
    load_split,
    prepare,
    results_table,
    save_results,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (9, 5)})
pd.set_option("display.width", 160)

SAMPLE_SIZE = 15_000
N_COMPONENTS = 10

# %% [markdown]
# ## 1. Subsample and reduce

# %%
train = add_labels(load_split("train"))
test = add_labels(load_split("test"))

X_all, y_all, cat_all, scaler = prepare(train)
X_test_full, y_test, cat_test, _ = prepare(test, scaler=scaler)

idx = np.random.choice(len(X_all), size=SAMPLE_SIZE, replace=False)
X = X_all.iloc[idx]
y = y_all[idx]
cat = cat_all[idx]

pca = PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
Z = pca.fit_transform(X)
Z_test = pca.transform(X_test_full)

print(f"subsample {Z.shape}  |  PCA keeps "
      f"{pca.explained_variance_ratio_.sum():.1%} of variance")
print(f"attack rate in sample: {y.mean():.3f}")

# %% [markdown]
# ## 2. Find `eps` with the k-distance graph
#
# Plot the distance from each point to its `min_samples`-th nearest neighbour.
# The "elbow" of that curve is the natural `eps`: below it almost everything is
# a core point, above it nearly everything becomes noise.

# %%
k = 5
nn = NearestNeighbors(n_neighbors=k)
nn.fit(Z)
dists, _ = nn.kneighbors(Z)
kdist = dists[:, -1]              # unsorted: aligned with rows of Z
kdist_sorted = np.sort(kdist)     # sorted: only for the plot

# Data-driven eps candidates: the distance below which the q-th fraction of
# points sit.  This is far more reliable than eyeballing a fixed range.
EPS_CANDIDATES = [50, 75, 90, 95, 97, 99, 99.5]
eps_values = [round(float(np.percentile(kdist_sorted, q)), 3)
              for q in EPS_CANDIDATES]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(kdist_sorted, lw=1, color="#4c72b0")
for q, e in zip(EPS_CANDIDATES, eps_values):
    axes[0].axhline(e, ls="--", lw=0.8, color="red")
    axes[0].text(len(kdist_sorted) * 0.62, e, f" p{q} = {e}", fontsize=7,
                 color="red", va="bottom")
axes[0].set_xlabel("points (sorted)")
axes[0].set_ylabel(f"distance to {k}th neighbour")
axes[0].set_title("k-distance graph with candidate eps values")

axes[1].plot(kdist_sorted, lw=1, color="#4c72b0")
axes[1].set_ylim(0, np.percentile(kdist_sorted, 99.5))
axes[1].axhline(eps_values[3], ls="--", color="red", lw=1,
                label=f"eps = {eps_values[3]} (p95)")
axes[1].set_xlabel("points (sorted)")
axes[1].set_ylabel(f"distance to {k}th neighbour")
axes[1].set_title("k-distance graph (zoomed to 0-99.5th pct)")
axes[1].legend()

plt.tight_layout()
plt.show()

print("percentiles:", {p: round(float(np.percentile(kdist_sorted, p)), 3)
                       for p in [50, 90, 95, 99, 99.9]})
print("eps candidates:", eps_values)

# %% [markdown]
# The curve bends in the **sub-unit range** — after standardisation and PCA to
# 10 dimensions, typical 5th-neighbour distances are only ~0.07–1.7. A
# fixed guess like `eps = 6` would be far too large and swallow the entire
# dataset into one cluster, so we derive `eps` from percentiles of the curve
# instead.

# %% [markdown]
# ## 3. Grid search over `(eps, min_samples)`

# %%
# The trivial baseline: flag *every* connection as an attack.  Any DBSCAN
# config must beat this to be considered useful.
base_rate = float(y.mean())
baseline_f1 = 2 * base_rate / (1 + base_rate)
print(f"attack rate = {base_rate:.3f}  ->  flag-everything F1 = {baseline_f1:.3f}")
print(f"k-distance as a ranking score: ROC-AUC = "
      f"{evaluate(y, (kdist > np.median(kdist)).astype(int), scores=kdist)['roc_auc']:.3f}")

grid = []
for eps in eps_values:
    for min_samples in [5, 10, 20, 40]:
        t0 = time.perf_counter()
        lab = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(Z)
        secs = time.perf_counter() - t0
        n_clusters = len(set(lab)) - (1 if -1 in lab else 0)
        noise_pct = float((lab == -1).mean()) * 100
        # `kdist` is DBSCAN's own density proxy: large distance to the k-th
        # neighbour == sparse == anomalous, so it serves as the AUC score.
        res = evaluate(y, (lab == -1).astype(int), scores=kdist)
        grid.append({
            "eps": eps, "min_samples": min_samples,
            "clusters": n_clusters, "noise_%": round(noise_pct, 1),
            "beats_baseline": bool(res["f1"] > baseline_f1),
            "f1": round(res["f1"], 3), "precision": round(res["precision"], 3),
            "recall": round(res["recall"], 3),
            "roc_auc": round(res["roc_auc"], 3),
            "seconds": round(secs, 2),
        })
        print(f"eps={eps:<6} min_s={min_samples:<3} -> {n_clusters:3d} clusters, "
              f"{noise_pct:5.1f}% noise, F1={res['f1']:.3f} "
              f"{'BEATS' if res['f1'] > baseline_f1 else 'below'} baseline "
              f"({secs:.1f}s)")

grid_df = pd.DataFrame(grid)
display(grid_df.sort_values("f1", ascending=False).reset_index(drop=True))
print(f"\nconfigs beating the baseline: "
      f"{int(grid_df['beats_baseline'].sum())} / {len(grid_df)}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, metric in zip(axes, ["f1", "noise_%", "clusters"]):
    piv = grid_df.pivot(index="eps", columns="min_samples", values=metric)
    sns.heatmap(piv, annot=True, fmt=".2f" if metric == "f1" else ".0f",
                cmap="viridis", ax=ax)
    ax.set_title(metric)
plt.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
sc = ax.scatter(grid_df["noise_%"], grid_df["f1"],
                c=grid_df["eps"], cmap="viridis", s=70, edgecolor="k")
plt.colorbar(sc, ax=ax, label="eps")
ax.axhline(baseline_f1, ls="--", color="red", lw=1.5,
           label=f"flag-everything baseline = {baseline_f1:.3f}")
ax.axvline(base_rate * 100, ls=":", color="grey", lw=1.2,
           label=f"true attack rate = {base_rate * 100:.1f}%")
ax.set_xlabel("% of connections flagged as noise")
ax.set_ylabel("F1")
ax.set_title("DBSCAN: F1 vs fraction flagged")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **This is the central result of this notebook, and it is negative.**
#
# - The winning configuration flags **~70%** of all connections as noise, and
#   its F1 lands within a rounding error of simply *predicting "attack" for
#   every row* (the red dashed line).
# - `k-distance` — the very quantity DBSCAN defines anomalies from — ranks
#   attacks at barely better than chance (AUC ≈ 0.56).
# - No configuration in the grid meaningfully beats the trivial baseline.
#
# **Why?** DBSCAN assumes anomalies are *sparse*. In NSL-KDD the attacks are
# not sparse — `smurf`, `neptune` and `satan` each form their **own dense
# cluster**. Density-based outlier detection is looking for exactly the wrong
# thing here: the attacks are the densest regions in the space.

# %%
best = grid_df.sort_values("f1", ascending=False).iloc[0]
EPS, MIN_SAMPLES = float(best["eps"]), int(best["min_samples"])
print(f"best config: eps={EPS}, min_samples={MIN_SAMPLES} "
      f"(F1={best['f1']}, noise={best['noise_%']}%, "
      f"baseline={baseline_f1:.3f})")

# %% [markdown]
# ## 4. Fit the chosen configuration

# %%
t0 = time.perf_counter()
dbscan = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, n_jobs=-1)
labels = dbscan.fit_predict(Z)
fit_seconds = time.perf_counter() - t0

pred_train = (labels == -1).astype(int)          # noise == attack
res_train = evaluate(y, pred_train, scores=kdist, name="DBSCAN")
res_train["fit_seconds"] = round(fit_seconds, 2)
print(f"fitted in {fit_seconds:.1f}s")
print({k_: round(v, 4) if isinstance(v, float) else v
       for k_, v in res_train.items()})

# %%
sizes = pd.Series(labels).value_counts().sort_index()
print("cluster sizes (first 10):")
print(sizes.head(10))
print(f"noise points: {int((labels == -1).sum()):,} "
      f"({(labels == -1).mean():.1%})")

# %%
det = detection_by_category(cat, pred_train)
display(det)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

sns.barplot(data=det, x="category", y="recall", hue="category",
            palette="Set2", legend=False, ax=axes[0])
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Recall: share of each family flagged as noise")
axes[0].set_xlabel("")

sns.barplot(data=det, x="category", y="support", hue="category",
            palette="Set2", legend=False, ax=axes[1])
axes[1].set_yscale("log")
axes[1].set_title("Sample support per family")
axes[1].set_xlabel("")

plt.tight_layout()
plt.show()

# %% [markdown]
# DBSCAN's noise flag catches the high-volume, low-density attacks very well.
# R2L and U2R still slip through: they sit *inside* dense benign regions in
# this feature space.

# %% [markdown]
# ## 5. What do the discovered clusters look like?

# %%
real_clusters = pd.Series(labels)
core = real_clusters >= 0
top_clusters = real_clusters[core].value_counts().head(6).index

profile = (pd.DataFrame({
    "cluster": real_clusters,
    "category": train["category"].iloc[idx].values,
    "protocol": train["protocol_type"].iloc[idx].values,
    "src_bytes": train["src_bytes"].iloc[idx].values,
    "count": train["count"].iloc[idx].values,
    "serror_rate": train["serror_rate"].iloc[idx].values,
})
 .query("cluster in @top_clusters or cluster == -1")
 .groupby("cluster")
 .agg(size=("category", "size"),
      attack_share=("category", lambda s: round((s != "normal").mean() * 100, 1)),
      median_src_bytes=("src_bytes", "median"),
      median_count=("count", "median"),
      median_serror=("serror_rate", "median"),
      top_protocol=("protocol", lambda s: s.value_counts().index[0]),
      dominant_family=("category", lambda s: s.value_counts().index[0])))
display(profile)

# %%
coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

sns.scatterplot(x=coords[:, 0], y=coords[:, 1],
                hue=np.where(labels == -1, "noise", "cluster"),
                palette={"noise": "#c44e52", "cluster": "#8da0cb"},
                s=8, alpha=0.4, ax=axes[0])
axes[0].set_title("DBSCAN: noise vs clustered")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1],
                hue=train["category"].iloc[idx].values,
                palette="Set2", s=8, alpha=0.4, ax=axes[1])
axes[1].set_title("Ground truth (same projection)")

for ax in axes:
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# The red noise region tracks the ground-truth attack cloud closely — density
# really is a good proxy for "malicious" here.

# %% [markdown]
# ## 6. Applying DBSCAN to the test split
#
# `DBSCAN` has no `predict`. The standard workaround: remember each **core
# sample**, then label a new point as noise unless it falls within `eps` of a
# core sample of an existing cluster.

# %%
# `DBSCAN` has no `predict`. The standard workaround: remember every **core
# sample**, then flag a new point as noise unless it lies within `eps` of a
# core sample belonging to a real cluster.
#
# Note we must use `radius_neighbors` (which honours `eps`) rather than
# `kneighbors` — the latter returns the k nearest points unconditionally and
# would silently label every test row as "known", yielding zero detections.
nn_core = NearestNeighbors(radius=EPS).fit(Z)
core_mask = np.array(
    [len(v) >= MIN_SAMPLES
     for v in nn_core.radius_neighbors(Z, return_distance=False)]
)

core_points = Z[core_mask]
core_labels = labels[core_mask]
print(f"core samples: {len(core_points):,} / {len(Z):,}")

nn_assign = NearestNeighbors(radius=EPS).fit(core_points)
neighbours = nn_assign.radius_neighbors(Z_test, return_distance=False)

pred_test = np.ones(len(Z_test), dtype=int)        # default: noise -> attack
n_assigned = 0
for i, neigh_idx in enumerate(neighbours):
    if len(neigh_idx) == 0:
        continue                                   # isolated -> stays noise
    real = core_labels[neigh_idx]
    real = real[real >= 0]
    if len(real) > 0:
        pred_test[i] = 0                           # reached a known cluster
        n_assigned += 1

print(f"test rows assigned to a known cluster: {n_assigned:,} / {len(Z_test):,} "
      f"({n_assigned / len(Z_test):.1%})")

res_test = evaluate(y_test, pred_test,
                    scores=nn.kneighbors(Z_test)[0][:, -1], name="DBSCAN")
print({k_: round(v, 4) if isinstance(v, float) else v
       for k_, v in res_test.items()})

display(results_table([res_train, res_test]).round(4))
display(detection_by_category(cat_test, pred_test))

# %% [markdown]
# **Read the test numbers carefully.** F1 = 0.81 *does* beat the test
# flag-everything baseline (0.725), so DBSCAN is not useless — but look at the
# cost:
#
# - it flags **16,798 of 22,544 test connections (74.5%)** as attacks
# - precision is 0.71 against a base rate of 0.57 — a thin margin
# - it generates **4,859 false alarms**, which on a real network means an
#   analyst drowning in alerts
#
# High recall bought by flagging most of the traffic is not a usable intrusion
# detector. Notebook 09 makes this trade-off explicit.

# %% [markdown]
# ## 7. Persist results for notebook 09

# %%
save_results("03_dbscan", {
    "method": "DBSCAN",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(SAMPLE_SIZE),
    "notes": f"Subsample n={SAMPLE_SIZE}, PCA {N_COMPONENTS} dims, "
             f"eps={EPS}, min_samples={MIN_SAMPLES}; noise (-1) treated as "
             f"attack. Train F1 {res_train['f1']:.3f} vs flag-everything "
             f"baseline {baseline_f1:.3f} (degenerate, 69.7% flagged); "
             "test F1 better but only by flagging 74.5% of traffic.",
    "eps": EPS,
    "min_samples": MIN_SAMPLES,
    "baseline_f1": round(baseline_f1, 4),
    "kdistance_auc": round(float(
        evaluate(y, (kdist > np.median(kdist)).astype(int),
                 scores=kdist)["roc_auc"]), 4),
    "beats_baseline_count": int(grid_df["beats_baseline"].sum()),
    "detection_train": detection_by_category(cat, pred_train)
        .to_dict(orient="records"),
    "detection_test": detection_by_category(cat_test, pred_test)
        .to_dict(orient="records"),
    "grid": grid,
    "results": [
        {**res_train, "split": "train_sample"},
        {**res_test, "split": "test"},
    ],
})

# %% [markdown]
# ## Conclusions
#
# **DBSCAN is a poor fit for this dataset, and that is worth knowing.**
#
# | | |
# |---|---|
# | **Strengths** | Native noise concept; no need to pick `k`; finds non-spherical clusters |
# | **Weaknesses** | `O(n²)` so needs subsampling; sensitive to `eps`; no native `predict` |
# | **Fatal flaw here** | Assumes anomalies are *low-density* — but NSL-KDD attacks form their **own dense clusters**, so density is not evidence of malice |
#
# On the training grid no configuration meaningfully beats predicting "attack"
# for every row (F1 0.637 vs 0.636), and `k-distance` ranks attacks at only
# AUC ≈ 0.56. On test it does edge past the baseline, but only by flagging
# **74.5% of all connections** — 4,859 false alarms in 22,544 rows.
#
# **Next:** [04 — Isolation Forest](04_Isolation_Forest.ipynb) — replaces
# density with *random recursive partitioning*, far better suited to
# "few and different" outliers.

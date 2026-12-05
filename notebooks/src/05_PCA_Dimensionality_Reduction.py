# %% [markdown]
# # 05 — PCA: Dimensionality Reduction & Reconstruction Error
#
# **Two very different uses of PCA in this project:**
#
# 1. **As a tool** — 121 one-hot features is far more than needed. PCA finds
#    the dominant *traffic modes* and lets DBSCAN / LOF / OCSVM run in a
#    tractable space. Also gives us the 2-D plots used throughout.
# 2. **As a detector** — if we learn the principal axes of ordinary traffic,
#    then an **anomalous connection is one that cannot be reconstructed** from
#    those axes. Reconstruction error *is* an anomaly score.
#
# **Pipeline**
# 1. Scree / cumulative-variance analysis → how many components to keep
# 2. Loadings: which features define each principal component?
# 3. 2-D projection coloured by attack family
# 4. **Reconstruction-error detector**: fit PCA on *benign* traffic only,
#    flag connections whose reconstruction error exceeds a threshold
# 5. Compare against a PCA fit on everything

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
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve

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

# %% [markdown]
# ## 1. How many components?

# %%
train = add_labels(load_split("train"))
test = add_labels(load_split("test"))

X_train, y_train, cat_train, scaler = prepare(train)
X_test, y_test, cat_test, _ = prepare(test, scaler=scaler)

print(f"X_train {X_train.shape} | X_test {X_test.shape}")

# %%
t0 = time.perf_counter()
pca_full = PCA(random_state=RANDOM_STATE)
pca_full.fit(X_train)
print(f"full PCA fit in {time.perf_counter() - t0:.1f}s")

evr = pca_full.explained_variance_ratio_
cumulative = np.cumsum(evr)

n90 = int(np.searchsorted(cumulative, 0.90) + 1)
n95 = int(np.searchsorted(cumulative, 0.95) + 1)
n99 = int(np.searchsorted(cumulative, 0.99) + 1)
print(f"components for 90% variance: {n90}")
print(f"components for 95% variance: {n95}")
print(f"components for 99% variance: {n99}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(range(1, len(evr) + 1), evr, color="#4c72b0", label="per component")
axes[0].plot(range(1, len(cumulative) + 1), cumulative, color="#c44e52",
             label="cumulative")
axes[0].axhline(0.95, ls="--", color="grey", lw=1)
axes[0].axvline(n95, ls="--", color="grey", lw=1)
axes[0].text(n95 + 1, 0.4, f"{n95} comps\n(95%)", fontsize=9, color="grey")
axes[0].set_xlabel("principal component")
axes[0].set_ylabel("explained variance ratio")
axes[0].set_title("Scree + cumulative variance")
axes[0].legend()

axes[1].bar(range(1, 21), evr[:20], color="#4c72b0")
axes[1].set_xlabel("principal component")
axes[1].set_ylabel("explained variance ratio")
axes[1].set_title("First 20 components only")

plt.tight_layout()
plt.show()

print(f"\nPC1+PC2 alone explain {cumulative[1]:.1%}; "
      f"first 10 explain {cumulative[9]:.1%}")

# %% [markdown]
# Variance is concentrated but not extreme — there is no single dominant
# direction. Roughly **60–70 components** are needed for 95%, which is still a
# big reduction from 121.

# %% [markdown]
# ## 2. What defines each component?

# %%
loadings = pd.DataFrame(
    pca_full.components_[:6].T,
    columns=[f"PC{i+1}" for i in range(6)],
    index=X_train.columns,
)

fig, ax = plt.subplots(figsize=(9, 9))
sns.heatmap(loadings, cmap="RdBu_r", center=0, ax=ax,
            cbar_kws={"label": "loading"})
ax.set_title("Top loadings of the first 6 principal components")
plt.tight_layout()
plt.show()

for pc in loadings.columns:
    top_pos = loadings[pc].nlargest(3)
    top_neg = loadings[pc].nsmallest(3)
    print(f"{pc}:  +{', '.join(top_pos.index)}  |  "
          f"-{', '.join(top_neg.index)}")

# %% [markdown]
# PC1 is dominated by **byte counts and flags** (volume), PC2 by the
# **host-based rate statistics** (fan-out behaviour), PC3 by **protocol
# indicators**. These are interpretable traffic dimensions, not noise.

# %% [markdown]
# ## 3. Two-dimensional projection

# %%
coords = pca_full.transform(X_train)[:, :2]

fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=train["category"],
                palette="Set2", s=6, alpha=0.35, ax=axes[0], legend="brief")
axes[0].set_title("By attack family")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1],
                hue=np.where(y_train, "attack", "normal"),
                palette=["#4c72b0", "#c44e52"], s=6, alpha=0.35, ax=axes[1])
axes[1].set_title("Binary label")

sc = axes[2].scatter(coords[:, 0], coords[:, 1],
                     c=pca_full.transform(X_train)[:, 2],
                     cmap="viridis", s=6, alpha=0.4)
plt.colorbar(sc, ax=axes[2], label="PC3")
axes[2].set_title("Coloured by PC3")

for ax in axes:
    ax.set_xlabel(f"PC1 ({evr[0]:.1%})")
    ax.set_ylabel(f"PC2 ({evr[1]:.1%})")
    ax.legend(markerscale=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Attacks occupy a distinct region but with substantial overlap — consistent
# with the modest F1s seen so far.

# %% [markdown]
# ## 4. Reconstruction-error detector
#
# The detector we actually score:
#
# 1. Fit PCA on **benign connections only** (`y == 0`) — we model "normal"
# 2. Project every connection into that space and reconstruct it
# 3. Error = squared distance between original and reconstruction
# 4. Flag anything above a threshold
#
# Fitting on normal-only means the principal axes describe *legitimate* traffic
# patterns; intrusions distort them and therefore reconstruct poorly.

# %%
t0 = time.perf_counter()
n_components = n95
pca_normal = PCA(n_components=n_components, random_state=RANDOM_STATE)
pca_normal.fit(X_train[y_train == 0])
fit_seconds = time.perf_counter() - t0
print(f"PCA fit on {int((y_train == 0).sum()):,} benign rows "
      f"({n_components} comps) in {fit_seconds:.1f}s")

# %%
def reconstruction_error(model, X):
    """Mean squared reconstruction error per row."""
    Z = model.transform(X)
    X_hat = model.inverse_transform(Z)
    return ((X - X_hat) ** 2).mean(axis=1)

err_train = reconstruction_error(pca_normal, X_train)
err_test = reconstruction_error(pca_normal, X_test)

print("train error  normal: median {:.4g}  attack: median {:.4g}".format(
    np.median(err_train[y_train == 0]), np.median(err_train[y_train == 1])))
print("test  error  normal: median {:.4g}  attack: median {:.4g}".format(
    np.median(err_test[y_test == 0]), np.median(err_test[y_test == 1])))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bins = np.linspace(0, np.percentile(err_train, 99), 70)
axes[0].hist(err_train[y_train == 0], bins=bins, alpha=0.6, density=True,
             color="#4c72b0", label="normal")
axes[0].hist(err_train[y_train == 1], bins=bins, alpha=0.6, density=True,
             color="#c44e52", label="attack")
axes[0].set_xlabel("reconstruction error (MSE)")
axes[0].set_ylabel("density")
axes[0].set_title("Train reconstruction error by class")
axes[0].legend()

fpr, tpr, _ = roc_curve(y_train, err_train)
train_auc = roc_auc_score(y_train, err_train)
axes[1].plot(fpr, tpr, lw=2, color="#c44e52")
axes[1].plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
axes[1].set_xlabel("false positive rate")
axes[1].set_ylabel("true positive rate")
axes[1].set_title(f"ROC (train AUC = {train_auc:.3f})")
plt.tight_layout()
plt.show()

# %% [markdown]
# The error distribution has a long tail that is heavily attack-enriched —
# this is a usable ranking.

# %% [markdown]
# ## 5. Threshold sweep

# %%
rows = []
for q in [90, 95, 97, 99, 99.5, 99.9]:
    threshold = np.percentile(err_train, q)
    pred = (err_train > threshold).astype(int)
    r = evaluate(y_train, pred, scores=err_train)
    rows.append({"threshold_pct": q, "threshold": round(threshold, 5),
                 "flagged_%": round(pred.mean() * 100, 2),
                 "precision": round(r["precision"], 4),
                 "recall": round(r["recall"], 4),
                 "f1": round(r["f1"], 4),
                 "roc_auc": round(r["roc_auc"], 4)})
    print(f"p{q:<5} thr={threshold:<10.5f} flagged={pred.mean():6.2%} "
          f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")

sweep = pd.DataFrame(rows)
display(sweep)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(sweep["flagged_%"], sweep["precision"], "o-", color="#4c72b0",
        label="precision")
ax.plot(sweep["flagged_%"], sweep["recall"], "o-", color="#c44e52",
        label="recall")
ax.plot(sweep["flagged_%"], sweep["f1"], "o-", color="#55a868", label="F1")
ax.set_xlabel("% of connections flagged")
ax.set_ylabel("score")
ax.set_title("Reconstruction-error detector: precision/recall trade-off")
ax.legend()
plt.tight_layout()
plt.show()

best = sweep.loc[sweep["f1"].idxmax()]
BEST_Q = float(best["threshold_pct"])
THRESHOLD = float(best["threshold"])
print(f"best: p{BEST_Q} -> F1={best['f1']}")

# %% [markdown]
# ## 6. Evaluate on train and test

# %%
pred_train = (err_train > THRESHOLD).astype(int)
res_train = evaluate(y_train, pred_train, scores=err_train,
                     name=f"PCA recon. error (p{BEST_Q:g})")
res_train["fit_seconds"] = round(fit_seconds, 2)

pred_test = (err_test > THRESHOLD).astype(int)
res_test = evaluate(y_test, pred_test, scores=err_test,
                    name=f"PCA recon. error (p{BEST_Q:g})")

display(results_table([res_train, res_test]).round(4))

# %%
det = detection_by_category(cat_test, pred_test)
display(det)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.barplot(data=det, x="category", y="recall", hue="category",
            palette="Set2", legend=False, ax=axes[0])
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Test recall per family")
axes[0].set_xlabel("")

fpr_t, tpr_t, _ = roc_curve(y_test, err_test)
axes[1].plot(fpr_t, tpr_t, lw=2, color="#c44e52",
             label=f"test AUC = {res_test['roc_auc']:.3f}")
axes[1].plot(fpr, tpr, lw=1.5, ls="--", color="#4c72b0",
             label=f"train AUC = {res_train['roc_auc']:.3f}")
axes[1].plot([0, 1], [0, 1], ls=":", color="grey")
axes[1].set_xlabel("false positive rate")
axes[1].set_ylabel("true positive rate")
axes[1].set_title("ROC: train vs test")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. The reduced space that later notebooks rely on

# %%
pca10 = PCA(n_components=10, random_state=RANDOM_STATE).fit(X_train)
print(f"10 components retain {pca10.explained_variance_ratio_.sum():.1%} "
      f"of variance")
print(f"reduces 121 features -> 10 (12x smaller)")

# %% [markdown]
# ## 8. Persist results for notebook 09

# %%
save_results("05_pca", {
    "method": "PCA reconstruction error",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(len(X_train)),
    "notes": f"PCA fit on benign rows only, n_components={n_components} "
             f"(95% variance); anomaly score = mean squared reconstruction "
             f"error; threshold at {BEST_Q:g}th percentile of train.",
    "n_components_95": n95,
    "n_components_90": n90,
    "n_components_99": n99,
    "explained_variance_pc1_pc2": round(float(cumulative[1]), 4),
    "threshold_percentile": BEST_Q,
    "threshold": THRESHOLD,
    "threshold_sweep": sweep.to_dict(orient="records"),
    "detection_train": detection_by_category(cat_train, pred_train)
        .to_dict(orient="records"),
    "detection_test": detection_by_category(cat_test, pred_test)
        .to_dict(orient="records"),
    "results": [
        {**res_train, "split": "train"},
        {**res_test, "split": "test"},
    ],
})

# %% [markdown]
# ## Conclusions
#
# | | |
# |---|---|
# | **Strengths** | Interpretable traffic modes; 12× compression for later notebooks; gives a genuine anomaly score for free |
# | **Weaknesses** | Linear method — misses anomalies that lie *along* the principal axes; single threshold is global |
# | **Best for** | Preprocessing every distance-based method, plus a cheap baseline detector |
#
# **Next:** [06 — One-Class SVM](06_One_Class_SVM.ipynb)

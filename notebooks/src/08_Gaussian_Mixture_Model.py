# %% [markdown]
# # 08 — Gaussian Mixture Model
#
# **Idea:** model the traffic as a weighted blend of `k` multivariate
# Gaussians. Unlike K-Means, components can be **elliptical** (via a full
# covariance matrix) and every point gets a **soft** probability of belonging
# to each component — so we get both a clustering and a principled
# anomaly score: **negative log-likelihood**.
#
# `−log p(x)` is a much better-behaved score than K-Means' distance-to-centroid
# because it accounts for each component's shape and scale.
#
# **Pipeline**
# 1. 15,000-row sample, 20 PCA components
# 2. Choose `k` and covariance type by **BIC / AIC**
# 3. Score every connection by negative log-likelihood
# 4. Post-hoc map components to attack families
# 5. 2-D mixture contours
# 6. Out-of-sample evaluation on the test split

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
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture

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

SAMPLE_SIZE = 15_000
N_COMPONENTS = 20

# %% [markdown]
# ## 1. Sample and reduce

# %%
train = add_labels(load_split("train"))
test = add_labels(load_split("test"))

X_all, y_all, cat_all, scaler = prepare(train)
X_test_full, y_test, cat_test, _ = prepare(test, scaler=scaler)

idx = np.random.choice(len(X_all), size=SAMPLE_SIZE, replace=False)
X, y, cat = X_all.iloc[idx], y_all[idx], cat_all[idx]

pca = PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
Z = pca.fit_transform(X)
Z_test = pca.transform(X_test_full)

print(f"train sample {Z.shape} ({y.mean():.1%} attacks) | test {Z_test.shape}")

# %% [markdown]
# ## 2. Choose `k` and the covariance structure
#
# BIC penalises complexity harder than AIC; both are computed automatically by
# scikit-learn.

# %%
KS = [2, 3, 5, 8, 10, 15, 20]
COVS = ["full", "tied", "diag", "spherical"]

rows = []
for cov in COVS:
    for k in KS:
        t0 = time.perf_counter()
        gmm = GaussianMixture(n_components=k, covariance_type=cov,
                              max_iter=200, n_init=3,
                              random_state=RANDOM_STATE)
        gmm.fit(Z)
        secs = time.perf_counter() - t0
        rows.append({
            "covariance": cov, "k": k,
            "bic": round(gmm.bic(Z), 1), "aic": round(gmm.aic(Z), 1),
            "converged": bool(gmm.converged_),
            "iterations": int(gmm.n_iter_), "seconds": round(secs, 1),
        })
        print(f"{cov:10s} k={k:<3} BIC={gmm.bic(Z):>10,.0f} "
              f"AIC={gmm.aic(Z):>10,.0f} iters={gmm.n_iter_:<4} "
              f"{'ok' if gmm.converged_ else 'NOT CONVERGED'} ({secs:.1f}s)")

ic = pd.DataFrame(rows)
display(ic.sort_values("bic").reset_index(drop=True).head(10))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for cov, colour in zip(COVS, ["#4c72b0", "#c44e52", "#55a868", "#8172b2"]):
    sub = ic[ic["covariance"] == cov]
    axes[0].plot(sub["k"], sub["bic"], "o-", color=colour, label=cov)
    axes[1].plot(sub["k"], sub["aic"], "o-", color=colour, label=cov)
axes[0].set_title("BIC (lower is better)")
axes[1].set_title("AIC (lower is better)")
for ax in axes:
    ax.set_xlabel("number of components k")
    ax.legend()
plt.tight_layout()
plt.show()

best = ic.sort_values("bic").iloc[0]
BEST_K, BEST_COV = int(best["k"]), best["covariance"]
print(f"BIC selects: k={BEST_K}, covariance={BEST_COV} "
      f"(BIC={best['bic']:,.0f})")

# %% [markdown]
# BIC and AIC usually disagree a little — AIC keeps improving as components are
# added (it rewards fit more than parsimony), while BIC flattens out. We follow
# **BIC**, the more conservative criterion.

# %% [markdown]
# ## 3. Fit and score by negative log-likelihood

# %%
t0 = time.perf_counter()
gmm = GaussianMixture(n_components=BEST_K, covariance_type=BEST_COV,
                      max_iter=300, n_init=5, random_state=RANDOM_STATE)
gmm.fit(Z)
fit_seconds = time.perf_counter() - t0

# score() returns mean log-likelihood per sample; negate so higher = anomalous
score_train = -gmm.score_samples(Z)
pred_train = (score_train > np.percentile(score_train,
                                          100 - y.mean() * 100)).astype(int)
res_train = evaluate(y, pred_train, scores=score_train,
                     name="Gaussian Mixture")
res_train["fit_seconds"] = round(fit_seconds, 2)
print(f"fitted in {fit_seconds:.1f}s  (converged={gmm.converged_}, "
      f"iters={gmm.n_iter_})")
print({k_: round(v, 4) if isinstance(v, float) else v
       for k_, v in res_train.items()})

# %%
rows = []
for q in [50, 70, 80, 90, 95, 99, 99.9]:
    thr = np.percentile(score_train, q)
    pred = (score_train > thr).astype(int)
    r = evaluate(y, pred, scores=score_train)
    rows.append({"percentile": q, "flagged_%": round(pred.mean() * 100, 1),
                 "precision": round(r["precision"], 4),
                 "recall": round(r["recall"], 4),
                 "f1": round(r["f1"], 4),
                 "roc_auc": round(r["roc_auc"], 4)})
    print(f"p{q:<5} flagged={pred.mean():6.2%} P={r['precision']:.3f} "
          f"R={r['recall']:.3f} F1={r['f1']:.3f}")

thr_sweep = pd.DataFrame(rows)
display(thr_sweep)

best_thr = thr_sweep.loc[thr_sweep["f1"].idxmax()]
BEST_PCT = float(best_thr["percentile"])
THRESHOLD = float(np.percentile(score_train, BEST_PCT))
pred_train = (score_train > THRESHOLD).astype(int)
res_train = evaluate(y, pred_train, scores=score_train,
                     name="Gaussian Mixture")
res_train["fit_seconds"] = round(fit_seconds, 2)
print(f"\nbest threshold p{BEST_PCT} ({THRESHOLD:.4f}) -> F1={best_thr['f1']}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bins = np.linspace(np.percentile(score_train, 0.5),
                   np.percentile(score_train, 99.5), 70)
axes[0].hist(score_train[y == 0], bins=bins, alpha=0.6, density=True,
             color="#4c72b0", label="normal")
axes[0].hist(score_train[y == 1], bins=bins, alpha=0.6, density=True,
             color="#c44e52", label="attack")
axes[0].axvline(THRESHOLD, ls="--", color="black", lw=1.2,
                label=f"threshold (p{BEST_PCT:g})")
axes[0].set_xlabel("-log likelihood")
axes[0].set_ylabel("density")
axes[0].set_title("GMM negative log-likelihood by class")
axes[0].legend()

fpr, tpr, _ = roc_curve(y, score_train)
axes[1].plot(fpr, tpr, lw=2, color="#c44e52",
             label=f"AUC = {res_train['roc_auc']:.3f}")
axes[1].plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
axes[1].set_xlabel("false positive rate")
axes[1].set_ylabel("true positive rate")
axes[1].set_title("ROC (train)")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Soft assignment — which component is malicious?

# %%
components = gmm.predict(Z)
pred_clusters, mapping = map_clusters(components, y, n_clusters=BEST_K)

comp_df = pd.DataFrame({
    "component": components,
    "category": cat,
    "weight": gmm.weights_[components],
    "nll": score_train,
})
summary = (comp_df.groupby("component")
           .agg(size=("category", "size"),
                weight=("weight", "first"),
                attack_share=("category",
                              lambda s: round((s != "normal").mean() * 100, 1)),
                median_nll=("nll", "median"),
                dominant_family=("category", lambda s: s.value_counts().index[0]))
           .sort_values("size", ascending=False))
summary["weight"] = summary["weight"].round(4)
display(summary)

print("component -> class mapping:", mapping)
print(f"\ncomponents labelled as attack: "
      f"{sum(1 for v in mapping.values() if v == 1)} / {BEST_K}")

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=summary.reset_index(), x="component", y="attack_share",
            hue="dominant_family", palette="Set2", dodge=False, ax=ax)
ax.axhline(50, ls="--", color="grey", lw=1)
ax.set_ylabel("% of component that is an attack")
ax.set_title("Attack composition of each mixture component")
ax.legend(title="dominant family", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# A well-formed mixture would have some components that are almost entirely
# benign and others almost entirely attack. Real traffic rarely separates that
# cleanly — the attack share tends to be smeared across components.

# %% [markdown]
# ## 5. Mixture contours in two dimensions

# %%
coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)

gmm2 = GaussianMixture(n_components=BEST_K, covariance_type=BEST_COV,
                       max_iter=300, n_init=3,
                       random_state=RANDOM_STATE).fit(coords)

x_grid = np.linspace(coords[:, 0].min(), coords[:, 0].max(), 300)
y_grid = np.linspace(coords[:, 1].min(), coords[:, 1].max(), 300)
XX, YY = np.meshgrid(x_grid, y_grid)
grid = np.c_[XX.ravel(), YY.ravel()]
dens = np.exp(gmm2.score_samples(grid)).reshape(XX.shape)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
axes[0].contourf(XX, YY, dens, levels=40, cmap="Blues")
axes[0].set_title("GMM density (2-D fit)")

sc = axes[1].scatter(coords[:, 0], coords[:, 1], c=score_train,
                     cmap="RdYlGn_r", s=8, alpha=0.45)
plt.colorbar(sc, ax=axes[1], label="-log likelihood")
axes[1].set_title("GMM anomaly score")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=np.where(y, "attack", "normal"),
                palette=["#4c72b0", "#c44e52"], s=8, alpha=0.4, ax=axes[2])
axes[2].set_title("Ground truth")

for ax in axes:
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=3, fontsize=8)
axes[0].legend().remove()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Out-of-sample evaluation

# %%
t0 = time.perf_counter()
score_test = -gmm.score_samples(Z_test)
pred_test = (score_test > THRESHOLD).astype(int)
pred_seconds = time.perf_counter() - t0

res_test = evaluate(y_test, pred_test, scores=score_test,
                    name="Gaussian Mixture")
res_test["predict_seconds"] = round(pred_seconds, 3)
print({k_: round(v, 4) if isinstance(v, float) else v
       for k_, v in res_test.items()})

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

fpr_t, tpr_t, _ = roc_curve(y_test, score_test)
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
# ## 7. Persist results for notebook 09

# %%
save_results("08_gmm", {
    "method": "Gaussian Mixture",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(SAMPLE_SIZE),
    "notes": f"k={BEST_K}, covariance={BEST_COV} (BIC-selected), "
             f"PCA {N_COMPONENTS} dims on {SAMPLE_SIZE:,} rows; score = "
             f"-log likelihood, threshold at {BEST_PCT:g}th percentile.",
    "n_components": BEST_K,
    "covariance_type": BEST_COV,
    "threshold_percentile": BEST_PCT,
    "threshold": round(THRESHOLD, 5),
    "bic_aic_sweep": ic.to_dict(orient="records"),
    "threshold_sweep": thr_sweep.to_dict(orient="records"),
    "detection_train": detection_by_category(cat, pred_train)
        .to_dict(orient="records"),
    "detection_test": detection_by_category(cat_test, pred_test)
        .to_dict(orient="records"),
    "results": [
        {**res_train, "split": "train_sample"},
        {**res_test, "split": "test"},
    ],
})

# %% [markdown]
# ## Conclusions
#
# | | |
# |---|---|
# | **Strengths** | Elliptical clusters (unlike K-Means); soft probabilities; `-log p(x)` is a principled, calibrated anomaly score; `predict` works on new data |
# | **Weaknesses** | Assumes Gaussian components; EM can land in local optima (`n_init` mitigates); BIC/AIC disagree on `k` |
# | **Best for** | When you want both a clustering *and* a defensible anomaly score with probabilistic semantics |
#
# **Next:** [09 — Comparison of All Methods](09_Comparison_of_All_Methods.ipynb)

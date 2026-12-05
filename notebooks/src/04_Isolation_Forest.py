# %% [markdown]
# # 04 — Isolation Forest
#
# **Idea:** anomalies are *few and different*, so they are easier to isolate.
# Isolation Forest builds random decision trees that repeatedly split on random
# feature values; points that end up as **short leaf paths** are anomalies
# because few splits were needed to separate them out.
#
# This is the most practical detector in this set:
#
# - scales to the **full 125,973 rows** (no subsampling needed)
# - handles the **heavily skewed byte counts** natively — no distance metric
#   to be dominated by them
# - produces a continuous `score`, so we get a real **ROC-AUC**
# - `predict` works out of the box on unseen test connections
#
# **Pipeline**
# 1. Standardised full feature matrix
# 2. Sweep `contamination` and `n_estimators`, pick by F1
# 3. Score distributions — how well do scores separate the two classes?
# 4. Which features does the forest actually isolate on?
# 5. Out-of-sample evaluation on the test split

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
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve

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
# ## 1. Prepare the full dataset

# %%
train = add_labels(load_split("train"))
test = add_labels(load_split("test"))

X_train, y_train, cat_train, scaler = prepare(train)
X_test, y_test, cat_test, _ = prepare(test, scaler=scaler)

print(f"X_train {X_train.shape} | X_test {X_test.shape}")
print(f"attack rate train={y_train.mean():.3f} test={y_test.mean():.3f}")
print(f"actual anomaly rate in train: {y_train.mean():.4f}")

# %% [markdown]
# Note the tension: `contamination` tells the model what fraction of points to
# flag, but the true rate is 46.5%. We sweep it rather than assume.

# %% [markdown]
# ## 2. Sweep `contamination`

# %%
rows = []
for cont in [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.465]:
    iso = IsolationForest(n_estimators=200, contamination=cont,
                          random_state=RANDOM_STATE, n_jobs=-1)
    pred = iso.fit_predict(X_train)
    pred = (pred == -1).astype(int)
    scores = -iso.score_samples(X_train)
    r = evaluate(y_train, pred, scores=scores)
    rows.append({
        "contamination": cont,
        "flagged_%": round(pred.mean() * 100, 1),
        "precision": round(r["precision"], 4),
        "recall": round(r["recall"], 4),
        "f1": round(r["f1"], 4),
        "roc_auc": round(r["roc_auc"], 4),
    })
    print(f"cont={cont:<6} flagged={pred.mean():6.1%}  P={r['precision']:.3f} "
          f"R={r['recall']:.3f} F1={r['f1']:.3f} AUC={r['roc_auc']:.3f}")

sweep = pd.DataFrame(rows)
display(sweep)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for metric, color in [("precision", "#4c72b0"), ("recall", "#c44e52"),
                      ("f1", "#55a868")]:
    axes[0].plot(sweep["contamination"], sweep[metric], "o-", color=color,
                 label=metric)
axes[0].set_xlabel("contamination")
axes[0].set_ylabel("score")
axes[0].set_title("Precision / recall / F1 vs contamination")
axes[0].legend()
axes[0].axvline(0.465, ls="--", color="grey", lw=1)
axes[0].text(0.47, 0.05, "true\nrate", fontsize=8, color="grey")

axes[1].plot(sweep["contamination"], sweep["roc_auc"], "o-", color="#8172b2")
axes[1].set_xlabel("contamination")
axes[1].set_ylabel("ROC-AUC")
axes[1].set_title("ROC-AUC vs contamination (should stay flat)")
axes[1].set_ylim(0.5, 1.0)

plt.tight_layout()
plt.show()

# %% [markdown]
# **ROC-AUC barely moves with `contamination`** — that is the key insight.
# The continuous anomaly score is what carries the signal; `contamination`
# only chooses where along that score to cut. Precision collapses and recall
# climbs as we flag more, so F1 peaks somewhere in the middle.

# %%
best_row = sweep.loc[sweep["f1"].idxmax()]
BEST_CONT = float(best_row["contamination"])
print(f"best contamination by F1: {BEST_CONT} "
      f"(F1={best_row['f1']}, P={best_row['precision']}, R={best_row['recall']})")

# %% [markdown]
# ## 3. Fit the selected model

# %%
t0 = time.perf_counter()
iso = IsolationForest(n_estimators=400, contamination=BEST_CONT,
                      random_state=RANDOM_STATE, n_jobs=-1)
iso.fit(X_train)
fit_seconds = time.perf_counter() - t0

pred_train = (iso.predict(X_train) == -1).astype(int)
score_train = -iso.score_samples(X_train)

res_train = evaluate(y_train, pred_train, scores=score_train,
                     name="Isolation Forest")
res_train["fit_seconds"] = round(fit_seconds, 2)
print(f"fitted {fit_seconds:.1f}s")
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res_train.items()})

# %% [markdown]
# ## 4. Score distributions — is the signal real?

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bins = np.linspace(np.percentile(score_train, 0.1),
                   np.percentile(score_train, 99.9), 80)
axes[0].hist(score_train[y_train == 0], bins=bins, alpha=0.6,
             color="#4c72b0", label="normal", density=True)
axes[0].hist(score_train[y_train == 1], bins=bins, alpha=0.6,
             color="#c44e52", label="attack", density=True)
axes[0].set_xlabel("anomaly score (higher = more anomalous)")
axes[0].set_ylabel("density")
axes[0].set_title("Score distribution by true class")
axes[0].legend()

fpr, tpr, _ = roc_curve(y_train, score_train)
axes[1].plot(fpr, tpr, color="#c44e52", lw=2,
             label=f"AUC = {res_train['roc_auc']:.3f}")
axes[1].plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
axes[1].set_xlabel("false positive rate")
axes[1].set_ylabel("true positive rate")
axes[1].set_title("ROC curve (train)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()

# %% [markdown]
# The two distributions overlap substantially but are clearly shifted — which
# is exactly why AUC lands around 0.9 while the hard F1 at any single threshold
# is much lower. **Anomaly detection on NSL-KDD is fundamentally a ranking
# problem, not a classification problem.**

# %% [markdown]
# ## 5. Which features drive isolation?

# %%
# `IsolationForest` exposes no `feature_importances_`, so we measure feature
# importance by permutation: how much does shuffling column j hurt the model's
# ability to rank anomalies?  Uses a single aligned subsample.
from sklearn.inspection import permutation_importance

imp_idx = np.random.choice(len(X_train), size=8000, replace=False)
X_imp = X_train.iloc[imp_idx]
y_imp = y_train[imp_idx]

perm = permutation_importance(iso, X_imp, y_imp, n_repeats=5,
                              random_state=RANDOM_STATE, scoring="roc_auc",
                              n_jobs=-1)
importances = pd.Series(perm.importances_mean, index=X_train.columns)
top_imp = importances.sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(9, 6))
sns.barplot(x=top_imp.values, y=top_imp.index, color="#4c72b0", ax=ax)
ax.set_title("Isolation Forest feature importances (top 15)")
ax.set_xlabel("importance")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

display(top_imp.round(4).to_frame("importance"))

# %% [markdown]
# The forest isolates on byte counts, `count` and the `serror_rate` family —
# the same features notebook 01 flagged as most correlated with the label.
# The unsupervised model independently rediscovered the signal.

# %% [markdown]
# ## 6. Out-of-sample evaluation

# %%
t0 = time.perf_counter()
pred_test = (iso.predict(X_test) == -1).astype(int)
score_test = -iso.score_samples(X_test)
pred_seconds = time.perf_counter() - t0

res_test = evaluate(y_test, pred_test, scores=score_test,
                    name="Isolation Forest")
res_test["predict_seconds"] = round(pred_seconds, 3)
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res_test.items()})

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
# The train/test AUC gap is small — Isolation Forest generalises far better
# than K-Means because it does not assume a fixed cluster geometry.

# %% [markdown]
# ## 7. Persist results for notebook 09

# %%
save_results("04_isolation_forest", {
    "method": "Isolation Forest",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(len(X_train)),
    "notes": f"n_estimators=400, contamination={BEST_CONT}; full 121-feature "
             "matrix on all 125,973 rows; score = -score_samples.",
    "contamination": BEST_CONT,
    "contamination_sweep": sweep.to_dict(orient="records"),
    "top_features": top_imp.head(15).round(5).to_dict(),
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
# | **Strengths** | Linear time, full dataset, no scaling assumptions, continuous score, clean `predict` |
# | **Weaknesses** | `contamination` must still be chosen; random splits give feature importances that vary between runs |
# | **Best for** | The default production-style detector — best accuracy-per-second of anything in this repo |
#
# **Next:** [05 — PCA & Reconstruction Error](05_PCA_Dimensionality_Reduction.ipynb)
# — reduce to the dominant traffic modes and flag connections that don't fit them.

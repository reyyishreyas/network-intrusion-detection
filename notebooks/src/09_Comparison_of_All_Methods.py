# %% [markdown]
# # 09 — Comparison of All Approaches
#
# Notebooks 02–08 each cached their metrics to `outputs/*.json`. This notebook
# aggregates them into one head-to-head comparison and asks the question that
# actually matters:
#
# > **Which unsupervised detector would you deploy, and at what cost?**
#
# | # | Method | Notebook | Core idea |
# |---|---|---|---|
# | 1 | K-Means | [02](02_KMeans_Clustering.ipynb) | Partition into `k` spherical clusters |
# | 2 | DBSCAN | [03](03_DBSCAN_Clustering.ipynb) | Grow clusters from dense regions, rest is noise |
# | 3 | Isolation Forest | [04](04_Isolation_Forest.ipynb) | Random recursive partitioning |
# | 4 | PCA reconstruction error | [05](05_PCA_Dimensionality_Reduction.ipynb) | Traffic that doesn't fit the principal axes |
# | 5 | One-Class SVM | [06](06_One_Class_SVM.ipynb) | Kernel boundary around normal traffic |
# | 6 | Local Outlier Factor | [07](07_Local_Outlier_Factor.ipynb) | Local density *ratio* |
# | 7 | Gaussian Mixture | [08](08_Gaussian_Mixture_Model.ipynb) | Soft blend of elliptical Gaussians |

# %%
from __future__ import annotations

import sys
from pathlib import Path

for _p in [Path.cwd(), *Path.cwd().parents]:
    if (_p / "src" / "nslkdd.py").exists():
        sys.path.insert(0, str(_p))
        break

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.nslkdd import (
    CATEGORY_NAMES,
    OUTPUT_DIR,
    load_all_results,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (9, 5)})
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 60)

# %% [markdown]
# ## 1. Load every cached result

# %%
results = load_all_results()
print(f"{len(results)} result rows from {len(list(OUTPUT_DIR.glob('*.json')))} files")
display(results[["method", "split", "precision", "recall", "f1",
                 "roc_auc", "fit_seconds"]].round(4))

# %%
# Per-family detection data was saved alongside the metrics.
payloads = {p.stem: json.loads(p.read_text())
            for p in sorted(OUTPUT_DIR.glob("*.json"))}

detection_rows = []
for name, payload in payloads.items():
    for rec in payload.get("detection_test", []):
        detection_rows.append({"method": payload["method"], **rec})
detection = pd.DataFrame(detection_rows)
print(f"per-family test detection rows: {len(detection)}")

# %% [markdown]
# ## 2. Baselines
#
# Every score needs a reference point. Two matter:
#
# - **flag-everything** — predict "attack" for every row. F1 is then a pure
#   function of the attack rate: `2p/(1+p)`.
# - **random guessing** — expected ROC-AUC of 0.5.

# %%
test_rate = float(results[results["split"] == "test"]
                  ["actual_attacks"].iloc[0] /
                  (results[results["split"] == "test"]["actual_attacks"].iloc[0] +
                   results[results["split"] == "test"]["true_negatives"].iloc[0] +
                   results[results["split"] == "test"]["false_positives"].iloc[0]))
flag_all_f1 = 2 * test_rate / (1 + test_rate)
print(f"test attack rate      = {test_rate:.3f}")
print(f"flag-everything F1    = {flag_all_f1:.3f}")
print(f"random-guess ROC-AUC  = 0.500")

# %% [markdown]
# ## 3. Head-to-head on the held-out test split
#
# **The test split is the only fair ground**: it contains 17 attack types that
# appear nowhere in training, so it measures genuine generalisation.

# %%
test = results[results["split"] == "test"].copy()
train = results[results["split"].isin(["train", "train_sample"])].copy()

# `method` is payload-level (7 names) and NOT unique: the K-Means notebook
# writes two rows, k=2 and k=5, sharing method="K-Means".  Indexing by it
# would silently duplicate rows via `.loc`, so use `model` instead.
order = test.sort_values("f1", ascending=False)["model"].tolist()

comparison = (test.set_index("model").loc[
                  order, ["method", "precision", "recall", "f1", "roc_auc",
                          "accuracy", "fit_seconds"]]
              .round(4))
comparison.index.name = "model"
display(comparison)

# %%
fig, axes = plt.subplots(2, 2, figsize=(16, 11))

metrics = [("f1", "F1", flag_all_f1), ("roc_auc", "ROC-AUC", 0.5),
           ("precision", "Precision", test_rate),
           ("recall", "Recall", None)]
palette = sns.color_palette("viridis", len(order))

for ax, (col, title, baseline) in zip(axes.ravel(), metrics):
    sub = test.set_index("model").loc[order, col]
    sns.barplot(x=sub.values, y=sub.index, hue=sub.index,
                palette=palette, legend=False, ax=ax)
    if baseline is not None:
        ax.axvline(baseline, ls="--", color="red", lw=1.5,
                   label=f"baseline = {baseline:.3f}")
        ax.legend(fontsize=9, loc="lower right")
    ax.set_title(f"Test {title}")
    ax.set_xlabel("")
    ax.set_ylabel("")
    if col == "f1":
        ax.set_xlim(0, 1.05)

plt.suptitle("Unsupervised detectors on the NSL-KDD test split",
             fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Reading these charts:**
#
# - **ROC-AUC** tells us which model *ranks* attacks highest — the fairest
#   comparison since no threshold choice is involved.
# - **F1** reflects where each model chose to cut its score, so it is
#   partly a tuning artifact.
# - The red dashed lines show that several models sit near the trivial
#   baseline; only those clearly to the right are doing real work.

# %% [markdown]
# ## 4. The cost axis — accuracy is not free

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

t = test.copy()
t["fit_seconds"] = t["fit_seconds"].fillna(0.001).clip(lower=0.001)

sns.scatterplot(data=t, x="fit_seconds", y="f1", hue="model",
                s=140, ax=axes[0], palette="viridis")
for _, r in t.iterrows():
    axes[0].annotate(r["model"], (r["fit_seconds"], r["f1"]),
                     textcoords="offset points", xytext=(8, 5), fontsize=8)
axes[0].set_xscale("log")
axes[0].set_xlabel("fit time (seconds, log scale)")
axes[0].set_ylabel("test F1")
axes[0].set_title("Accuracy vs training cost")
axes[0].legend(fontsize=8, loc="lower right")

sns.scatterplot(data=t, x="fit_seconds", y="roc_auc", hue="model",
                s=140, ax=axes[1], palette="viridis")
for _, r in t.iterrows():
    axes[1].annotate(r["model"], (r["fit_seconds"], r["roc_auc"]),
                     textcoords="offset points", xytext=(8, 5), fontsize=8)
axes[1].axhline(0.5, ls="--", color="red", lw=1.2, label="random = 0.5")
axes[1].set_xscale("log")
axes[1].set_xlabel("fit time (seconds, log scale)")
axes[1].set_ylabel("test ROC-AUC")
axes[1].set_title("Ranking quality vs training cost")
axes[1].legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.show()

# %%
display(t[["model", "fit_seconds", "n_train", "f1", "roc_auc"]]
        .sort_values("fit_seconds").round(4))

# %% [markdown]
# ## 5. Generalisation gap — train vs test

# %%
gap = (train.groupby("model")[["f1", "roc_auc"]].mean()
       .add_suffix("_train")
       .join(test.set_index("model")[["f1", "roc_auc"]].add_suffix("_test"))
       .reset_index())
gap["f1_gap"] = (gap["f1_train"] - gap["f1_test"]).round(4)
gap["auc_gap"] = (gap["roc_auc_train"] - gap["roc_auc_test"]).round(4)
display(gap.round(4).sort_values("f1_test", ascending=False))

# %%
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(gap))
w = 0.35
ax.barh(x - w / 2, gap["f1_train"], w, label="train", color="#4c72b0")
ax.barh(x + w / 2, gap["f1_test"], w, label="test", color="#c44e52")
ax.axvline(flag_all_f1, ls="--", color="red", lw=1.2,
           label=f"test flag-all baseline ({flag_all_f1:.3f})")
ax.set_yticks(x)
ax.set_yticklabels(gap["model"])
ax.set_xlabel("F1")
ax.set_title("Train vs test F1 — how well does each method transfer?")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# A large **negative** gap (test worse than train) signals overfitting to the
# training distribution; a large **positive** gap usually means the test set
# happens to be easier for that particular score. Either way, only the test
# column should drive the decision.

# %% [markdown]
# ## 6. Which attack families does each method actually catch?
#
# Aggregate F1 hides the fact that `U2R` has only **67 examples** in test.
# A model can score well while missing every privilege-escalation attempt.

# %%
# Detection was cached at payload level (7 methods); the K-Means row is the
# k=2 variant, since that is what the payload's `detection_test` describes.
method_order = (test.groupby("method")[["roc_auc", "f1"]].mean()
                .assign(score=lambda d: d.mean(axis=1))
                .sort_values("score", ascending=False).index.tolist())

ATTACK_FAMILIES = ["DoS", "Probe", "R2L", "U2R"]

# `normal` is excluded: its "recall" is really the false-positive rate, which
# would be misleading in a chart titled "recall by attack family".
piv = (detection.pivot(index="method", columns="category", values="recall")
       .reindex(columns=ATTACK_FAMILIES)
       .reindex(method_order))

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlGn",
            vmin=0, vmax=1, linewidths=0.5, ax=ax,
            cbar_kws={"label": "recall"})
ax.set_title("Test-set recall by attack family")
ax.set_xlabel("")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

# %%
# Support is a property of the test split, so it is identical for every
# method -- print it once rather than repeating it per row.
support = (detection[detection["method"] == method_order[0]]
           .set_index("category")["support"].reindex(ATTACK_FAMILIES))
print("test-set support per attack family:")
print(support.to_string())
print(f"\nU2R has only {support['U2R']} rows, so its recall estimates carry "
      "wide error bars.")

# %% [markdown]
# **The families split sharply by method type — and the picture is not what
# you might expect.**
#
# | Catches R2L / U2R well | Misses them entirely |
# |---|---|
# | Gaussian Mixture (0.91 / 1.00), Isolation Forest (0.75 / 0.87), DBSCAN (1.00 / 1.00), LOF (0.92 / 0.99) | K-Means (0.04 / 0.00), PCA reconstruction (0.00 / 0.00) |
#
# The dividing line is **whether the method models shape or position**:
# centroid-based (K-Means) and axis-aligned reconstruction (PCA) methods ask
# *"is this far from the average connection?"* — and an R2L intrusion buried
# inside an established session is not far from average, so it passes.
# Mixture models and isolation forests instead ask *"does this fit a learned
# sub-population?"*, and rare attack-shaped sub-populations get their own
# component or their own shallow tree path.
#
# Two caveats before reading too much into it:
#
# - **`U2R` has only 67 test rows**, so a recall of 1.00 means 67/67 — one
#   extra miss would swing it by 1.5 points.
# - The high-recall entries for DBSCAN and LOF come with precision of 0.71 and
#   0.65 respectively — they catch everything partly because they flag most of
#   everything (see §7b). Isolation Forest and Gaussian Mixture are the only
#   two that combine strong R2L/U2R recall with useful precision.

# %% [markdown]
# ## 7. Scorecard

# %%
scorecard = test.set_index("model").loc[order].copy()
scorecard["beats_f1_baseline"] = scorecard["f1"] > flag_all_f1
scorecard["beats_auc_random"] = scorecard["roc_auc"] > 0.55

rank = (scorecard[["roc_auc", "f1", "precision", "recall"]]
        .rank(ascending=False))
scorecard["mean_rank"] = rank.mean(axis=1).round(2)
scorecard = scorecard.sort_values("mean_rank")

display(scorecard[["roc_auc", "f1", "precision", "recall", "fit_seconds",
                   "mean_rank", "beats_f1_baseline", "beats_auc_random"]]
        .round(4))

print("\n=== Ranked by mean rank across the four test metrics ===")
for i, (m, r) in enumerate(scorecard.iterrows(), 1):
    print(f"{i}. {m:28s} AUC={r['roc_auc']:.3f}  F1={r['f1']:.3f}  "
          f"fit={r['fit_seconds']:.2f}s")

# %% [markdown]
# A caveat on `beats_f1_baseline`: the flag-everything baseline has
# **recall = 1.0 and precision = 0.569**, so its F1 of 0.725 is a surprisingly
# high bar. Beating it is necessary but nowhere near sufficient — a detector
# that raises an alert on every packet is useless even if its F1 is good.
#
# That pushes us to the metric that actually matters operationally.

# %% [markdown]
# ## 7b. The alert-budget view
#
# A SOC analyst has a fixed capacity: how many alerts per day can be triaged?
# The question becomes **"of the alerts raised, how many are real?"** —
# precision — at a given alert volume.

# %%
budget = test.copy()
# predicted_attacks / total test rows  (== TP+FP+FN+TN)
budget["alert_share"] = (budget["predicted_attacks"] /
                         (budget["true_positives"] + budget["false_positives"] +
                          budget["false_negatives"] + budget["true_negatives"]))

fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(data=budget, x="alert_share", y="precision", hue="model",
                s=170, ax=ax, palette="viridis")

for _, r in budget.iterrows():
    ax.annotate(r["model"], (r["alert_share"], r["precision"]),
                textcoords="offset points", xytext=(9, 5), fontsize=8.5)

ax.axhline(test_rate, ls="--", color="red", lw=1.4,
           label=f"flag-everything precision = {test_rate:.3f}")
ax.axvline(1.0, ls=":", color="grey", lw=1.2)
ax.set_xlabel("share of test connections raised as alerts")
ax.set_ylabel("precision (of alerts raised, how many are real)")
ax.set_title("Operational trade-off: alert volume vs alert quality")
ax.set_xlim(0, 1.05)
ax.set_ylim(0.5, 1.05)
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()

display(budget.sort_values("precision", ascending=False)
        [["model", "alert_share", "precision", "recall", "f1", "roc_auc"]]
        .round(4))

# %% [markdown]
# This reframes the ranking substantially:
#
# - **PCA reconstruction error** raises alerts on only **4.3%** of traffic and
#   **99.7% of them are real** — superb if alerts are expensive, useless if
#   you need to catch everything.
# - **K-Means** flags ~31% of traffic at **98.7% precision**.
# - **Isolation Forest / GMM** flag ~60% at ~78–80% precision — the balanced
#   middle.
# - **DBSCAN** flags **74.5%** of all connections at 71% precision.
#
# There is no single winner: the right method depends entirely on whether your
# constraint is *analyst time* (favour precision) or *missed intrusions*
# (favour recall).

# %% [markdown]
# ## 8. Verdict
#
# ### Two different questions, two different winners
#
# **Q1 — which model ranks attacks highest?** (threshold-free, ROC-AUC)
#
# | Rank | Method | Test AUC |
# |---|---|---|
# | 1 | PCA reconstruction error | **0.932** |
# | 2 | K-Means (k=5) | 0.928 |
# | 3 | K-Means (k=2) | 0.927 |
# | 4 | Gaussian Mixture | 0.888 |
# | 5 | Isolation Forest | 0.875 |
# | 6 | One-Class SVM | 0.796 |
# | 7 | DBSCAN | 0.789 |
# | 8 | Local Outlier Factor | 0.663 |
#
# **Q2 — which model is usable once you pick a threshold?** (F1 + precision)
#
# | Rank | Method | Test F1 | Precision | Alerts raised |
# |---|---|---|---|---|
# | 1 | **Isolation Forest** | **0.823** | 0.805 | 59.5% |
# | 2 | Gaussian Mixture | 0.806 | 0.773 | 62.0% |
# | 2 | DBSCAN | 0.806 | 0.711 | 74.5% |
# | 4 | One-Class SVM | 0.793 | 0.943 | 41.3% |
# | 5 | K-Means (k=5) | 0.727 | 0.984 | 33.4% |
# | 6 | Local Outlier Factor | 0.702 | 0.654 | 65.8% |
# | 7 | K-Means (k=2) | 0.699 | 0.988 | 31.2% |
# | 8 | PCA reconstruction error | 0.140 | 0.997 | 4.3% |
#
# ### The single recommendation
#
# **Isolation Forest.** It is the only method that is simultaneously top-tier
# on *both* questions (AUC 0.875, F1 0.823), runs on the **full 125,973 rows
# in 2.1 s** with no PCA or subsampling, and needs no post-hoc cluster
# labelling. Every other method either needs a smaller sample (OCSVM, LOF,
# GMM, DBSCAN), a manual threshold with poor recall (PCA), or a score that
# has to be constructed by hand (K-Means).
#
# **Runners-up, for specific constraints:**
#
# - **PCA reconstruction error** — best AUC *and* best precision at 1/50th the
#   cost. Choose it when false alarms are expensive and you can tolerate
#   catching only the most extreme 4%.
# - **Gaussian Mixture** — tied for best mean rank, with the added benefit of
#   a calibrated probability rather than a raw score.
# - **K-Means** — excellent ranker, but its default F1 sits at/below the
#   trivial baseline; it needs a better threshold than `contamination`
#   provides.
#
# ### What failed, and why
#
# - **DBSCAN** — its premise is that anomalies are *low-density*. In NSL-KDD
#   the attacks form their **own dense clusters**, so density is evidence of
#   attack, not of normality. It only clears the baseline by flagging 74.5% of
#   all traffic (notebook 03).
# - **Local Outlier Factor** — last on mean rank, AUC 0.663, and F1 0.702
#   which is *below* the flag-everything baseline. Fixing DBSCAN's absolute-`eps`
#   flaw was not enough; the density-ratio framing still doesn't fit this data.
#
# ### Honest limitations
#
# - All seven methods are **unsupervised**. Labels are used only to *score*
#   them — except post-hoc cluster naming in notebooks 02 and 08, which is
#   flagged as such there.
# - Thresholds were chosen against the training distribution. In production
#   you would set them from a validation window or an alert-volume budget,
#   never from the test set.
# - The flag-everything baseline (F1 0.725) is a weak bar: it has recall 1.0
#   and precision 0.569. Beating it proves little — see §7b for the metric that
#   matters.
# - NSL-KDD is from 2009 and its 41 features are hand-engineered. Encrypted
#   traffic, DNS tunnelling and living-off-the-land techniques are absent.
#   Treat this as a **methodology comparison**, not a claim about real-world
#   IDS accuracy.
# - **R2L and U2R are not uniformly hopeless** (§6): Isolation Forest and
#   Gaussian Mixture reach 0.75–1.00 recall on both. K-Means and PCA
#   reconstruction reach 0.00 — they are structurally incapable of spotting
#   attacks that sit close to the benign centroid. Choosing a method family
#   matters more here than tuning it.
# - `U2R` has just 67 test examples, so every U2R number in this notebook is a
#   rough estimate.

# %% [markdown]
# ---
#
# ## Project map
#
# | Notebook | Focus |
# |---|---|
# | [01](01_EDA_and_Preprocessing.ipynb) | Data validation, imbalance, feature separation, shared pipeline |
# | [02](02_KMeans_Clustering.ipynb) | K-Means, elbow + silhouette, cluster profiling |
# | [03](03_DBSCAN_Clustering.ipynb) | DBSCAN, k-distance, density assumption tested (and rejected) |
# | [04](04_Isolation_Forest.ipynb) | Isolation Forest, contamination sweep, feature importance |
# | [05](05_PCA_Dimensionality_Reduction.ipynb) | Variance analysis, loadings, reconstruction-error detector |
# | [06](06_One_Class_SVM.ipynb) | One-Class SVM, `nu` sweep, two fitting strategies |
# | [07](07_Local_Outlier_Factor.ipynb) | LOF, `n_neighbors` sweep, novelty mode |
# | [08](08_Gaussian_Mixture_Model.ipynb) | GMM, BIC/AIC model selection, soft assignment |
# | **09** | **Head-to-head comparison and verdict** |

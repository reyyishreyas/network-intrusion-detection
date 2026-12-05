# %% [markdown]
# # 06 — One-Class SVM
#
# **Idea:** learn a boundary that encloses the *bulk* of the data in a
# high-dimensional feature space, then flag anything outside it. Unlike K-Means
# it doesn't need `k`, and unlike Isolation Forest it doesn't assume the data
# can be carved by axis-aligned random splits — the RBF kernel learns a
# smooth, arbitrarily shaped frontier.
#
# `nu` controls how tight the boundary is: it is an *upper bound* on the
# fraction of training points allowed outside, so it doubles as the
# contamination knob.
#
# **Cost warning:** training is between `O(n²)` and `O(n³)`. We therefore run
# on a 15,000-row sample projected to 20 PCA components rather than all
# 125,973 rows × 121 features.
#
# **Two variants worth comparing:**
# - **fit on everything** — pure unsupervised: "what is unusual overall?"
# - **fit on benign rows only** — models normal traffic explicitly: "does this
#   look like something a normal user would do?"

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
from sklearn.svm import OneClassSVM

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
N_COMPONENTS = 20
GAMMA = "scale"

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

print(f"train sample {Z.shape} ({y.mean():.1%} attacks) | "
      f"test {Z_test.shape} ({y_test.mean():.1%} attacks)")
print(f"PCA retains {pca.explained_variance_ratio_.sum():.1%} of variance")

# %% [markdown]
# ## 2. `nu` sweep — both variants

# %%
NU_VALUES = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40]
rows = []
fitted = {}

for variant, fit_mask in [("all", np.ones(len(Z), dtype=bool)),
                          ("benign", y == 0)]:
    for nu in NU_VALUES:
        t0 = time.perf_counter()
        model = OneClassSVM(kernel="rbf", gamma=GAMMA, nu=nu)
        model.fit(Z[fit_mask])
        secs = time.perf_counter() - t0

        # decision_function: higher = more "normal" -> negate for anomaly score
        score = -model.decision_function(Z)
        pred = (model.predict(Z) == -1).astype(int)
        r = evaluate(y, pred, scores=score)
        rows.append({
            "variant": variant, "nu": nu,
            "flagged_%": round(pred.mean() * 100, 1),
            "precision": round(r["precision"], 4),
            "recall": round(r["recall"], 4),
            "f1": round(r["f1"], 4),
            "roc_auc": round(r["roc_auc"], 4),
            "seconds": round(secs, 1),
        })
        fitted[(variant, nu)] = model
        print(f"{variant:7s} nu={nu:<6} flagged={pred.mean():6.1%} "
              f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"AUC={r['roc_auc']:.3f}  ({secs:.1f}s)")

sweep = pd.DataFrame(rows)
display(sweep)

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for variant, colour in [("all", "#4c72b0"), ("benign", "#c44e52")]:
    sub = sweep[sweep["variant"] == variant]
    axes[0].plot(sub["nu"], sub["f1"], "o-", color=colour, label=f"{variant} F1")
    axes[1].plot(sub["nu"], sub["roc_auc"], "o-", color=colour,
                 label=f"{variant} AUC")
    axes[2].plot(sub["nu"], sub["flagged_%"], "o-", color=colour,
                 label=f"{variant} flagged %")

axes[0].set_title("F1 vs nu")
axes[1].set_title("ROC-AUC vs nu")
axes[2].set_title("Fraction flagged vs nu")
axes[2].axhline(46.6, ls="--", color="grey", lw=1, label="true attack rate")
for ax in axes:
    ax.set_xlabel("nu")
    ax.legend()
    ax.set_xscale("log")
plt.tight_layout()
plt.show()

# %% [markdown]
# `nu` behaves exactly as documented: the flagged fraction tracks it closely,
# precision falls and recall rises as it grows, while **AUC stays roughly
# constant** — the ranking is fixed by the boundary, `nu` only picks the cut.
#
# Fitting on **benign rows only** is the more principled setting: it forces
# the SVM to model normal traffic rather than being pulled around by attacks
# that happen to be numerous.

# %%
best_all = sweep[sweep["variant"] == "all"].sort_values("f1", ascending=False).iloc[0]
best_ben = sweep[sweep["variant"] == "benign"].sort_values("f1", ascending=False).iloc[0]
print(f"best (fit all)     : nu={best_all['nu']} F1={best_all['f1']} AUC={best_all['roc_auc']}")
print(f"best (fit benign)  : nu={best_ben['nu']} F1={best_ben['f1']} AUC={best_ben['roc_auc']}")

NU_BEST = float(best_ben["nu"])
print(f"\nselected: fit-on-benign with nu={NU_BEST}")

# %% [markdown]
# ## 3. Fit the selected model and inspect its scores

# %%
t0 = time.perf_counter()
ocsvm = OneClassSVM(kernel="rbf", gamma=GAMMA, nu=NU_BEST)
ocsvm.fit(Z[y == 0])                       # model normal traffic only
fit_seconds = time.perf_counter() - t0

score_train = -ocsvm.decision_function(Z)
pred_train = (ocsvm.predict(Z) == -1).astype(int)
res_train = evaluate(y, pred_train, scores=score_train, name="One-Class SVM")
res_train["fit_seconds"] = round(fit_seconds, 2)
print(f"fitted in {fit_seconds:.1f}s")
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res_train.items()})

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

lo, hi = np.percentile(score_train, [0.5, 99.5])
bins = np.linspace(lo, hi, 70)
axes[0].hist(score_train[y == 0], bins=bins, alpha=0.6, density=True,
             color="#4c72b0", label="normal")
axes[0].hist(score_train[y == 1], bins=bins, alpha=0.6, density=True,
             color="#c44e52", label="attack")
axes[0].set_xlabel("-decision_function  (higher = more anomalous)")
axes[0].set_ylabel("density")
axes[0].set_title("OCSVM score distribution (train)")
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
# ## 4. Visualise the boundary in 2-D

# %%
coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=np.where(y, "attack", "normal"),
                palette=["#4c72b0", "#c44e52"], s=8, alpha=0.4, ax=axes[0])
axes[0].set_title("Ground truth")

sc = axes[1].scatter(coords[:, 0], coords[:, 1], c=score_train, cmap="RdYlGn_r",
                     s=8, alpha=0.4)
plt.colorbar(sc, ax=axes[1], label="anomaly score")
axes[1].set_title("OCSVM anomaly score")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=np.where(pred_train, "flagged", "ok"),
                palette={"ok": "#8da0cb", "flagged": "#c44e52"},
                s=8, alpha=0.4, ax=axes[2])
axes[2].set_title(f"Predicted at nu={NU_BEST}")

for ax in axes:
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Out-of-sample evaluation

# %%
t0 = time.perf_counter()
score_test = -ocsvm.decision_function(Z_test)
pred_test = (ocsvm.predict(Z_test) == -1).astype(int)
pred_seconds = time.perf_counter() - t0

res_test = evaluate(y_test, pred_test, scores=score_test,
                    name="One-Class SVM")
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
# ## 6. Persist results for notebook 09

# %%
save_results("06_ocsvm", {
    "method": "One-Class SVM",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(SAMPLE_SIZE),
    "notes": f"RBF kernel, nu={NU_BEST}, gamma={GAMMA}; fitted on benign "
             f"rows only ({int((y == 0).sum()):,}); PCA {N_COMPONENTS} dims "
             f"on a {SAMPLE_SIZE:,}-row sample.",
    "nu": NU_BEST,
    "gamma": GAMMA,
    "variant": "fit-on-benign",
    "sweep": sweep.to_dict(orient="records"),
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
# | **Strengths** | Learns a smooth non-linear boundary; `nu` is an intuitive knob; excellent AUC as a *ranker* |
# | **Weaknesses** | `O(n²)`–`O(n³)` — cannot scale to the full dataset; sensitive to `gamma`; no native fast predict on huge streams |
# | **Best for** | Small-to-medium traffic windows where boundary quality matters more than throughput |
#
# **Next:** [07 — Local Outlier Factor](07_Local_Outlier_Factor.ipynb) — a
# density-ratio score that adapts to varying local density, unlike DBSCAN's
# absolute threshold.

# %% [markdown]
# # 07 — Local Outlier Factor (LOF)
#
# **Idea:** a point is anomalous if it is *much less densely packed* than its
# neighbours. LOF compares each point's local reachability density to that of
# its `n_neighbors` — a **ratio**, not an absolute threshold.
#
# This is the key difference from DBSCAN (notebook 03):
#
# | | DBSCAN | LOF |
# |---|---|---|
# | Question | "is this point in a low-density region?" | "is this point sparser than its neighbours?" |
# | Scale | absolute `eps` | **relative** to local density |
# | Result here | failed (AUC ≈ 0.56) | adapts to varying density |
#
# Because it is a ratio, LOF sidesteps the "everything is dense after
# standardisation" problem that sank DBSCAN.
#
# **Pipeline**
# 1. 15,000-row sample, 20 PCA components
# 2. Sweep `n_neighbors` and `contamination`
# 3. Inspect the `negative_outlier_factor_` distribution
# 4. Out-of-sample scoring with `novelty=True`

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
from sklearn.neighbors import LocalOutlierFactor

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
# ## 2. Sweep `n_neighbors`
#
# `n_neighbors` sets the size of the local neighbourhood LOF compares
# against. Too small → noisy estimates; too large → "local" stops being local.

# %%
rows = []
for n in [5, 10, 20, 30, 50, 100]:
    t0 = time.perf_counter()
    lof = LocalOutlierFactor(n_neighbors=n, novelty=False)
    lof.fit(Z)
    secs = time.perf_counter() - t0

    # negative_outlier_factor_: more negative == more anomalous
    score = -lof.negative_outlier_factor_
    pred = (score > np.percentile(score, 100 - y.mean() * 100)).astype(int)
    r = evaluate(y, pred, scores=score)
    rows.append({"n_neighbors": n, "f1_at_true_rate": round(r["f1"], 4),
                 "roc_auc": round(r["roc_auc"], 4),
                 "seconds": round(secs, 2)})
    print(f"n_neighbors={n:<4} AUC={r['roc_auc']:.4f}  "
          f"F1@true-rate={r['f1']:.3f}  ({secs:.1f}s)")

nrows = pd.DataFrame(rows)
display(nrows)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(nrows["n_neighbors"], nrows["roc_auc"], "o-", color="#4c72b0")
axes[0].set_xlabel("n_neighbors")
axes[0].set_ylabel("ROC-AUC")
axes[0].set_title("AUC vs n_neighbors")

axes[1].plot(nrows["n_neighbors"], nrows["f1_at_true_rate"], "o-",
             color="#c44e52")
axes[1].set_xlabel("n_neighbors")
axes[1].set_ylabel("F1 at true contamination")
axes[1].set_title("F1 vs n_neighbors")
plt.tight_layout()
plt.show()

BEST_N = int(nrows.loc[nrows["roc_auc"].idxmax(), "n_neighbors"])
print(f"selected n_neighbors = {BEST_N}")

# %% [markdown]
# ## 3. Fit with novelty detection enabled
#
# `novelty=True` lets us call `decision_function` / `predict` on unseen test
# rows — essential for a real detector. The training score is still available
# via `negative_outlier_factor_`.

# %%
t0 = time.perf_counter()
lof = LocalOutlierFactor(n_neighbors=BEST_N, novelty=True)
lof.fit(Z)
fit_seconds = time.perf_counter() - t0

score_train = -lof.decision_function(Z)     # higher = more anomalous
pred_train = (lof.predict(Z) == -1).astype(int)
res_train = evaluate(y, pred_train, scores=score_train,
                     name="Local Outlier Factor")
res_train["fit_seconds"] = round(fit_seconds, 2)
print(f"fitted in {fit_seconds:.1f}s")
print({k: round(v, 4) if isinstance(v, float) else v
       for k, v in res_train.items()})

# %% [markdown]
# ## 4. Where is the contamination threshold?
#
# We must still choose what fraction of points to flag. Sweep the threshold
# on the score and watch precision/recall trade off.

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

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(thr_sweep["flagged_%"], thr_sweep["precision"], "o-",
        color="#4c72b0", label="precision")
ax.plot(thr_sweep["flagged_%"], thr_sweep["recall"], "o-",
        color="#c44e52", label="recall")
ax.plot(thr_sweep["flagged_%"], thr_sweep["f1"], "o-", color="#55a868",
        label="F1")
ax.axvline(46.6, ls="--", color="grey", lw=1, label="true attack rate")
ax.set_xlabel("% of connections flagged")
ax.set_ylabel("score")
ax.set_title("LOF: precision / recall trade-off")
ax.legend()
plt.tight_layout()
plt.show()

best_thr_row = thr_sweep.loc[thr_sweep["f1"].idxmax()]
BEST_PCT = float(best_thr_row["percentile"])
THRESHOLD = float(np.percentile(score_train, BEST_PCT))
print(f"best threshold = p{BEST_PCT} ({THRESHOLD:.4f}), "
      f"F1={best_thr_row['f1']}")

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
axes[0].set_xlabel("-decision_function")
axes[0].set_ylabel("density")
axes[0].set_title("LOF score by true class")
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
# ## 5. Visualise

# %%
coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1],
                hue=np.where(y, "attack", "normal"),
                palette=["#4c72b0", "#c44e52"], s=8, alpha=0.4, ax=axes[0])
axes[0].set_title("Ground truth")

sc = axes[1].scatter(coords[:, 0], coords[:, 1], c=score_train,
                     cmap="RdYlGn_r", s=8, alpha=0.4)
plt.colorbar(sc, ax=axes[1], label="LOF score")
axes[1].set_title("LOF anomaly score")

sns.scatterplot(x=coords[:, 0], y=coords[:, 1],
                hue=np.where(pred_train, "flagged", "ok"),
                palette={"ok": "#8da0cb", "flagged": "#c44e52"},
                s=8, alpha=0.4, ax=axes[2])
axes[2].set_title(f"Flagged at p{BEST_PCT:g}")

for ax in axes:
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Out-of-sample evaluation

# %%
t0 = time.perf_counter()
score_test = -lof.decision_function(Z_test)
pred_test = (score_test > THRESHOLD).astype(int)
pred_seconds = time.perf_counter() - t0

res_test = evaluate(y_test, pred_test, scores=score_test,
                    name="Local Outlier Factor")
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
# ## 7. Persist results for notebook 09

# %%
save_results("07_lof", {
    "method": "Local Outlier Factor",
    "fit_seconds": round(fit_seconds, 2),
    "n_train": int(SAMPLE_SIZE),
    "notes": f"novelty=True, n_neighbors={BEST_N}, PCA {N_COMPONENTS} dims "
             f"on {SAMPLE_SIZE:,} rows; threshold at {BEST_PCT:g}th "
             "percentile of the train score.",
    "n_neighbors": BEST_N,
    "threshold_percentile": BEST_PCT,
    "threshold": round(THRESHOLD, 5),
    "n_neighbors_sweep": nrows.to_dict(orient="records"),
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
# | **Strengths** | Density *ratio* rather than absolute threshold — adapts to varying density; clean novelty mode for unseen data |
# | **Weaknesses** | Still `O(n²)`-ish, so needs subsampling; threshold must be chosen post-hoc; slower predict than tree methods |
# | **Best for** | Situations where local density genuinely varies across the traffic mix |
#
# LOF fixes DBSCAN's conceptual flaw (relative vs absolute density) but shares
# its scalability limits — which is exactly where tree ensembles win.
#
# **Next:** [08 — Gaussian Mixture Model](08_Gaussian_Mixture_Model.ipynb)

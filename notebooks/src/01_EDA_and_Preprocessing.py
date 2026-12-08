# %% [markdown]
# # 01 — Exploratory Data Analysis & Preprocessing
#
# **Dataset:** [NSL-KDD Network Intrusion Dataset](https://www.unb.ca/cic/datasets/nsl.html)
# **Goal:** understand the connection-level features before feeding them to the
# unsupervised detectors in notebooks 02–09.
#
# NSL-KDD is a cleaned re-issue of the KDD'99 cup data. Each row is a single
# network connection described by **41 features** covering:
#
# | Block | Features |
# |---|---|
# | Basic | `duration`, `protocol_type`, `service`, `flag` |
# | Content | `hot`, `num_failed_logins`, `logged_in`, `root_shell`, … |
# | Time-based traffic | `count`, `srv_count`, `serror_rate`, `rerror_rate`, … |
# | Host-based traffic | `dst_host_count`, `dst_host_srv_count`, `dst_host_*` |
#
# Labels are attack **names** (40 distinct values) which group into 4 families
# — *DoS*, *Probe*, *R2L*, *U2R* — plus `normal`.
#
# **This notebook covers**
# 1. Loading and validating both splits
# 2. Class imbalance and attack-family mix
# 3. Categorical structure (protocol / service / flag)
# 4. Which features actually separate attacks from benign traffic
# 5. Distribution shape, skew and constant columns
# 6. The featurisation pipeline shared by every later notebook

# %%
from __future__ import annotations

import sys
from pathlib import Path

for _p in [Path.cwd(), *Path.cwd().parents]:
    if (_p / "src" / "nslkdd.py").exists():
        sys.path.insert(0, str(_p))
        break

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.nslkdd import (
    CATEGORY_NAMES,
    CATEGORICAL,
    COLUMNS,
    ATTACK_CATEGORY,
    add_labels,
    load_split,
    prepare,
    save_results,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (9, 5)})
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 160)

print(f"numpy {np.__version__} | pandas {pd.__version__}")

# %% [markdown]
# ## 1. Load and validate
#
# `load_split` gives us named columns straight away (the raw files are
# headerless), and `add_labels` derives the binary `is_attack` flag plus the
# four-family `category`.

# %%
train_raw = load_split("train")
test_raw = load_split("test")

train = add_labels(train_raw)
test = add_labels(test_raw)

print(f"train: {train.shape[0]:,} rows x {train.shape[1]} columns")
print(f"test : {test.shape[0]:,} rows x {test.shape[1]} columns")

# %%
train.head()

# %%
# Structural sanity checks ------------------------------------------------
missing = train.isna().sum()
print("Missing values in train:", int(missing.sum()))

dupes = int(train.drop(columns=["label", "difficulty"]).duplicated().sum())
print(f"Duplicate feature rows: {dupes}")

constant = [c for c in COLUMNS if c in train and train[c].nunique() == 1]
print("Constant columns:", constant)

dtypes = train.dtypes.value_counts()
print("\nColumn types:")
print(dtypes)

# %% [markdown]
# Two things to note:
#
# - **No missing values** and essentially no duplicated rows — one of the
#   improvements NSL-KDD made over KDD'99.
# - **`num_outbound_cmds` is constant (always 0)** and `difficulty` is a
#   labelling artifact, not a feature. Both are dropped by `prepare()`.

# %% [markdown]
# ## 2. Class imbalance
#
# This is an *unsupervised* study — models never see the labels — but we still
# need them to score how well the discovered anomalies line up with reality.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

counts = train["is_attack"].map({0: "normal", 1: "attack"}).value_counts()
colors = ["#4c72b0", "#c44e52"]
axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%",
            colors=colors, startangle=90, wedgeprops={"edgecolor": "white"})
axes[0].set_title("Binary class balance (train)")

order = CATEGORY_NAMES
sns.countplot(data=train, y="category", order=order, hue="category",
              palette="Set2", legend=False, ax=axes[1])
axes[1].set_title("Attack family distribution (train)")
axes[1].set_xlabel("connections")

plt.tight_layout()
plt.show()

# %%
print("Train label mix:")
print(train["category"].value_counts().reindex(order))
print()
print("Test label mix:")
print(test["category"].value_counts().reindex(order))

# %% [markdown]
# **Severe imbalance.** `normal` is ~53% of train; `U2R` has just **52** rows
# (0.04%). Any detector that only ever predicts "normal" scores 53% accuracy —
# so accuracy is a useless metric here and we will lean on **precision /
# recall / F1 / ROC-AUC** instead.
#
# The test split is deliberately harder: the attack share jumps from 46% to
# **57%**, and 17 attack types appear *only* in test (including `worm`,
# `apache2`, `udpstorm`). A model that merely memorises train labels will fail.

# %%
top_labels = train["label"].value_counts().head(20)

fig, ax = plt.subplots(figsize=(9, 6))
sns.barplot(x=top_labels.values, y=top_labels.index, hue=top_labels.index,
            palette="rocket", legend=False, ax=ax)
ax.set_title("Top 20 attack labels (train)")
ax.set_xlabel("connections")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

# %% [markdown]
# `neptune`, `smurf` and `normal` dominate. Notice how the tail is extremely
# long — 20 of the 40 labels cover only a few thousand rows combined.

# %% [markdown]
# ## 3. Categorical structure
#
# `protocol_type`, `service` and `flag` are the only non-numeric columns.
# `protocol_type` and `flag` are low-cardinality; `service` has 70 values.

# %%
for col in CATEGORICAL:
    print(f"{col}: {train[col].nunique()} unique -> {sorted(train[col].unique())[:12]} ...")

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Protocol x class
proto = (train.groupby(["protocol_type", "is_attack"]).size()
         .rename("n").reset_index())
proto["is_attack"] = proto["is_attack"].map({0: "normal", 1: "attack"})
sns.barplot(data=proto, x="protocol_type", y="n", hue="is_attack",
            palette=colors, ax=axes[0])
axes[0].set_title("Protocol type by class")
axes[0].set_xlabel("")
axes[0].set_ylabel("connections")

# Flag x class (top 10 flags by volume)
flag = (train.groupby(["flag", "is_attack"]).size()
        .rename("n").reset_index())
top_flags = (train["flag"].value_counts().head(10).index)
flag = flag[flag["flag"].isin(top_flags)]
flag["is_attack"] = flag["is_attack"].map({0: "normal", 1: "attack"})
sns.barplot(data=flag, x="n", y="flag", hue="is_attack",
            palette=colors, ax=axes[1])
axes[1].set_title("Connection flags by class (top 10)")
axes[1].set_xlabel("connections")
axes[1].set_ylabel("")

plt.tight_layout()
plt.show()

# %%
# Attack families per protocol
ct = pd.crosstab(train["category"], train["protocol_type"]).reindex(order)
display(ct)
display((ct.div(ct.sum(axis=0), axis=1) * 100).round(1).add_suffix(" %"))

# %% [markdown]
# Clear structural signatures:
#
# - **ICMP traffic in this dataset is always malicious** (100% attack) — it is
#   almost entirely `smurf` DoS.
# - **UDP** skews heavily malicious too, while **TCP** is majority benign.
# - Flags `S0` (SYN sent, no reply) and `REJ` are attack-dominated; `SF`
#   (normal establishment) is majority benign.
#
# These are exactly the kind of rules a clusterer should rediscover on its own.

# %% [markdown]
# ## 4. Which features separate attacks?
#
# Since we *do* have labels for evaluation, we can measure separation directly
# with point-biserial correlation against `is_attack`, then compare the
# distributions of the most discriminating numeric features.

# %%
numeric = train.select_dtypes(include=[np.number]).drop(
    columns=[c for c in ["difficulty"] if c in train], errors="ignore")
numeric = numeric.drop(columns=["is_attack"], errors="ignore")

corr = numeric.corrwith(train["is_attack"]).sort_values(key=abs, ascending=False)
print("Top 12 features by |correlation with is_attack|")
print(corr.head(12).round(3))

# %%
fig, ax = plt.subplots(figsize=(9, 6))
top = corr.head(12)
sns.barplot(x=top.values, y=top.index, hue=np.sign(top.values),
            palette={-1.0: "#4c72b0", 1.0: "#c44e52"}, legend=False, ax=ax)
ax.axvline(0, color="black", lw=0.8)
ax.set_title("Correlation of each feature with the attack label")
ax.set_xlabel("Pearson r")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

# %%
key_features = ["src_bytes", "dst_bytes", "count", "dst_host_count",
                "same_srv_rate", "serror_rate"]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, col in zip(axes.ravel(), key_features):
    sample = train.sample(min(len(train), 20000), random_state=RANDOM_STATE)
    sns.histplot(data=sample, x=col, hue="category", kde=False,
                 bins=50, log_scale=(True, False), element="step",
                 ax=ax, legend=(col == key_features[0]))
    ax.set_title(f"{col} by class")
    ax.set_xlabel(col + "  (log scale)")

handles, labels_ = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
plt.tight_layout()
plt.show()

# %% [markdown]
# - **`src_bytes` / `dst_bytes`** are hugely separated: attacks tend to move
#   either nothing (probes) or enormous volumes (smurf/DoS floods).
# - **`count`** — connections to the same host in 2 seconds — spikes for DoS.
# - **`dst_host_count`** — connections to the same *destination host* — drops
#   for probing attacks that fan out across many hosts.

# %% [markdown]
# ## 5. Skew, spread and outliers

# %%
skew = numeric.skew().sort_values(ascending=False)
print("Most right-skewed features:")
print(skew.head(8).round(1))
print("\nLeast skewed:")
print(skew.tail(5).round(1))

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col in zip(axes, ["src_bytes", "dst_bytes", "duration"]):
    sns.boxplot(data=train, x="is_attack", y=col, showfliers=False,
                hue="is_attack", palette=colors, legend=False, ax=ax)
    ax.set_yscale("symlog")
    ax.set_xticklabels(["normal", "attack"])
    ax.set_title(f"{col} (symlog)")
plt.tight_layout()
plt.show()

print("\nPercentiles of src_bytes:")
print(train["src_bytes"].describe(percentiles=[.5, .9, .99, .999]).round(1))

# %% [markdown]
# Nearly every byte-count feature is **log-normal-ish with extreme tails** —
# the 99.9th percentile of `src_bytes` is orders of magnitude above the median.
# Two consequences for the rest of the project:
#
# 1. We **standardise** every feature (`StandardScaler`) so distance-based
#    methods (K-Means, DBSCAN, LOF) are not dominated by byte counts.
# 2. Heavy tails are exactly what an **Isolation Forest** exploits, so we keep
#    the raw skewed values available too rather than log-transforming blindly.

# %% [markdown]
# ## 6. The shared featurisation pipeline
#
# `prepare()` is the single source of truth for notebooks 02–09:
#
# - drops `num_outbound_cmds` and `difficulty`
# - one-hot encodes `protocol_type`, `service`, `flag`
# - applies `StandardScaler`
# - returns `X`, the binary `y` and integer-encoded `y_category`
#
# Because the test split contains services never seen during training, the
# helper **reindexes onto the training schema** and zero-fills unseen
# categories — otherwise `StandardScaler.transform` raises a shape error.

# %%
X_train, y_train, cat_train, scaler = prepare(train)
X_test, y_test, cat_test, _ = prepare(test, scaler=scaler)

print(f"X_train: {X_train.shape}   X_test: {X_test.shape}")

# Derive the numeric/one-hot split instead of hardcoding it.  prepare()
# prefixes encoded columns with protocol_type_/service_/flag_, and drops the
# always-zero num_outbound_cmds -- so there are 37 numeric, not 38.
onehot_cols = [c for c in X_train.columns
               if c.startswith(("protocol_type_", "service_", "flag_"))]
n_onehot = len(onehot_cols)
n_numeric = X_train.shape[1] - n_onehot
print(f"features = {X_train.shape[1]} "
      f"({n_numeric} numeric + {n_onehot} one-hot indicators)")
print(f"attack rate: train={y_train.mean():.3f}  test={y_test.mean():.3f}")

X_train_core, _, _, _ = prepare(train, core=True)
print(f"\ncompact 'core' subset: {X_train_core.shape[1]} features "
      f"(duration, bytes, connection & host statistics)")

# %%
X_train.describe().T.head(8).round(2)

# %%
# Persist the class balance so the comparison notebook can reference it.
summary = {
    "train_rows": int(len(train)),
    "test_rows": int(len(test)),
    "n_features": int(X_train.shape[1]),
    "n_core_features": int(X_train_core.shape[1]),
    "train_attack_rate": float(y_train.mean()),
    "test_attack_rate": float(y_test.mean()),
    "category_counts_train": train["category"].value_counts().reindex(order)
        .astype(int).to_dict(),
    "category_counts_test": test["category"].value_counts().reindex(order)
        .astype(int).to_dict(),
    "constant_columns": constant,
}
path = save_results("01_eda", {"method": "eda", "notes": summary,
                               "results": []})
print(f"wrote {path}")

# %% [markdown]
# ---
#
# ## Findings carried into the rest of the project
#
# | # | Finding | Consequence |
# |---|---|---|
# | 1 | No missing values, no duplicate rows, one constant column | Simple `StandardScaler` pipeline is enough |
# | 2 | 46.5% attacks in train vs 56.9% in test; 17 test-only attack types | Always report test-set metrics, never train only |
# | 3 | `U2R` has 52 train / 67 test examples | Per-family recall needed; F1 alone hides failures |
# | 4 | ICMP is 100% malicious; flags `S0`/`REJ` attack-dominated | Expect clusters to key on protocol & flag |
# | 5 | Byte counts span many orders of magnitude | Scaling is mandatory for distance-based models |
# | 6 | One-hot encoding gives 121 features (37 numeric + 84 categorical) | PCA is needed before DBSCAN / LOF / OCSVM |
#
# **Next:** [02 — K-Means Clustering](02_KMeans_Clustering.ipynb)

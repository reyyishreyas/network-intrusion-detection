# Network Intrusion Pattern Detection

Unsupervised machine learning for identifying unusual network traffic on the
**[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)** dataset.

Nine Jupyter notebooks, nine approaches, one comparison — each one executed
end-to-end so the charts and numbers below are reproducible from the committed
outputs.

> **Problem:** analyse connection duration, protocol type, byte counts and
> connection statistics, then detect and investigate unusual connections
> *without* using the labels for training.

---

## Results at a glance

Held-out **test split** (22,544 connections, 56.9% attacks) — the only split
containing attack types absent from training:

| Method | ROC-AUC | F1 | Precision | Recall | Alerts raised | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| **Isolation Forest** | 0.875 | **0.823** | 0.805 | 0.842 | 59.5% | 2.19 s |
| Gaussian Mixture | 0.888 | 0.806 | 0.773 | 0.842 | 62.0% | 6.24 s |
| DBSCAN | 0.789 | 0.806 | 0.711 | 0.930 | 74.5% | 0.05 s |
| One-Class SVM | 0.796 | 0.793 | 0.943 | 0.685 | 41.3% | 0.02 s |
| K-Means (k=5) | **0.928** | 0.727 | 0.984 | 0.577 | 33.4% | 1.05 s |
| Local Outlier Factor | 0.663 | 0.702 | 0.654 | 0.757 | 65.8% | 0.15 s |
| K-Means (k=2) | 0.927 | 0.699 | 0.988 | 0.541 | 31.2% | 1.05 s |
| PCA reconstruction error | **0.932** | 0.140 | **0.997** | 0.075 | 4.3% | 0.03 s |

**Baselines:** flag-everything F1 = **0.725** · random ROC-AUC = **0.500**

### Verdict

- **Isolation Forest** is the single recommendation — top-tier on *both*
  ranking quality and thresholded F1, runs on the **full 125,973 rows in
  2.1 s** with no PCA or subsampling, and needs no post-hoc labelling.
- **PCA reconstruction error** wins on AUC (0.932) and precision (0.997) at
  1/50th the cost — ideal when false alarms are expensive, useless when you
  need recall.
- **DBSCAN fails**, and the reason is instructive: it assumes anomalies are
  *low-density*, but NSL-KDD attacks form their **own dense clusters**. It
  only clears the baseline by flagging 74.5% of all traffic.
- **Local Outlier Factor** comes last (AUC 0.663, F1 below baseline) — fixing
  DBSCAN's absolute-`eps` flaw wasn't enough; the density framing itself
  doesn't fit this data.

---

## Notebooks

| # | Notebook | Techniques | Focus |
|---|---|---|---|
| 01 | [EDA & Preprocessing](notebooks/01_EDA_and_Preprocessing.ipynb) | — | Data validation, class imbalance, feature separation, shared pipeline |
| 02 | [K-Means](notebooks/02_KMeans_Clustering.ipynb) | K-Means, PCA | Elbow + silhouette, cluster profiling, why distance-to-centroid inverts |
| 03 | [DBSCAN](notebooks/03_DBSCAN_Clustering.ipynb) | DBSCAN | k-distance graph, grid search, **density assumption tested and rejected** |
| 04 | [Isolation Forest](notebooks/04_Isolation_Forest.ipynb) | Isolation Forest | Contamination sweep, score distributions, permutation importance |
| 05 | [PCA](notebooks/05_PCA_Dimensionality_Reduction.ipynb) | PCA | Variance analysis, loadings, reconstruction-error detector |
| 06 | [One-Class SVM](notebooks/06_One_Class_SVM.ipynb) | OCSVM | `nu` sweep, fit-on-all vs fit-on-benign |
| 07 | [Local Outlier Factor](notebooks/07_Local_Outlier_Factor.ipynb) | LOF | `n_neighbors` sweep, novelty mode, threshold selection |
| 08 | [Gaussian Mixture](notebooks/08_Gaussian_Mixture_Model.ipynb) | GMM | BIC/AIC model selection, soft assignment, mixture contours |
| 09 | [**Comparison**](notebooks/09_Comparison_of_All_Methods.ipynb) | — | Head-to-head, alert-budget analysis, verdict |

Each notebook is self-contained but shares [`src/nslkdd.py`](src/nslkdd.py),
which guarantees identical splits, column names, encoding and metrics across
every experiment.

---

## Key findings

1. **Accuracy is meaningless here.** 46.5% of train is malicious, so a model
   predicting "attack" for everything scores 46.5% accuracy and F1 0.725.
   Everything is reported as precision / recall / F1 / ROC-AUC instead.
2. **Ranking and thresholding are different skills.** PCA ranks best (AUC
   0.932) yet has the worst F1 (0.140) — its default threshold only flags the
   most extreme 4%. K-Means ranks 0.927 but cuts at F1 0.699.
3. **Method family matters more than tuning.** Isolation Forest and GMM reach
   0.75–1.00 recall on R2L/U2R; K-Means and PCA reconstruction reach 0.00 —
   they cannot see attacks sitting near the benign centroid.
4. **The density lens is wrong for this data.** Both DBSCAN and LOF
   underperform, because attacks here are dense, not sparse.
5. **17 attack types appear only in the test split** (`worm`, `apache2`,
   `udpstorm`, …), so train-only metrics overstate performance.

---

## Getting started

```bash
git clone https://github.com/reyyishreyas/network-intrusion-detection.git
cd network-intrusion-detection

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook notebooks/
```

The NSL-KDD raw files are already in `data/`, so the notebooks run straight
away. If you ever need to re-fetch them:

```bash
python scripts/download_data.py     # skips files already present
```

To re-run everything and regenerate the cached metrics:

```bash
python scripts/build_notebooks.py            # notebooks/src/*.py -> *.ipynb
for nb in notebooks/*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

> **Note:** `build_notebooks.py` rewrites `notebooks/*.ipynb` from the
> `# %%`-delimited sources in `notebooks/src/`, *clearing outputs*. Always
> build first, then execute.

### Project layout

```
network-intrusion-detection/
├── README.md
├── requirements.txt
├── data/                       # NSL-KDD raw files (committed, ~22 MB)
│   ├── KDDTrain+.txt           # 125,973 rows
│   ├── KDDTest+.txt            #  22,544 rows
│   └── KDDTrain+_20Percent.txt #  25,192 rows
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb        # executed, with outputs
│   ├── 02_KMeans_Clustering.ipynb
│   ├── ...                                   # 03 - 08
│   ├── 09_Comparison_of_All_Methods.ipynb
│   └── src/                      # notebook sources (# %% cell markers)
├── outputs/                      # cached metrics consumed by notebook 09
├── scripts/
│   ├── download_data.py
│   └── build_notebooks.py
└── src/
    └── nslkdd.py                 # shared loading / featurisation / metrics
```

---

## Dataset

**NSL-KDD** — 125,973 training and 22,544 test connections, 41 features plus
label and difficulty level. A cleaned re-issue of KDD'99 that removes
redundant and duplicate records.

- Official page: <https://www.unb.ca/cic/datasets/nsl.html>
- The three raw `.txt` files are **committed in [`data/`](data/)**, mirrored
  from [`jmnwong/NSL-KDD-Dataset`](https://github.com/jmnwong/NSL-KDD-Dataset)
  because the official download sits behind an interactive page.

Attack families used throughout:

| Family | Meaning | Train | Test |
|---|---|---:|---:|
| DoS | Denial of service | 45,927 | 7,167 |
| Probe | Scanning / reconnaissance | 11,656 | 2,421 |
| R2L | Remote-to-local access attempts | 995 | 3,178 |
| U2R | User-to-root privilege escalation | 52 | 67 |
| normal | Benign | 67,343 | 9,711 |

---

## Caveats

- These are **methodology comparisons**, not claims about production IDS
  accuracy. NSL-KDD is from 2009; encrypted traffic, DNS tunnelling and
  living-off-the-land techniques are absent from it.
- Labels are used **only to score** the models, never to fit them — with one
  disclosed exception: cluster-to-class naming in notebooks 02 and 08.
- Thresholds are chosen post-hoc against the training distribution. In
  production you would set them from a validation window or an alert-volume
  budget, never from the test set.
- `U2R` has 67 test examples, so its recall numbers carry wide error bars.

"""Shared helpers for the NSL-KDD network intrusion detection notebooks.

The nine notebooks in ``notebooks/`` all load and featurise the data through
this module so that every experiment is comparable: same splits, same column
names, same encoding, same metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

#: The 41 NSL-KDD features plus the attack label and the difficulty level.
COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

#: ``num_outbound_cmds`` is constant (always 0) and carries no signal.
DROP_COLUMNS = ["num_outbound_cmds", "difficulty"]

#: Attack name -> one of the four attack families used by the NSL-KDD authors
#: (plus ``normal``).  Covers all 40 labels present in the train and test set.
ATTACK_CATEGORY = {
    "normal": "normal",
    # Denial of Service
    "apache2": "DoS",
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "processtable": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",
    # Probing / reconnaissance
    "ipsweep": "Probe",
    "mscan": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "saint": "Probe",
    "satan": "Probe",
    # Remote to local (unauthorised access attempts)
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "httptunnel": "R2L",
    "imap": "R2L",
    "mailbomb": "R2L",
    "multihop": "R2L",
    "named": "R2L",
    "phf": "R2L",
    "sendmail": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    # User to root (privilege escalation)
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "ps": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}

#: A compact subset highlighted in the problem statement: connection duration,
#: byte counts and the per-connection / per-destination-host statistics.
CORE_FEATURES = [
    "duration",
    "protocol_type",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "serror_rate",
    "rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_serror_rate",
    "dst_host_rerror_rate",
]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _find_data_file(name: str) -> Path:
    """Return the path to a raw data file, searching upward from this module."""
    for base in (DATA_DIR, Path.cwd(), *Path.cwd().parents):
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
        if (base / name).exists():
            return base / name
    raise FileNotFoundError(
        f"Could not find {name!r}. Run `python scripts/download_data.py` first."
    )


def load_split(split: str = "train", *, sample: int | None = None,
               random_state: int = 42) -> pd.DataFrame:
    """Load an NSL-KDD split as a labelled DataFrame.

    Parameters
    ----------
    split:
        ``"train"`` (KDDTrain+.txt, 125,973 rows), ``"test"`` (KDDTest+.txt,
        22,544 rows) or ``"train20"`` (the 20% subset, 25,192 rows).
    sample:
        If given, randomly draw this many rows without replacement.
    """
    names = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt",
             "train20": "KDDTrain+_20Percent.txt"}
    if split not in names:
        raise ValueError(f"split must be one of {sorted(names)}, got {split!r}")

    df = pd.read_csv(_find_data_file(names[split]), header=None, names=COLUMNS)
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=random_state).reset_index(drop=True)
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``is_attack`` (binary) and ``category`` (4 families + normal)."""
    out = df.copy()
    out["is_attack"] = (out["label"] != "normal").astype(np.int8)
    unknown = set(out["label"].unique()) - set(ATTACK_CATEGORY)
    if unknown:
        raise KeyError(f"Unmapped attack labels: {sorted(unknown)}")
    out["category"] = out["label"].map(ATTACK_CATEGORY)
    return out


# --------------------------------------------------------------------------
# Featurisation
# --------------------------------------------------------------------------

def prepare(df: pd.DataFrame, *, core: bool = False, scale: bool = True,
            onehot: bool = True, scaler: StandardScaler | None = None
            ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, StandardScaler | None]:
    """Turn raw NSL-KDD rows into a numeric matrix suitable for ML.

    Returns ``(X, y_binary, y_category_codes, scaler)`` where ``y_binary`` is
    1 for an attack and ``y_category_codes`` are integer codes ordered as
    ``["DoS", "Probe", "R2L", "U2R", "normal"]``.
    """
    work = add_labels(df)

    feature_cols = [c for c in (CORE_FEATURES if core else COLUMNS)
                    if c in work.columns and c not in DROP_COLUMNS + ["label"]]
    X = work[feature_cols].copy()

    # Categorical columns -> one-hot indicators.
    cats = [c for c in CATEGORICAL if c in X.columns]
    if onehot:
        X = pd.get_dummies(X, columns=cats, prefix=cats, dtype=np.float64)
    else:
        for c in cats:
            X[c] = X[c].astype("category").cat.codes.astype(np.float64)

    X = X.astype(np.float64)

    if scale:
        if scaler is None:
            scaler = StandardScaler()
            X_values = scaler.fit_transform(X)
        else:
            # The test split contains services/flags never seen in train, so
            # the one-hot blocks differ in width.  Reindex onto the training
            # schema and zero-fill the unseen categories.
            X = X.reindex(columns=list(scaler.feature_names_in_), fill_value=0.0)
            X_values = scaler.transform(X)
        X = pd.DataFrame(X_values, columns=X.columns, index=X.index)

    y_bin = work["is_attack"].to_numpy()
    y_cat = work["category"].map(
        {"DoS": 0, "Probe": 1, "R2L": 2, "U2R": 3, "normal": 4}
    ).to_numpy()
    return X, y_bin, y_cat, scaler


CATEGORY_NAMES = ["DoS", "Probe", "R2L", "U2R", "normal"]


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
             scores: np.ndarray | None = None, *, name: str = "model") -> dict:
    """Score a binary detector (1 = attack) against the ground truth.

    ``scores`` is an optional continuous anomaly score where *higher* means
    more anomalous; when supplied ROC-AUC is reported too.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    result = {
        "model": name,
        "precision": p,
        "recall": r,
        "f1": f1,
        "accuracy": float((y_true == y_pred).mean()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "predicted_attacks": int(y_pred.sum()),
        "actual_attacks": int(y_true.sum()),
    }
    if scores is not None:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    return result


def detection_by_category(y_true_cat: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Per-attack-family detection rate (recall) for a binary detector."""
    rows = []
    for code, name in enumerate(CATEGORY_NAMES):
        mask = np.asarray(y_true_cat) == code
        if mask.sum() == 0:
            continue
        rows.append({
            "category": name,
            "support": int(mask.sum()),
            "detected": int(np.asarray(y_pred)[mask].sum()),
            "recall": float(np.asarray(y_pred)[mask].mean()),
        })
    return pd.DataFrame(rows)


def map_clusters(clusters: np.ndarray, y_true: np.ndarray,
                 n_clusters: int) -> tuple[np.ndarray, dict[int, int]]:
    """Name each cluster 0/1 by agreement with the ground truth.

    Unsupervised clusters come back with arbitrary integer ids, so to score
    them as a binary detector we post-hoc label each cluster by whichever
    class its members mostly belong to (Hungarian assignment on the
    contingency table).  **Labels are used only for naming, never for
    fitting** -- the clustering itself never sees them.
    """
    from scipy.optimize import linear_sum_assignment

    clusters = np.asarray(clusters)
    y_true = np.asarray(y_true).astype(int)
    contingency = np.zeros((n_clusters, 2))
    for c in range(n_clusters):
        members = clusters == c
        contingency[c, 0] = (y_true[members] == 0).sum()
        contingency[c, 1] = (y_true[members] == 1).sum()

    rows, cols = linear_sum_assignment(-contingency)
    mapping = {int(r): int(c) for r, c in zip(rows, cols)}
    for c in range(n_clusters):            # clusters with no assignment
        mapping.setdefault(c, int(contingency[c].argmax()))

    predicted = np.array([mapping[c] for c in clusters], dtype=int)
    return predicted, mapping


def results_table(records: list[dict]) -> pd.DataFrame:
    """Build a tidy comparison table from a list of :func:`evaluate` outputs."""
    df = pd.DataFrame(records)
    ordered = ["model", "accuracy", "precision", "recall", "f1"]
    ordered += ["roc_auc"] if "roc_auc" in df.columns else []
    ordered += [c for c in df.columns if c not in ordered]
    return df[ordered]


# --------------------------------------------------------------------------
# Result caching (notebook 09 aggregates these)
# --------------------------------------------------------------------------

def save_results(name: str, payload: dict) -> Path:
    """Persist one notebook's metrics to ``outputs/<name>.json``."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=_json_default))
    return path


def load_results(name: str) -> dict:
    """Read back a payload written by :func:`save_results`."""
    path = OUTPUT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run the corresponding notebook first."
        )
    return json.loads(path.read_text())


def load_all_results() -> pd.DataFrame:
    """Combine every ``outputs/*.json`` into one tidy comparison frame.

    Each payload is expected to expose a ``results`` list of dicts shaped like
    :func:`evaluate` output, plus scalar metadata such as ``method`` and
    ``fit_seconds``.
    """
    rows = []
    for path in sorted(OUTPUT_DIR.glob("*.json")):
        payload = json.loads(path.read_text())
        base = {
            "method": payload.get("method", path.stem),
            "fit_seconds": payload.get("fit_seconds"),
            "n_train": payload.get("n_train"),
            "notes": payload.get("notes", ""),
        }
        for rec in payload.get("results", []):
            rows.append({**base, **rec})
    if not rows:
        raise FileNotFoundError(
            "No result files in outputs/. Run notebooks 02-08 first."
        )
    return pd.DataFrame(rows)


def _json_default(obj):
    """Serialise numpy scalars/arrays that ``json`` does not handle."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")

"""Offline datasets, disjoint stratified splits and deterministic model pools."""

import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
import psutil

# New Windows versions may omit WMIC, which joblib otherwise calls to discover
# physical cores. Use the detected physical-core count without launching WMIC.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(psutil.cpu_count(logical=False) or 1))

from sklearn.datasets import load_breast_cancer, load_digits, load_wine, load_iris
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier


def load_data(name):
    if name == "dry_bean":
        folder = Path(__file__).resolve().parents[1] / "data" / "dry_bean"
        path = folder / "dataset.npz"
        if not path.exists():
            raise FileNotFoundError("Run python -m experiments.fetch_dry_bean first")
        provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["processed_sha256"]:
            raise ValueError("Dry Bean cached data checksum mismatch")
        with np.load(path) as record:
            return record["x"], record["y"]
    if name == "breast_cancer":
        data = load_breast_cancer()
        binary_labels = data.target
    elif name in {"digits", "digits_parity"}:
        data = load_digits()
        binary_labels = data.target % 2 if name == "digits_parity" else None
    elif name in {"wine", "iris"}:
        data = load_wine() if name == "wine" else load_iris()
        binary_labels = None
    else:
        raise ValueError(f"Unknown dataset: {name}")
    target = np.where(binary_labels == 1, 1, -1) if binary_labels is not None else data.target
    return np.asarray(data.data, dtype=np.float64), np.asarray(target, dtype=np.int32)


def split_indices(y, seed):
    train, hold = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(hold, test_size=0.5, stratify=y[hold], random_state=seed + 100000)
    return train, val, test


def train_pool(x, y, train, pool, size, seed):
    if pool not in {"bagging", "heterogeneous"}:
        raise ValueError(f"Unknown pool: {pool}")
    models, metadata = [], []
    # Pool recipe and RNG do not depend on selection budgets or method.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 401 if pool == "bagging" else 402]))
    n_classes = len(np.unique(y[train]))
    for model_id in range(size):
        model_seed = int(rng.integers(0, 2**31 - 1))
        family = (
            "tree" if pool == "bagging" else ("tree", "extra_tree", "logistic", "knn")[model_id % 4]
        )
        if pool == "bagging":
            model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=2, random_state=model_seed)
        elif family in {"tree", "extra_tree"}:
            tree_class = DecisionTreeClassifier if family == "tree" else ExtraTreeClassifier
            depth = [2, 4, 8, None][int(rng.integers(4))]
            model = tree_class(
                max_depth=depth,
                min_samples_leaf=int(rng.choice([1, 2, 4])),
                max_features=rng.choice([0.5, 0.8, 1.0]),
                random_state=model_seed,
            )
        elif family == "logistic":
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=float(10 ** rng.uniform(-2, 2)),
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=model_seed,
                ),
            )
        else:
            model = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(
                    n_neighbors=int(rng.choice([3, 5, 9, 15])),
                    weights=str(rng.choice(["uniform", "distance"])),
                    n_jobs=1,
                ),
            )
        # Require each bootstrap replicate to support all classes, including for logistic regression.
        for _ in range(100):
            sample = rng.choice(train, size=len(train), replace=True)
            if len(np.unique(y[sample])) == n_classes:
                break
        else:
            raise RuntimeError("Failed to draw a bootstrap sample containing every class")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x[sample], y[sample])
        models.append(model)
        metadata.append(
            {
                "model_id": model_id,
                "family": family,
                "seed": model_seed,
                "parameters": repr(model),
                "bootstrap_indices": sample.tolist(),
            }
        )
    return models, metadata


def predictions(models, x):
    return np.stack([model.predict(x) for model in models]).astype(np.int32)

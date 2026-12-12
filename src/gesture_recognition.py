import csv
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from utils.config import (
    DATA_FILE,
    FEATURE_COUNT,
    MODEL_FILE,
    MODEL_METADATA_FILE,
)

_MODEL_CACHE = {}


def _feature_columns():
    return [f"f{i}" for i in range(FEATURE_COUNT)]


def collect_sample(features, label, root):
    """Append a single 63-feature gesture sample and label to landmarks.csv."""
    values = list(map(float, features))
    if len(values) != FEATURE_COUNT:
        raise ValueError(
            f"Expected {FEATURE_COUNT} features, got {len(values)}."
        )

    clean_label = str(label).strip().upper()
    if not clean_label:
        raise ValueError("Label must not be empty.")

    path = Path(root) / DATA_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    new_file = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(_feature_columns() + ["label"])
        writer.writerow(values + [clean_label])


def load_collected_data(root):
    """Load collected samples DataFrame, returning None if missing or empty."""
    path = Path(root) / DATA_FILE
    if not path.exists() or path.stat().st_size == 0:
        return None

    data = pd.read_csv(path)
    expected_cols = _feature_columns() + ["label"]
    if not set(expected_cols).issubset(data.columns) or data.empty:
        return None

    data = data.dropna(subset=expected_cols).copy()
    if data.empty:
        return None

    data["label"] = data["label"].astype(str).str.strip().str.upper()
    return data


def get_sample_counts(root):
    """Return a sorted {label: count} mapping of collected samples."""
    data = load_collected_data(root)
    if data is None:
        return {}

    counts = data["label"].value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def train_model(root):
    """Train a RandomForestClassifier on collected samples and save it."""
    root_path = Path(root)
    data = load_collected_data(root_path)
    if data is None:
        print("No training data found.")
        return None

    n_classes = data["label"].nunique()
    if n_classes < 2:
        print("Collect at least two different gesture labels.")
        return None

    if data["label"].value_counts().min() < 2:
        print("Collect at least two samples per label.")
        return None

    X = data[_feature_columns()].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy()

    test_size = max(n_classes, int(round(0.2 * len(y))))
    if test_size >= len(y) or (len(y) - test_size) < n_classes:
        print("Collect more samples.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    model_path = root_path / MODEL_FILE
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    _MODEL_CACHE.pop(str(model_path.resolve()), None)

    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(y_test, predictions, zero_division=0)

    counts = {
        str(k): int(v)
        for k, v in data["label"].value_counts().sort_index().items()
    }
    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "total_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "accuracy": accuracy,
        "labels": list(counts.keys()),
        "sample_counts": counts,
    }
    metadata_path = root_path / MODEL_METADATA_FILE
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Model trained successfully!")
    print(f"Accuracy: {accuracy:.4f}")
    print(report)
    return metadata


def load_model(root):
    """Load the trained gesture classifier with mtime caching."""
    path = Path(root) / MODEL_FILE
    if not path.exists() or path.stat().st_size == 0:
        return None

    resolved = str(path.resolve())
    mtime_ns = path.stat().st_mtime_ns
    cached = _MODEL_CACHE.get(resolved)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]

    try:
        model = joblib.load(path)
    except Exception:
        return None

    _MODEL_CACHE[resolved] = (mtime_ns, model)
    return model


def predict_gesture(features, root, model=None):
    """Predict gesture label and confidence score from 63 normalized features."""
    clf = model if model is not None else load_model(root)
    if clf is None:
        return "No model", 0.0

    values = np.asarray(features, dtype=np.float32).reshape(1, -1)
    prediction = clf.predict(values)[0]

    if hasattr(clf, "predict_proba"):
        confidence = float(np.max(clf.predict_proba(values)))
    else:
        confidence = 1.0

    return str(prediction), confidence


from src.builtin_signs import classify_builtin_sign


def predict_builtin_gesture(results):
    """Predict one of 17+ built-in static signs from MediaPipe results."""
    return classify_builtin_sign(results)

import csv
import math
import time
from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from utils.config import (
    CONFIDENCE_THRESHOLD,
    FEATURE_COUNT,
    MOTION_DATA_FILE,
    MOTION_MODEL_FILE,
    MOTION_SEQ_LEN,
)

# Downsampled temporal pose frames + trajectory statistics
MOTION_SAMPLE_STEPS = 10
MOTION_FEATURE_COUNT = MOTION_SAMPLE_STEPS * FEATURE_COUNT + 4

_MOTION_MODEL_CACHE = {}


def sequence_to_motion_features(frames):
    """Convert a sequence of (wrist_x, wrist_y, palm_size, static_label, feat63) to 1D features."""
    if len(frames) < 2:
        return None

    indices = np.linspace(0, len(frames) - 1, MOTION_SAMPLE_STEPS, dtype=int)
    sampled = np.concatenate([frames[i]["features"] for i in indices]).astype(
        np.float32
    )

    xs = np.array([f["wrist_x"] for f in frames], dtype=np.float32)
    ys = np.array([f["wrist_y"] for f in frames], dtype=np.float32)
    palm = max(float(np.median([f["palm_size"] for f in frames])), 1e-4)

    dx = (xs[-1] - xs[0]) / palm
    dy = (ys[-1] - ys[0]) / palm
    path_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))) / palm)
    x_span = float((xs.max() - xs.min()) / palm)

    summary = np.array([dx, dy, path_len, x_span], dtype=np.float32)
    return np.concatenate([sampled, summary])


def _count_reversals(values, min_delta=0.025):
    """Count significant direction changes along a 1D trajectory."""
    diffs = np.diff(values)
    signs = []
    accum = 0.0
    for d in diffs:
        accum += float(d)
        if abs(accum) >= min_delta:
            s = 1 if accum > 0 else -1
            if not signs or signs[-1] != s:
                signs.append(s)
            accum = 0.0
    return max(0, len(signs) - 1)


def _extract_wrist_and_palm(results):
    hand_landmarks = getattr(results, "hand_landmarks", None)
    if not hand_landmarks or len(hand_landmarks[0]) != 21:
        return None
    lm = hand_landmarks[0]
    wrist = lm[0]
    mid_mcp = lm[9]
    palm_size = max(math.hypot(wrist.x - mid_mcp.x, wrist.y - mid_mcp.y), 1e-4)
    return float(wrist.x), float(wrist.y), float(palm_size)


class DynamicSignTracker:
    """Tracks recent hand trajectory to detect dynamic/movement sign language gestures."""

    def __init__(self, window_size=MOTION_SEQ_LEN, cooldown_sec=1.6):
        self.window = deque(maxlen=window_size)
        self.cooldown_sec = cooldown_sec
        self._last_trigger_time = 0.0
        self._active_motion = None
        self._active_until = 0.0

    def reset(self):
        self.window.clear()
        self._active_motion = None
        self._active_until = 0.0

    def update(self, results, features, static_label, motion_model=None):
        """Record current frame and return (motion_label, confidence) if active, else (None, 0.0)."""
        now = time.monotonic()
        info = _extract_wrist_and_palm(results)
        if info is None or features is None:
            self.window.clear()
            if self._active_motion and now < self._active_until:
                return self._active_motion
            return None, 0.0

        wrist_x, wrist_y, palm_size = info
        self.window.append(
            {
                "wrist_x": wrist_x,
                "wrist_y": wrist_y,
                "palm_size": palm_size,
                "static": static_label,
                "features": np.asarray(features, dtype=np.float32),
            }
        )

        # Keep displaying recently triggered movement sign briefly so user can read it
        if self._active_motion and now < self._active_until:
            return self._active_motion

        if len(self.window) < 12 or (now - self._last_trigger_time) < self.cooldown_sec:
            return None, 0.0

        seq = list(self.window)
        detected = None

        # 1. Custom trained motion classifier (if available)
        if motion_model is not None and len(seq) >= MOTION_SEQ_LEN:
            vec = sequence_to_motion_features(seq)
            if vec is not None:
                vals = vec.reshape(1, -1)
                pred = str(motion_model.predict(vals)[0])
                conf = (
                    float(np.max(motion_model.predict_proba(vals)))
                    if hasattr(motion_model, "predict_proba")
                    else 1.0
                )
                if conf >= CONFIDENCE_THRESHOLD:
                    detected = (pred, conf)

        # 2. Built-in movement sign heuristics (HELP, THANK_YOU, PLEASE, SORRY, WAVE_HELLO, etc.)
        if detected is None:
            detected = self._classify_builtin_motion(seq[-16:])

        if detected is not None:
            self._active_motion = detected
            self._active_until = now + 1.5
            self._last_trigger_time = now
            self.window.clear()
            return detected

        return None, 0.0

    def _classify_builtin_motion(self, seq):
        xs = np.array([f["wrist_x"] for f in seq], dtype=np.float32)
        ys = np.array([f["wrist_y"] for f in seq], dtype=np.float32)
        palm = max(float(np.median([f["palm_size"] for f in seq])), 1e-4)

        dx = float(xs[-1] - xs[0])
        dy = float(ys[-1] - ys[0])
        net_disp = math.hypot(dx, dy)
        path_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))

        x_span = float(xs.max() - xs.min())
        y_span = float(ys.max() - ys.min())

        # Ignore tiny hand jitter
        if path_len < max(0.14, palm * 0.9):
            return None

        reversals_x = _count_reversals(xs, min_delta=max(0.02, palm * 0.16))
        reversals_y = _count_reversals(ys, min_delta=max(0.02, palm * 0.16))

        statics = Counter(
            f["static"] for f in seq if f["static"] not in ("None", "No model")
        )
        dominant = statics.most_common(1)[0][0] if statics else "None"

        open_shapes = {"HELLO", "FOUR", "WATER", "THREE"}
        fist_shapes = {"WAIT", "YES"}
        point_shapes = {"ONE", "PEACE", "NO", "TOGETHER"}

        # 1. WAVE_HELLO: open hand waving left-right
        if (
            dominant in open_shapes
            and reversals_x >= 2
            and x_span >= max(0.08, palm * 0.55)
            and x_span > y_span * 1.15
        ):
            return "WAVE_HELLO", 0.90

        # 2. STOP_SHAKING: pointing / peace / no shaking side-to-side
        if (
            dominant in point_shapes
            and reversals_x >= 2
            and x_span >= max(0.07, palm * 0.50)
            and x_span > y_span * 1.15
        ):
            return "STOP_SHAKING", 0.87

        # 3. COME_HERE: hand bobbing up-and-down repeatedly
        if (
            reversals_y >= 2
            and y_span >= max(0.07, palm * 0.45)
            and y_span > x_span * 1.15
        ):
            return "COME_HERE", 0.86

        # 4. PLEASE / SORRY: circular motion (closed loop: high path_len, low net_disp)
        is_circle = (
            path_len >= max(0.28, palm * 1.7)
            and (net_disp / max(path_len, 1e-4)) < 0.42
            and x_span >= palm * 0.35
            and y_span >= palm * 0.35
        )
        if is_circle:
            if dominant in open_shapes:
                return "PLEASE", 0.89
            if dominant in fist_shapes:
                return "SORRY", 0.88

        # 5. HELP: fist or thumbs-up lifting steadily upward (dy negative)
        if (
            dominant in fist_shapes
            and dy < -max(0.11, palm * 0.65)
            and abs(dy) > abs(dx) * 1.25
        ):
            return "HELP", 0.90

        # 6. THANK_YOU: flat/open hand sweeping cleanly downward/forward (dy positive)
        if (
            dominant in open_shapes
            and dy > max(0.11, palm * 0.65)
            and abs(dy) > abs(dx) * 1.20
        ):
            return "THANK_YOU", 0.89

        return None


def _motion_columns():
    return [f"m{i}" for i in range(MOTION_FEATURE_COUNT)]


def collect_motion_sample(frames, label, root):
    """Save a recorded motion sequence (list of frame dicts) to motion_sequences.csv."""
    vec = sequence_to_motion_features(frames)
    if vec is None or len(vec) != MOTION_FEATURE_COUNT:
        raise ValueError("Invalid motion sequence.")

    clean_label = str(label).strip().upper()
    if not clean_label:
        raise ValueError("Label must not be empty.")

    path = Path(root) / MOTION_DATA_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(_motion_columns() + ["label"])
        writer.writerow(list(map(float, vec)) + [clean_label])


def get_motion_sample_counts(root):
    """Return {label: count} for recorded motion sequences."""
    path = Path(root) / MOTION_DATA_FILE
    if not path.exists() or path.stat().st_size == 0:
        return {}

    df = pd.read_csv(path)
    if df.empty or "label" not in df.columns:
        return {}

    counts = df["label"].astype(str).str.strip().str.upper().value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def train_motion_model(root):
    """Train a RandomForestClassifier on recorded movement sign sequences."""
    root_path = Path(root)
    path = root_path / MOTION_DATA_FILE
    if not path.exists() or path.stat().st_size == 0:
        print("No motion sequence data found.")
        return None

    df = pd.read_csv(path).dropna()
    if df.empty or "label" not in df.columns:
        print("No valid motion sequence data found.")
        return None

    df["label"] = df["label"].astype(str).str.strip().str.upper()
    n_classes = df["label"].nunique()
    if n_classes < 2:
        print("Collect at least two different movement sign labels.")
        return None
    if df["label"].value_counts().min() < 2:
        print("Collect at least two sequence samples per movement sign.")
        return None

    X = df[_motion_columns()].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()

    test_size = max(n_classes, int(round(0.2 * len(y))))
    if test_size >= len(y) or (len(y) - test_size) < n_classes:
        print("Collect more movement sequence samples.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)

    model_path = root_path / MOTION_MODEL_FILE
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    _MOTION_MODEL_CACHE.pop(str(model_path.resolve()), None)

    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    print(f"Motion model trained successfully! Accuracy: {acc:.4f}")
    return {"accuracy": acc, "samples": int(len(y)), "labels": sorted(set(y))}


def load_motion_model(root):
    """Load trained dynamic movement classifier with mtime caching."""
    path = Path(root) / MOTION_MODEL_FILE
    if not path.exists() or path.stat().st_size == 0:
        return None

    resolved = str(path.resolve())
    mtime_ns = path.stat().st_mtime_ns
    cached = _MOTION_MODEL_CACHE.get(resolved)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]

    try:
        model = joblib.load(path)
    except Exception:
        return None

    _MOTION_MODEL_CACHE[resolved] = (mtime_ns, model)
    return model

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.gesture_recognition import collect_sample
from src.landmark_extraction import extract_features
from utils.config import DATA_FILE, FEATURE_COUNT
from utils.data_utils import ensure_hand_landmarker_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_class_directories(root_dir):
    """Locate class subdirectories containing sign images (handles nested Kaggle zips)."""
    root_path = Path(root_dir)
    best_parent = None
    best_classes = []

    for candidate in [root_path] + [p for p in root_path.rglob("*") if p.is_dir()]:
        subdirs = [d for d in candidate.iterdir() if d.is_dir()]
        class_dirs = []
        for sub in subdirs:
            has_imgs = any(
                f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                for f in sub.iterdir()
            )
            if has_imgs:
                class_dirs.append(sub)
        if len(class_dirs) > len(best_classes):
            best_classes = class_dirs
            best_parent = candidate

    return best_parent, sorted(best_classes, key=lambda p: p.name.upper())


def _download_kaggle_dataset(slug):
    """Download a public Kaggle dataset using kagglehub."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Run: python -m pip install kagglehub"
        ) from exc

    try:
        path = kagglehub.dataset_download(slug)
        return Path(path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download Kaggle dataset '{slug}'. "
            "Kaggle requires authentication via ~/.kaggle/kaggle.json (or "
            "KAGGLE_USERNAME and KAGGLE_KEY environment variables), OR you can "
            "download the zip in your browser, extract it into dataset/raw/, and "
            "pass that folder path to `python main.py import-kaggle <folder>`."
        ) from exc


def _import_from_landmark_csv(csv_path, root, max_per_class, replace):
    """Import pre-extracted 63-feature or x0..z20 landmark CSV into landmarks.csv."""
    df = pd.read_csv(csv_path)
    label_col = next(
        (c for c in df.columns if c.strip().lower() in {"label", "class", "sign", "target"}),
        None,
    )
    if label_col is None:
        raise ValueError(f"No label column found in {csv_path}")

    f_cols = [f"f{i}" for i in range(FEATURE_COUNT)]
    if set(f_cols).issubset(df.columns):
        feat_df = df[f_cols].copy()
    else:
        xyz_cols = []
        for i in range(21):
            xyz_cols.extend([f"x{i}", f"y{i}", f"z{i}"])
        if not set(xyz_cols).issubset(df.columns):
            raise ValueError(
                f"CSV {csv_path} does not contain f0..f62 or x0..z20 landmark columns."
            )
        feat_df = df[xyz_cols].copy()
        feat_df.columns = f_cols

    target_csv = Path(root) / DATA_FILE
    if replace and target_csv.exists():
        target_csv.unlink()

    imported = {}
    for label, group in df.groupby(label_col):
        clean_label = str(label).strip().upper()
        if not clean_label:
            continue
        subset = feat_df.loc[group.index].dropna()
        if max_per_class and len(subset) > max_per_class:
            subset = subset.iloc[:max_per_class]
        for row in subset.to_numpy(dtype=np.float32):
            collect_sample(row, clean_label, root)
        imported[clean_label] = len(subset)

    return imported, {}


def _import_from_image_folder(folder_path, root, max_per_class, replace, skip_labels):
    """Extract MediaPipe 63-feature hand landmarks from class image folders."""
    parent, class_dirs = _find_class_directories(folder_path)
    if not class_dirs:
        csv_files = list(Path(folder_path).rglob("*.csv"))
        if csv_files:
            return _import_from_landmark_csv(
                csv_files[0], root, max_per_class, replace
            )
        raise FileNotFoundError(
            f"No class image folders or landmark CSV found in {folder_path}."
        )

    target_csv = Path(root) / DATA_FILE
    if replace and target_csv.exists():
        target_csv.unlink()

    model_path = ensure_hand_landmarker_model(root)
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.45,
    )

    skip_set = {s.strip().upper() for s in skip_labels}
    imported_counts = {}
    skipped_counts = {}

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for class_dir in class_dirs:
            label = class_dir.name.strip().upper()
            if not label or label in skip_set:
                continue

            images = sorted(
                f
                for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            if max_per_class and len(images) > max_per_class:
                indices = np.linspace(0, len(images) - 1, max_per_class, dtype=int)
                images = [images[i] for i in indices]

            saved = 0
            failed = 0
            for img_path in images:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    failed += 1
                    continue

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = landmarker.detect(mp_img)
                features = extract_features(results)
                if features is None:
                    failed += 1
                    continue

                collect_sample(features, label, root)
                saved += 1

            imported_counts[label] = saved
            skipped_counts[label] = failed
            print(f"[{label}] imported {saved} samples (skipped {failed} undetected)")

    return imported_counts, skipped_counts


def import_kaggle_dataset(
    source,
    root,
    max_per_class=150,
    replace=False,
    skip_labels=("NOTHING", "DEL", "SPACE"),
):
    """Import a Kaggle sign dataset (slug or local folder/CSV) into landmarks.csv."""
    root_path = Path(root)
    candidate = Path(source)
    if not candidate.exists():
        candidate = root_path / source

    if candidate.exists():
        dataset_dir = candidate
    else:
        print(f"Downloading Kaggle dataset '{source}'...")
        dataset_dir = _download_kaggle_dataset(source)

    if dataset_dir.is_file() and dataset_dir.suffix.lower() == ".csv":
        imported, skipped = _import_from_landmark_csv(
            dataset_dir, root_path, max_per_class, replace
        )
    else:
        imported, skipped = _import_from_image_folder(
            dataset_dir, root_path, max_per_class, replace, skip_labels
        )

    summary = {
        "imported_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(source),
        "resolved_path": str(dataset_dir),
        "total_imported": int(sum(imported.values())),
        "classes": imported,
        "skipped_no_hand": skipped,
    }
    summary_path = root_path / "dataset" / "processed" / "import_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

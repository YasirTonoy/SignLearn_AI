import csv
from datetime import datetime
from pathlib import Path

import pandas as pd

from utils.config import PROGRESS_FILE


def record_attempt(root, target, predicted, correct):
    """Append a practice attempt row to outputs/reports/practice_progress.csv."""
    path = Path(root) / PROGRESS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    new_file = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "target", "predicted", "correct"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            str(target).strip().upper(),
            str(predicted).strip(),
            bool(correct),
        ])


def load_progress_history(root):
    """Load saved practice attempts as a DataFrame, or None if unavailable."""
    path = Path(root) / PROGRESS_FILE
    if not path.exists() or path.stat().st_size == 0:
        return None

    df = pd.read_csv(path)
    if df.empty:
        return None

    return df

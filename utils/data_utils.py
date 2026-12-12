import json
import urllib.request
from pathlib import Path

from utils.config import (
    GESTURE_RECOGNIZER_FILE,
    GESTURE_RECOGNIZER_URL,
    HAND_LANDMARKER_FILE,
    HAND_LANDMARKER_URL,
    LESSON_DATA_FILE,
)

DEFAULT_SIGN_MEANINGS = {
    "HELLO": {"en": "Hello / Five / Stop", "bn": "হ্যালো / পাঁচ / থামুন"},
    "WAVE_HELLO": {"en": "Hello / Goodbye", "bn": "হ্যালো / বিদায়"},
    "YES": {"en": "Yes / Good", "bn": "হ্যাঁ / ভালো"},
    "NO": {"en": "No / Bad", "bn": "না / খারাপ"},
    "PEACE": {"en": "Peace / Two", "bn": "শান্তি / দুই"},
    "TOGETHER": {"en": "Together / Letter U", "bn": "একসাথে / অক্ষর U"},
    "ONE": {"en": "One / Look", "bn": "এক / দেখুন"},
    "THREE": {"en": "Three / Number 3", "bn": "তিন / সংখ্যা ৩"},
    "WATER": {"en": "Water / Letter W", "bn": "পানি / অক্ষর W"},
    "FOUR": {"en": "Four / Number 4", "bn": "চার / সংখ্যা ৪"},
    "WAIT": {"en": "Wait / Hold", "bn": "অপেক্ষা করুন"},
    "OK": {"en": "OK / Fine", "bn": "ঠিক আছে / ভালো"},
    "PINCH": {"en": "Small / Little", "bn": "অল্প / একটু"},
    "CALL_ME": {"en": "Call Me / Same", "bn": "কল করুন / একই"},
    "I_LOVE_YOU": {"en": "I Love You", "bn": "আমি তোমাকে ভালোবাসি"},
    "STRONG": {"en": "Strong / Courage", "bn": "শক্তি / সাহস"},
    "L_SIGN": {"en": "Letter L / Left", "bn": "অক্ষর L / বামে"},
    "ME_I": {"en": "I / Me (Letter I)", "bn": "আমি (অক্ষর I)"},
    "HELP": {"en": "Help", "bn": "সাহায্য করুন"},
    "THANK_YOU": {"en": "Thank you", "bn": "ধন্যবাদ"},
    "THANKS": {"en": "Thank you", "bn": "ধন্যবাদ"},
    "PLEASE": {"en": "Please", "bn": "দয়া করে"},
    "SORRY": {"en": "Sorry", "bn": "দুঃখিত"},
    "COME_HERE": {"en": "Come here", "bn": "এদিকে আসুন"},
    "STOP_SHAKING": {"en": "No / Never", "bn": "না / কখনো না"},
    "GOOD": {"en": "Good", "bn": "ভালো"},
    "BAD": {"en": "Bad", "bn": "খারাপ"},
    "LOVE": {"en": "Love", "bn": "ভালোবাসা"},
    "Open_Palm": {"en": "Hello / Stop", "bn": "হ্যালো / থামুন"},
    "Thumb_Up": {"en": "Yes / Good", "bn": "হ্যাঁ / ভালো"},
    "Thumb_Down": {"en": "No / Bad", "bn": "না / খারাপ"},
    "Victory": {"en": "Peace / Two", "bn": "শান্তি / দুই"},
    "Pointing_Up": {"en": "Look / One", "bn": "দেখুন / এক"},
    "Closed_Fist": {"en": "Wait / Hold", "bn": "অপেক্ষা করুন"},
    "ILoveYou": {"en": "I Love You", "bn": "আমি তোমাকে ভালোবাসি"},
}


def ensure_project_directories(root):
    """Create all expected workspace directories if they do not exist."""
    folders = [
        "models",
        "dataset/raw",
        "dataset/processed",
        "dataset/collected",
        "lessons/alphabet",
        "lessons/vocabulary",
        "outputs/screenshots",
        "outputs/reports",
    ]

    root_path = Path(root)
    for folder in folders:
        (root_path / folder).mkdir(parents=True, exist_ok=True)


def _ensure_model_file(root, relative_path, url, label):
    """Return path to a MediaPipe .task model, downloading it if missing."""
    model_path = Path(root) / relative_path
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe {label} model to {model_path}...")
    try:
        urllib.request.urlretrieve(url, model_path)
    except Exception as exc:
        if model_path.exists():
            model_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download '{model_path.name}'. "
            f"Download it from {url} and place it at {model_path}."
        ) from exc

    return model_path


def ensure_hand_landmarker_model(root):
    """Return the path to hand_landmarker.task, downloading it if missing."""
    return _ensure_model_file(
        root, HAND_LANDMARKER_FILE, HAND_LANDMARKER_URL, "hand landmarker"
    )


def ensure_gesture_recognizer_model(root):
    """Return the path to gesture_recognizer.task, downloading it if missing."""
    return _ensure_model_file(
        root,
        GESTURE_RECOGNIZER_FILE,
        GESTURE_RECOGNIZER_URL,
        "gesture recognizer",
    )


def load_lesson_config(root):
    """Load lessons/lesson_data.json if present, returning a normalized dict."""
    path = Path(root) / LESSON_DATA_FILE
    if not path.exists() or path.stat().st_size == 0:
        return {
            "language": "BdSL + ASL (Bangla & English)",
            "note": "Bilingual Bangla and English sign meanings.",
            "meanings": dict(DEFAULT_SIGN_MEANINGS),
            "lessons": [],
        }

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    merged_meanings = dict(DEFAULT_SIGN_MEANINGS)
    merged_meanings.update(data.get("meanings", {}))
    data["meanings"] = merged_meanings
    data.setdefault("lessons", [])
    return data


def save_sign_meaning(root, label, english=None, bangla=None):
    """Save or update a sign label's English/Bangla meaning in lesson_data.json."""
    path = Path(root) / LESSON_DATA_FILE
    data = load_lesson_config(root)
    meanings = data.setdefault("meanings", {})
    key = str(label).strip().upper()
    entry = dict(meanings.get(key, {}))
    if english:
        entry["en"] = english.strip()
    if bangla:
        entry["bn"] = bangla.strip()
    if entry:
        meanings[key] = entry
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


def lookup_sign_meaning(label, meanings=None):
    """Return {'en': ..., 'bn': ...} for a gesture or custom sign label."""
    catalog = meanings if meanings is not None else DEFAULT_SIGN_MEANINGS
    raw = str(label).strip()
    for candidate in (raw, raw.upper(), raw.replace("_", " ").upper()):
        if candidate in catalog:
            entry = catalog[candidate]
            return {
                "en": entry.get("en", raw),
                "bn": entry.get("bn", entry.get("en", raw)),
            }

    readable = raw.replace("_", " ")
    return {"en": readable, "bn": readable}

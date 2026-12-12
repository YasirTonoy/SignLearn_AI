from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

CAMERA_INDEX = 0
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7

FEATURE_COUNT = 63
MOTION_SEQ_LEN = 20
CONFIDENCE_THRESHOLD = 0.60

DATA_FILE = Path("dataset/collected/landmarks.csv")
MOTION_DATA_FILE = Path("dataset/collected/motion_sequences.csv")
MODEL_FILE = Path("models/gesture_model.pkl")
MOTION_MODEL_FILE = Path("models/motion_model.pkl")
MODEL_METADATA_FILE = Path("models/model_metadata.json")
HAND_LANDMARKER_FILE = Path("models/hand_landmarker.task")
GESTURE_RECOGNIZER_FILE = Path("models/gesture_recognizer.task")
PROGRESS_FILE = Path("outputs/reports/practice_progress.csv")
LESSON_DATA_FILE = Path("lessons/lesson_data.json")
SCREENSHOTS_DIR = Path("outputs/screenshots")

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
GESTURE_RECOGNIZER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)

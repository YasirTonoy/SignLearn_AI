import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils.config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    ROOT_DIR,
)
from utils.data_utils import (
    ensure_gesture_recognizer_model,
    ensure_hand_landmarker_model,
)


class HandDetector:
    """MediaPipe Tasks detector supporting HandLandmarker or built-in GestureRecognizer."""

    def __init__(
        self,
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        model_path=None,
        root=ROOT_DIR,
        use_gesture_recognizer=False,
    ):
        self._use_gesture_recognizer = bool(use_gesture_recognizer)

        if self._use_gesture_recognizer:
            resolved_model = (
                Path(model_path)
                if model_path is not None
                else ensure_gesture_recognizer_model(root)
            )
            options = vision.GestureRecognizerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(resolved_model)
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = vision.GestureRecognizer.create_from_options(options)
        else:
            resolved_model = (
                Path(model_path)
                if model_path is not None
                else ensure_hand_landmarker_model(root)
            )
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(resolved_model)
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)

        self._connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
        self._landmark_style = vision.drawing_utils.DrawingSpec(
            color=(255, 235, 130), thickness=2, circle_radius=3
        )
        self._connection_style = vision.drawing_utils.DrawingSpec(
            color=(210, 175, 45), thickness=2, circle_radius=2
        )
        self._last_timestamp_ms = 0

    def detect(self, frame):
        """Detect hand landmarks (and built-in gestures if enabled) on a BGR frame."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        if self._use_gesture_recognizer:
            results = self._detector.recognize_for_video(mp_image, timestamp_ms)
        else:
            results = self._detector.detect_for_video(mp_image, timestamp_ms)

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                vision.drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self._connections,
                    self._landmark_style,
                    self._connection_style,
                )

        return frame, results

    def close(self):
        if self._detector is not None:
            self._detector.close()
            self._detector = None

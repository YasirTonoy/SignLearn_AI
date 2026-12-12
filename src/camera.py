import cv2

from utils.config import CAMERA_INDEX


class Camera:
    """Wrapper around OpenCV VideoCapture that returns horizontally mirrored frames."""

    def __init__(self, camera_index=CAMERA_INDEX):
        self.cap = cv2.VideoCapture(camera_index)

    def is_opened(self):
        return self.cap.isOpened()

    def get_frame(self):
        success, frame = self.cap.read()
        if success and frame is not None:
            frame = cv2.flip(frame, 1)
        return success, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()

import time
import cv2
import numpy as np

from PyQt6.QtCore import QObject, pyqtSignal


class CameraWorker(QObject):
    frame_ready = pyqtSignal(object, float, int)  # frame(np.ndarray BGR), ts, frame_idx
    status_changed = pyqtSignal(bool)

    def __init__(self, cam_index=0, width=640, height=480, fps=30):
        super().__init__()
        self.cam_index = int(cam_index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)

        self._stop = False
        self._freeze = False
        self._cap = None

    def set_freeze(self, freeze: bool):
        self._freeze = bool(freeze)

    def stop(self):
        self._stop = True

    def _safe_release(self):
        try:
            if self._cap is not None:
                self._cap.release()
        except Exception:
            pass
        self._cap = None

    def run(self):
        self._stop = False
        frame_idx = 0

        self._cap = cv2.VideoCapture("/dev/video2", cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        ok_open = self._cap.isOpened()
        self.status_changed.emit(bool(ok_open))
        if not ok_open:
            self._safe_release()
            return

        period = 1.0 / max(1, self.fps)
        last_emit = 0.0

        while not self._stop:
            if self._freeze:
                time.sleep(0.03)
                continue

            ok = self._cap.grab()
            if not ok:
                self.status_changed.emit(False)
                time.sleep(0.03)
                continue

            ok, frame = self._cap.retrieve()
            if not ok or frame is None:
                self.status_changed.emit(False)
                time.sleep(0.03)
                continue

            ts = time.time()
            self.status_changed.emit(True)

            if (ts - last_emit) >= period:
                frame_idx += 1
                # frame em BGR (OpenCV)
                self.frame_ready.emit(frame, ts, frame_idx)
                last_emit = ts

        self._safe_release()
        self.status_changed.emit(False)

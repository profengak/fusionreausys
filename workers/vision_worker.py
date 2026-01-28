# workers/vision_worker.py
import time
import math
import queue
from typing import Dict, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from models.data_models import VisionSample, ANGLE_DEFS, ALL_JOINTS


def _angle_abc(a, b, c) -> float:
    ax, ay = a
    bx, by = b
    cx, cy = c
    v1 = np.array([ax - bx, ay - by], dtype=np.float32)
    v2 = np.array([cx - bx, cy - by], dtype=np.float32)
    n1 = np.linalg.norm(v1) + 1e-6
    n2 = np.linalg.norm(v2) + 1e-6
    cosang = float(np.dot(v1, v2) / (n1 * n2))
    cosang = max(-1.0, min(1.0, cosang))
    return float(np.degrees(np.arccos(cosang)))


class VisionWorker(QObject):
    sample_ready = pyqtSignal(object)  # VisionSample
    status_changed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._stop = False
        self._enabled = True
        self._frame_q = queue.Queue(maxsize=1)

        self._mock = False
        self._mp_ok = False

        # Tasks API objects
        self._mp = None
        self._landmarker = None
        self._mp_img = None
        self._running_mode = None

        try:
            import mediapipe as mp
            self._mp = mp

            # Detecta se é Tasks-only (teu caso)
            if not hasattr(mp, "solutions"):
                # Usa Tasks PoseLandmarker
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                self._mp_python = mp_python
                self._mp_vision = mp_vision

                # modelo padrão do PoseLandmarker
                # Se tu já tiver o .task local, aponta aqui.
                model_path = "pose_landmarker_lite.task"

                # dica: se não existir, cai em mock e avisa no console
                import os
                if not os.path.exists(model_path):
                    print(
                        "[VisionWorker] PoseLandmarker model não encontrado:",
                        model_path,
                        "| Baixe o arquivo .task e coloque na raiz do projeto."
                    )
                    raise FileNotFoundError(model_path)

                base_options = mp_python.BaseOptions(model_asset_path=model_path)
                options = mp_vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                )
                self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
                self._running_mode = mp_vision.RunningMode.VIDEO
                self._mp_img = mp.Image
                self._mp_ok = True
                print("[VisionWorker] MediaPipe Tasks PoseLandmarker OK")

            else:
                # Caso clássico (mp.solutions existe)
                self._mock = True  # não vamos usar aqui (teu mediapipe não tem solutions)
                self._mp_ok = False
                print("[VisionWorker] mediapipe.solutions existe, mas este worker está configurado para Tasks-only.")
        except Exception as e:
            print("[VisionWorker] MediaPipe FAIL:", e)
            self._mp_ok = False
            self._mock = True

        if self._mock:
            print("[VisionWorker] Rodando em modo MOCK (sem landmarks reais).")

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    def stop(self):
        self._stop = True
        try:
            if self._landmarker is not None:
                self._landmarker.close()
        except Exception:
            pass

    def push_frame(self, frame_bgr: np.ndarray, ts: float, frame_idx: int):
        try:
            self._frame_q.put_nowait((frame_bgr, ts, frame_idx))
        except queue.Full:
            try:
                _ = self._frame_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_q.put_nowait((frame_bgr, ts, frame_idx))
            except queue.Full:
                pass

    def run(self):
        self._stop = False
        self.status_changed.emit(True)

        t0 = time.time()
        last_video_ts_ms = 0

        while not self._stop:
            if not self._enabled:
                time.sleep(0.02)
                continue

            try:
                frame_bgr, ts, frame_idx = self._frame_q.get(timeout=0.2)
            except queue.Empty:
                continue

            # MOCK
            if self._mock or not self._mp_ok:
                t = time.time() - t0
                base = 120 + 20 * math.sin(2 * math.pi * 0.4 * t)
                angles = {j: float(base + 10 * math.sin(2 * math.pi * (0.2 + i * 0.03) * t))
                          for i, j in enumerate(ALL_JOINTS)}
                self.sample_ready.emit(VisionSample(angles=angles, ts=ts, frame_idx=frame_idx, landmarks=None))
                continue

            # TASKS PoseLandmarker
            # BGR -> RGB
            frame_rgb = frame_bgr[:, :, ::-1].copy()

            # timestamp ms deve ser monotônico crescente
            video_ts_ms = int((ts - t0) * 1000.0)
            if video_ts_ms <= last_video_ts_ms:
                video_ts_ms = last_video_ts_ms + 1
            last_video_ts_ms = video_ts_ms

            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)

            try:
                result = self._landmarker.detect_for_video(mp_image, video_ts_ms)
            except Exception as e:
                print("[VisionWorker] detect_for_video FAIL:", e)
                self.sample_ready.emit(VisionSample(angles={}, ts=ts, frame_idx=frame_idx, landmarks=None))
                continue

            if not result.pose_landmarks:
                self.sample_ready.emit(VisionSample(angles={}, ts=ts, frame_idx=frame_idx, landmarks=None))
                continue

            # landmarks normalizados (0..1), z relativo
            pose = result.pose_landmarks[0]  # 1ª pose

            # Nomeia landmarks pelo índice do PoseLandmarker
            # Vamos usar nomes “tipo solutions” (RIGHT_ELBOW, LEFT_SHOULDER, etc)
            # A lista do PoseLandmarker é a mesma ordem do BlazePose:
            names = [
                "NOSE",
                "LEFT_EYE_INNER","LEFT_EYE","LEFT_EYE_OUTER",
                "RIGHT_EYE_INNER","RIGHT_EYE","RIGHT_EYE_OUTER",
                "LEFT_EAR","RIGHT_EAR",
                "MOUTH_LEFT","MOUTH_RIGHT",
                "LEFT_SHOULDER","RIGHT_SHOULDER",
                "LEFT_ELBOW","RIGHT_ELBOW",
                "LEFT_WRIST","RIGHT_WRIST",
                "LEFT_PINKY","RIGHT_PINKY",
                "LEFT_INDEX","RIGHT_INDEX",
                "LEFT_THUMB","RIGHT_THUMB",
                "LEFT_HIP","RIGHT_HIP",
                "LEFT_KNEE","RIGHT_KNEE",
                "LEFT_ANKLE","RIGHT_ANKLE",
                "LEFT_HEEL","RIGHT_HEEL",
                "LEFT_FOOT_INDEX","RIGHT_FOOT_INDEX"
            ]

            landmarks: Dict[str, Tuple[float, float, float, float]] = {}
            for i, lm in enumerate(pose):
                nm = names[i] if i < len(names) else f"LM_{i}"
                # Tasks PoseLandmarker retorna NormalizedLandmark (x,y,z,visibility?)
                vis = float(getattr(lm, "visibility", 1.0)) if hasattr(lm, "visibility") else 1.0
                landmarks[nm] = (float(lm.x), float(lm.y), float(lm.z), vis)

            angles: Dict[str, float] = {}
            for joint_name, (A, B, C), _ in ANGLE_DEFS:
                if A in landmarks and B in landmarks and C in landmarks:
                    ax, ay, *_ = landmarks[A]
                    bx, by, *_ = landmarks[B]
                    cx, cy, *_ = landmarks[C]
                    angles[joint_name] = _angle_abc((ax, ay), (bx, by), (cx, cy))

            self.sample_ready.emit(VisionSample(angles=angles, ts=ts, frame_idx=frame_idx, landmarks=landmarks))

        self.status_changed.emit(False)

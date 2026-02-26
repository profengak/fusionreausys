# workers/vision_worker.py
import time
import math
import queue
from typing import Dict, Tuple, Optional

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
    # agora sample_ready pode emitir VisionSample (modo normal) OU dict (modo benchmark)
    sample_ready = pyqtSignal(object)
    status_changed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._stop = False
        self._enabled = True
        self._frame_q = queue.Queue(maxsize=1)

        # benchmark control (opção 2: só roda quando habilitado)
        self._benchmark_enabled = False
        self._benchmark_skip = 0
        self._bench_counter = 0
        self._frame_budget_ms = 1000.0 / 30.0  # default; main pode atualizar se quiser
        self._acc_lag = {"lite": 0.0, "full": 0.0, "heavy": 0.0}

        self._mock = False
        self._mp_ok = False

        # MediaPipe Tasks API
        self._mp = None
        self._mp_python = None
        self._mp_vision = None
        self._landmarkers = {}  # model_name -> PoseLandmarker

        try:
            import mediapipe as mp
            self._mp = mp

            # Tasks-only (teu caso)
            if not hasattr(mp, "solutions"):
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision
                self._mp_python = mp_python
                self._mp_vision = mp_vision

                import os

                model_paths = {
                    "lite": "pose_landmarker_lite.task",
                    "full": "pose_landmarker_full.task",
                    "heavy": "pose_landmarker_heavy.task",
                }

                # valida se os 3 existem
                for k, p in model_paths.items():
                    if not os.path.exists(p):
                        print(f"[VisionWorker] Modelo não encontrado: {p}")
                        raise FileNotFoundError(p)

                # cria landmarkers (carrega 1 vez)
                for k, p in model_paths.items():
                    base_options = mp_python.BaseOptions(model_asset_path=p)
                    options = mp_vision.PoseLandmarkerOptions(
                        base_options=base_options,
                        running_mode=mp_vision.RunningMode.VIDEO,
                        num_poses=1,
                        min_pose_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                        min_pose_presence_confidence=0.5,
                    )
                    self._landmarkers[k] = mp_vision.PoseLandmarker.create_from_options(options)

                self._mp_ok = True
                print("[VisionWorker] MediaPipe Tasks PoseLandmarker OK (lite/full/heavy)")

            else:
                # mp.solutions existe, mas teu app está no modo Tasks-only
                self._mock = True
                self._mp_ok = False
                print("[VisionWorker] mediapipe.solutions existe, mas este worker está configurado para Tasks-only.")

        except Exception as e:
            print("[VisionWorker] MediaPipe FAIL:", e)
            self._mp_ok = False
            self._mock = True

        if self._mock:
            print("[VisionWorker] Rodando em modo MOCK (sem landmarks reais).")

        # nomes BlazePose (33 landmarks)
        self._names = [
            "NOSE",
            "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
            "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
            "LEFT_EAR", "RIGHT_EAR",
            "MOUTH_LEFT", "MOUTH_RIGHT",
            "LEFT_SHOULDER", "RIGHT_SHOULDER",
            "LEFT_ELBOW", "RIGHT_ELBOW",
            "LEFT_WRIST", "RIGHT_WRIST",
            "LEFT_PINKY", "RIGHT_PINKY",
            "LEFT_INDEX", "RIGHT_INDEX",
            "LEFT_THUMB", "RIGHT_THUMB",
            "LEFT_HIP", "RIGHT_HIP",
            "LEFT_KNEE", "RIGHT_KNEE",
            "LEFT_ANKLE", "RIGHT_ANKLE",
            "LEFT_HEEL", "RIGHT_HEEL",
            "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"
        ]

    # =========================
    # control API (chamada pelo MainWindow)
    # =========================
    def set_enabled(self, enabled: bool):
        self._enabled = bool(enabled)

    def set_frame_budget_ms(self, ms: float):
        try:
            ms = float(ms)
            if ms > 0:
                self._frame_budget_ms = ms
        except Exception:
            pass

    def set_benchmark(self, enabled: bool, skip: int = 0):
        self._benchmark_enabled = bool(enabled)
        self._benchmark_skip = max(0, int(skip))
        self._bench_counter = 0
        for k in self._acc_lag:
            self._acc_lag[k] = 0.0
        print(f"[VisionWorker] Benchmark {'ON' if self._benchmark_enabled else 'OFF'} | skip={self._benchmark_skip}")

    def stop(self):
        self._stop = True
        try:
            for lm in self._landmarkers.values():
                lm.close()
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

    # =========================
    # internals
    # =========================
    def _pose_to_landmarks(self, pose) -> Dict[str, Tuple[float, float, float, float]]:
        landmarks: Dict[str, Tuple[float, float, float, float]] = {}
        for i, lm in enumerate(pose):
            nm = self._names[i] if i < len(self._names) else f"LM_{i}"
            vis = float(getattr(lm, "visibility", 1.0)) if hasattr(lm, "visibility") else 1.0
            landmarks[nm] = (float(lm.x), float(lm.y), float(lm.z), vis)
        return landmarks

    def _landmarks_to_angles(self, landmarks: Dict[str, Tuple[float, float, float, float]]) -> Dict[str, float]:
        angles: Dict[str, float] = {}
        for joint_name, (A, B, C), _ in ANGLE_DEFS:
            if A in landmarks and B in landmarks and C in landmarks:
                ax, ay, *_ = landmarks[A]
                bx, by, *_ = landmarks[B]
                cx, cy, *_ = landmarks[C]
                angles[joint_name] = _angle_abc((ax, ay), (bx, by), (cx, cy))
        return angles

    # =========================
    # main loop
    # =========================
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

            # timestamp ms monotônico (necessário para detect_for_video)
            video_ts_ms = int((ts - t0) * 1000.0)
            if video_ts_ms <= last_video_ts_ms:
                video_ts_ms = last_video_ts_ms + 1
            last_video_ts_ms = video_ts_ms

            # BGR -> RGB
            frame_rgb = frame_bgr[:, :, ::-1].copy()
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)

            # =========================
            # Benchmark OFF: roda só "lite" (rápido) e emite VisionSample normal
            # =========================
            if not self._benchmark_enabled:
                try:
                    result = self._landmarkers["lite"].detect_for_video(mp_image, video_ts_ms)
                except Exception as e:
                    print("[VisionWorker] detect_for_video FAIL:", e)
                    self.sample_ready.emit(VisionSample(angles={}, ts=ts, frame_idx=frame_idx, landmarks=None))
                    continue

                if not result.pose_landmarks:
                    self.sample_ready.emit(VisionSample(angles={}, ts=ts, frame_idx=frame_idx, landmarks=None))
                    continue

                pose = result.pose_landmarks[0]
                lms = self._pose_to_landmarks(pose)
                angles = self._landmarks_to_angles(lms)
                self.sample_ready.emit(VisionSample(angles=angles, ts=ts, frame_idx=frame_idx, landmarks=lms))
                continue

            # =========================
            # Benchmark ON: aplica skip e roda 3 modelos
            # =========================
            self._bench_counter += 1
            every = self._benchmark_skip + 1
            if every > 1 and (self._bench_counter % every) != 0:
                # não emite nada neste frame (economiza CPU)
                continue

            infer_ms: Dict[str, float] = {}
            lag_ms: Dict[str, float] = {}
            angles_by_model: Dict[str, Dict[str, float]] = {}
            landmarks_by_model: Dict[str, Optional[Dict[str, Tuple[float, float, float, float]]]] = {}

            for model_name in ("lite", "full", "heavy"):
                lmkr = self._landmarkers[model_name]
                tstart = time.perf_counter()
                try:
                    result = lmkr.detect_for_video(mp_image, video_ts_ms)
                except Exception as e:
                    print(f"[VisionWorker] detect_for_video FAIL ({model_name}):", e)
                    infer_ms[model_name] = 0.0
                    angles_by_model[model_name] = {}
                    landmarks_by_model[model_name] = None
                    continue

                dt_ms = (time.perf_counter() - tstart) * 1000.0
                infer_ms[model_name] = float(dt_ms)

                over = max(0.0, dt_ms - self._frame_budget_ms)
                self._acc_lag[model_name] += over
                lag_ms[model_name] = float(self._acc_lag[model_name])

                if not result.pose_landmarks:
                    angles_by_model[model_name] = {}
                    landmarks_by_model[model_name] = None
                    continue

                pose = result.pose_landmarks[0]
                lms = self._pose_to_landmarks(pose)
                angles = self._landmarks_to_angles(lms)

                landmarks_by_model[model_name] = lms
                angles_by_model[model_name] = angles

            payload = {
                "type": "benchmark",
                "ts": ts,
                "frame_idx": frame_idx,
                "infer_ms": infer_ms,
                "lag_ms": lag_ms,
                "angles_by_model": angles_by_model,
                "landmarks_by_model": landmarks_by_model,
            }
            self.sample_ready.emit(payload)

        self.status_changed.emit(False)

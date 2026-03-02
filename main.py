# main.py
from collections import deque

import sys
import os





import time
from collections import deque
from typing import Dict, Optional, Set, List, Tuple

import numpy as np
import cv2

from PyQt6.QtCore import Qt, QTimer, QThread
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QStackedWidget, QMessageBox, QFileDialog
)
import pyqtgraph as pg
from openpyxl import Workbook, load_workbook

# --- local imports ---
from models.data_models import ImuSample, VisionSample
from models.data_models import ANGLE_DEFS
from models.config import ALL_JOINTS, CAM_W, CAM_H, CAM_FPS, PREVIEW_W, PREVIEW_H, CAM_INDEX
from workers.camera_worker import CameraWorker
from workers.vision_worker import VisionWorker
from workers.serial_worker import SerialImuWorker
from visualization.arm3d_widget import Arm3DWidget

from pages.home_page import HomePage
from pages.imu_page import ImuPage
from pages.camera_page import CameraPage
from pages.fusion_page import FusionPage
from pages.dashboard_page import DashboardPage
from pages.about_page import AboutPage
from pages.benchmark_page import BenchmarkPage
# controller or main_window where pages are created
from pages.gametherapy_config_page import GameTherapyConfigPage





class ComplementaryFilter:
    def __init__(self, alpha=0.98):
        self.alpha = alpha
        self._y = None

    def reset(self):
        self._y = None

    def update(self, vision_angle: Optional[float], imu_angle: Optional[float]) -> Optional[float]:
        if vision_angle is None and imu_angle is None:
            return None
        if vision_angle is None:
            self._y = imu_angle
            return imu_angle
        if imu_angle is None:
            self._y = vision_angle
            return vision_angle
        y = self.alpha * imu_angle + (1.0 - self.alpha) * vision_angle
        self._y = y
        return y


class MainWindow(QMainWindow):
    """
    Controller central:
    - gerencia workers (camera/visão/serial)
    - mantém estado compartilhado
    - oferece métodos que as páginas chamam:
        toggle_camera, toggle_recording, open_review, stop_review,
        toggle_serial, toggle_fusion, set_alpha, etc.
    """
    def __init__(self):
        super().__init__()

        self.imu_hist_yaw = {i: deque(maxlen=250) for i in range(1, 5)}
        self.selected_joint = "Cotovelo direito"  # default
        self.set_selected_joints([self.selected_joint])
        self.setWindowTitle("Reausys Fusion")
        self.resize(1500, 900)

        # ===== Benchmark (ângulo da junta selecionada) =====
        self.bench_joint = None  # nome da junta em benchmark (ex: "Cotovelo direito")

        self.bench_angle_hist = {
            "lite": deque(maxlen=250),
            "full": deque(maxlen=250),
            "heavy": deque(maxlen=250),
        }

        # ===== Benchmark (tempo) =====
        self.bench_hist_infer_ms = {
            "lite": deque(maxlen=250),
            "full": deque(maxlen=250),
            "heavy": deque(maxlen=250),
        }

        self.bench_hist_lag_ms = {
            "lite": deque(maxlen=250),
            "full": deque(maxlen=250),
            "heavy": deque(maxlen=250),
        }

        self.bench_enabled = False

        # -------------------------
        # Estado compartilhado
        # -------------------------
        self.camera_enabled = False
        self.serial_connected = False
        self.fusion_enabled = True

        self.imu_enabled: Dict[int, bool] = {1: True, 2: True, 3: True, 4: True}
        self.enabled_imu_ids: Set[int] = {1, 2, 3, 4}

        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_ts: float = 0.0
        self.latest_frame_idx: int = 0
        self.latest_vision: Optional[VisionSample] = None

        self.imu_latest: Dict[int, Optional[ImuSample]] = {1: None, 2: None, 3: None, 4: None}
        self.imu_last_ts: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

        self.vision_hist = {name: deque(maxlen=250) for name in ALL_JOINTS}
        self.imu_hist_roll = {i: deque(maxlen=250) for i in range(1, 5)}
        self.imu_hist_pitch = {i: deque(maxlen=250) for i in range(1, 5)}
        self.fused_history = deque(maxlen=250)

        self.bench_enabled = False
        self.bench_skip = 0
        self.bench_hist_infer_ms = {k: deque(maxlen=250) for k in ["lite", "full", "heavy"]}
        self.bench_hist_lag_ms = {k: deque(maxlen=250) for k in ["lite", "full", "heavy"]}

        self.selected_joints: List[str] = []   # para páginas de visão
        self.fuse_pair: Tuple[int, int] = (1, 2)
        self.fuse_joint: str = ALL_JOINTS[0] if ALL_JOINTS else ""
        self.comp_filter = ComplementaryFilter(alpha=0.98)

        # -------------------------
        # Recording / Review
        # -------------------------
        self.recording = False
        self.rec_folder = None
        self.rec_xlsx_path = None
        self.rec_video_path = None
        self.wb = None
        self.ws = None
        self.video_writer = None
        self.rec_start_ts = None
        self.rec_row_idx = 0
        self.rec_timer: Optional[QTimer] = None

        self.reviewing = False
        self.review_rows = []
        self.review_i = 0
        self.review_cap = None
        self.review_xlsx_path: Optional[str] = None
        self.review_video_path: Optional[str] = None

        self.review_timer = QTimer()
        self.review_timer.timeout.connect(self._review_tick)

        # -------------------------
        # UI (pages)
        # -------------------------
        self._build_shell_ui()

        # -------------------------
        # Workers
        # -------------------------
        self._setup_workers()

        # tick central p/ atualizar páginas
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self._ui_tick)
        self.ui_timer.start(50)

    # ==========================================================
    # UI shell / navegação
    # ==========================================================
    def _build_shell_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # sidebar
        side = QWidget()
        side.setFixedWidth(190)
        sv = QVBoxLayout(side)
        sv.setSpacing(8)

        title = QLabel("Reausys Fusion")
        title.setStyleSheet("font-weight: 900; font-size: 16px;")
        sv.addWidget(title)

        self.btn_home = QPushButton("Home")
        self.btn_about = QPushButton("About")
        #self.btn_imu = QPushButton("IMUs")
        self.btn_bench = QPushButton("Benchmark")
        self.btn_cam = QPushButton("Camera Detect")
        self.btn_dash = QPushButton("Imu Dashboard")
        self.btn_fusion = QPushButton("Fusion (Imu + Camera)")
        self.btn_gt = QPushButton("GameTherapy Config")

        for b in (self.btn_home, self.btn_about, self.btn_cam, self.btn_fusion, self.btn_dash, self.btn_bench, self.btn_gt):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet("padding:10px; font-weight:900; border-radius:10px; background:#242432;")
            sv.addWidget(b)

        sv.addStretch()
        layout.addWidget(side)

        # stacked pages
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.benchmark_page = BenchmarkPage(self)
        self.stack.addWidget(self.benchmark_page)
        self.btn_bench.clicked.connect(lambda: self.stack.setCurrentWidget(self.benchmark_page))
        self.gametherapy_config_page = GameTherapyConfigPage(self)
        self.stack.addWidget(self.gametherapy_config_page)
        self.btn_gt.clicked.connect(lambda: self.stack.setCurrentWidget(self.gametherapy_config_page))

        # instantiate pages (pass controller = self)
        self.home_page = HomePage(self)
        self.imu_page = ImuPage(self)
        self.camera_page = CameraPage(self)
        self.fusion_page = FusionPage(self)
        self.dashboard_page = DashboardPage(self)
        self.about_page = AboutPage(self)

        self.stack.addWidget(self.home_page)
        self.stack.addWidget(self.imu_page)
        self.stack.addWidget(self.camera_page)
        self.stack.addWidget(self.fusion_page)
        self.stack.addWidget(self.dashboard_page)
        self.stack.addWidget(self.about_page)

        # nav binds
        self.btn_home.clicked.connect(lambda: self.stack.setCurrentWidget(self.home_page))
        #self.btn_imu.clicked.connect(lambda: self.stack.setCurrentWidget(self.imu_page))
        self.btn_cam.clicked.connect(lambda: self.stack.setCurrentWidget(self.camera_page))
        self.btn_fusion.clicked.connect(lambda: self.stack.setCurrentWidget(self.fusion_page))
        self.btn_dash.clicked.connect(lambda: self.stack.setCurrentWidget(self.dashboard_page))
        self.btn_about.clicked.connect(lambda: self.stack.setCurrentWidget(self.about_page))

        # theme
        self.setStyleSheet("""
            QWidget { font-family: Inter, Segoe UI, Arial; font-size: 12px; color: #EDEDED; }
            QMainWindow { background: #121216; }
            QPushButton:hover { background: #2B2B3A; }
            QLineEdit, QComboBox {
                background: #1B1B22;
                border: 1px solid #2C2C34;
                border-radius: 10px;
                padding: 6px 10px;
            }
            QGroupBox {
                border: 1px solid #2C2C34;
                border-radius: 12px;
                margin-top: 10px;
                padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #FFFFFF;
                font-weight: 900;
            }
        """)

    def set_benchmark_enabled(self, enabled: bool):
        self.bench_enabled = bool(enabled)
        fn = getattr(self.vision_worker, "set_benchmark", None)
        if callable(fn):
            fn(enabled=self.bench_enabled, skip=self.bench_skip)

    def set_benchmark_skip(self, skip: int):
        self.bench_skip = max(0, int(skip))
        fn = getattr(self.vision_worker, "set_benchmark", None)
        if callable(fn):
            fn(enabled=self.bench_enabled, skip=self.bench_skip)

    def set_benchmark_joint(self, joint_name: str):
        self.bench_joint = joint_name

        # opcional: limpar histórico ao trocar a junta
        for k in ("lite", "full", "heavy"):
            self.bench_angle_hist[k].clear()

    def reset_benchmark_metrics(self):
        for k in ("lite", "full", "heavy"):
            self.bench_hist_infer_ms[k].clear()
            self.bench_hist_lag_ms[k].clear()

    # ==========================================================
    # Workers
    # ==========================================================
    def _setup_workers(self):
        # Vision worker thread
        self.vision_thread = QThread()
        self.vision_worker = VisionWorker()
        self.vision_worker.moveToThread(self.vision_thread)
        self.vision_thread.started.connect(self.vision_worker.run)
        self.vision_worker.sample_ready.connect(self._on_vision_sample)
        self.vision_thread.start()

        # Serial worker thread
        self.serial_thread = QThread()
        self.serial_worker = SerialImuWorker()
        self.serial_worker.moveToThread(self.serial_thread)
        self.serial_thread.started.connect(self.serial_worker.run)
        self.serial_worker.sample_ready.connect(self._on_imu_sample)
        self.serial_worker.status_changed.connect(self._on_serial_status)
        self.serial_thread.start()

        # Camera on demand
        self.camera_thread: Optional[QThread] = None
        self.camera_worker: Optional[CameraWorker] = None

        self._push_enabled_imu_ids()

    # ==========================================================
    # API que as páginas chamam
    # ==========================================================
    # -------- Camera --------
    def toggle_camera(self):
        if self.reviewing:
            QMessageBox.warning(self, "Revisão ativa", "Pare a revisão antes de ligar a câmera.")
            return
        if not self.camera_enabled:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self):
        if self.camera_enabled:
            return
        self.camera_enabled = True

        self.camera_thread = QThread()
        self.camera_worker = CameraWorker(cam_index=CAM_INDEX, width=CAM_W, height=CAM_H, fps=CAM_FPS)
        self.camera_worker.moveToThread(self.camera_thread)
        self.camera_thread.started.connect(self.camera_worker.run)
        self.camera_worker.frame_ready.connect(self._on_frame)
        self.camera_worker.status_changed.connect(self._on_camera_status)
        self.camera_thread.start()

        # notifica páginas (se tiverem handlers)
        self._notify_pages("on_camera_toggled", True)

    def stop_camera(self):
        if not self.camera_enabled:
            return
        self.camera_enabled = False

        try:
            if self.camera_worker is not None:
                self.camera_worker.set_freeze(False)
                self.camera_worker.stop()
        except Exception:
            pass

        try:
            if self.camera_thread is not None:
                self.camera_thread.quit()
                self.camera_thread.wait(1500)
        except Exception:
            pass

        self.camera_worker = None
        self.camera_thread = None
        self.latest_frame = None
        self.latest_frame_ts = 0.0
        self.latest_frame_idx = 0

        self._notify_pages("on_camera_toggled", False)

    def set_camera_freeze(self, freeze: bool):
        if self.camera_worker is not None:
            self.camera_worker.set_freeze(freeze)

    # -------- Serial / IMUs --------
    def toggle_serial(self, port: str, baud: int = 230400):
        """
        Páginas podem chamar:
          controller.toggle_serial(port_text)
        """
        port = (port or "").strip()
        if not port:
            QMessageBox.warning(self, "Serial", "Informe a porta serial (ex: /dev/ttyUSB0).")
            return
        if not self.serial_connected:
            self.serial_worker.connect_serial(port, baud)
        else:
            self.serial_worker.disconnect_serial()

    def set_imu_enabled(self, imu_id: int, enabled: bool):
        self.imu_enabled[imu_id] = bool(enabled)
        if not enabled:
            self.imu_latest[imu_id] = None
            self.imu_hist_roll[imu_id].clear()
            self.imu_hist_pitch[imu_id].clear()
            self.imu_last_ts[imu_id] = 0.0
        self._push_enabled_imu_ids()

    def _push_enabled_imu_ids(self):
        self.enabled_imu_ids = {i for i in range(1, 5) if self.imu_enabled[i]}
        self.serial_worker.set_enabled_ids(self.enabled_imu_ids)

    # -------- Vision selection --------
    def set_selected_joints(self, joints: List[str]):
        self.selected_joints = list(joints)[:3] if joints else []

    # -------- Joint selection (single, for camera overlay/3D) --------
    def set_selected_joint(self, name: str):
        """CameraPage chama quando o usuário clica numa junta."""
        if name in ALL_JOINTS:
            self.selected_joint = name

    def _joint_triplet_names(self, joint_name: str):
        """Retorna (A,B,C) em nomes MediaPipe para a junta."""
        for name, (A, B, C), _ in ANGLE_DEFS:
            if name == joint_name:
                return A, B, C
        return None

    def _draw_joint_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Desenha no preview: 2 elos (A-B e B-C) + ponto da junta (B) + texto com ângulo.
        Requer VisionSample.landmarks no self.latest_vision.
        """
        if frame_bgr is None:
            return frame_bgr
        if self.latest_vision is None or not getattr(self.latest_vision, "landmarks", None):
            return frame_bgr

        trip = self._joint_triplet_names(self.selected_joint)
        if not trip:
            return frame_bgr

        Aname, Bname, Cname = trip
        lms = self.latest_vision.landmarks
        if Aname not in lms or Bname not in lms or Cname not in lms:
            return frame_bgr

        h, w = frame_bgr.shape[:2]

        def to_px(name: str):
            x, y, z, vis = lms[name]
            return int(x * w), int(y * h), float(vis)

        ax, ay, av = to_px(Aname)
        bx, by, bv = to_px(Bname)
        cx, cy, cv = to_px(Cname)

        out = frame_bgr.copy()

        # elos (linhas)
        cv2.line(out, (ax, ay), (bx, by), (0, 255, 255), 2)
        cv2.line(out, (bx, by), (cx, cy), (0, 255, 255), 2)

        # pontos A, B, C (B destacado)
        cv2.circle(out, (ax, ay), 6, (0, 255, 255), -1)
        cv2.circle(out, (cx, cy), 6, (0, 255, 255), -1)
        cv2.circle(out, (bx, by), 9, (0, 0, 255), -1)

        # texto com ângulo
        ang = None
        if self.latest_vision and getattr(self.latest_vision, "angles", None):
            ang = self.latest_vision.angles.get(self.selected_joint)

        txt = f"{self.selected_joint}"
        if ang is not None:
            txt += f"  {ang:.1f} deg"
        cv2.putText(out, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return out


    # -------- Fusion --------
    def toggle_fusion(self):
        self.fusion_enabled = not self.fusion_enabled
        if not self.fusion_enabled:
            self.fused_history.clear()
            self.comp_filter.reset()
        self._notify_pages("on_fusion_toggled", self.fusion_enabled)

    def set_fusion_pair(self, text: str):
        if text == "IMU3+IMU4":
            self.fuse_pair = (3, 4)
        else:
            self.fuse_pair = (1, 2)

    def set_fuse_joint(self, joint: str):
        if joint in ALL_JOINTS:
            self.fuse_joint = joint

    def set_alpha(self, alpha: float):
        alpha = float(alpha)
        alpha = max(0.0, min(1.0, alpha))
        self.comp_filter.alpha = alpha

    # -------- Recording --------
    def toggle_recording(self, options: Optional[dict] = None):
        """
        options esperado (dict) vindo da página:
          {
            "timestamp": True,
            "video": True,
            "imus": True,
            "camera": True,
            "fusion": True
          }
        Se None: assume tudo True (menos video se não houver camera).
        """
        if self.reviewing:
            QMessageBox.warning(self, "Revisão ativa", "Pare a revisão antes de gravar.")
            return

        if not self.recording:
            folder = QFileDialog.getExistingDirectory(self, "Escolha a pasta para salvar")
            if not folder:
                return
            self.start_recording(folder, options or {})
        else:
            self.stop_recording()

    def start_recording(self, folder: str, options: dict):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.rec_folder = folder
        self.rec_xlsx_path = os.path.join(folder, f"terapia_{ts}.xlsx")
        self.rec_video_path = os.path.join(folder, f"terapia_{ts}.avi")

        # defaults
        opt_ts = bool(options.get("timestamp", True))
        opt_video = bool(options.get("video", True))
        opt_imus = bool(options.get("imus", True))
        opt_cam = bool(options.get("camera", True))
        opt_fusion = bool(options.get("fusion", True))

        self.wb = Workbook()
        self.ws = self.wb.active
        self.ws.title = "data"

        header = []
        if opt_ts:
            header += ["t_sec", "unix_ts", "frame_idx"]
        if opt_cam:
            header += [f"cam_{j}" for j in ALL_JOINTS]
        if opt_imus:
            for i in range(1, 5):
                header += [f"imu{i}_roll", f"imu{i}_pitch"]
        if opt_fusion:
            header += ["fused"]
        self.ws.append(header)

        self.video_writer = None
        if opt_video:
            try:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                self.video_writer = cv2.VideoWriter(self.rec_video_path, fourcc, CAM_FPS, (CAM_W, CAM_H))
            except Exception:
                self.video_writer = None

        self.recording = True
        self.rec_start_ts = time.time()
        self.rec_row_idx = 0

        # timer 20Hz
        self.rec_timer = QTimer()
        self.rec_timer.timeout.connect(lambda: self._record_tick(opt_ts, opt_cam, opt_imus, opt_fusion))
        self.rec_timer.start(50)

        self._notify_pages("on_recording_toggled", True)

    def stop_recording(self):
        try:
            if self.rec_timer is not None:
                self.rec_timer.stop()
        except Exception:
            pass

        try:
            if self.video_writer is not None:
                self.video_writer.release()
        except Exception:
            pass
        self.video_writer = None

        ok_xlsx = False
        try:
            if self.wb is not None and self.rec_xlsx_path:
                self.wb.save(self.rec_xlsx_path)
                ok_xlsx = os.path.exists(self.rec_xlsx_path) and os.path.getsize(self.rec_xlsx_path) > 0
        except Exception:
            ok_xlsx = False

        self.recording = False
        self.wb = None
        self.ws = None
        self.rec_folder = None
        self.rec_start_ts = None
        self.rec_row_idx = 0

        self._notify_pages("on_recording_toggled", False)

        if ok_xlsx:
            QMessageBox.information(self, "Gravação", "Dados salvos com sucesso.")
        else:
            QMessageBox.warning(self, "Gravação", "Falha ao salvar XLSX.")

    def _record_tick(self, opt_ts: bool, opt_cam: bool, opt_imus: bool, opt_fusion: bool):
        if not self.recording or self.ws is None or self.rec_start_ts is None:
            return

        row = []
        t_sec = time.time() - self.rec_start_ts
        unix_ts = time.time()
        frame_idx = int(self.latest_frame_idx)

        if opt_ts:
            row += [t_sec, unix_ts, frame_idx]

        if opt_cam:
            angles = self.latest_vision.angles if self.latest_vision else {}
            for j in ALL_JOINTS:
                row.append(angles.get(j, ""))

        if opt_imus:
            for i in range(1, 5):
                s = self.imu_latest[i]
                row += [("" if s is None else s.roll), ("" if s is None else s.pitch)]

        if opt_fusion:
            fused = self.compute_fused_value()
            row.append("" if fused is None else float(fused))

        try:
            self.ws.append(row)
            self.rec_row_idx += 1
            if (self.rec_row_idx % 40) == 0:
                self.wb.save(self.rec_xlsx_path)
        except Exception:
            pass

    # -------- Review --------
    def open_review(self):
        if self.recording:
            QMessageBox.warning(self, "Gravação ativa", "Pare a gravação antes de revisar.")
            return

        xlsx_path, _ = QFileDialog.getOpenFileName(self, "Abrir terapia (.xlsx)", "", "Excel (*.xlsx)")
        if not xlsx_path:
            return

        video_path, _ = QFileDialog.getOpenFileName(self, "Abrir vídeo da terapia", "", "Video (*.avi *.mp4 *.mkv)")
        if not video_path:
            return

        try:
            wb = load_workbook(xlsx_path, data_only=True)
            ws = wb.active
            rows = list(ws.iter_rows(values_only=True))
            if len(rows) < 2:
                QMessageBox.warning(self, "Erro", "XLSX sem dados.")
                return
            header = [str(x) for x in rows[0]]
            data = rows[1:]
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Falha ao abrir XLSX:\n{e}")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            QMessageBox.critical(self, "Erro", "Não consegui abrir o vídeo.")
            return

        # entra em modo review (desliga câmera live)
        if self.camera_enabled:
            self.stop_camera()

        self.review_xlsx_path = xlsx_path
        self.review_video_path = video_path
        self.review_rows = self._parse_review_rows(header, data)
        self.review_i = 0
        self.review_cap = cap
        self.reviewing = True

        # limpa históricos
        for j in ALL_JOINTS:
            self.vision_hist[j].clear()
        for i in range(1, 5):
            self.imu_hist_roll[i].clear()
            self.imu_hist_pitch[i].clear()
            self.imu_latest[i] = None
        self.fused_history.clear()
        self.comp_filter.reset()

        self.review_timer.start(33)
        self._notify_pages("on_review_toggled", True)
        QMessageBox.information(self, "Revisão", "Revisão iniciada (loop).")

    def stop_review(self):
        if not self.reviewing:
            return
        self.review_timer.stop()
        try:
            if self.review_cap is not None:
                self.review_cap.release()
        except Exception:
            pass
        self.review_cap = None
        self.reviewing = False
        self.review_rows = []
        self.review_i = 0
        self.review_xlsx_path = None
        self.review_video_path = None

        self._notify_pages("on_review_toggled", False)

    # ==========================================================
    # Callbacks dos workers
    # ==========================================================
    def _on_camera_status(self, ok: bool):
        # páginas usam "stale" via ui_tick, então aqui pode ficar vazio
        pass

    def _on_frame(self, frame_bgr: np.ndarray, ts: float, frame_idx: int):
        self.latest_frame = frame_bgr
        self.latest_frame_ts = ts
        self.latest_frame_idx = frame_idx

        # sincroniza frame_idx no serial
        self.serial_worker.set_latest_frame_idx(frame_idx)

        # empurra frame para visão
        self.vision_worker.push_frame(frame_bgr, ts, frame_idx)

        # grava vídeo (se houver)
        if self.recording and self.video_writer is not None:
            try:
                self.video_writer.write(frame_bgr)
            except Exception:
                pass

    def _on_serial_status(self, connected: bool):
        self.serial_connected = connected
        self._notify_pages("on_serial_status", connected)

    def _on_imu_sample(self, imu_id: int, sample: ImuSample):
        if not self.imu_enabled.get(imu_id, False):
            return
        self.imu_latest[imu_id] = sample
        self.imu_last_ts[imu_id] = sample.ts
        self.imu_hist_roll[imu_id].append(sample.roll)
        self.imu_hist_pitch[imu_id].append(sample.pitch)
        # se existir yaw no sample
        syaw = getattr(sample, "yaw", None)
        if syaw is not None:
            self.imu_hist_yaw[imu_id].append(float(syaw))

    def _on_vision_sample(self, sample):

        # ============================
        # MODO BENCHMARK
        # ============================
        if isinstance(sample, dict) and sample.get("type") == "benchmark":

            # --- tempos ---
            infer_ms = sample.get("infer_ms", {})
            lag_ms = sample.get("lag_ms", {})

            for k in ("lite", "full", "heavy"):
                if k in infer_ms:
                    self.bench_hist_infer_ms[k].append(float(infer_ms[k]))
                if k in lag_ms:
                    self.bench_hist_lag_ms[k].append(float(lag_ms[k]))

            # --- ÂNGULO da junta selecionada ---
            # self.bench_joint vem da BenchmarkPage (combo de juntas)
            joint = self.bench_joint
            angles_by_model = sample.get("angles_by_model", {})

            if joint:
                for k in ("lite", "full", "heavy"):
                    angs = angles_by_model.get(k, {})
                    if joint in angs:
                        self.bench_angle_hist[k].append(float(angs[joint]))

            return  # ⚠️ importante: não cai no modo normal

        # ============================
        # MODO NORMAL (CameraPage)
        # ============================
        self.latest_vision = sample

        for j in self.selected_joints:
            if j in sample.angles:
                self.vision_hist[j].append(sample.angles[j])

    # ==========================================================
    # Fusion compute
    # ==========================================================
    def compute_fused_value(self) -> Optional[float]:
        if not self.fusion_enabled:
            return None

        a, b = self.fuse_pair
        imu_a = self.imu_latest[a].pitch if self.imu_latest[a] is not None else None
        imu_b = self.imu_latest[b].pitch if self.imu_latest[b] is not None else None

        imu_angle = None
        if imu_a is not None and imu_b is not None:
            imu_angle = 0.5 * (imu_a + imu_b)
        elif imu_a is not None:
            imu_angle = imu_a
        elif imu_b is not None:
            imu_angle = imu_b

        vision_angle = self.latest_vision.angles.get(self.fuse_joint) if self.latest_vision else None
        return self.comp_filter.update(vision_angle, imu_angle)

    # ==========================================================
    # Review internals
    # ==========================================================
    def _parse_review_rows(self, header: List[str], data_rows: List[Tuple]) -> List[Dict]:
        idx = {h: i for i, h in enumerate(header)}
        out = []

        def get(row, key, default=None):
            if key not in idx:
                return default
            return row[idx[key]]

        for r in data_rows:
            frame_idx = int(get(r, "frame_idx", 0) or 0)

            angles = {}
            for j in ALL_JOINTS:
                v = get(r, f"cam_{j}", None)
                if v not in (None, ""):
                    try:
                        angles[j] = float(v)
                    except Exception:
                        pass

            imus = {}
            for i in range(1, 5):
                rr = get(r, f"imu{i}_roll", None)
                pp = get(r, f"imu{i}_pitch", None)
                try:
                    rr = float(rr) if rr not in (None, "") else None
                    pp = float(pp) if pp not in (None, "") else None
                except Exception:
                    rr, pp = None, None
                imus[i] = (rr, pp)

            fused = get(r, "fused", None)
            try:
                fused = float(fused) if fused not in (None, "") else None
            except Exception:
                fused = None

            out.append({"frame_idx": frame_idx, "angles": angles, "imus": imus, "fused": fused})

        return out

    def _review_tick(self):
        if not self.reviewing or not self.review_rows or self.review_cap is None:
            return

        if self.review_i >= len(self.review_rows):
            self.review_i = 0

        row = self.review_rows[self.review_i]
        self.review_i += 1

        fi = int(row["frame_idx"])
        if fi > 0:
            self.review_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fi - 1))

        ok, frame = self.review_cap.read()
        if not ok or frame is None:
            self.review_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        self.latest_frame = frame
        self.latest_frame_ts = time.time()
        self.latest_frame_idx = fi

        for j, val in row["angles"].items():
            self.vision_hist[j].append(val)

        for i in range(1, 5):
            rr, pp = row["imus"].get(i, (None, None))
            if rr is not None:
                self.imu_hist_roll[i].append(rr)
            if pp is not None:
                self.imu_hist_pitch[i].append(pp)

        if row["fused"] is not None:
            self.fused_history.append(row["fused"])

    # ==========================================================
    # UI tick: empurra estado para páginas
    # ==========================================================
    def _joint_triplet_names(self, joint_name: str):
        for name, (A, B, C), _ in ANGLE_DEFS:
            if name == joint_name:
                return A, B, C
        return None

    def _draw_joint_overlay(self, frame_bgr: np.ndarray, joint_name: str) -> np.ndarray:
        """
        Desenha A-B-C (dois elos e pontos) no frame usando latest_vision.landmarks.
        """
        if frame_bgr is None or self.latest_vision is None or not getattr(self.latest_vision, "landmarks", None):
            return frame_bgr

        trip = self._joint_triplet_names(joint_name)
        if not trip:
            return frame_bgr

        A, B, C = trip
        lms = self.latest_vision.landmarks
        if A not in lms or B not in lms or C not in lms:
            return frame_bgr

        ax, ay, az, av = lms[A]
        bx, by, bz, bv = lms[B]
        cx, cy, cz, cv = lms[C]

        # opcional: ignora se pouca visibilidade
        if (av < 0.3) or (bv < 0.3) or (cv < 0.3):
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        pa = (int(ax * w), int(ay * h))
        pb = (int(bx * w), int(by * h))
        pc = (int(cx * w), int(cy * h))

        out = frame_bgr.copy()

        # elos (linhas)
        cv2.line(out, pa, pb, (0, 255, 255), 2)  # amarelo
        cv2.line(out, pb, pc, (0, 255, 255), 2)

        # pontos (A e C)
        cv2.circle(out, pa, 6, (0, 255, 255), -1)
        cv2.circle(out, pc, 6, (0, 255, 255), -1)

        # junta de interesse (B) destacada
        cv2.circle(out, pb, 9, (0, 0, 255), -1)  # vermelho

        # label
        cv2.putText(out, joint_name, (pb[0] + 10, pb[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return out

    def _ui_tick(self):
        now = time.time()

        # fused history (live)
        if self.fusion_enabled and not self.reviewing:
            fused = self.compute_fused_value()
            if fused is not None:
                self.fused_history.append(float(fused))

        # envia preview frame para páginas (com overlay da junta selecionada)
        if self.latest_frame is not None:
            # desenha overlay do triplet A-B-C da junta selecionada
            joint_name = getattr(self, "selected_joint", None) or (
                self.selected_joints[0] if self.selected_joints else None)

            # manda frame cru; CameraPage decide desenhar (checkbox)
            self._notify_pages("update_preview_frame", self.latest_frame)

        # envia alguns “status” úteis
        cam_ok = self.latest_frame is not None and (now - self.latest_frame_ts) < 0.8
        self._notify_pages("update_status", {
            "camera_enabled": self.camera_enabled,
            "camera_ok": cam_ok,
            "serial_connected": self.serial_connected,
            "reviewing": self.reviewing,
            "review_xlsx": os.path.basename(self.review_xlsx_path) if self.review_xlsx_path else None,
        })

        # envia dados para gráficos/3D (se páginas implementarem)
        self._notify_pages("update_timeseries", {
            "vision_hist": self.vision_hist,
            "imu_hist_roll": self.imu_hist_roll,
            "imu_hist_pitch": self.imu_hist_pitch,
            "imu_hist_yaw": self.imu_hist_yaw,
            "fused_history": self.fused_history,
            "imu_latest": self.imu_latest,
            "latest_vision": self.latest_vision,
            "fuse_joint": self.fuse_joint,
            "fuse_pair": self.fuse_pair,
            "bench_infer_ms": self.bench_hist_infer_ms,
            "bench_lag_ms": self.bench_hist_lag_ms,
            "bench_fps": float(CAM_FPS),
            "bench_joint": self.bench_joint,
            "bench_angle_hist": self.bench_angle_hist,
            "bench_infer_ms": self.bench_hist_infer_ms,
            "bench_enabled": self.bench_enabled,
        }

                           )

    def _notify_pages(self, method_name: str, *args):
        """
        Chama method_name(page, *args) se existir.
        Evita quebrar quando uma página ainda não implementou um handler.
        """
        pages = [self.home_page, self.imu_page, self.camera_page, self.fusion_page,
                 self.dashboard_page, self.benchmark_page, self.about_page,
                 self.gametherapy_config_page]

        for p in pages:
            fn = getattr(p, method_name, None)
            if callable(fn):
                try:
                    fn(*args)
                except Exception as e:
                    print(f"[notify_pages] ERRO em {p.__class__.__name__}.{method_name}: {e}")
                    traceback.print_exc()

    # ==========================================================
    # Close
    # ==========================================================
    def closeEvent(self, event):
        # stop review
        try:
            self.stop_review()
        except Exception:
            pass

        # stop recording
        try:
            if self.recording:
                self.stop_recording()
        except Exception:
            pass

        # stop camera
        try:
            if self.camera_enabled:
                self.stop_camera()
        except Exception:
            pass

        # stop vision
        try:
            self.vision_worker.stop()
        except Exception:
            pass
        try:
            self.vision_thread.quit()
            self.vision_thread.wait(1500)
        except Exception:
            pass

        # stop serial
        try:
            self.serial_worker.stop()
        except Exception:
            pass
        try:
            self.serial_thread.quit()
            self.serial_thread.wait(1500)
        except Exception:
            pass

        event.accept()


def main():
    os.environ.setdefault("NO_AT_BRIDGE", "1")
    os.environ["QT_OPENGL"] = "software"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    app = QApplication(sys.argv)

    pg.setConfigOption("background", (18, 18, 22))
    pg.setConfigOption("foreground", (240, 240, 240))
    pg.setConfigOptions(antialias=True)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

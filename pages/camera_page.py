# pages/camera_page.py
import cv2
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QComboBox, QCheckBox
)

from models.config import PREVIEW_W, PREVIEW_H
from models.data_models import ANGLE_DEFS
from visualization.arm3d_widget import Arm3DWidget


def _find_triplet_for_joint(joint_name: str):
    """
    joint_name: ex "Cotovelo direito"
    retorna (A,B,C,Bname) onde A/B/C são nomes de landmarks do mediapipe tasks
    """
    for name, (A, B, C), Bname in ANGLE_DEFS:
        if name == joint_name:
            return A, B, C, Bname
    return None


def _to_qimage(frame_bgr, w, h):
    frame = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hh, ww, ch = rgb.shape
    return QImage(rgb.data, ww, hh, ch * ww, QImage.Format.Format_RGB888).copy()


class CameraPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        self._last_frame = None
        self._last_landmarks = None
        self._last_angles = {}

        # ---- layout base ----
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # ---- topo: status + controles ----
        top = QHBoxLayout()
        self.lbl_status = QLabel("Camera: OFF | Visão: ...")
        self.lbl_status.setStyleSheet("font-weight: 900;")
        top.addWidget(self.lbl_status, 1)

        self.btn_toggle = QPushButton("Ativar / Desativar Camera")
        self.btn_toggle.clicked.connect(controller.toggle_camera)
        top.addWidget(self.btn_toggle)

        self.cb_freeze = QCheckBox("Freeze preview")
        self.cb_freeze.stateChanged.connect(self._on_freeze)
        top.addWidget(self.cb_freeze)

        root.addLayout(top)

        # ---- row principal: preview + 2D stick + gráfico ----
        mid = QHBoxLayout()
        mid.setSpacing(12)

        # preview
        left_box = QGroupBox("Preview + landmarks")
        lv = QVBoxLayout(left_box)
        self.preview = QLabel()
        self.preview.setFixedSize(PREVIEW_W, PREVIEW_H)
        self.preview.setStyleSheet("background:#0D0D10; border:1px solid #2C2C34; border-radius:12px;")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lv.addWidget(self.preview)

        # seletor de junta
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Junta de interesse:"))
        self.cmb_joint = QComboBox()
        self.cmb_joint.addItems([n for n, *_ in ANGLE_DEFS])
        self.cmb_joint.currentTextChanged.connect(self._on_joint_changed)
        sel_row.addWidget(self.cmb_joint, 1)
        lv.addLayout(sel_row)

        mid.addWidget(left_box, 2)

        # stick 2D
        stick_box = QGroupBox("Reconstrução (2D)")
        sv = QVBoxLayout(stick_box)
        self.arm2d = Arm3DWidget()  # agora é 2D
        sv.addWidget(self.arm2d, 1)
        mid.addWidget(stick_box, 2)

        # gráfico do ângulo
        plot_box = QGroupBox("Ângulo ao longo do tempo")
        pv = QVBoxLayout(plot_box)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setTitle("Ângulo (deg)")
        self.curve = self.plot.plot([], [])
        pv.addWidget(self.plot, 1)
        mid.addWidget(plot_box, 3)

        root.addLayout(mid, 1)

        # ---- gravação/revisão ----
        rec_box = QGroupBox("Gravação / Revisão")
        rv = QHBoxLayout(rec_box)
        self.btn_record = QPushButton("Gravar")
        self.btn_record.clicked.connect(self._on_record)
        rv.addWidget(self.btn_record)

        self.btn_review = QPushButton("Revisar")
        self.btn_review.clicked.connect(controller.open_review)
        rv.addWidget(self.btn_review)

        self.btn_stop_review = QPushButton("Parar revisão")
        self.btn_stop_review.clicked.connect(controller.stop_review)
        rv.addWidget(self.btn_stop_review)

        rv.addStretch()
        root.addWidget(rec_box)

        # default joint
        self.controller.selected_joint = self.cmb_joint.currentText()

    # ---------- callbacks UI ----------
    def _on_freeze(self):
        self.controller.set_camera_freeze(self.cb_freeze.isChecked())

    def _on_joint_changed(self, joint_name: str):
        self.controller.selected_joint = joint_name
        # garante que esse joint esteja sendo historizado
        self.controller.set_selected_joints([joint_name])

    def _on_record(self):
        # grava do jeito “completo” (timestamp/video/imus/camera/fusion)
        self.controller.toggle_recording({
            "timestamp": True,
            "video": True,
            "imus": True,
            "camera": True,
            "fusion": True
        })

    # ---------- chamados pelo controller (MainWindow._notify_pages) ----------
    def update_status(self, st: dict):
        cam_enabled = st.get("camera_enabled", False)
        cam_ok = st.get("camera_ok", False)
        reviewing = st.get("reviewing", False)
        review_xlsx = st.get("review_xlsx", None)

        if reviewing:
            self.lbl_status.setText(f"Camera: REVIEW | {review_xlsx or ''}")
        else:
            if not cam_enabled:
                self.lbl_status.setText("Camera: OFF")
            else:
                self.lbl_status.setText(f"Camera: {'OK' if cam_ok else 'Stale'}")

    def update_preview_frame(self, frame_bgr: np.ndarray):
        self._last_frame = frame_bgr

        # desenha overlay se tiver landmarks
        frame = frame_bgr.copy()
        if self._last_landmarks is not None:
            self._draw_joint_overlay(frame)

        self.preview.setPixmap(QPixmap.fromImage(_to_qimage(frame, PREVIEW_W, PREVIEW_H)))

    def update_timeseries(self, payload: dict):
        latest_vision = payload.get("latest_vision", None)
        if latest_vision is not None:
            self._last_angles = latest_vision.angles or {}
            self._last_landmarks = latest_vision.landmarks

        # atualiza gráfico do ângulo da junta selecionada
        j = self.cmb_joint.currentText()
        hist = payload.get("vision_hist", {}).get(j, None)
        if hist is not None:
            data = list(hist)
            self.curve.setData(np.arange(len(data)), np.array(data, dtype=np.float32) if data else [])
            if j in self._last_angles:
                self.plot.setTitle(f"{j}: {self._last_angles[j]:.1f} deg")
            else:
                self.plot.setTitle(f"{j}: (sem detecção)")

        # atualiza stick 2D (A-B-C)
        self._update_stick_from_landmarks()

    # ---------- helpers ----------
    def _update_stick_from_landmarks(self):
        lm = self._last_landmarks
        if not lm:
            self.arm2d.set_triplet(None, None, None)
            return

        joint = self.cmb_joint.currentText()
        trip = _find_triplet_for_joint(joint)
        if not trip:
            self.arm2d.set_triplet(None, None, None)
            return

        Aname, Bname, Cname, _ = trip
        if Aname not in lm or Bname not in lm or Cname not in lm:
            self.arm2d.set_triplet(None, None, None)
            return

        ax, ay, az, av = lm[Aname]
        bx, by, bz, bv = lm[Bname]
        cx, cy, cz, cv = lm[Cname]

        # se visibilidade muito baixa, evita “piscadas”
        if (av < 0.3) or (bv < 0.3) or (cv < 0.3):
            self.arm2d.set_triplet(None, None, None)
            return

        self.arm2d.set_triplet((ax, ay, az), (bx, by, bz), (cx, cy, cz))

    def _draw_joint_overlay(self, frame_bgr: np.ndarray):
        """
        Desenha A, B e C do ângulo selecionado no preview.
        """
        lm = self._last_landmarks
        if not lm:
            return

        joint = self.cmb_joint.currentText()
        trip = _find_triplet_for_joint(joint)
        if not trip:
            return

        Aname, Bname, Cname, _ = trip
        h, w = frame_bgr.shape[:2]

        def draw_pt(name, color):
            if name not in lm:
                return
            x, y, z, vis = lm[name]
            if vis < 0.3:
                return
            px = int(x * w)
            py = int(y * h)
            cv2.circle(frame_bgr, (px, py), 6, color, -1)
            cv2.circle(frame_bgr, (px, py), 10, color, 2)

        # cores BGR
        draw_pt(Aname, (0, 0, 255))     # A vermelho
        draw_pt(Bname, (0, 255, 0))     # B verde
        draw_pt(Cname, (255, 0, 0))     # C azul

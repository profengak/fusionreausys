# pages/camera_page.py
import cv2
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QCheckBox
)

from models.data_models import ANGLE_DEFS
from models.config import PREVIEW_W, PREVIEW_H
from visualization.arm3d_widget import Arm3DWidget


def _triplet_for_joint(joint_name: str):
    for name, (A, B, C), _b in ANGLE_DEFS:
        if name == joint_name:
            return A, B, C
    return None


class CameraPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        self._last_frame = None
        self._last_landmarks = None  # dict name -> (x,y,z,vis)
        self._selected_joint = controller.selected_joint if hasattr(controller, "selected_joint") else None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Top bar
        top = QHBoxLayout()
        top.addWidget(QLabel("Câmera (detecção + overlay + 3D)"))

        top.addStretch()

        top.addWidget(QLabel("Junta:"))
        self.cmb_joint = QComboBox()
        self.cmb_joint.addItems([n for n, *_ in ANGLE_DEFS])
        if self._selected_joint:
            i = self.cmb_joint.findText(self._selected_joint)
            if i >= 0:
                self.cmb_joint.setCurrentIndex(i)
        self.cmb_joint.currentTextChanged.connect(self._on_joint_changed)
        top.addWidget(self.cmb_joint, 1)

        self.cb_overlay = QCheckBox("Mostrar overlay")
        self.cb_overlay.setChecked(True)
        top.addWidget(self.cb_overlay)

        self.btn_toggle = QPushButton("Ativar / Desativar Câmera")
        self.btn_toggle.clicked.connect(controller.toggle_camera)
        top.addWidget(self.btn_toggle)

        root.addLayout(top)

        # Main row: preview + 3D
        row = QHBoxLayout()
        row.setSpacing(10)

        # Preview
        preview_box = QGroupBox("Preview")
        pv = QVBoxLayout(preview_box)
        self.lbl_preview = QLabel()
        self.lbl_preview.setFixedSize(PREVIEW_W, PREVIEW_H)
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setStyleSheet("background:#0D0D10; border:1px solid #2C2C34; border-radius:12px;")
        pv.addWidget(self.lbl_preview, alignment=Qt.AlignmentFlag.AlignLeft)
        row.addWidget(preview_box, 2)

        # 3D
        three_box = QGroupBox("Reconstrução 3D (elos A-B-C)")
        tv = QVBoxLayout(three_box)
        self.arm3d = Arm3DWidget()
        tv.addWidget(self.arm3d, 1)
        row.addWidget(three_box, 2)

        root.addLayout(row)

        # Plot
        plot_box = QGroupBox("Ângulo selecionado ao longo do tempo")
        pl = QVBoxLayout(plot_box)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setTitle("Ângulo (deg)")
        self.curve = self.plot.plot([], [])
        pl.addWidget(self.plot)
        root.addWidget(plot_box)

        # Recording / Review
        rec_box = QGroupBox("Gravação / Revisão")
        rv = QHBoxLayout(rec_box)

        self.cb_ts = QCheckBox("timestamp"); self.cb_ts.setChecked(True)
        self.cb_video = QCheckBox("video"); self.cb_video.setChecked(True)
        self.cb_imus = QCheckBox("imus"); self.cb_imus.setChecked(True)
        self.cb_cam = QCheckBox("camera"); self.cb_cam.setChecked(True)
        self.cb_fusion = QCheckBox("fusion"); self.cb_fusion.setChecked(True)

        for cb in (self.cb_ts, self.cb_video, self.cb_imus, self.cb_cam, self.cb_fusion):
            rv.addWidget(cb)

        rv.addStretch()

        btn_record = QPushButton("Gravar")
        btn_record.clicked.connect(self._on_record_clicked)
        rv.addWidget(btn_record)

        btn_review = QPushButton("Revisar")
        btn_review.clicked.connect(controller.open_review)
        rv.addWidget(btn_review)

        btn_stop = QPushButton("Parar revisão")
        btn_stop.clicked.connect(controller.stop_review)
        rv.addWidget(btn_stop)

        root.addWidget(rec_box)

        # define joint inicial no controller
        self._on_joint_changed(self.cmb_joint.currentText())

    def _on_joint_changed(self, joint_name: str):
        self._selected_joint = joint_name
        self.controller.selected_joint = joint_name  # mantém no controller

        # importante: para o MainWindow alimentar o hist, precisa estar selecionado
        self.controller.set_selected_joints([joint_name])

    def _on_record_clicked(self):
        opts = {
            "timestamp": self.cb_ts.isChecked(),
            "video": self.cb_video.isChecked(),
            "imus": self.cb_imus.isChecked(),
            "camera": self.cb_cam.isChecked(),
            "fusion": self.cb_fusion.isChecked(),
        }
        self.controller.toggle_recording(opts)

    # ----- called by controller -----
    def update_preview_frame(self, frame_bgr: np.ndarray):
        self._last_frame = frame_bgr

        if frame_bgr is None:
            self.lbl_preview.clear()
            return

        # overlay (A,B,C)
        out = frame_bgr.copy()
        if self.cb_overlay.isChecked() and self._last_landmarks is not None and self._selected_joint:
            trip = _triplet_for_joint(self._selected_joint)
            if trip:
                A, B, C = trip
                self._draw_triplet(out, A, B, C, self._last_landmarks)

        # render
        qimg = self._to_qimage_small(out, PREVIEW_W, PREVIEW_H)
        self.lbl_preview.setPixmap(QPixmap.fromImage(qimg))

    def update_timeseries(self, payload: dict):
        latest_vision = payload.get("latest_vision", None)
        vision_hist = payload.get("vision_hist", None)

        # pega landmarks para 3D/overlay
        if latest_vision is not None:
            self._last_landmarks = getattr(latest_vision, "landmarks", None)

        # Atualiza 3D: usa A,B,C do joint selecionado
        if self._last_landmarks is not None and self._selected_joint:
            trip = _triplet_for_joint(self._selected_joint)
            if trip:
                A, B, C = trip
                Axyz = self._lm_xyz(A)
                Bxyz = self._lm_xyz(B)
                Cxyz = self._lm_xyz(C)
                if Axyz and Bxyz and Cxyz:
                    self.arm3d.set_triplet(Axyz, Bxyz, Cxyz)
                else:
                    self.arm3d.set_triplet(None, None, None)
        else:
            self.arm3d.set_triplet(None, None, None)

        # Atualiza gráfico: hist do joint
        if vision_hist is not None and self._selected_joint in vision_hist:
            data = list(vision_hist[self._selected_joint])
            if data:
                x = np.arange(len(data), dtype=np.float32)
                y = np.array(data, dtype=np.float32)
                self.curve.setData(x, y)
            else:
                self.curve.setData([], [])

    # ----- helpers -----
    def _lm_xyz(self, name: str):
        if not self._last_landmarks or name not in self._last_landmarks:
            return None
        x, y, z, vis = self._last_landmarks[name]
        # opcional: filtra visibilidade
        if vis is not None and float(vis) < 0.2:
            return None
        return (float(x), float(y), float(z))

    def _draw_triplet(self, img_bgr: np.ndarray, A: str, B: str, C: str, lms: dict):
        h, w = img_bgr.shape[:2]

        def pt(nm):
            if nm not in lms:
                return None
            x, y, z, vis = lms[nm]
            if vis is not None and float(vis) < 0.2:
                return None
            return (int(x * w), int(y * h))

        pA = pt(A)
        pB = pt(B)
        pC = pt(C)

        # desenha linhas e pontos
        if pA and pB:
            cv2.line(img_bgr, pA, pB, (0, 255, 255), 2)
        if pB and pC:
            cv2.line(img_bgr, pB, pC, (0, 255, 255), 2)

        # A e C menores
        if pA:
            cv2.circle(img_bgr, pA, 5, (255, 255, 0), -1)
        if pC:
            cv2.circle(img_bgr, pC, 5, (255, 255, 0), -1)

        # B destacado (junta de interesse)
        if pB:
            cv2.circle(img_bgr, pB, 9, (0, 0, 255), -1)
            cv2.putText(img_bgr, B, (pB[0] + 8, pB[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    def _to_qimage_small(self, frame_bgr: np.ndarray, w: int, h: int) -> QImage:
        frame = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hh, ww, ch = rgb.shape
        bytes_per_line = ch * ww
        return QImage(rgb.data, ww, hh, bytes_per_line, QImage.Format.Format_RGB888).copy()

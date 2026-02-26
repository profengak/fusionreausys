# pages/benchmark_page.py
import cv2
import numpy as np
import pyqtgraph as pg

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QCheckBox, QSpinBox
)

from models.data_models import ANGLE_DEFS
from models.config import PREVIEW_W, PREVIEW_H


class BenchmarkPage(QWidget):
    """
    Benchmark comparativo (lite/full/heavy) com junta de interesse.

    Espera receber do controller em update_timeseries(payload):
      payload["bench_joint"]        : str
      payload["bench_angle_hist"]   : dict {"lite": deque, "full": deque, "heavy": deque}
      payload["bench_infer_ms"]     : dict {"lite": deque, "full": deque, "heavy": deque}
      payload["bench_enabled"]      : bool (opcional)

    E recebe o preview via update_preview_frame(frame_bgr).
    """

    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # =========================
        # Top bar (controles)
        # =========================
        top = QHBoxLayout()
        top.addWidget(QLabel("Benchmark — Junta selecionada (lite vs full vs heavy)"))
        top.addStretch()

        top.addWidget(QLabel("Junta:"))
        self.cmb_joint = QComboBox()
        self.cmb_joint.addItems([n for n, *_ in ANGLE_DEFS])
        self.cmb_joint.currentTextChanged.connect(self._on_joint_changed)
        top.addWidget(self.cmb_joint, 1)

        self.cb_enable = QCheckBox("Ativar benchmark")
        self.cb_enable.setChecked(False)
        self.cb_enable.stateChanged.connect(self._on_enable_changed)
        top.addWidget(self.cb_enable)

        top.addWidget(QLabel("Skip:"))
        self.spn_skip = QSpinBox()
        self.spn_skip.setRange(0, 10)
        self.spn_skip.setValue(0)
        self.spn_skip.valueChanged.connect(self._on_skip_changed)
        top.addWidget(self.spn_skip)

        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self._on_reset_clicked)
        top.addWidget(self.btn_reset)

        root.addLayout(top)

        # =========================
        # Row: preview + plots
        # =========================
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

        # Plots
        plots_box = QGroupBox("Gráficos")
        pl = QVBoxLayout(plots_box)

        # Pens fixos (cores fixas)
        self._pen = {
            "lite": pg.mkPen((0, 200, 0), width=2),     # verde
            "full": pg.mkPen((255, 200, 0), width=2),   # amarelo
            "heavy": pg.mkPen((255, 60, 60), width=2),  # vermelho
        }

        # Plot ângulo
        self.plot_angle = pg.PlotWidget()
        self.plot_angle.showGrid(x=True, y=True, alpha=0.2)
        self.plot_angle.setTitle("Ângulo da junta (deg) — 3 modelos")
        self.plot_angle.addLegend(offset=(10, 10))
        self.cur_angle = {
            "lite": self.plot_angle.plot([], [], pen=self._pen["lite"], name="lite (pose_landmarker_lite.task)"),
            "full": self.plot_angle.plot([], [], pen=self._pen["full"], name="full (pose_landmarker_full.task)"),
            "heavy": self.plot_angle.plot([], [], pen=self._pen["heavy"], name="heavy (pose_landmarker_heavy.task)"),
        }
        pl.addWidget(self.plot_angle, 1)

        # Plot inferência
        self.plot_infer = pg.PlotWidget()
        self.plot_infer.showGrid(x=True, y=True, alpha=0.2)
        self.plot_infer.setTitle("Tempo de inferência (ms) — 3 modelos")
        self.plot_infer.addLegend(offset=(10, 10))
        self.cur_infer = {
            "lite": self.plot_infer.plot([], [], pen=self._pen["lite"], name="lite"),
            "full": self.plot_infer.plot([], [], pen=self._pen["full"], name="full"),
            "heavy": self.plot_infer.plot([], [], pen=self._pen["heavy"], name="heavy"),
        }
        pl.addWidget(self.plot_infer, 1)

        row.addWidget(plots_box, 3)
        root.addLayout(row)

        self.lbl_status = QLabel("Status: benchmark desligado")
        self.lbl_status.setStyleSheet("color:#BFBFBF;")
        root.addWidget(self.lbl_status)

        # inicializa a junta no controller (se existir setter)
        self._on_joint_changed(self.cmb_joint.currentText())

    # =========================
    # handlers UI → controller
    # =========================
    def _on_joint_changed(self, joint_name: str):
        fn = getattr(self.controller, "set_benchmark_joint", None)
        if callable(fn):
            fn(joint_name)

    def _on_enable_changed(self, _state: int):
        enabled = self.cb_enable.isChecked()
        fn = getattr(self.controller, "set_benchmark_enabled", None)
        if callable(fn):
            fn(enabled)
        self.lbl_status.setText(f"Status: benchmark {'ligado' if enabled else 'desligado'}")

    def _on_skip_changed(self, v: int):
        fn = getattr(self.controller, "set_benchmark_skip", None)
        if callable(fn):
            fn(int(v))

    def _on_reset_clicked(self):
        fn = getattr(self.controller, "reset_benchmark_metrics", None)
        if callable(fn):
            fn()

    # =========================
    # called by controller
    # =========================
    def update_preview_frame(self, frame_bgr):
        if frame_bgr is None:
            self.lbl_preview.clear()
            return
        qimg = self._to_qimage_small(frame_bgr, PREVIEW_W, PREVIEW_H)
        self.lbl_preview.setPixmap(QPixmap.fromImage(qimg))

    def update_timeseries(self, payload: dict):
        bench_joint = payload.get("bench_joint", None)
        bench_angle = payload.get("bench_angle_hist", None)
        bench_infer = payload.get("bench_infer_ms", None)
        enabled = payload.get("bench_enabled", None)

        if enabled is not None:
            self.lbl_status.setText(
                f"Status: benchmark {'ligado' if bool(enabled) else 'desligado'}"
                + (f" | Junta: {bench_joint}" if bench_joint else "")
            )
        elif bench_joint:
            self.lbl_status.setText(f"Status: benchmark {'ligado' if self.cb_enable.isChecked() else 'desligado'} | Junta: {bench_joint}")

        # Ângulo
        if isinstance(bench_angle, dict):
            for k in ("lite", "full", "heavy"):
                data = list(bench_angle.get(k, []))
                x = np.arange(len(data), dtype=np.float32)
                y = np.array(data, dtype=np.float32) if data else np.array([], dtype=np.float32)
                self.cur_angle[k].setData(x, y)

        # Inferência
        if isinstance(bench_infer, dict):
            for k in ("lite", "full", "heavy"):
                data = list(bench_infer.get(k, []))
                x = np.arange(len(data), dtype=np.float32)
                y = np.array(data, dtype=np.float32) if data else np.array([], dtype=np.float32)
                self.cur_infer[k].setData(x, y)

    # =========================
    # helper
    # =========================
    def _to_qimage_small(self, frame_bgr, w: int, h: int) -> QImage:
        frame = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hh, ww, ch = rgb.shape
        bytes_per_line = ch * ww
        return QImage(rgb.data, ww, hh, bytes_per_line, QImage.Format.Format_RGB888).copy()

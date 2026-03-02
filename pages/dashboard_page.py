# pages/dashboard_page.py
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QLabel, QComboBox, QLineEdit, QPushButton, QCheckBox
)


def _safe_list(obj):
    try:
        return list(obj)
    except Exception:
        return []


class DashboardPage(QWidget):
    """
    Dashboard IMU:
    - Porta serial (textbox) + Connect/Disconnect (botão vermelho/verde)
    - Status Serial ON/OFF e LIVE/REPLAY
    - 4 blocos IMU (Roll/Pitch/Yaw com cores + valores numéricos)
    - 2 gráficos de diferença (axis selecionável)
    - Log da última linha da serial (atualiza)
    - Gravação / Revisão (chama controller.toggle_recording / open_review / stop_review)
    """

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._serial_connected = False

        # cores (consistentes para todos)
        self.pen_roll = pg.mkPen(width=2)   # cor default do pyqtgraph, mas vamos setar RGB
        self.pen_pitch = pg.mkPen(width=2)
        self.pen_yaw = pg.mkPen(width=2)

        # Setar cores fixas (RGB) — pedido explícito
        self.pen_roll = pg.mkPen(color=(231, 76, 60), width=2)    # vermelho
        self.pen_pitch = pg.mkPen(color=(46, 204, 113), width=2) # verde
        self.pen_yaw = pg.mkPen(color=(52, 152, 219), width=2)   # azul

        self.setStyleSheet("QLabel{font-weight:900;}")

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # =========================
        # TOP BAR: status + serial + axis
        # =========================
        top = QHBoxLayout()

        self.lbl_status = QLabel("Serial: ... | Modo: ...")
        top.addWidget(self.lbl_status, 1)

        top.addWidget(QLabel("Porta:"))
        self.txt_port = QLineEdit()
        self.txt_port.setPlaceholderText("/dev/ttyUSB0  (Linux) | COM5 (Windows)")
        self.txt_port.setText("/dev/ttyUSB0")  # padrão que tu pediu
        self.txt_port.setFixedWidth(220)
        top.addWidget(self.txt_port)

        self.btn_serial = QPushButton("Connect")
        self.btn_serial.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_serial.clicked.connect(self._on_click_serial)
        top.addWidget(self.btn_serial)
        self._apply_serial_button_style(False)

        top.addSpacing(12)

        top.addWidget(QLabel("Eixo p/ diferença:"))
        self.cmb_axis = QComboBox()
        self.cmb_axis.addItems(["pitch", "roll", "yaw"])
        self.cmb_axis.setCurrentText("pitch")
        top.addWidget(self.cmb_axis)

        root.addLayout(top)

        # =========================
        # IMU PANELS (4)
        # =========================
        imu_row1 = QHBoxLayout()
        imu_row1.setSpacing(10)
        imu_row2 = QHBoxLayout()
        imu_row2.setSpacing(10)

        self.imu_panels = {}
        for imu_id in (1, 2, 3, 4):
            panel = self._build_imu_panel(imu_id)
            self.imu_panels[imu_id] = panel
            if imu_id in (1, 2):
                imu_row1.addWidget(panel["box"], 1)
            else:
                imu_row2.addWidget(panel["box"], 1)

        root.addLayout(imu_row1, 2)
        root.addLayout(imu_row2, 2)

        # =========================
        # DIFF PANELS (2)
        # =========================
        diff_row = QHBoxLayout()
        diff_row.setSpacing(10)

        self.diff12 = self._build_diff_panel("Δ IMU1 - IMU2 (ex: cotovelo direito)")
        self.diff34 = self._build_diff_panel("Δ IMU3 - IMU4 (ex: cotovelo esquerdo)")

        diff_row.addWidget(self.diff12["box"], 1)
        diff_row.addWidget(self.diff34["box"], 1)

        root.addLayout(diff_row, 1)

        # =========================
        # RECORD / REVIEW
        # =========================
        rr = QGroupBox("Gravação / Revisão")
        rr_l = QVBoxLayout(rr)
        rr_l.setSpacing(8)

        cb_row = QHBoxLayout()
        self.cb_ts = QCheckBox("timestamp"); self.cb_ts.setChecked(True)
        self.cb_video = QCheckBox("video"); self.cb_video.setChecked(True)
        self.cb_imus = QCheckBox("imus"); self.cb_imus.setChecked(True)
        self.cb_cam = QCheckBox("camera"); self.cb_cam.setChecked(True)
        self.cb_fusion = QCheckBox("fusion"); self.cb_fusion.setChecked(True)
        for cb in (self.cb_ts, self.cb_video, self.cb_imus, self.cb_cam, self.cb_fusion):
            cb.setStyleSheet("font-weight:900;")
            cb_row.addWidget(cb)
        cb_row.addStretch()
        rr_l.addLayout(cb_row)

        btn_row = QHBoxLayout()
        self.btn_record = QPushButton("Gravar")
        self.btn_record.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_record.clicked.connect(self._on_click_record)
        btn_row.addWidget(self.btn_record, 1)

        self.btn_review = QPushButton("Revisar")
        self.btn_review.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_review.clicked.connect(self.controller.open_review)
        btn_row.addWidget(self.btn_review, 1)

        self.btn_stop_review = QPushButton("Parar revisão")
        self.btn_stop_review.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop_review.clicked.connect(self.controller.stop_review)
        btn_row.addWidget(self.btn_stop_review, 1)

        rr_l.addLayout(btn_row)

        root.addWidget(rr, 0)

        # =========================
        # SERIAL LOG (bottom)
        # =========================
        """log_box = QGroupBox("Serial log (última linha)")
        log_l = QVBoxLayout(log_box)
        self.lbl_serial_line = QLabel("(aguardando...)")
        self.lbl_serial_line.setStyleSheet("color:#B8E994; font-family:monospace; font-weight:900;")
        self.lbl_serial_line.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        log_l.addWidget(self.lbl_serial_line)
        root.addWidget(log_box, 0)
"""
    # ==========================================================
    # UI handlers
    # ==========================================================
    def _on_click_serial(self):
        port = self.txt_port.text().strip()
        if not port and not self._serial_connected:
            self.lbl_status.setText("Serial: OFF (informe a porta) | Modo: ...")
            return
        self.controller.toggle_serial(port)

    def _on_click_record(self):
        options = {
            "timestamp": self.cb_ts.isChecked(),
            "video": self.cb_video.isChecked(),
            "imus": self.cb_imus.isChecked(),
            "camera": self.cb_cam.isChecked(),
            "fusion": self.cb_fusion.isChecked(),
        }
        self.controller.toggle_recording(options)

    def _apply_serial_button_style(self, connected: bool):
        if connected:
            self.btn_serial.setStyleSheet("""
                QPushButton{
                    background:#2ECC71;
                    color:white;
                    font-weight:900;
                    border:none;
                    border-radius:10px;
                    padding:8px 12px;
                }
                QPushButton:hover{ background:#27AE60; }
            """)
        else:
            self.btn_serial.setStyleSheet("""
                QPushButton{
                    background:#E74C3C;
                    color:white;
                    font-weight:900;
                    border:none;
                    border-radius:10px;
                    padding:8px 12px;
                }
                QPushButton:hover{ background:#C0392B; }
            """)

    # ==========================================================
    # Builders
    # ==========================================================
    def _build_imu_panel(self, imu_id: int):
        box = QGroupBox(f"IMU {imu_id}")
        v = QVBoxLayout(box)
        v.setSpacing(6)

        lbl = QLabel("Status: ...")
        v.addWidget(lbl)

        row = QHBoxLayout()
        row.setSpacing(8)

        p_roll, c_roll = self._mk_plot("Roll (deg)", pen=self.pen_roll)
        p_pitch, c_pitch = self._mk_plot("Pitch (deg)", pen=self.pen_pitch)
        p_yaw, c_yaw = self._mk_plot("Yaw (deg)", pen=self.pen_yaw)

        row.addWidget(p_roll, 1)
        row.addWidget(p_pitch, 1)
        row.addWidget(p_yaw, 1)
        v.addLayout(row)

        # valores numéricos embaixo
        vals = QHBoxLayout()
        vals.setSpacing(8)

        lbl_roll = QLabel("Roll: --")
        lbl_pitch = QLabel("Pitch: --")
        lbl_yaw = QLabel("Yaw: --")

        lbl_roll.setStyleSheet("color:#E74C3C; font-weight:900;")
        lbl_pitch.setStyleSheet("color:#2ECC71; font-weight:900;")
        lbl_yaw.setStyleSheet("color:#3498DB; font-weight:900;")

        vals.addWidget(lbl_roll, 1)
        vals.addWidget(lbl_pitch, 1)
        vals.addWidget(lbl_yaw, 1)

        v.addLayout(vals)

        return {
            "box": box,
            "lbl": lbl,
            "roll_curve": c_roll,
            "pitch_curve": c_pitch,
            "yaw_curve": c_yaw,
            "lbl_roll": lbl_roll,
            "lbl_pitch": lbl_pitch,
            "lbl_yaw": lbl_yaw,
        }

    def _build_diff_panel(self, title: str):
        box = QGroupBox(title)
        v = QVBoxLayout(box)
        v.setSpacing(6)

        p = pg.PlotWidget()
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setMinimumHeight(220)
        c = p.plot([], [], pen=pg.mkPen((241, 196, 15), width=2))  # amarelo
        v.addWidget(p, 1)

        return {"box": box, "plot": p, "curve": c}

    def _mk_plot(self, title: str, pen=None):
        p = pg.PlotWidget()
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setTitle(title)
        c = p.plot([], [], pen=pen)
        return p, c

    # ==========================================================
    # Controller hooks
    # ==========================================================
    def update_status(self, st: dict):
        serial = bool(st.get("serial_connected", False))
        reviewing = bool(st.get("reviewing", False))

        self._serial_connected = serial
        self.btn_serial.setText("Disconnect" if serial else "Connect")
        self._apply_serial_button_style(serial)

        self.lbl_status.setText(
            f"Serial: {'ON' if serial else 'OFF'} | Modo: {'REPLAY' if reviewing else 'LIVE'}"
        )

    def update_timeseries(self, payload: dict):
        imu_hist_roll = payload.get("imu_hist_roll", {})
        imu_hist_pitch = payload.get("imu_hist_pitch", {})
        imu_hist_yaw = payload.get("imu_hist_yaw", None)  # pode não existir ainda
        imu_latest = payload.get("imu_latest", {})

        # serial raw line opcional via payload
        serial_line = payload.get("serial_line", None)
        if isinstance(serial_line, str) and serial_line.strip():
            self.lbl_serial_line.setText(serial_line.strip())

        axis = self.cmb_axis.currentText().strip().lower()

        # atualiza 4 IMUs
        for imu_id in (1, 2, 3, 4):
            roll = _safe_list(imu_hist_roll.get(imu_id, []))
            pitch = _safe_list(imu_hist_pitch.get(imu_id, []))

            # yaw:
            # 1) se controller passar imu_hist_yaw -> usa
            # 2) senão, tenta usar atributo yaw no imu_latest (sem histórico)
            # 3) fallback: zeros
            yaw = []
            if isinstance(imu_hist_yaw, dict):
                yaw = _safe_list(imu_hist_yaw.get(imu_id, []))

            panel = self.imu_panels[imu_id]
            panel["roll_curve"].setData(np.arange(len(roll)), np.array(roll, dtype=np.float32) if roll else [])
            panel["pitch_curve"].setData(np.arange(len(pitch)), np.array(pitch, dtype=np.float32) if pitch else [])

            if yaw:
                panel["yaw_curve"].setData(np.arange(len(yaw)), np.array(yaw, dtype=np.float32))
            else:
                # desenha vazio (não “engana” com zeros)
                panel["yaw_curve"].setData([], [])

            s = imu_latest.get(imu_id, None)
            if s is None:
                panel["lbl"].setText("Status: sem dados")
                panel["lbl_roll"].setText("Roll: --")
                panel["lbl_pitch"].setText("Pitch: --")
                panel["lbl_yaw"].setText("Yaw: --")
            else:
                # roll/pitch sempre ok
                panel["lbl_roll"].setText(f"Roll: {float(getattr(s, 'roll', 0.0)):.2f}")
                panel["lbl_pitch"].setText(f"Pitch: {float(getattr(s, 'pitch', 0.0)):.2f}")

                # yaw: tenta ler atributo (se existir)
                yaw_now = getattr(s, "yaw", None)
                if yaw_now is None:
                    panel["lbl_yaw"].setText("Yaw: (sem dado)")
                else:
                    panel["lbl_yaw"].setText(f"Yaw: {float(yaw_now):.2f}")

                panel["lbl"].setText("Status: recebendo")

        # diferenças
        diff12 = self._compute_diff(1, 2, imu_hist_roll, imu_hist_pitch, imu_hist_yaw, axis)
        diff34 = self._compute_diff(3, 4, imu_hist_roll, imu_hist_pitch, imu_hist_yaw, axis)

        self.diff12["curve"].setData(np.arange(len(diff12)), np.array(diff12, dtype=np.float32) if diff12 else [])
        self.diff34["curve"].setData(np.arange(len(diff34)), np.array(diff34, dtype=np.float32) if diff34 else [])

        self.diff12["plot"].setTitle(f"Δ IMU1-IMU2 usando {axis.upper()} (deg)")
        self.diff34["plot"].setTitle(f"Δ IMU3-IMU4 usando {axis.upper()} (deg)")

    # também pode chegar separado via notify_pages("update_serial_line", line)
    def update_serial_line(self, line: str):
        if isinstance(line, str) and line.strip():
            self.lbl_serial_line.setText(line.strip())

    # ==========================================================
    # helpers
    # ==========================================================
    def _compute_diff(self, a: int, b: int, hist_roll, hist_pitch, hist_yaw, axis: str):
        if axis == "roll":
            A = _safe_list(hist_roll.get(a, []))
            B = _safe_list(hist_roll.get(b, []))
        elif axis == "yaw":
            if isinstance(hist_yaw, dict):
                A = _safe_list(hist_yaw.get(a, []))
                B = _safe_list(hist_yaw.get(b, []))
            else:
                A, B = [], []
        else:
            A = _safe_list(hist_pitch.get(a, []))
            B = _safe_list(hist_pitch.get(b, []))

        n = min(len(A), len(B))
        if n <= 0:
            return []
        A = np.array(A[-n:], dtype=np.float32)
        B = np.array(B[-n:], dtype=np.float32)
        return list(A - B)

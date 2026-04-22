# pages/fusion_page.py
import time
from collections import deque
from typing import Optional, Dict, Tuple, List

import numpy as np
import pyqtgraph as pg
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QLabel, QComboBox, QCheckBox, QPushButton, QSpinBox
)

from models.data_models import ANGLE_DEFS


# =========================
# Utility helpers
# =========================
def _safe_list(x):
    try:
        return list(x)
    except Exception:
        return []


def _triplet_for_joint(joint_name: str) -> Optional[Tuple[str, str, str]]:
    for name, (A, B, C), _ in ANGLE_DEFS:
        if name == joint_name:
            return A, B, C
    return None


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _norm_angle_deg(a: float) -> float:
    a = float(a)
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


# =========================
# Filters (online)
# =========================
class MovingAverageFilter:
    """Online moving average with fixed window (N). Ignores None/NaN."""
    def __init__(self, window: int = 10):
        self.window = int(max(1, window))
        self.buf = deque(maxlen=self.window)

    def reset(self):
        self.buf.clear()

    def step(self, x: Optional[float]) -> Optional[float]:
        if x is None:
            return None
        x = float(x)
        if not np.isfinite(x):
            return None
        self.buf.append(x)
        return float(np.mean(self.buf))


class BiquadLowpassButterworth:
    """
    2nd-order low-pass biquad (RBJ cookbook) with Q=1/sqrt(2) => Butterworth-like response.

    "Butterworth" here means the standard 2nd-order prototype (fixed Q).
    Great for lightweight online filtering without SciPy.
    """
    def __init__(self, fc_hz: float = 3.0, fs_hz: float = 30.0, Q: float = 1.0 / np.sqrt(2.0)):
        self.fc = float(max(0.05, fc_hz))
        self.fs = float(max(1.0, fs_hz))
        self.Q = float(max(0.05, Q))
        self._set_coeffs(self.fc, self.fs, self.Q)
        self.z1 = 0.0
        self.z2 = 0.0

    def reset(self):
        self.z1 = 0.0
        self.z2 = 0.0

    def set_params(self, fc_hz: float, fs_hz: float):
        fc_hz = float(max(0.05, fc_hz))
        fs_hz = float(max(1.0, fs_hz))
        # only recompute if changed enough
        if abs(fc_hz - self.fc) > 1e-6 or abs(fs_hz - self.fs) / max(1e-6, self.fs) > 0.15:
            self.fc = fc_hz
            self.fs = fs_hz
            self._set_coeffs(self.fc, self.fs, self.Q)

    def _set_coeffs(self, fc: float, fs: float, Q: float):
        w0 = 2.0 * np.pi * (fc / fs)
        w0 = float(np.clip(w0, 1e-6, np.pi - 1e-6))
        cosw = float(np.cos(w0))
        sinw = float(np.sin(w0))
        alpha = sinw / (2.0 * Q)

        b0 = (1.0 - cosw) / 2.0
        b1 = 1.0 - cosw
        b2 = (1.0 - cosw) / 2.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cosw
        a2 = 1.0 - alpha

        # normalize
        self.b0 = b0 / a0
        self.b1 = b1 / a0
        self.b2 = b2 / a0
        self.a1 = a1 / a0
        self.a2 = a2 / a0

    def step(self, x: Optional[float]) -> Optional[float]:
        if x is None:
            return None
        x = float(x)
        if not np.isfinite(x):
            return None

        # Direct Form II Transposed
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return float(y)


class OnlineSignalFilters:
    """
    Holds Butterworth (biquad) + Moving Average filters for a channel.
    """
    def __init__(self, ma_window: int = 10, bw_fc_hz: float = 3.0, fs_guess_hz: float = 30.0):
        self.ma = MovingAverageFilter(window=ma_window)
        self.bw = BiquadLowpassButterworth(fc_hz=bw_fc_hz, fs_hz=fs_guess_hz)
        self._last_t = None

    def reset(self):
        self.ma.reset()
        self.bw.reset()
        self._last_t = None

    def _update_fs(self, t_now: float):
        if self._last_t is None:
            self._last_t = float(t_now)
            return
        dt = float(t_now) - float(self._last_t)
        self._last_t = float(t_now)
        if dt <= 1e-6:
            return
        fs = 1.0 / dt
        self.bw.set_params(self.bw.fc, fs)

    def step_all(self, t_now: float, x: Optional[float]) -> Dict[str, Optional[float]]:
        """
        Returns:
          raw: x
          bw:  butterworth(raw)
          ma:  movingavg(raw)
        """
        self._update_fs(t_now)

        raw = x if (x is None or np.isfinite(float(x))) else None
        bw = self.bw.step(raw)
        ma = self.ma.step(raw)
        return {"raw": raw, "bw": bw, "ma": ma}


# =========================
# Robust IMU -> Vision normalization (gain + offset)
# =========================
class IMURangeCalibrator:
    """
    Robust IMU->Vision normalization using percentiles (avoid outliers).
    Linear mapping: y = a*x + b

    - Gain a from robust range matching:
        a = (vis_hi - vis_lo) / (imu_hi - imu_lo)
    - Offset b from robust median alignment (recommended):
        b = median(vis) - a * median(imu)
    """
    def __init__(self, p_lo: float = 5.0, p_hi: float = 95.0):
        self.p_lo = float(p_lo)
        self.p_hi = float(p_hi)
        self.reset()

    def reset(self):
        self.active = False
        self.done = False
        self.t0 = 0.0
        self.duration_s = 3

        self._vis_samples: List[float] = []
        self._imu_samples: List[float] = []

        self.vis_lo = np.nan
        self.vis_hi = np.nan
        self.imu_lo = np.nan
        self.imu_hi = np.nan

        self.a = 1.0
        self.b = 0.0
        self.valid = False
        self.last_msg = "Not calibrated."

    @property
    def samples(self) -> int:
        return min(len(self._vis_samples), len(self._imu_samples))

    def start(self, duration_s: int = 3):
        self.reset()
        self.active = True
        self.done = False
        self.t0 = time.time()
        self.duration_s = int(max(1, duration_s))
        self.last_msg = f"Calibrating... ({self.duration_s}s) using P{self.p_lo:.0f}-P{self.p_hi:.0f}"

    def stop_and_apply(self) -> bool:
        self.active = False
        self.done = True
        return self._compute_mapping()

    def update(self, vision_angle: Optional[float], imu_angle: Optional[float]):
        if not self.active:
            return

        now = time.time()
        if (now - self.t0) >= float(self.duration_s):
            self.stop_and_apply()
            return

        if vision_angle is None or imu_angle is None:
            return

        v = float(vision_angle)
        i = float(imu_angle)
        if not np.isfinite(v) or not np.isfinite(i):
            return

        self._vis_samples.append(v)
        self._imu_samples.append(i)

    def _compute_mapping(self) -> bool:
        n = self.samples
        if n < 30:
            self.valid = False
            self.last_msg = f"Calibration failed: not enough samples ({n}/30)."
            return False

        vis = np.asarray(self._vis_samples, dtype=np.float64)
        imu = np.asarray(self._imu_samples, dtype=np.float64)

        self.vis_lo, self.vis_hi = np.percentile(vis, [self.p_lo, self.p_hi])
        self.imu_lo, self.imu_hi = np.percentile(imu, [self.p_lo, self.p_hi])

        vis_rng = float(self.vis_hi - self.vis_lo)
        imu_rng = float(self.imu_hi - self.imu_lo)

        if (not np.isfinite(vis_rng)) or (not np.isfinite(imu_rng)) or abs(imu_rng) < 1e-6:
            self.valid = False
            self.last_msg = "Calibration failed: invalid robust ranges."
            return False

        # gain from robust ranges
        self.a = vis_rng / imu_rng

        # offset from robust medians (align signal centers)
        vis_med = float(np.median(vis))
        imu_med = float(np.median(imu))
        self.b = vis_med - self.a * imu_med

        self.valid = True
        self.last_msg = (
            f"Calibrated OK (P{self.p_lo:.0f}-P{self.p_hi:.0f}): "
            f"vis[{self.vis_lo:.1f},{self.vis_hi:.1f}] "
            f"imu[{self.imu_lo:.1f},{self.imu_hi:.1f}] -> "
            f"a={self.a:.3f}, b={self.b:.2f} (median-aligned)"
        )
        return True

    def map_imu(self, imu_angle: Optional[float]) -> Optional[float]:
        if imu_angle is None:
            return None
        if not self.valid:
            return float(imu_angle)
        return float(self.a * float(imu_angle) + self.b)


# =========================
# Fusion blocks
# =========================
class ConfidenceGatedFusion:
    def __init__(self, base_w_imu: float = 0.7, p: float = 4.0, base_mix: float = 0.10):
        self.base_w_imu = float(base_w_imu)
        self.p = float(p)
        self.base_mix = float(base_mix)

    def fuse(
        self,
        vision_angle: Optional[float],
        imu_angle: Optional[float],
        conf_vis: float,
        conf_imu: float
    ) -> Optional[float]:
        if vision_angle is None and imu_angle is None:
            return None
        if vision_angle is None:
            return float(imu_angle)
        if imu_angle is None:
            return float(vision_angle)

        cv = _clamp01(conf_vis)
        ci = _clamp01(conf_imu)

        p = max(1.0, self.p)
        num = ci ** p
        den = (ci ** p + cv ** p + 1e-6)
        w_imu = num / den

        bm = _clamp01(self.base_mix)
        w_imu = _clamp01((1.0 - bm) * w_imu + bm * self.base_w_imu)

        return float(w_imu * float(imu_angle) + (1.0 - w_imu) * float(vision_angle))


class ESKF1DBias:
    def __init__(self):
        self.x = np.zeros((2, 1), dtype=np.float64)  # [theta, b]
        self.P = np.eye(2, dtype=np.float64) * 50.0

        self.q_theta = 1.5
        self.q_bias = 0.05
        self.r_imu = 6.0
        self.r_vis = 4.0

        self._last_t = None
        self._initialized = False

    def reset(self):
        self.x[:] = 0.0
        self.P[:] = np.eye(2, dtype=np.float64) * 50.0
        self._last_t = None
        self._initialized = False

    def predict(self, t_now: float):
        if self._last_t is None:
            self._last_t = float(t_now)
            return

        dt = float(t_now) - float(self._last_t)
        self._last_t = float(t_now)
        if dt <= 0.0:
            dt = 1e-3

        Q = np.array([
            [self.q_theta * dt, 0.0],
            [0.0, self.q_bias * dt]
        ], dtype=np.float64)
        self.P = self.P + Q

    def _update_scalar(self, z: float, H: np.ndarray, R: float):
        z = float(z)
        H = H.reshape((1, 2)).astype(np.float64)
        R = float(R)

        y = z - float(H @ self.x)
        S = float(H @ self.P @ H.T + R)
        K = (self.P @ H.T) / (S + 1e-9)
        self.x = self.x + K * y

        I = np.eye(2, dtype=np.float64)
        self.P = (I - K @ H) @ self.P

    def step(
        self,
        t_now: float,
        vision_angle: Optional[float],
        imu_angle: Optional[float],
        conf_vis: float,
        conf_imu: float,
        use_vision_update: bool = True
    ) -> Optional[float]:
        if not self._initialized:
            seed = None
            if vision_angle is not None:
                seed = float(vision_angle)
            elif imu_angle is not None:
                seed = float(imu_angle)
            if seed is None:
                return None
            self.x[0, 0] = seed
            self.x[1, 0] = 0.0
            self._initialized = True
            self._last_t = float(t_now)

        self.predict(t_now)

        cv = _clamp01(conf_vis)
        ci = _clamp01(conf_imu)

        R_vis = self.r_vis / (0.2 + 0.8 * cv)
        R_imu = self.r_imu / (0.2 + 0.8 * ci)

        if imu_angle is not None:
            H_imu = np.array([1.0, 1.0], dtype=np.float64)
            self._update_scalar(float(imu_angle), H_imu, R_imu)

        if use_vision_update and vision_angle is not None:
            H_vis = np.array([1.0, 0.0], dtype=np.float64)
            self._update_scalar(float(vision_angle), H_vis, R_vis)

        return float(self.x[0, 0])


# =========================
# Fusion Page
# =========================
class FusionPage(QWidget):
    """
    Fusion dashboard:
    - Vision RAW + Butterworth + MovingAverage (overlaid)
    - IMU RAW (+ optional IMU->Vision normalization) + Butterworth + MovingAverage (overlaid)
    - Confidence-gated fusion
    - ESKF (1D bias-aware)
    - Optional Combined (confidence-based switch)
    """
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        self._hist_len = 400
        self._t = deque(maxlen=self._hist_len)

        # raw inputs
        self._vision_raw = deque(maxlen=self._hist_len)
        self._imu_raw = deque(maxlen=self._hist_len)

        # filtered inputs (for saving/plotting)
        self._vision_bw = deque(maxlen=self._hist_len)
        self._vision_ma = deque(maxlen=self._hist_len)

        self._imu_bw = deque(maxlen=self._hist_len)
        self._imu_ma = deque(maxlen=self._hist_len)

        # fusion outputs
        self._fused_gated = deque(maxlen=self._hist_len)
        self._fused_eskf = deque(maxlen=self._hist_len)
        self._fused_combined = deque(maxlen=self._hist_len)

        # Vision dropout params
        self._vis_drop = False
        self._vis_drop_in = 0.35
        self._vis_drop_out = 0.55
        self._vis_tau = 0.25

        # IMU freshness tau
        self._imu_tau = 0.60

        # blocks
        self.gated = ConfidenceGatedFusion(base_w_imu=0.7, p=4.0, base_mix=0.10)
        self.eskf = ESKF1DBias()

        # Robust normalization IMU->Vision
        self.calib = IMURangeCalibrator(p_lo=5.0, p_hi=95.0)

        # Online filters
        self.f_vis = OnlineSignalFilters(ma_window=10, bw_fc_hz=3.0, fs_guess_hz=30.0)
        self.f_imu = OnlineSignalFilters(ma_window=10, bw_fc_hz=3.0, fs_guess_hz=50.0)

        # Dedicated MA states for cascade BW->MA
        self._vis_ma_on_bw = MovingAverageFilter(window=10)
        self._imu_ma_on_bw = MovingAverageFilter(window=10)

        self._build_ui()

    # ================= UI =================
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # header row
        top = QHBoxLayout()
        self.lbl_joint = QLabel("Joint: ...")
        self.lbl_joint.setStyleSheet("font-weight: 900;")
        top.addWidget(self.lbl_joint, 2)

        top.addWidget(QLabel("IMU pair:"))
        self.cmb_pair = QComboBox()
        self.cmb_pair.addItems(["IMU1-IMU2", "IMU3-IMU4"])
        top.addWidget(self.cmb_pair)

        top.addWidget(QLabel("Axis:"))
        self.cmb_axis = QComboBox()
        self.cmb_axis.addItems(["pitch", "roll", "yaw"])
        self.cmb_axis.setCurrentText("pitch")
        top.addWidget(self.cmb_axis)

        self.cb_gated = QCheckBox("Enable confidence-gated fusion")
        self.cb_gated.setChecked(True)
        top.addWidget(self.cb_gated)

        self.cb_eskf = QCheckBox("Enable Error-State Kalman Filter (ESKF)")
        self.cb_eskf.setChecked(True)
        top.addWidget(self.cb_eskf)

        self.cb_combine = QCheckBox("Combined (confidence-based)")
        self.cb_combine.setChecked(False)
        top.addWidget(self.cb_combine)

        top.addStretch()
        root.addLayout(top)

        # ---- Normalization row ----
        cal = QHBoxLayout()

        self.cb_apply_norm = QCheckBox("Apply IMU→Vision normalization (robust percentiles)")
        self.cb_apply_norm.setChecked(False)
        cal.addWidget(self.cb_apply_norm)

        cal.addWidget(QLabel("Auto-calib window (s):"))
        self.sp_calib_s = QSpinBox()
        self.sp_calib_s.setRange(1, 15)
        self.sp_calib_s.setValue(3)
        self.sp_calib_s.setFixedWidth(70)
        cal.addWidget(self.sp_calib_s)

        self.btn_calib = QPushButton("Start auto-calib (IMU→Vision)")
        self.btn_calib.clicked.connect(self._on_toggle_calib)
        cal.addWidget(self.btn_calib)

        self.btn_calib_reset = QPushButton("Reset calib")
        self.btn_calib_reset.clicked.connect(self._on_reset_calib)
        cal.addWidget(self.btn_calib_reset)

        self.lbl_calib = QLabel("Calib: Not calibrated.")
        self.lbl_calib.setStyleSheet("color:#CFCFCF; font-weight: 700;")
        cal.addWidget(self.lbl_calib, 2)
        cal.addStretch()

        root.addLayout(cal)

        # ---- Filters + Combined settings row ----
        flt = QHBoxLayout()

        self.cb_invert_imu = QCheckBox("Invert IMU (sign)")
        self.cb_invert_imu.setChecked(False)
        flt.addWidget(self.cb_invert_imu)

        self.cb_vis_bw = QCheckBox("Vision Butterworth")
        self.cb_vis_bw.setChecked(False)
        flt.addWidget(self.cb_vis_bw)

        self.cb_vis_ma = QCheckBox("Vision MovingAvg(10)")
        self.cb_vis_ma.setChecked(False)
        flt.addWidget(self.cb_vis_ma)

        self.cb_imu_bw = QCheckBox("IMU Butterworth")
        self.cb_imu_bw.setChecked(False)
        flt.addWidget(self.cb_imu_bw)

        self.cb_imu_ma = QCheckBox("IMU MovingAvg(10)")
        self.cb_imu_ma.setChecked(False)
        flt.addWidget(self.cb_imu_ma)

        self.btn_filters_reset = QPushButton("Reset filters")
        self.btn_filters_reset.clicked.connect(self._on_reset_filters)
        flt.addWidget(self.btn_filters_reset)

        # NEW: Combined confidence threshold
        flt.addWidget(QLabel("Vision conf thr (%):"))
        self.sp_vis_conf_thr = QSpinBox()
        self.sp_vis_conf_thr.setRange(0, 100)
        self.sp_vis_conf_thr.setValue(55)
        self.sp_vis_conf_thr.setFixedWidth(70)
        flt.addWidget(self.sp_vis_conf_thr)

        self.lbl_comb_method = QLabel("Combined: IMU if conf_vis < thr, else FUSED")
        self.lbl_comb_method.setStyleSheet("color:#CFCFCF; font-weight: 700;")
        flt.addWidget(self.lbl_comb_method, 2)

        self.lbl_filters = QLabel("Filters: OFF")
        self.lbl_filters.setStyleSheet("color:#CFCFCF; font-weight: 700;")
        flt.addWidget(self.lbl_filters, 2)

        flt.addStretch()
        root.addLayout(flt)

        # plots grid
        grid = QHBoxLayout()
        grid.setSpacing(10)

        left = QVBoxLayout()
        right = QVBoxLayout()

        # Inputs: Vision plot (RAW + BW + MA)
        self.p_vis = pg.PlotWidget()
        self.p_vis.showGrid(x=True, y=True, alpha=0.2)
        self.p_vis.setTitle("Vision (deg)")
        self.c_vis_raw = self.p_vis.plot([], [])
        self.c_vis_bw = self.p_vis.plot([], [])
        self.c_vis_ma = self.p_vis.plot([], [])

        # Inputs: IMU plot (RAW + BW + MA)
        self.p_imu = pg.PlotWidget()
        self.p_imu.showGrid(x=True, y=True, alpha=0.2)
        self.p_imu.setTitle("IMU (deg)")
        self.c_imu_raw = self.p_imu.plot([], [])
        self.c_imu_bw = self.p_imu.plot([], [])
        self.c_imu_ma = self.p_imu.plot([], [])

        left.addWidget(self._wrap("Inputs (overlaid)", [self.p_vis, self.p_imu]), 1)

        # Outputs
        self.p_gated, self.c_gated = self._mk_plot("Confidence-gated fusion (deg)")
        self.p_eskf, self.c_eskf = self._mk_plot("ESKF (bias-aware) (deg)")
        self.p_comb, self.c_comb = self._mk_plot("Combined (deg)")
        right.addWidget(self._wrap("Fused outputs", [self.p_gated, self.p_eskf, self.p_comb]), 1)

        grid.addLayout(left, 1)
        grid.addLayout(right, 1)
        root.addLayout(grid, 1)

        # status line
        self.lbl_status = QLabel("Status: ...")
        self.lbl_status.setStyleSheet("color:#CFCFCF; font-weight: 900;")
        root.addWidget(self.lbl_status)

        # pens (RAW + BW + MA)
        self.c_vis_raw.setPen(pg.mkPen(QColor(52, 152, 219), width=2))    # blue
        self.c_vis_bw.setPen(pg.mkPen(QColor(0, 220, 220), width=2))      # cyan
        self.c_vis_ma.setPen(pg.mkPen(QColor(120, 200, 255), width=2))    # light blue

        self.c_imu_raw.setPen(pg.mkPen(QColor(231, 76, 60), width=2))     # red
        self.c_imu_bw.setPen(pg.mkPen(QColor(255, 160, 0), width=2))      # orange
        self.c_imu_ma.setPen(pg.mkPen(QColor(255, 120, 180), width=2))    # pink

        self.c_gated.setPen(pg.mkPen(QColor(46, 204, 113), width=2))      # green
        self.c_eskf.setPen(pg.mkPen(QColor(241, 196, 15), width=2))       # yellow
        self.c_comb.setPen(pg.mkPen(QColor(155, 89, 182), width=2))       # purple

    def _wrap(self, title: str, plots: List[pg.PlotWidget]) -> QGroupBox:
        box = QGroupBox(title)
        v = QVBoxLayout(box)
        v.setSpacing(8)
        for p in plots:
            p.setMinimumHeight(170)
            v.addWidget(p)
        return box

    def _mk_plot(self, title: str):
        p = pg.PlotWidget()
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setTitle(title)
        c = p.plot([], [])
        return p, c

    # ---- calibration handlers ----
    def _on_toggle_calib(self):
        if not self.calib.active:
            self.calib.start(duration_s=int(self.sp_calib_s.value()))
            self.btn_calib.setText("Stop & apply auto-calib")
        else:
            ok = self.calib.stop_and_apply()
            self.btn_calib.setText("Start auto-calib (IMU→Vision)")
            if ok:
                self.cb_apply_norm.setChecked(True)

    def _on_reset_calib(self):
        self.calib.reset()
        self.btn_calib.setText("Start auto-calib (IMU→Vision)")
        self.lbl_calib.setText("Calib: Not calibrated.")

    def _on_reset_filters(self):
        self.f_vis.reset()
        self.f_imu.reset()
        self._vis_ma_on_bw.reset()
        self._imu_ma_on_bw.reset()
        self.lbl_filters.setText("Filters: reset done.")

    # ================= hooks from controller =================
    def update_status(self, st: dict):
        serial = st.get("serial_connected", False)
        reviewing = st.get("reviewing", False)
        cam_ok = st.get("camera_ok", False)
        joint = getattr(self.controller, "selected_joint", None) or "—"
        self.lbl_joint.setText(f"Joint: {joint}")
        self.lbl_status.setText(
            f"Serial: {'ON' if serial else 'OFF'} | Mode: {'REPLAY' if reviewing else 'LIVE'} | Camera: {'OK' if cam_ok else 'OFF/Stale'}"
        )

    def update_timeseries(self, payload: dict):
        """
        payload from controller:
          imu_latest, latest_vision, ...
        """
        now = time.time()

        imu_latest = payload.get("imu_latest", {})
        latest_vision = payload.get("latest_vision", None)

        # 1) target joint
        joint = getattr(self.controller, "selected_joint", None) or getattr(self.controller, "fuse_joint", None)
        if not joint:
            return

        # 2) vision raw
        vision_raw = None
        landmarks = None
        ts_vis = 0.0
        if latest_vision is not None and hasattr(latest_vision, "angles"):
            vision_raw = latest_vision.angles.get(joint, None)
            landmarks = getattr(latest_vision, "landmarks", None)
            ts_vis = float(getattr(latest_vision, "ts", 0.0) or 0.0)

        # 3) IMU raw diff (pair + axis)
        pair_text = self.cmb_pair.currentText().strip()
        axis = self.cmb_axis.currentText().strip().lower()

        a, b = (1, 2) if ("IMU1-IMU2" in pair_text or "1-IMU2" in pair_text) else (3, 4)

        imu_a = imu_latest.get(a, None)
        imu_b = imu_latest.get(b, None)

        imu_raw = None
        conf_imu = 0.0
        if imu_a is not None and imu_b is not None:
            tsa = float(getattr(imu_a, "ts", 0.0) or 0.0)
            tsb = float(getattr(imu_b, "ts", 0.0) or 0.0)
            age_imu = now - max(tsa, tsb)
            conf_imu = _clamp01(np.exp(-age_imu / self._imu_tau))

            va = self._get_axis_value(imu_a, axis)
            vb = self._get_axis_value(imu_b, axis)
            if va is not None and vb is not None:
                imu_raw = _norm_angle_deg(float(va) - float(vb))

                # optional sign inversion
                if self.cb_invert_imu.isChecked():
                    imu_raw = -float(imu_raw)

        # 4) vision confidence (landmarks + freshness)
        conf_lm = self._vision_confidence_from_landmarks(joint, landmarks)
        age_vis = (now - ts_vis) if ts_vis > 0 else 999.0
        conf_vis_time = _clamp01(np.exp(-age_vis / self._vis_tau))
        conf_vis = _clamp01(conf_lm * conf_vis_time)

        # dropout / hard gate
        if not self._vis_drop:
            if conf_vis < self._vis_drop_in:
                self._vis_drop = True
        else:
            if conf_vis > self._vis_drop_out:
                self._vis_drop = False

        use_vis = (not self._vis_drop)
        if not use_vis:
            vision_raw = None

        # ---- calibration update (only when vision is valid) ----
        if use_vis:
            self.calib.update(vision_raw, imu_raw)

        # calib label
        if self.calib.active:
            remaining = max(0.0, float(self.calib.duration_s) - (time.time() - self.calib.t0))
            self.lbl_calib.setText(f"Calib: collecting... {remaining:.1f}s | samples={self.calib.samples}")
        else:
            self.lbl_calib.setText(f"Calib: {self.calib.last_msg}")

        # ---- apply IMU->Vision normalization (before filters) ----
        imu_norm = imu_raw
        if self.cb_apply_norm.isChecked():
            imu_norm = self.calib.map_imu(imu_raw)

        # ---- filters (always computed for plotting/saving) ----
        vis_f = self.f_vis.step_all(now, vision_raw)
        imu_f = self.f_imu.step_all(now, imu_norm)

        vis_bw = vis_f["bw"]
        vis_ma = vis_f["ma"]
        imu_bw = imu_f["bw"]
        imu_ma = imu_f["ma"]

        # ---- pick inputs for fusion based on checkboxes (cascade if both) ----
        vision_used = vision_raw
        if self.cb_vis_bw.isChecked() and self.cb_vis_ma.isChecked():
            vision_used = self._vis_ma_on_bw.step(vis_bw)
        elif self.cb_vis_bw.isChecked():
            vision_used = vis_bw
        elif self.cb_vis_ma.isChecked():
            vision_used = vis_ma

        imu_used = imu_norm
        if self.cb_imu_bw.isChecked() and self.cb_imu_ma.isChecked():
            imu_used = self._imu_ma_on_bw.step(imu_bw)
        elif self.cb_imu_bw.isChecked():
            imu_used = imu_bw
        elif self.cb_imu_ma.isChecked():
            imu_used = imu_ma

        # filters label
        def _onoff(cb: QCheckBox) -> str:
            return "ON" if cb.isChecked() else "OFF"

        self.lbl_filters.setText(
            f"Filters: V(BW={_onoff(self.cb_vis_bw)}, MA={_onoff(self.cb_vis_ma)}) "
            f"| IMU(BW={_onoff(self.cb_imu_bw)}, MA={_onoff(self.cb_imu_ma)})"
        )

        # 5) history
        self._t.append(now)

        # store raw + filtered (even if None)
        self._vision_raw.append(float(vision_raw) if vision_raw is not None else np.nan)
        self._vision_bw.append(float(vis_bw) if vis_bw is not None else np.nan)
        self._vision_ma.append(float(vis_ma) if vis_ma is not None else np.nan)

        # note: _imu_raw stores imu_norm (after normalization if applied)
        self._imu_raw.append(float(imu_norm) if imu_norm is not None else np.nan)
        self._imu_bw.append(float(imu_bw) if imu_bw is not None else np.nan)
        self._imu_ma.append(float(imu_ma) if imu_ma is not None else np.nan)

        # 6) fusions
        gated_val = None
        eskf_val = None

        if self.cb_gated.isChecked():
            gated_val = self.gated.fuse(vision_used, imu_used, conf_vis, conf_imu)

        # If vision is dropped, prevent vision update inside ESKF too
        if self.cb_eskf.isChecked():
            eskf_val = self.eskf.step(
                now,
                vision_used,
                imu_used,
                conf_vis,
                conf_imu,
                use_vision_update=use_vis
            )

        self._fused_gated.append(float(gated_val) if gated_val is not None else np.nan)
        self._fused_eskf.append(float(eskf_val) if eskf_val is not None else np.nan)

        # 7) Combined (confidence-based switch)
        combined = None
        if self.cb_combine.isChecked():
            thr = float(self.sp_vis_conf_thr.value()) / 100.0  # 0..1

            # If camera confidence is low -> full priority to IMU
            if conf_vis < thr:
                combined = imu_used
            else:
                # If camera is reliable -> prefer best available estimator
                if self.cb_eskf.isChecked() and eskf_val is not None:
                    combined = eskf_val
                elif self.cb_gated.isChecked() and gated_val is not None:
                    combined = gated_val
                else:
                    combined = vision_used  # fallback

        self._fused_combined.append(float(combined) if combined is not None else np.nan)

        # 8) plot
        x = np.arange(len(self._t), dtype=np.int32)

        # Inputs overlay
        self._plot_curve(self.c_vis_raw, x, self._vision_raw)
        self._plot_curve(self.c_vis_bw, x, self._vision_bw)
        self._plot_curve(self.c_vis_ma, x, self._vision_ma)

        self._plot_curve(self.c_imu_raw, x, self._imu_raw)
        self._plot_curve(self.c_imu_bw, x, self._imu_bw)
        self._plot_curve(self.c_imu_ma, x, self._imu_ma)

        # Outputs
        self._plot_curve(self.c_gated, x, self._fused_gated)
        self._plot_curve(self.c_eskf, x, self._fused_eskf)

        if self.cb_combine.isChecked():
            self._plot_curve(self.c_comb, x, self._fused_combined)
        else:
            self.c_comb.setData([], [])

        # dynamic titles
        drop_txt = "DROP" if self._vis_drop else "OK"

        imu_opts_txt = ""
        if self.cb_invert_imu.isChecked():
            imu_opts_txt += " | IMU INV"

        if self.cb_apply_norm.isChecked():
            imu_opts_txt += " | IMU→VIS NORM"
            if self.calib.valid:
                imu_opts_txt += f" (P{self.calib.p_lo:.0f}-P{self.calib.p_hi:.0f})"
            else:
                imu_opts_txt += " (not calibrated)"

        self.p_vis.setTitle(f"Vision — {joint} (deg) | conf_vis={conf_vis:.2f} | {drop_txt}")
        self.p_imu.setTitle(f"IMU — {pair_text} using {axis.upper()} (deg) | conf_imu={conf_imu:.2f}{imu_opts_txt}")

        self.p_gated.setTitle("Confidence-gated fusion (filtered inputs if enabled)")
        self.p_eskf.setTitle("Error-State Kalman Filter (ESKF) — 1D bias-aware (simplified)")

        thr_txt = f"{self.sp_vis_conf_thr.value()}%"
        self.p_comb.setTitle(f"Combined (confidence-based) — IMU if conf_vis < {thr_txt}")

        # --- send data to benchmark page ---
        if hasattr(self.controller, "benchmark_page"):
            self.controller.benchmark_page.log_sample({
                "t": now,

                "imu_raw": imu_norm,
                "vision_raw": vision_raw,

                "imu_bw": imu_bw,
                "imu_ma": imu_ma,

                "vision_bw": vis_bw,
                "vision_ma": vis_ma,

                "fused_gated": gated_val,
                "fused_eskf": eskf_val,
                "fused_combined": combined,
                "joint": joint,
                "imu_pair": pair_text,
                "axis": axis,
                "vision_state": "DROP" if self._vis_drop else "OK",
                "conf_vision": conf_vis,
                "conf_imu": conf_imu,
            })

    # ================= exporting for saving =================
    def export_timeseries(self) -> Dict[str, np.ndarray]:
        """
        Returns arrays ready to save alongside IMU and Camera logs:
          - raw inputs
          - filtered inputs (bw/ma)
          - fused outputs
        """
        return {
            "t": np.asarray(_safe_list(self._t), dtype=np.float64),

            "vision_raw": np.asarray(_safe_list(self._vision_raw), dtype=np.float32),
            "vision_bw": np.asarray(_safe_list(self._vision_bw), dtype=np.float32),
            "vision_ma": np.asarray(_safe_list(self._vision_ma), dtype=np.float32),

            "imu_raw": np.asarray(_safe_list(self._imu_raw), dtype=np.float32),  # imu_norm if normalization enabled
            "imu_bw": np.asarray(_safe_list(self._imu_bw), dtype=np.float32),
            "imu_ma": np.asarray(_safe_list(self._imu_ma), dtype=np.float32),

            "fused_gated": np.asarray(_safe_list(self._fused_gated), dtype=np.float32),
            "fused_eskf": np.asarray(_safe_list(self._fused_eskf), dtype=np.float32),
            "fused_combined": np.asarray(_safe_list(self._fused_combined), dtype=np.float32),
        }

    # ================= helpers =================
    def _plot_curve(self, curve, x, y_deque):
        y = np.array(_safe_list(y_deque), dtype=np.float32)
        if y.size == 0:
            curve.setData([], [])
            return
        curve.setData(x, y)

    def _get_axis_value(self, imu_sample, axis: str) -> Optional[float]:
        axis = (axis or "").lower().strip()
        if axis == "roll":
            return getattr(imu_sample, "roll", None)
        if axis == "yaw":
            return getattr(imu_sample, "yaw", None)
        return getattr(imu_sample, "pitch", None)

    def _vision_confidence_from_landmarks(self, joint: str, landmarks) -> float:
        if not landmarks or not isinstance(landmarks, dict):
            return 0.05

        trip = _triplet_for_joint(joint)
        if not trip:
            return 0.05

        A, B, C = trip
        vis = []
        for k in (A, B, C):
            v = landmarks.get(k, None)
            if v is None:
                vis.append(0.0)
            else:
                try:
                    vis.append(float(v[3]))
                except Exception:
                    vis.append(0.0)

        return _clamp01(min(vis))
# pages/benchmark_page.py

import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog
)

import pyqtgraph as pg


# =========================================================
# Logger
# =========================================================
class FusionLogger:
    def __init__(self):
        self.rows = []
        self.recording = False

    def start(self):
        self.rows = []
        self.recording = True

    def stop(self):
        self.recording = False

    def append(self, row: dict):
        if self.recording:
            self.rows.append(row)

    def dataframe(self):
        if len(self.rows) == 0:
            return pd.DataFrame()
        return pd.DataFrame(self.rows)


# =========================================================
# Benchmark Page
# =========================================================
class BenchmarkPage(QWidget):
    """
    Scientific validation page:
    - Live plotting
    - Global metrics
    - Angular range metrics
    - Robust plateau detection
    - Plateau-only metrics
    """

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.logger = FusionLogger()
        self._build_ui()

    # ================= UI =================
    def _build_ui(self):
        root = QVBoxLayout(self)

        # Control buttons
        ctrl = QHBoxLayout()

        self.btn_start = QPushButton("Start Recording")
        self.btn_start.clicked.connect(self._on_start)
        ctrl.addWidget(self.btn_start)

        self.btn_stop = QPushButton("Stop Recording")
        self.btn_stop.clicked.connect(self._on_stop)
        ctrl.addWidget(self.btn_stop)

        self.btn_export = QPushButton("Export Raw CSV")
        self.btn_export.clicked.connect(self._on_export_csv)
        ctrl.addWidget(self.btn_export)

        self.btn_metrics = QPushButton("Compute Metrics")
        self.btn_metrics.clicked.connect(self._on_compute_metrics)
        ctrl.addWidget(self.btn_metrics)

        ctrl.addStretch()
        root.addLayout(ctrl)

        # Live plot
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setTitle("Live Benchmark Signals")

        self.curve_imu = self.plot.plot([], [], pen=pg.mkPen('r', width=2))
        self.curve_vis = self.plot.plot([], [], pen=pg.mkPen('b', width=2))
        self.curve_fused = self.plot.plot([], [], pen=pg.mkPen('g', width=2))

        root.addWidget(self.plot)

        self.lbl_metrics = QLabel("Metrics: Not computed.")
        self.lbl_metrics.setStyleSheet("font-weight: 900; color:#CFCFCF;")
        root.addWidget(self.lbl_metrics)

        self.lbl_samples = QLabel("Samples: 0")
        root.addWidget(self.lbl_samples)

        root.addStretch()

    # ================= Logging =================
    def log_sample(self, data: dict):
        self.logger.append(data)
        self.lbl_samples.setText(f"Samples: {len(self.logger.rows)}")
        self._update_plot()

    def _on_start(self):
        self.logger.start()
        self.lbl_metrics.setText("Recording...")

    def _on_stop(self):
        self.logger.stop()
        self.lbl_metrics.setText("Recording stopped.")

    # ================= Plot =================
    def _update_plot(self):
        df = self.logger.dataframe()
        if df.empty:
            return

        x = np.arange(len(df))

        if "imu_raw" in df:
            self.curve_imu.setData(x, df["imu_raw"])
        if "vision_raw" in df:
            self.curve_vis.setData(x, df["vision_raw"])
        if "fused_eskf" in df:
            self.curve_fused.setData(x, df["fused_eskf"])

    # ================= Export =================
    def _on_export_csv(self):
        df = self.logger.dataframe()
        if df.empty:
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "", "CSV Files (*.csv)")
        if path:
            df.to_csv(path, index=False)
            self.lbl_metrics.setText("Raw CSV exported.")

    # ================= Metrics =================
    def _compute_metrics(self, y_pred, y_true):
        err = y_pred - y_true
        return {
            "N": len(err),
            "MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err**2)),
            "Bias": np.mean(err),
            "Std": np.std(err),
            "Max": np.max(np.abs(err))
        }

    # ================= Robust Plateau Detection =================
    def _detect_plateaus(self, signal, deriv_thr=0.5, var_thr=1.0, min_len=20):
        signal = np.asarray(signal)

        if len(signal) < min_len + 2:
            return []

        deriv = np.abs(np.diff(signal))
        mask = deriv < deriv_thr

        plateaus = []
        start = None

        for i in range(len(mask)):
            if mask[i]:
                if start is None:
                    start = i
            else:
                if start is not None:
                    end = i
                    segment = signal[start:end]
                    if len(segment) >= min_len and np.var(segment) < var_thr:
                        plateaus.append((start, end))
                    start = None

        if start is not None:
            end = len(signal) - 1
            segment = signal[start:end]
            if len(segment) >= min_len and np.var(segment) < var_thr:
                plateaus.append((start, end))

        return plateaus

    # ================= Plateau Metrics =================
    def _plateau_metrics(self, df, pred_col, ref_col):
        plateaus = self._detect_plateaus(df[ref_col].values)

        if not plateaus:
            return None, 0

        errors = []

        for start, end in plateaus:
            segment = df.iloc[start:end]
            valid = segment[[pred_col, ref_col]].dropna()
            if len(valid) < 3:
                continue

            err = valid[pred_col] - valid[ref_col]
            errors.extend(err.values)

        if len(errors) == 0:
            return None, len(plateaus)

        errors = np.array(errors)

        metrics = {
            "N": len(errors),
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(errors**2)),
            "Bias": np.mean(errors),
            "Std": np.std(errors),
            "Max": np.max(np.abs(errors)),
        }

        return metrics, len(plateaus)

    # ================= Angular Range Metrics =================
    def _range_metrics(self, df, pred_col, ref_col):
        bins = [(0,30), (30,60), (60,90), (90,180)]
        results = []

        for low, high in bins:
            subset = df[(df[ref_col].abs() >= low) & (df[ref_col].abs() < high)]
            if len(subset) < 5:
                continue

            m = self._compute_metrics(subset[pred_col], subset[ref_col])
            results.append([f"{low}-{high}", *m.values()])

        return results

    # ================= Main Compute =================
    def _on_compute_metrics(self):

        df = self.logger.dataframe()
        if df.empty:
            return

        df = df.dropna(subset=["vision_raw"])

        # GLOBAL
        imu_global = self._compute_metrics(df["imu_raw"], df["vision_raw"])
        fused_global = self._compute_metrics(df["fused_eskf"], df["vision_raw"])

        # PLATEAUS
        imu_plateau, n_plat = self._plateau_metrics(df, "imu_raw", "vision_raw")
        fused_plateau, _ = self._plateau_metrics(df, "fused_eskf", "vision_raw")

        # RANGE
        range_results = self._range_metrics(df, "fused_eskf", "vision_raw")

        summary = f"""
GLOBAL:
IMU-only     MAE={imu_global['MAE']:.2f}  RMSE={imu_global['RMSE']:.2f}
Multimodal   MAE={fused_global['MAE']:.2f}  RMSE={fused_global['RMSE']:.2f}

PLATEAUS (detected: {n_plat})
IMU-only     MAE={imu_plateau['MAE']:.2f}  RMSE={imu_plateau['RMSE']:.2f}
Multimodal   MAE={fused_plateau['MAE']:.2f}  RMSE={fused_plateau['RMSE']:.2f}
"""

        self.lbl_metrics.setText(summary)

        # Export plateau metrics
        plateau_df = pd.DataFrame([
            ["IMU-only", *imu_plateau.values()],
            ["Multimodal", *fused_plateau.values()],
        ], columns=["Modality", "N", "MAE", "RMSE", "Bias", "Std", "Max"])

        path, _ = QFileDialog.getSaveFileName(self, "Save Plateau Metrics", "", "CSV Files (*.csv)")
        if path:
            plateau_df.to_csv(path, index=False)

        # Export range metrics
        if range_results:
            range_df = pd.DataFrame(range_results,
                columns=["Range (deg)", "N", "MAE", "RMSE", "Bias", "Std", "Max"])

            path2, _ = QFileDialog.getSaveFileName(self, "Save Range Metrics", "", "CSV Files (*.csv)")
            if path2:
                range_df.to_csv(path2, index=False)
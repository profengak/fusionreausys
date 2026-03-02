# pages/about_page.py
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QGroupBox, QScrollArea
)


class AboutPage(QWidget):
    """
    About / Help page (English) with scrollable content.
    """
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        title = QLabel("About — Reausys Fusion")
        title.setStyleSheet("font-weight: 900; font-size: 18px;")
        root.addWidget(title)

        # ---- Scrollable area ----
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(scroll, 1)

        container = QWidget()
        scroll.setWidget(container)
        v = QVBoxLayout(container)
        v.setSpacing(10)

        subtitle = QLabel(
            "Reausys Fusion is a multimodal motion acquisition interface combining "
            "wearable IMUs and vision-based pose estimation to visualize and record joint angles in real time."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color:#CFCFCF;")
        v.addWidget(subtitle)

        # -------------------------
        # Main capabilities
        # -------------------------
        box_cap = QGroupBox("Main capabilities")
        v1 = QVBoxLayout(box_cap)
        cap = QLabel(
            "• Real-time camera-based pose estimation (MediaPipe) with joint-angle computation.\n"
            "• Real-time IMU streaming (up to 4 sensors) and visualization (roll/pitch/yaw when available).\n"
            "• Multimodal Fusion page: compare Vision vs IMU and view fused outputs.\n"
            "  – Confidence-gated fusion (adaptive weighting)\n"
            "  – Error-State Kalman Filter (ESKF, 1D bias-aware)\n"
            "  – Optional IMU→Vision robust normalization (percentile-based calibration)\n"
            "  – Optional signal filters (Butterworth / Moving Average)\n"
            "• Benchmark mode to compare inference latency and angle stability across vision models.\n"
            "• Data recording to XLSX and optional video recording.\n"
            "• Review mode (replay): open a previous XLSX + video and inspect signals in a loop.\n"
            "• GameTherapy Config: specialist-defined virtual keyboard rules (up to 10)."
        )
        cap.setWordWrap(True)
        v1.addWidget(cap)
        v.addWidget(box_cap)

        # -------------------------
        # Quick start
        # -------------------------
        box_qs = QGroupBox("Quick start (recommended workflow)")
        v2 = QVBoxLayout(box_qs)
        qs = QLabel(
            "1) Connect IMUs:\n"
            "   • Open the IMU/Dashboard page and connect the serial port.\n"
            "   • Enable/disable IMU IDs if needed.\n\n"
            "2) Start camera:\n"
            "   • Open Camera Detect and toggle the camera ON.\n"
            "   • Select a joint to display its overlay (A–B–C segments + angle).\n\n"
            "3) Check Fusion:\n"
            "   • Open Fusion (IMU + Camera).\n"
            "   • Choose IMU pair and axis (pitch/roll/yaw).\n"
            "   • Enable/disable fusion methods (Confidence-gated / ESKF).\n"
            "   • Optional: run Auto-Calib (IMU→Vision) if you want IMU angles scaled to match the vision range.\n\n"
            "4) Record an exercise:\n"
            "   • Start Recording and select which channels to save (timestamp, camera angles, IMUs, fusion).\n"
            "   • Stop Recording to save the XLSX (and video if enabled).\n\n"
            "5) Review a session:\n"
            "   • Open Review and select the XLSX file and its corresponding video.\n"
            "   • The system will replay in a loop; stop Review to return to live mode."
        )
        qs.setWordWrap(True)
        v2.addWidget(qs)
        v.addWidget(box_qs)

        # -------------------------
        # Fusion tips
        # -------------------------
        box_f = QGroupBox("Fusion tips")
        v3 = QVBoxLayout(box_f)
        tips = QLabel(
            "• Vision confidence may drop due to occlusions, fast motion, or poor lighting. The Fusion page applies a dropout/hysteresis gate.\n"
            "• If IMU and Vision ranges do not match, use Auto-Calib (robust percentiles) and enable IMU→Vision normalization.\n"
            "• Use Butterworth filtering to reduce high-frequency noise; use Moving Average(10) to smooth jitter.\n"
            "• For fair comparisons, keep the same joint and movement plane during tests."
        )
        tips.setWordWrap(True)
        v3.addWidget(tips)
        v.addWidget(box_f)

        # -------------------------
        # GameTherapy Config help
        # -------------------------
        box_gt = QGroupBox("GameTherapy Config — How to use")
        v4 = QVBoxLayout(box_gt)
        gt = QLabel(
            "• Click “Add rule” to create a new trigger row (up to 10).\n"
            "• Choose the Member (joint), the Algorithm source (IMU only, Vision only, Fusion ESKF, Fusion Complementary), and a Target angle.\n"
            "• Choose Condition:\n"
            "  – Event: triggers when the condition is satisfied (threshold-style).\n"
            "  – Time: triggers only if the condition is held for the specified number of seconds.\n"
            "• Select the Key to be pressed (A–Z, arrows, Tab, Enter, Backspace) and click “Save rule”."
        )
        gt.setWordWrap(True)
        v4.addWidget(gt)
        v.addWidget(box_gt)

        # -------------------------
        # Notes
        # -------------------------
        box_notes = QGroupBox("Notes")
        v5 = QVBoxLayout(box_notes)
        notes = QLabel(
            "• This software is intended for research and engineering validation. It is not a certified medical device.\n"
            "• Recorded XLSX files store numeric values when available; missing samples are left blank.\n"
            "• If you experience choppy camera preview, reduce the vision model load or close other heavy applications."
        )
        notes.setWordWrap(True)
        v5.addWidget(notes)
        v.addWidget(box_notes)

        v.addStretch()

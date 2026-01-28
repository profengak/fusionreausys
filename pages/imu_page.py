from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QGroupBox, QPushButton,
    QHBoxLayout, QSlider, QLabel
)
from PyQt6.QtCore import Qt
from visualization.arm3d_widget import Arm3DWidget


class ImuPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        layout = QVBoxLayout(self)

        self.arm3d = Arm3DWidget()
        layout.addWidget(self.arm3d, 3)

        control_box = QGroupBox("IMUs Control")
        control_layout = QVBoxLayout(control_box)

        self.slider_joint = QSlider(Qt.Orientation.Horizontal)
        self.slider_joint.setMinimum(-180)
        self.slider_joint.setMaximum(180)
        self.slider_joint.valueChanged.connect(self._manual_angle)

        control_layout.addWidget(QLabel("Simulação manual IMU"))
        control_layout.addWidget(self.slider_joint)

        layout.addWidget(control_box)

        # Recording / Review
        rec_box = QGroupBox("Gravação / Revisão")
        rec_layout = QHBoxLayout(rec_box)

        btn_record = QPushButton("Gravar")
        btn_record.clicked.connect(controller.toggle_recording)

        btn_review = QPushButton("Revisar")
        btn_review.clicked.connect(controller.open_review)

        rec_layout.addWidget(btn_record)
        rec_layout.addWidget(btn_review)

        layout.addWidget(rec_box)

    def _manual_angle(self, val):
        self.arm3d.set_angles(val, 0)

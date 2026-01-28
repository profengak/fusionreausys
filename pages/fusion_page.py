from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QGroupBox,
    QSlider, QLabel, QPushButton, QHBoxLayout
)
from PyQt6.QtCore import Qt
from visualization.arm3d_widget import Arm3DWidget


class FusionPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        layout = QVBoxLayout(self)

        self.arm3d = Arm3DWidget()
        layout.addWidget(self.arm3d, 3)

        box = QGroupBox("Filtro Complementar")
        v = QVBoxLayout(box)

        self.slider_alpha = QSlider(Qt.Orientation.Horizontal)
        self.slider_alpha.setMinimum(0)
        self.slider_alpha.setMaximum(1000)
        self.slider_alpha.setValue(980)
        self.slider_alpha.valueChanged.connect(self._update_alpha)

        v.addWidget(QLabel("Alpha"))
        v.addWidget(self.slider_alpha)

        layout.addWidget(box)

        rec_box = QGroupBox("Gravação / Revisão")
        rec_layout = QHBoxLayout(rec_box)

        btn_record = QPushButton("Gravar")
        btn_record.clicked.connect(controller.toggle_recording)

        btn_review = QPushButton("Revisar")
        btn_review.clicked.connect(controller.open_review)

        rec_layout.addWidget(btn_record)
        rec_layout.addWidget(btn_review)

        layout.addWidget(rec_box)

    def _update_alpha(self, val):
        self.controller.set_alpha(val / 1000.0)

    def update_fused_angle(self, angle):
        self.arm3d.set_angles(angle, 0)

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel
from visualization.arm3d_widget import Arm3DWidget


class DashboardPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        layout = QVBoxLayout(self)

        self.arm3d = Arm3DWidget()
        layout.addWidget(self.arm3d, 4)

        layout.addWidget(QLabel("Visão geral do sistema"))

    def update_all(self, angle):
        self.arm3d.set_angles(angle, 0)

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QGroupBox
from PyQt6.QtCore import Qt


class AboutPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        layout = QVBoxLayout(self)

        title = QLabel("Sobre o FusionRehabSys")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 22px; font-weight: 900;")

        info = QLabel(
            "FusionRehabSys é um sistema multimodal para reabilitação motora,\n"
            "integrando dados de IMUs, visão por câmera e fusão de sensores.\n\n"
            "Recursos principais:\n"
            "• Aquisição IMU via serial\n"
            "• Aquisição por câmera (visão)\n"
            "• Filtro complementar (fusão)\n"
            "• Gravação e revisão de terapia\n"
            "• Reconstrução 3D (visualização do membro)\n"
        )
        info.setAlignment(Qt.AlignmentFlag.AlignTop)
        info.setStyleSheet("font-size: 13px;")

        box = QGroupBox("Versão")
        box_layout = QVBoxLayout(box)
        box_layout.addWidget(QLabel("v2 (arquitetura por páginas)"))

        layout.addWidget(title)
        layout.addWidget(info)
        layout.addWidget(box)
        layout.addStretch()

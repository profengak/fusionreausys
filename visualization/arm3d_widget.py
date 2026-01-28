# visualization/arm3d_widget.py
import numpy as np
import pyqtgraph.opengl as gl
from PyQt6.QtWidgets import QWidget, QVBoxLayout


class Arm3DWidget(QWidget):
    """
    Mostra 3 pontos (A-B-C) e duas linhas AB e BC em 3D.
    - Método principal: set_triplet(A,B,C)
    - Métodos compatíveis com CameraPage v2.1:
        set_points_abc(a,b,c, joint_name=None)
        set_segment_points(a,b,c, joint_name=None)
        set_angles(angle1, angle2=0.0)   (fallback)
    Espera pontos em coords normalizadas (0..1) e z típico mediapipe (~negativo).
    """

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=2.2, elevation=18, azimuth=35)
        layout.addWidget(self.view)

        # grid
        g = gl.GLGridItem()
        g.scale(1, 1, 1)
        self.view.addItem(g)

        # linhas
        self._line_ab = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, antialias=True)
        self._line_bc = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, antialias=True)

        # pontos: [A,B,C]
        self._pts = gl.GLScatterPlotItem(pos=np.zeros((3, 3)), size=np.array([8, 12, 8], dtype=np.float32))
        self.view.addItem(self._line_ab)
        self.view.addItem(self._line_bc)
        self.view.addItem(self._pts)

        self._last_joint_name = ""
        self.set_triplet(None, None, None)

    # -------- Public API --------
    def set_triplet(self, A, B, C):
        """
        A,B,C = (x,y,z) normalizados. Se None -> limpa.
        """
        if A is None or B is None or C is None:
            self._line_ab.setData(pos=np.zeros((2, 3)))
            self._line_bc.setData(pos=np.zeros((2, 3)))
            self._pts.setData(pos=np.zeros((3, 3)), size=np.array([0, 0, 0], dtype=np.float32))
            return

        A = np.array(A, dtype=np.float32)
        B = np.array(B, dtype=np.float32)
        C = np.array(C, dtype=np.float32)

        pts = np.stack([A, B, C], axis=0)

        # ajuste mediapipe -> visualização
        pts[:, 1] = 1.0 - pts[:, 1]   # inverte y
        pts[:, 2] = -pts[:, 2]        # z mediapipe costuma ser negativo

        pts = pts - pts[1]            # centraliza no B
        pts *= 1.6                    # escala

        self._line_ab.setData(pos=pts[[0, 1], :])
        self._line_bc.setData(pos=pts[[1, 2], :])

        # destaca B (junta) com tamanho maior
        sizes = np.array([8, 14, 8], dtype=np.float32)
        self._pts.setData(pos=pts, size=sizes)

    # compat: usado pela CameraPage v2.1
    def set_points_abc(self, a, b, c, joint_name: str = ""):
        self._last_joint_name = joint_name or ""
        self.set_triplet(a, b, c)

    # compat: alias
    def set_segment_points(self, a, b, c, joint_name: str = ""):
        self._last_joint_name = joint_name or ""
        self.set_triplet(a, b, c)

    # fallback: mantém API antiga (não reconstrói elos, só “não quebra”)
    def set_angles(self, angle1: float, angle2: float = 0.0):
        # Sem landmarks não dá pra reconstruir o membro.
        # Aqui só deixamos um “V” genérico no plano X-Y pra visualizar algo.
        try:
            a1 = float(angle1)
        except Exception:
            return

        # cria dois segmentos genéricos com base no ângulo
        L = 0.6
        # ponto B na origem
        B = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        # segmento BA fixo
        A = np.array([-L, 0.0, 0.0], dtype=np.float32)
        # segmento BC rotacionado em torno de Z no plano X-Y
        rad = np.deg2rad(a1)
        C = np.array([L * np.cos(rad), L * np.sin(rad), 0.0], dtype=np.float32)

        # converte pra algo compatível com set_triplet (que espera normalizado),
        # mas aqui já estamos em coords locais -> chamamos diretamente o desenho interno:
        pts = np.stack([A, B, C], axis=0)
        self._line_ab.setData(pos=pts[[0, 1], :])
        self._line_bc.setData(pos=pts[[1, 2], :])
        self._pts.setData(pos=pts, size=np.array([8, 14, 8], dtype=np.float32))

    def set_visible(self, visible: bool):
        self.setVisible(bool(visible))

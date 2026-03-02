# visualization/arm3d_widget.py
import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QVBoxLayout


class Arm3DWidget(QWidget):
    """
    Implementação 2D estável (sem OpenGL).
    Desenha 3 pontos (A-B-C) e as linhas AB e BC.
    Mantém a API set_triplet(A,B,C) para não quebrar o resto do projeto.
    """

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setAspectLocked(True)
        self.plot.setTitle("Reconstrução (stick 2D)")
        self.plot.setXRange(-1.2, 1.2)
        self.plot.setYRange(-1.2, 1.2)
        layout.addWidget(self.plot)

        self.line_ab = self.plot.plot([], [], pen=pg.mkPen(width=4))
        self.line_bc = self.plot.plot([], [], pen=pg.mkPen(width=4))
        self.scatter = pg.ScatterPlotItem(size=14)
        self.plot.addItem(self.scatter)

        self.set_triplet(None, None, None)

    def set_triplet(self, A, B, C):
        """
        A,B,C = (x,y,z) normalizados do MediaPipe (0..1).
        z é ignorado no 2D (mas aceito para compatibilidade).
        Se None -> limpa.
        """
        if A is None or B is None or C is None:
            self.line_ab.setData([], [])
            self.line_bc.setData([], [])
            self.scatter.setData([], [])
            return

        A = np.array(A, dtype=np.float32)
        B = np.array(B, dtype=np.float32)
        C = np.array(C, dtype=np.float32)

        pts = np.stack([A, B, C], axis=0)

        # Inverte Y para ficar “em pé” e centraliza no B
        pts[:, 1] = 1.0 - pts[:, 1]
        pts[:, :2] = pts[:, :2] - pts[1, :2]

        # escala visual
        pts[:, :2] *= 2.0

        self.line_ab.setData([pts[0, 0], pts[1, 0]], [pts[0, 1], pts[1, 1]])
        self.line_bc.setData([pts[1, 0], pts[2, 0]], [pts[1, 1], pts[2, 1]])

        self.scatter.setData(
            x=pts[:, 0],
            y=pts[:, 1],
            brush=[pg.mkBrush(255, 80, 80), pg.mkBrush(80, 255, 80), pg.mkBrush(80, 80, 255)]
        )

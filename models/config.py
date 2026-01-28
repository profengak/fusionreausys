# =========================
# Configurações globais
# =========================

CAM_INDEX = 0
CAM_W = 640
CAM_H = 480
CAM_FPS = 30

PREVIEW_W = 520
PREVIEW_H = 280

# Juntas disponíveis
ANGLE_DEFS = [
    ("Cotovelo direito",   ("R_SHOULDER", "R_ELBOW",   "R_WRIST"),  "R_ELBOW"),
    ("Cotovelo esquerdo",  ("L_SHOULDER", "L_ELBOW",   "L_WRIST"),  "L_ELBOW"),
    ("Ombro direito",      ("R_ELBOW",    "R_SHOULDER","R_HIP"),    "R_SHOULDER"),
    ("Ombro esquerdo",     ("L_ELBOW",    "L_SHOULDER","L_HIP"),    "L_SHOULDER"),
    ("Joelho direito",     ("R_HIP",      "R_KNEE",    "R_ANKLE"),  "R_KNEE"),
    ("Joelho esquerdo",    ("L_HIP",      "L_KNEE",    "L_ANKLE"),  "L_KNEE"),
    ("Calcanhar direito",  ("R_ANKLE",    "R_HEEL",    "R_FOOT"),   "R_HEEL"),
    ("Calcanhar esquerdo", ("L_ANKLE",    "L_HEEL",    "R_FOOT"),   "L_HEEL"),
    ("Punho direito",      ("R_ELBOW",    "R_WRIST",   "R_INDEX"),  "R_WRIST"),
    ("Punho esquerdo",     ("L_ELBOW",    "L_WRIST",   "R_INDEX"),  "L_WRIST"),
]

ALL_JOINTS = [n for n, *_ in ANGLE_DEFS]

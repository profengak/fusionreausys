from dataclasses import dataclass
from typing import Dict, Tuple, Optional

# --- config ---
CAM_INDEX = 0
CAM_W, CAM_H = 640, 480
CAM_FPS = 30
PREVIEW_W, PREVIEW_H = 520, 280

# Junta -> (A,B,C) com B sendo o vértice do ângulo
ANGLE_DEFS = [
    ("Cotovelo direito",   ("RIGHT_SHOULDER","RIGHT_ELBOW","RIGHT_WRIST"), "RIGHT_ELBOW"),
    ("Cotovelo esquerdo",  ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),  "LEFT_ELBOW"),
    ("Ombro direito",      ("RIGHT_ELBOW",   "RIGHT_SHOULDER","RIGHT_HIP"), "RIGHT_SHOULDER"),
    ("Ombro esquerdo",     ("LEFT_ELBOW",    "LEFT_SHOULDER","LEFT_HIP"),  "LEFT_SHOULDER"),
    ("Joelho direito",     ("RIGHT_HIP",     "RIGHT_KNEE", "RIGHT_ANKLE"), "RIGHT_KNEE"),
    ("Joelho esquerdo",    ("LEFT_HIP",      "LEFT_KNEE",  "LEFT_ANKLE"),  "LEFT_KNEE"),
    ("Tornozelo direito",  ("RIGHT_KNEE",    "RIGHT_ANKLE","RIGHT_FOOT_INDEX"), "RIGHT_ANKLE"),
    ("Tornozelo esquerdo", ("LEFT_KNEE",     "LEFT_ANKLE", "LEFT_FOOT_INDEX"),  "LEFT_ANKLE"),
    ("Punho direito",      ("RIGHT_ELBOW",   "RIGHT_WRIST","RIGHT_INDEX"), "RIGHT_WRIST"),
    ("Punho esquerdo",     ("LEFT_ELBOW",    "LEFT_WRIST", "LEFT_INDEX"),  "LEFT_WRIST"),
]

ALL_JOINTS = [n for n, *_ in ANGLE_DEFS]

@dataclass
class ImuSample:
    roll: float
    pitch: float
    yaw: float
    ts: float
    frame_idx: int

@dataclass
class VisionSample:
    angles: Dict[str, float]                         # ex: {"Cotovelo direito": 132.4}
    ts: float
    frame_idx: int
    landmarks: Optional[Dict[str, Tuple[float,float,float,float]]] = None
    # landmarks[name] = (x_norm, y_norm, z_norm, visibility)

import cv2
import numpy as np
import time
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

# =========================
# Config
# =========================
MODEL_PATH = "pose_landmarker_lite.task"
CAM_INDEX = 0  # USB cam às vezes é 1 ou 2

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Modelo não encontrado em: {MODEL_PATH}")

# =========================
# FreeType (TTF) - UI moderna
# =========================
def load_ttf():
    # Caminhos comuns no Ubuntu/Debian
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    font_path = None
    for p in candidates:
        if os.path.exists(p):
            font_path = p
            break

    if font_path is None:
        return None, None

    if not hasattr(cv2, "freetype"):
        return None, None

    ft = cv2.freetype.createFreeType2()
    ft.loadFontData(fontFileName=font_path, id=0)
    return ft, font_path

FT, FT_PATH = load_ttf()
if FT is None:
    print("⚠️ FreeType não disponível. Confere se instalou opencv-contrib-python e fonts-dejavu-core.")
else:
    print(f"✅ FreeType OK usando fonte: {FT_PATH}")

def put_text(img, text, org, px=24, color=(240,240,240), thickness=-1):
    """
    Texto TTF com FreeType (melhor). Se FT não existir, cai no cv2.putText.
    px = altura da fonte em pixels (TTF).
    """
    if FT is not None:
        # lineType cv2.LINE_AA e bottomLeftOrigin True para melhor raster
        FT.putText(img, text, org, px, color, thickness, cv2.LINE_AA, True)
    else:
        # fallback simples
        scale = max(0.5, px / 40.0)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

def rounded_rect(img, x1, y1, x2, y2, r, color, thickness=-1):
    """Retângulo arredondado desenhado com círculos + retângulos."""
    # clamp
    r = max(0, min(r, (x2-x1)//2, (y2-y1)//2))
    if thickness == -1:
        # fill
        cv2.rectangle(img, (x1+r, y1), (x2-r, y2), color, -1)
        cv2.rectangle(img, (x1, y1+r), (x2, y2-r), color, -1)
        cv2.circle(img, (x1+r, y1+r), r, color, -1)
        cv2.circle(img, (x2-r, y1+r), r, color, -1)
        cv2.circle(img, (x1+r, y2-r), r, color, -1)
        cv2.circle(img, (x2-r, y2-r), r, color, -1)
    else:
        # outline
        cv2.line(img, (x1+r, y1), (x2-r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1+r, y2), (x2-r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1+r), (x1, y2-r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1+r), (x2, y2-r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1+r, y1+r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2-r, y1+r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1+r, y2-r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2-r, y2-r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)

# =========================
# Pose landmarks indices
# =========================
L = {
    "L_SHOULDER": 11, "R_SHOULDER": 12,
    "L_ELBOW": 13,    "R_ELBOW": 14,
    "L_WRIST": 15,    "R_WRIST": 16,
    "L_HIP": 23,      "R_HIP": 24,
    "L_KNEE": 25,     "R_KNEE": 26,
    "L_ANKLE": 27,    "R_ANKLE": 28,
    "L_HEEL": 29,     "R_HEEL": 30,
    "L_FOOT": 31,     "R_FOOT": 32,
    "L_INDEX": 19,    "R_INDEX": 20,
}

def calculate_angle(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return float(angle)

ANGLE_DEFS = [
    ("Cotovelo direito",  ("R_SHOULDER", "R_ELBOW",   "R_WRIST"),  "R_ELBOW"),
    ("Cotovelo esquerdo", ("L_SHOULDER", "L_ELBOW",   "L_WRIST"),  "L_ELBOW"),
    ("Ombro direito",     ("R_ELBOW",    "R_SHOULDER","R_HIP"),    "R_SHOULDER"),
    ("Ombro esquerdo",    ("L_ELBOW",    "L_SHOULDER","L_HIP"),    "L_SHOULDER"),
    ("Joelho direito",    ("R_HIP",      "R_KNEE",    "R_ANKLE"),  "R_KNEE"),
    ("Joelho esquerdo",   ("L_HIP",      "L_KNEE",    "L_ANKLE"),  "L_KNEE"),
    ("Calcanhar direito", ("R_ANKLE",    "R_HEEL",    "R_FOOT"),   "R_HEEL"),
    ("Calcanhar esquerdo",("L_ANKLE",    "L_HEEL",    "L_FOOT"),   "L_HEEL"),
    ("Punho direito",     ("R_ELBOW",    "R_WRIST",   "R_INDEX"),  "R_WRIST"),
    ("Punho esquerdo",    ("L_ELBOW",    "L_WRIST",   "L_INDEX"),  "L_WRIST"),
]

# =========================
# Sidebar UI
# =========================
class SidebarUI:
    def __init__(self):
        self.selected = {name: False for name, *_ in ANGLE_DEFS}
        self.hitboxes = []  # list of (name, (x1,y1,x2,y2))
        self.w_ratio = 0.30  # 30% da largura
        self.pad = 18
        self.top = 78
        self.gap = 12

    def toggle_at(self, x, y):
        for name, (x1,y1,x2,y2) in self.hitboxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.selected[name] = not self.selected[name]
                return True
        return False

    def draw(self, frame):
        h, w = frame.shape[:2]
        panel_w = int(w * self.w_ratio)

        # fundo com blur leve (simulado por overlay)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, h), (18, 18, 22), -1)
        frame[:] = cv2.addWeighted(overlay, 0.90, frame, 0.10, 0)

        # título
        put_text(frame, "Monitor de Ângulos", (self.pad, 46), px=32, color=(245,245,245))
        put_text(frame, "Clique para ativar/desativar", (self.pad, 72), px=18, color=(175,175,175))

        # layout responsivo
        item_h = int(h * 0.06)
        item_h = max(44, min(item_h, 62))

        self.hitboxes = []
        y = self.top

        for (name, *_rest) in ANGLE_DEFS:
            on = self.selected[name]

            x1, y1 = self.pad, y
            x2, y2 = panel_w - self.pad, y + item_h

            # sombra
            rounded_rect(frame, x1+2, y1+3, x2+2, y2+3, r=14, color=(0,0,0), thickness=-1)

            # card
            bg = (32, 32, 40) if not on else (34, 48, 70)
            rounded_rect(frame, x1, y1, x2, y2, r=14, color=bg, thickness=-1)

            # borda sutil
            border = (55,55,65) if not on else (110,170,255)
            rounded_rect(frame, x1, y1, x2, y2, r=14, color=border, thickness=2)

            # toggle (pill)
            toggle_w = int(panel_w * 0.18)
            toggle_h = int(item_h * 0.48)
            toggle_w = max(54, min(toggle_w, 84))
            toggle_h = max(22, min(toggle_h, 32))

            tx2 = x2 - 16
            ty1 = y1 + (item_h - toggle_h)//2
            tx1 = tx2 - toggle_w
            ty2 = ty1 + toggle_h

            rail = (70,70,82) if not on else (90, 150, 255)
            rounded_rect(frame, tx1, ty1, tx2, ty2, r=toggle_h//2, color=rail, thickness=-1)

            # knob
            r = toggle_h//2 - 2
            knob_x = tx1 + r + 2 if not on else tx2 - r - 2
            knob_y = ty1 + toggle_h//2
            cv2.circle(frame, (knob_x, knob_y), r, (245,245,245), -1, lineType=cv2.LINE_AA)

            # label
            label_color = (240,240,240) if on else (210,210,210)
            put_text(frame, name, (x1+16, y1 + int(item_h*0.68)), px=22, color=label_color)

            self.hitboxes.append((name, (x1, y1, x2, y2)))
            y += item_h + self.gap

        put_text(frame, "Q/ESC: sair", (self.pad, h-20), px=18, color=(150,150,150))
        return panel_w

ui = SidebarUI()

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        ui.toggle_at(x, y)

# =========================
# MediaPipe PoseLandmarker
# =========================
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
landmarker = vision.PoseLandmarker.create_from_options(options)

# =========================
# Camera
# =========================
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Não consegui abrir a webcam. Tenta CAM_INDEX=1 ou 2.")

# confirma resolução real
print("Camera resolution:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

WIN = "Pose + UI (TTF)"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, 1600, 900)  # janela maior melhora muito o aspecto
cv2.setMouseCallback(WIN, on_mouse)

start = time.time()

# =========================
# Loop
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    timestamp_ms = int((time.time() - start) * 1000)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    h, w = frame.shape[:2]
    panel_w = ui.draw(frame)  # desenha UI com TTF

    if result.pose_landmarks and len(result.pose_landmarks) > 0:
        lms = result.pose_landmarks[0]

        for name, (aN, bN, cN), anchorN in ANGLE_DEFS:
            if not ui.selected[name]:
                continue

            a = (lms[L[aN]].x, lms[L[aN]].y)
            b = (lms[L[bN]].x, lms[L[bN]].y)
            c = (lms[L[cN]].x, lms[L[cN]].y)
            ang = calculate_angle(a, b, c)

            anchor = lms[L[anchorN]]
            px = int(anchor.x * w)
            py = int(anchor.y * h)

            # não deixar texto em cima do painel
            if px < panel_w + 12:
                px = panel_w + 12

            label = f"{name}: {ang:.1f}°"

            # badge arredondado
            # (medida aproximada do texto: usamos um retângulo "generoso")
            badge_h = 34
            badge_w = min(520, max(240, 12 * len(label)))
            bx1, by1 = px - 10, py - badge_h - 10
            bx2, by2 = bx1 + badge_w, py + 8

            # sombra
            rounded_rect(frame, bx1+2, by1+2, bx2+2, by2+2, r=14, color=(0,0,0), thickness=-1)
            # fundo
            rounded_rect(frame, bx1, by1, bx2, by2, r=14, color=(20,20,26), thickness=-1)
            # borda azul
            rounded_rect(frame, bx1, by1, bx2, by2, r=14, color=(110,170,255), thickness=2)

            put_text(frame, label, (bx1+14, by2-10), px=20, color=(245,245,245))

    cv2.imshow(WIN, frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()

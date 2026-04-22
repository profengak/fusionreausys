import pandas as pd
import numpy as np
import sys
import os

# ===============================
# USO POR ARGUMENTO
# ===============================

if len(sys.argv) < 2:
    print("Usage: python analyze_temporal_performance.py <path_to_file>")
    sys.exit(1)

FILE_PATH = sys.argv[1]

if not os.path.exists(FILE_PATH):
    print(f"ERROR: File not found -> {FILE_PATH}")
    sys.exit(1)

print("\nLoading file:", FILE_PATH)

# ===============================
# LEITURA AUTOMÁTICA
# ===============================

try:
    df = pd.read_csv(FILE_PATH, sep=None, engine="python")
except Exception as e:
    print("Error reading file:", e)
    sys.exit(1)

# Remove linhas completamente vazias
df = df.dropna(how="all")

# ===============================
# CHECAGEM DE COLUNA t
# ===============================

if "t" not in df.columns:
    print("Columns detected:", df.columns.tolist())
    print("ERROR: Column 't' not found.")
    sys.exit(1)

# Converter timestamp para float
df["t"] = pd.to_numeric(df["t"], errors="coerce")
df = df.dropna(subset=["t"])

df = df.sort_values("t")

timestamps = df["t"].values

if len(timestamps) < 10:
    print("Not enough samples.")
    sys.exit(1)

duration = timestamps[-1] - timestamps[0]

print(f"\nTotal duration: {duration:.2f} seconds")
print(f"Total samples: {len(timestamps)}")

# ===============================
# FUNÇÃO DE FREQUÊNCIA
# ===============================

def compute_frequency(timestamps, label):
    dt = np.diff(timestamps)
    dt = dt[dt > 0]

    mean_dt = np.mean(dt)
    std_dt = np.std(dt)

    mean_freq = 1.0 / mean_dt
    std_freq = std_dt / (mean_dt**2)

    print(f"\n===== {label} =====")
    print(f"Mean frequency: {mean_freq:.2f} Hz")
    print(f"Std frequency:  {std_freq:.2f} Hz")
    print(f"Min frequency:  {1/np.max(dt):.2f} Hz")
    print(f"Max frequency:  {1/np.min(dt):.2f} Hz")

    return mean_freq


# ===============================
# IMU RATE
# ===============================

imu_freq = compute_frequency(timestamps, "IMU Effective Rate")

# ===============================
# CAMERA FPS (se existir vision_state)
# ===============================

if "vision_state" in df.columns:
    vision_ok = df[df["vision_state"] == "OK"]

    if len(vision_ok) > 10:
        vision_timestamps = vision_ok["t"].values
        compute_frequency(vision_timestamps, "Camera Effective FPS (Vision OK)")
    else:
        print("\nNot enough valid vision samples.")
else:
    print("\nColumn 'vision_state' not found — skipping FPS calculation.")

# ===============================
# ESTIMATIVA DE PACKET LOSS
# ===============================

CONFIGURED_IMU_RATE = 100.0  # Ajuste se necessário

expected_samples = duration * CONFIGURED_IMU_RATE
pdr = len(df) / expected_samples
loss = 1 - pdr

print("\n===== ESP-NOW ESTIMATION =====")
print(f"Configured rate: {CONFIGURED_IMU_RATE:.1f} Hz")
print(f"Expected samples: {expected_samples:.0f}")
print(f"Received samples: {len(df)}")
print(f"Packet delivery ratio: {pdr*100:.2f} %")
print(f"Estimated packet loss: {loss*100:.2f} %")
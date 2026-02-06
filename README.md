REAUSYS Fusion
Reliability-Aware Multimodal Fusion for Human Motion Measurement Using Wearable Inertial Sensors and Vision-Based Pose Estimation
Overview
REAUSYS Fusion is a modular and reliability-aware human motion measurement system designed for motor rehabilitation, movement analysis, and experimental research. The system integrates fully wireless wearable IMUs with markerless RGB camera-based pose estimation, enabling flexible acquisition under different instrumentation and environmental constraints.
The platform supports IMU-only, vision-only, and multimodal fusion configurations, allowing deployment in clinical, laboratory, and home-based rehabilitation scenarios. Sensor fusion is performed using confidence-aware strategies that adapt online to signal quality, occlusions, drift, and environmental disturbances.
Key Features
📡 Wireless wearable IMU network
Multiple IMU nodes based on ESP32
Low-latency streaming using ESP-NOW
Battery-powered, lightweight wearable design
🎥 Markerless vision-based motion capture
Monocular RGB camera
Real-time pose estimation using MediaPipe
Drift-free joint angle estimation
🔀 Reliability-aware multimodal fusion
Confidence-gated complementary fusion
Bias-aware 1D Error-State Kalman Filter (ESKF)
Online adaptation to sensor reliability indicators
📊 Real-time visualization and logging
Time-series plots of joint angles
Comparison between IMU, vision, and fused signals
CSV export of synchronized data streams
⚙️ Configurable signal processing
Butterworth low-pass filtering
Moving average filtering
Enable/disable filters via GUI checkboxes
System Architecture
The system is composed of three main layers:
Sensing Layer
Wearable IMUs (accelerometer, gyroscope, magnetometer)
RGB camera for vision-based pose estimation
Processing Layer
Joint angle estimation (IMU-based and vision-based)
Reliability estimation and confidence scoring
Multimodal fusion using complementary weighting and ESKF
Interface Layer
Python-based graphical interface (PyQt)
Real-time monitoring and visualization
Data recording and experiment configuration
Acquisition Modalities
REAUSYS Fusion supports the following acquisition modes:
IMU-only: High-rate, low-latency measurements, subject to drift and magnetic disturbances
Vision-only: Drift-free estimation without body-worn sensors, sensitive to occlusions and lighting
Multimodal fusion: Combines complementary strengths of both modalities for improved robustness
Technologies Used
Programming Language: Python
GUI: PyQt6, PyQtGraph
Vision: OpenCV, MediaPipe
Signal Processing: NumPy, SciPy
Embedded Hardware: ESP32, MPU-9250/MPU-9265 IMUs
Wireless Communication: ESP-NOW
Installation
Clone the repository:
git clone https://github.com/your-username/reausys-fusion.git
cd reausys-fusion
Create and activate a virtual environment (recommended):
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
Install dependencies:
pip install -r requirements.txt
Usage
Run the main application:
python main.py
From the graphical interface, you can:
Select joints and acquisition modality
Enable or disable filters and fusion strategies
Visualize joint angles in real time
Record synchronized IMU and vision data
Experimental Scope
This system is intended for engineering validation, research, and prototyping. It is not designed nor certified as a medical device. Current evaluations focus on signal consistency, robustness, and multimodal behavior rather than clinical efficacy.
Publications
If you use this project in academic work, please cite:
Reliability-Aware Multimodal Fusion for Human Motion Measurement Using Wearable Inertial Sensors and Vision-Based Pose Estimation.
(Preprint / publication details to be added.)
License
This project is released under the MIT License. See the LICENSE file for details.
Acknowledgments
Developed as part of ongoing research in rehabilitation engineering, wearable sensing, and human motion analysis.

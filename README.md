# SMART PPE Monitoring and Sanitizing Booth

An edge-AI computer vision and embedded hardware control system that verifies personal protective equipment (PPE) compliance before granting entry and activating automated sanitization.

## Overview
Built for a Raspberry Pi and ESP32 booth setup, the system uses pose estimation to trigger an inspection countdown, runs object detection to verify required PPE items, logs inspection results to a local SQLite database, and communicates over serial with an ESP32 microcontroller to drive relays and read sensor telemetry.

## Key Features
- **Pose-Triggered Scan & PPE Detection:** Uses `yolov8n-pose.pt` to detect raised hands/arms to start a countdown, then runs `my_model.pt` (YOLOv8) across camera feeds to check for **Facemask**, **Gloves (2 pcs)**, **Hairnet**, **Lab Coat**, and **Shoe Cover**.
- **ESP32 Serial Control & Telemetry:** Connects over `/dev/ttyUSB0` (115200 baud) with auto-reconnect and offline tolerance to toggle relays (solenoid lock with timed auto-lock, ultrasonic mist sprayers, indicator LEDs, blower, and water pump) and fetch UART water-level sensor readings.
- **Kiosk & Admin Views:** Fullscreen OpenCV interface featuring a user inspection view, PIN and security-question admin login, telemetry charts, inspection logs, manual relay controls, and PDF report exports (`Daily`, `Weekly`, `Monthly`).
- **Local Database & Audio Cues:** Persists inspection records and report exports via `database.py` (SQLite) and plays pass/fail sound effects through ALSA (`pygame`).

## Project Structure
- `main.py` — Main application loop, camera capture threads, YOLO inference, OpenCV UI views, serial manager, and PDF report exporter.
- `database.py` — SQLite database initialization, inspection logging, and export recording.
- `requirements.txt` — Python package dependencies.
- `start_booth.sh` — Startup launch script for the booth application.
- `kiosk.desktop` — Desktop/kiosk launch entry for autostart or quick launching.
- `my_model.pt` — Custom trained YOLOv8 model weights for PPE detection.
- `yolov8n-pose.pt` — YOLOv8 pose estimation model weights for scan trigger detection.
- `Buzzer/` — Audio files for pass and fail notifications.
- `icons/` — PNG icons used in the kiosk UI checklist and status banners.

## Installation & Setup
1. Create and activate a Python virtual environment, then install dependencies:
   ```bash
   python3 -m venv env
   source env/bin/activate
   pip install -r requirements.txt

# DeltaCam - Real-Time Multi-Camera Human Detection with Desktop Audio Alert

DeltaCam is a 100% offline, local real-time human detection and monitoring system designed for IP / RTSP security cameras.

Powered by **YOLOv8** and accelerated by local GPU/CPU compute, it monitors live feeds, displays a multi-camera grid, and triggers a continuous desktop sound alert whenever a person is in frame.

---

## Features

- **100% Local & Private**: No cloud APIs, no external data transmission, and no snapshots saved to disk. Cameras are only used to pull the video stream.
- **Continuous Desktop Audio Alert**: Native Windows sound alert (`winsound.Beep`) beeps rhythmically while any human is in the frame, and stops immediately once clear.
- **Multi-Camera Grid View**:
  - Single camera view (1024x576)
  - Dual camera split (`1x2`)
  - Quad camera grid (`2x2`)
  - Multi-stream grid (up to 8 cameras)
- **Active Tile Highlighting**: Flashing RED visual border and badge on the exact camera tile detecting a person.
- **GPU Accelerated**: Optimized with PyTorch & CUDA for high FPS batched inference on NVIDIA RTX graphics cards.
- **Zero-Latency Ingestion**: Threaded RTSP frame grabber prevents buffer lag.

---

## Quick Start

### 1. Configure Cameras
Copy `cameras.example.m3u` to `cameras.m3u`:
```bash
cp cameras.example.m3u cameras.m3u
```
Edit `cameras.m3u` with your RTSP camera links:
```text
#EXTM3U

#EXTINF:-1,Front Gate
rtsp://username:password@192.168.1.100:554/Streaming/Channels/101

#EXTINF:-1,Backyard
rtsp://username:password@192.168.1.100:554/Streaming/Channels/201
```

> **Security Note**: `cameras.m3u` is ignored in `.gitignore` to prevent leaking your camera passwords.

### 2. Install Dependencies
Set up a local virtual environment:
```bash
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 3. Run the System

#### Option A: Double-Click
Double-click `run_detector.bat`.

#### Option B: Terminal
```powershell
# Interactive camera selection:
.\.venv\Scripts\python detector.py

# Monitor 2 cameras side-by-side:
.\.venv\Scripts\python detector.py --cams 1,2

# Monitor 4 cameras in a 2x2 grid:
.\.venv\Scripts\python detector.py --cams 1,2,3,4

# Monitor all cameras in full grid:
.\.venv\Scripts\python detector.py --cams all

# Low-bandwidth sub-stream mode:
.\.venv\Scripts\python detector.py --cams all --substream
```

---

## Keyboard Controls

| Key | Action |
|---|---|
| **M** | Mute / Unmute the desktop beep alert |
| **Q** or **ESC** | Exit and stop all stream threads |


"""
DeltaCam - Multi-Camera Real-Time Human Detection with Desktop Audio Alert
100% Local, Offline RTSP Human Detection using YOLOv8, Multi-Cam Grid View, and Windows Sound.
"""

import sys
import os
import time
import re
import threading
import argparse
import numpy as np

# Keep Ultralytics cache and config 100% local inside project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["YOLO_CONFIG_DIR"] = os.path.join(BASE_DIR, ".yolo_cache")

import cv2
import winsound
from ultralytics import YOLO
import torch


class SoundAlertManager:
    """
    Background worker that continuously beeps while a person is in ANY active camera frame,
    and goes silent immediately when all monitored frames are clear.
    """
    def __init__(self, frequency=1500, beep_ms=200, interval_s=0.1):
        self.frequency = frequency
        self.beep_ms = beep_ms
        self.interval_s = interval_s
        self.is_alerting = False
        self.muted = False
        self.running = True
        self.last_detection_time = 0
        self.cooldown_grace_s = 0.6  # Smooth out brief 1-frame flickering
        self.active_alert_sources = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def trigger(self, alert_cams=None):
        """Called whenever a person is detected in any camera frame."""
        self.last_detection_time = time.time()
        self.is_alerting = True
        if alert_cams:
            self.active_alert_sources = alert_cams

    def _run(self):
        while self.running:
            now = time.time()
            if now - self.last_detection_time > self.cooldown_grace_s:
                self.is_alerting = False
                self.active_alert_sources = []

            if self.is_alerting and not self.muted:
                try:
                    winsound.Beep(self.frequency, self.beep_ms)
                    time.sleep(self.interval_s)
                except Exception:
                    time.sleep(0.1)
            else:
                time.sleep(0.05)

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted

    def stop(self):
        self.running = False


class ThreadedRTSPReader:
    """
    Threaded RTSP reader that drops intermediate buffered frames
    to ensure near-zero latency real-time streaming.
    """
    def __init__(self, rtsp_url, name="Camera"):
        self.rtsp_url = rtsp_url
        self.name = name
        self.cap = None
        self.latest_frame = None
        self.is_connected = False
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def _read_loop(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|buffer_size;1024000"

        while self.running:
            if self.cap is None or not self.cap.isOpened():
                print(f"[{self.name}] Connecting to RTSP stream...")
                self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                if not self.cap.isOpened():
                    print(f"[{self.name}] Connection failed. Retrying in 2 seconds...")
                    time.sleep(2)
                    continue
                print(f"[{self.name}] Connected successfully!")

            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.is_connected = False
                print(f"[{self.name}] Stream lost. Reconnecting...")
                if self.cap:
                    self.cap.release()
                time.sleep(1)
                continue

            with self.lock:
                self.latest_frame = frame
                self.is_connected = True

        if self.cap:
            self.cap.release()

    def get_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def stop(self):
        self.running = False


def load_cameras_from_m3u(file_path):
    """Parse cameras.m3u to extract names and RTSP URLs."""
    cameras = []
    if not os.path.exists(file_path):
        return cameras

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]

    current_name = None
    for line in lines:
        if line.startswith("#EXTINF"):
            parts = line.split(",", 1)
            current_name = parts[1].strip() if len(parts) > 1 else f"Camera {len(cameras)+1}"
        elif line.startswith("rtsp://"):
            cameras.append({
                "index": len(cameras) + 1,
                "name": current_name or f"Camera {len(cameras)+1}",
                "url": line
            })
            current_name = None
    return cameras


def mask_rtsp_url(url):
    """Mask password in RTSP URL to prevent credential leakage in console or screenshots."""
    return re.sub(r'(rtsp://[^:]+:)[^@]+(@)', r'\g<1>***\2', url)


def select_cameras_interactively(cameras):
    """Prompt user to select single or multiple cameras for grid view."""
    print("\n" + "=" * 65)
    print("             DeltaCam - Camera Selection Menu")
    print("=" * 65)
    for cam in cameras:
        masked_url = mask_rtsp_url(cam['url'])
        print(f"  [{cam['index']}] {cam['name']:<18} ({masked_url})")
    print("-" * 65)
    print("  Presets / Options:")
    print("    • Single camera   : Type camera number (e.g. 1)")
    print("    • Dual grid (1x2) : Type two numbers (e.g. 1,2)")
    print("    • Quad grid (2x2) : Type four numbers (e.g. 1,2,3,4)")
    print("    • First 4 cameras : Type '4' or 'quad'")
    print("    • All cameras     : Type 'A' or 'all'")
    print("=" * 65)

    while True:
        choice = input("\nEnter camera selection (e.g. 1,2 or 1,2,3,4): ").strip()
        if not choice:
            continue

        if choice.lower() in ['a', 'all']:
            return cameras
        if choice.lower() in ['4', 'quad']:
            return cameras[:4]

        # Parse comma-separated or space-separated numbers
        raw_indices = re.split(r'[,;\s]+', choice)
        valid_indices = []
        for item in raw_indices:
            if item.isdigit():
                idx = int(item)
                if 1 <= idx <= len(cameras) and idx not in valid_indices:
                    valid_indices.append(idx)

        if valid_indices:
            selected = [c for c in cameras if c['index'] in valid_indices]
            return selected

        print("Invalid selection. Please enter valid numbers (e.g. '1', '1,2', or '1,2,3,4').")


def build_camera_grid(tiles, grid_cols=2, tile_size=(640, 360)):
    """Combine multiple camera tiles into a clean grid."""
    tw, th = tile_size
    n = len(tiles)
    if n == 1:
        return tiles[0]

    grid_rows = (n + grid_cols - 1) // grid_cols

    # Resize all tiles to exact target tile_size
    resized_tiles = []
    for t in tiles:
        if t.shape[1] != tw or t.shape[0] != th:
            resized_tiles.append(cv2.resize(t, (tw, th)))
        else:
            resized_tiles.append(t)

    # Pad remaining slots if any
    total_slots = grid_rows * grid_cols
    while len(resized_tiles) < total_slots:
        blank = np.zeros((th, tw, 3), dtype=np.uint8)
        cv2.putText(blank, "STANDBY", (tw // 3, th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 70, 70), 2)
        resized_tiles.append(blank)

    # Combine into rows and stack
    row_images = []
    for r in range(grid_rows):
        row = np.hstack(resized_tiles[r * grid_cols : (r + 1) * grid_cols])
        row_images.append(row)

    return np.vstack(row_images)


def main():
    parser = argparse.ArgumentParser(description="DeltaCam Multi-Camera Real-Time Human Detection & Alert")
    parser.add_argument("--cam", type=str, default=None, help="Camera index or list (e.g. '1' or '1,2' or '1,2,3,4' or 'all')")
    parser.add_argument("--cams", type=str, default=None, help="Alias for --cam")
    parser.add_argument("--conf", type=float, default=0.45, help="Detection confidence threshold (default: 0.45)")
    parser.add_argument("--substream", action="store_true", help="Switch to sub-stream (e.g. 101 -> 102) for higher FPS and lower CPU/GPU usage")
    parser.add_argument("--mute", action="store_true", help="Start with audio alert muted")
    parser.add_argument("--device", type=str, default="", help="Inference device: '0' for CUDA GPU, 'cpu' for CPU (default: auto)")
    args = parser.parse_args()

    # Locate cameras.m3u
    m3u_path = os.path.join(BASE_DIR, "cameras.m3u")
    cameras = load_cameras_from_m3u(m3u_path)

    if not cameras:
        example_path = os.path.join(BASE_DIR, "cameras.example.m3u")
        print(f"\n[Error] No cameras found in: {m3u_path}")
        if os.path.exists(example_path):
            print("  Please copy 'cameras.example.m3u' to 'cameras.m3u' and add your RTSP stream URLs.")
        sys.exit(1)

    # Camera selection
    cam_arg = args.cams or args.cam
    if cam_arg is not None:
        if cam_arg.lower() in ['all', 'a']:
            selected_cameras = cameras
        else:
            indices = [int(x.strip()) for x in re.split(r'[,;\s]+', cam_arg) if x.strip().isdigit()]
            selected_cameras = [c for c in cameras if c['index'] in indices]
            if not selected_cameras:
                print(f"Error: Invalid camera selection '{cam_arg}'.")
                sys.exit(1)
    else:
        selected_cameras = select_cameras_interactively(cameras)

    num_cams = len(selected_cameras)

    # Determine Grid Dimensions
    if num_cams == 1:
        grid_cols = 1
        tile_size = (1024, 576)
    elif num_cams == 2:
        grid_cols = 2
        tile_size = (640, 360)
    elif num_cams <= 4:
        grid_cols = 2
        tile_size = (640, 360)
    elif num_cams <= 6:
        grid_cols = 3
        tile_size = (512, 288)
    else:
        grid_cols = 4
        tile_size = (480, 270)

    # Determine Compute Device
    if args.device:
        device = args.device
    else:
        device = 0 if torch.cuda.is_available() else 'cpu'

    device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"

    print("\n" + "=" * 65)
    print(" DeltaCam Multi-Camera Real-Time Human Detection")
    print("=" * 65)
    print(f"  Active Cameras   : {num_cams} selected")
    for sc in selected_cameras:
        print(f"    • [{sc['index']}] {sc['name']}")
    print(f"  Grid Layout      : {grid_cols} columns x {(num_cams + grid_cols - 1)//grid_cols} rows (Tile: {tile_size[0]}x{tile_size[1]})")
    print(f"  Compute Device   : {device_name} (device={device})")
    print(f"  Confidence Level : {args.conf * 100:.0f}%")
    print(f"  Audio Alert      : {'MUTED' if args.mute else 'ACTIVE (Beeps while human in ANY frame)'}")
    print("  Controls         :")
    print("    [Q] or [ESC]   : Quit")
    print("    [M]            : Toggle Audio Mute / Unmute")
    print("=" * 65 + "\n")

    # Initialize Audio Alert Manager
    alert_mgr = SoundAlertManager()
    if args.mute:
        alert_mgr.toggle_mute()

    # Load YOLO Model
    print("[AI Engine] Loading YOLOv8 human detection model...")
    model_path = os.path.join(BASE_DIR, "yolov8n.pt")
    model = YOLO(model_path if os.path.exists(model_path) else "yolov8n.pt")
    print("[AI Engine] Model loaded successfully.")

    # Initialize RTSP Readers
    print(f"[Stream] Starting {num_cams} camera streams in background threads...")
    readers = []
    for cam in selected_cameras:
        url = cam["url"]
        if args.substream:
            url = re.sub(r'(/Channels/\d+)01', r'\g<1>02', url)
        r = ThreadedRTSPReader(url, name=cam["name"])
        readers.append((cam, r))

    window_name = f"DeltaCam Multi-Stream Grid ({num_cams} Cameras)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Initial window sizing
    tw, th = tile_size
    grid_rows = (num_cams + grid_cols - 1) // grid_cols
    cv2.resizeWindow(window_name, tw * grid_cols, th * grid_rows + 55)

    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            # 1. Grab frames from all cameras
            current_frames = []
            valid_cam_indices = []
            cam_tiles = []

            for i, (cam_info, reader) in enumerate(readers):
                ret, frame = reader.get_frame()
                if ret and frame is not None:
                    # Resize tile
                    t_frame = cv2.resize(frame, tile_size)
                    current_frames.append(t_frame)
                    valid_cam_indices.append(i)
                else:
                    # Placeholder while connecting
                    blank = np.zeros((tile_size[1], tile_size[0], 3), dtype=np.uint8)
                    cv2.putText(blank, f"Connecting to {cam_info['name']}...", (20, tile_size[1]//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
                    cam_tiles.append((cam_info, blank, 0))

            # 2. Run batched YOLO inference on all valid frames simultaneously on GPU
            detection_results = {}
            if current_frames:
                results = model.predict(
                    source=current_frames,
                    device=device,
                    classes=[0],       # 0 = person
                    conf=args.conf,
                    verbose=False
                )
                for idx, res in zip(valid_cam_indices, results):
                    detection_results[idx] = res

            # 3. Annotate each tile
            any_human_detected = False
            alerting_cams = []

            v_count = 0
            for i, (cam_info, reader) in enumerate(readers):
                if i in detection_results:
                    tile = current_frames[v_count]
                    v_count += 1
                    res = detection_results[i]
                    boxes = res.boxes
                    num_persons = len(boxes)

                    if num_persons > 0:
                        any_human_detected = True
                        alerting_cams.append(cam_info['name'])

                    # Draw bounding boxes
                    for box in boxes:
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        conf_val = float(box.conf[0].cpu().numpy())
                        x1, y1, x2, y2 = xyxy

                        # Red bounding box around human
                        cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        label = f"HUMAN {conf_val*100:.0f}%"
                        (bw, bh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(tile, (x1, max(0, y1 - 20)), (x1 + bw + 6, y1), (0, 0, 255), -1)
                        cv2.putText(tile, label, (x1 + 3, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    # Draw camera tile border & status badge
                    tw, th = tile_size
                    if num_persons > 0:
                        # Flashing red border around alerting camera
                        blink = int(time.time() * 5) % 2 == 0
                        border_color = (0, 0, 255) if blink else (0, 0, 160)
                        cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), border_color, 4)

                        badge_text = f"{cam_info['name']} | ALERT: {num_persons} HUMAN"
                        badge_bg = (0, 0, 220)
                        badge_fg = (255, 255, 255)
                    else:
                        badge_text = f"{cam_info['name']} | OK"
                        badge_bg = (40, 120, 40)
                        badge_fg = (220, 255, 220)

                    # Top badge on tile
                    (bw, bh), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                    cv2.rectangle(tile, (5, 5), (bw + 15, bh + 14), badge_bg, -1)
                    cv2.putText(tile, badge_text, (10, bh + 9),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, badge_fg, 1)

                    cam_tiles.append((cam_info, tile, num_persons))

            # 4. Sound Alert Trigger (Global across all cameras)
            if any_human_detected:
                alert_mgr.trigger(alerting_cams)

            # 5. Build Grid
            ordered_tiles = [tile for (_, tile, _) in sorted(cam_tiles, key=lambda x: selected_cameras.index(x[0]))]
            grid_img = build_camera_grid(ordered_tiles, grid_cols=grid_cols, tile_size=tile_size)

            # 6. Global Top Banner
            grid_w = grid_img.shape[1]
            banner_height = 55
            banner = np.zeros((banner_height, grid_w, 3), dtype=np.uint8)

            if alert_mgr.is_alerting:
                blink = int(time.time() * 4) % 2 == 0
                banner_color = (0, 0, 220) if blink else (0, 0, 140)
                banner[:] = banner_color
                sources_str = ", ".join(alert_mgr.active_alert_sources) if alert_mgr.active_alert_sources else "Active"
                status_text = f"ALERT: HUMAN DETECTED IN [{sources_str}]"
                status_color = (255, 255, 255)
            else:
                banner[:] = (30, 110, 30)
                status_text = f"ALL CLEAR - {num_cams} CAMERA(S) MONITORED"
                status_color = (220, 255, 220)

            # FPS calculation
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 0.001))
            prev_time = now

            cv2.putText(banner, status_text, (15, 36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, status_color, 2)

            mute_str = "[MUTED (M)]" if alert_mgr.muted else "[SOUND ON (M)]"
            info_str = f"{fps:.1f} FPS | {mute_str} | [Q] Quit"
            (iw, ih), _ = cv2.getTextSize(info_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(banner, info_str, (grid_w - iw - 15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            # Combine banner + grid
            composite = np.vstack([banner, grid_img])
            cv2.imshow(window_name, composite)

            # Keyboard Input
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), 27]:
                print("\n[Exiting] User requested stop.")
                break
            elif key in [ord('m'), ord('M')]:
                is_muted = alert_mgr.toggle_mute()
                print(f"[Sound Alert] {'MUTED' if is_muted else 'UNMUTED'}")

    except KeyboardInterrupt:
        print("\n[Interrupted] Stopping...")
    finally:
        print("[Cleanup] Stopping all stream readers and alert buzzer...")
        for _, r in readers:
            r.stop()
        alert_mgr.stop()
        cv2.destroyAllWindows()
        print("[Done] Exited cleanly.")


if __name__ == "__main__":
    main()

"""
NarutoCam — PyQt6 Desktop Application
======================================
Standalone native Windows app that replaces the Flask web UI.
Imports VFX and utility functions from the existing codebase.

Threading model:
  - CameraWorker (QThread): webcam → MediaPipe → sign match → VFX → vcam → emit signal
  - MainWindow (UI thread): receives frames via Qt signal, displays in QLabel
"""

import sys
import os
import cv2
import csv
import time
import threading
import numpy as np
import mediapipe as mp
from collections import defaultdict
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont, QIcon
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QVBoxLayout, QHBoxLayout, QCheckBox, QPushButton,
    QFrame, QSizePolicy
)


# ---------------------------------------------------------------------------
# Resource path helper (works in dev mode AND PyInstaller frozen mode)
# ---------------------------------------------------------------------------
def resource_path(relative_path):
    """Resolve a path for both development and PyInstaller --onedir builds."""
    if getattr(sys, '_MEIPASS', None):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath(os.path.dirname(__file__)), relative_path)


# ---------------------------------------------------------------------------
# Constants — mirrored from app.py
# ---------------------------------------------------------------------------
HAND_MODEL = resource_path('models/hand_landmarker.task')
FACE_MODEL = resource_path('models/face_landmarker.task')
CSV_PATH = resource_path('hand_data.csv')

VCAM_WIDTH, VCAM_HEIGHT, VCAM_FPS = 1920, 1080, 30

JUTSU_RECIPES = {
    "FIREBALL": ["Serpent", "Horse"],
    "CHIDORI": ["Ox", "Hare", "Monkey"],
    "RASENGAN": ["Tiger"],
    "AMATERASU": ["Ram"],
    "WOOD_RELEASE": ["Dog"],
    "ICE_SHARDS": ["Dragon"],
}
ENABLED_JUTSUS = {name: True for name in JUTSU_RECIPES}

# Try importing pyvirtualcam
try:
    import pyvirtualcam
    VCAM_AVAILABLE = True
except ImportError:
    VCAM_AVAILABLE = False

# Import VFX and utils from existing codebase (these files are NOT modified)
from vfx import (
    draw_fireball, draw_chidori, draw_rasengan,
    draw_amaterasu, draw_wood_release, draw_ice_shards
)
from utils import normalize_landmarks, sort_hands_by_x
from recognizer import recognizer


# ---------------------------------------------------------------------------
# Centroid sign loader — ported from app.py get_trained_data()
# ---------------------------------------------------------------------------
def get_trained_data():
    """Loads CSV coordinate data and calculates the mean centroid vector for each sign."""
    data_by_sign = defaultdict(list)
    if not os.path.exists(CSV_PATH):
        print(f"[NarutoCam] CSV file not found at {CSV_PATH}")
        return []

    try:
        with open(CSV_PATH, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) > 40:
                    try:
                        raw_coords = list(map(float, row[1:]))
                        norm_coords = normalize_landmarks(raw_coords)
                        if norm_coords:
                            data_by_sign[row[0]].append(norm_coords)
                    except ValueError:
                        continue
    except Exception as e:
        print(f"[NarutoCam] Error reading {CSV_PATH}: {e}")
        return []

    centroids = []
    for sign_name, coords_list in data_by_sign.items():
        if coords_list:
            mean_coords = np.mean(coords_list, axis=0).tolist()
            centroids.append({'name': sign_name, 'coords': mean_coords})
    return centroids


# ---------------------------------------------------------------------------
# JUTSU emoji/icon map for pretty display
# ---------------------------------------------------------------------------
JUTSU_DISPLAY = {
    "FIREBALL":     ("🔥", "FIREBALL JUTSU",   "#FF6B35"),
    "CHIDORI":      ("⚡", "CHIDORI",           "#00D4FF"),
    "RASENGAN":     ("🌀", "RASENGAN",          "#4FC3F7"),
    "AMATERASU":    ("🖤", "AMATERASU",         "#9C27B0"),
    "WOOD_RELEASE": ("🌿", "WOOD RELEASE",      "#4CAF50"),
    "ICE_SHARDS":   ("❄️", "ICE SHARDS",        "#80DEEA"),
}


# ---------------------------------------------------------------------------
# CameraWorker — QThread that runs the full camera/AI/VFX pipeline
# ---------------------------------------------------------------------------
class CameraWorker(QThread):
    """
    Background thread that captures webcam frames, runs MediaPipe detection,
    matches hand signs, triggers VFX, and pushes to virtual camera.

    Ported directly from app.py camera_thread() (lines 193-337).
    """

    # Signals emitted to the UI thread
    frame_ready = pyqtSignal(np.ndarray)          # composited BGR frame
    status_updated = pyqtSignal(str, list, str, int)  # sign, combo, jutsu, timer

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = True
        self.vfx_enabled = True
        self.vcam_enabled = VCAM_AVAILABLE

        # Shared state (protected by state_lock)
        self.state_lock = threading.Lock()
        self.current_sequence = []
        self.last_sign_time = time.time()
        self.active_jutsu = None
        self.jutsu_timer = 0
        self.last_detected_sign = None

    def stop(self):
        """Signal the worker to stop cleanly."""
        self._running = False

    def run(self):
        """Main camera loop — direct port of app.py camera_thread()."""

        # --- MediaPipe setup (same options as app.py lines 197-206) ---
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.8
        )
        face_options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=FACE_MODEL),
            running_mode=vision.RunningMode.VIDEO
        )

        with vision.HandLandmarker.create_from_options(hand_options) as hand_detector, \
             vision.FaceLandmarker.create_from_options(face_options) as face_detector:

            # --- Virtual camera setup (same pattern as app.py lines 211-217) ---
            vcam = None
            if VCAM_AVAILABLE and self.vcam_enabled:
                try:
                    vcam = pyvirtualcam.Camera(
                        width=VCAM_WIDTH, height=VCAM_HEIGHT, fps=VCAM_FPS,
                        fmt=pyvirtualcam.PixelFormat.BGR
                    )
                    print(f"[NarutoCam] Virtual camera started: {vcam.device}")
                except Exception as e:
                    print(f"[NarutoCam] Virtual camera init failed: {e}")
                    vcam = None

            # --- Webcam capture ---
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("[NarutoCam] ERROR: Could not open webcam")
                return

            trained_signs = get_trained_data()
            print(f"[NarutoCam] Loaded {len(trained_signs)} sign centroids")
            current_sign_display = "None"
            last_time = time.time()

            # ============================================================
            # MAIN LOOP — ported from app.py lines 224-336
            # ============================================================
            while self._running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Resize and mirror (app.py line 235)
                frame = cv2.flip(cv2.resize(frame, (VCAM_WIDTH, VCAM_HEIGHT)), 1)
                h, w = frame.shape[:2]
                ts = int(time.time() * 1000)

                # Convert for MediaPipe (app.py line 238)
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                # Detect hands and face (app.py lines 240-241)
                hand_result = hand_detector.detect_for_video(mp_img, ts)
                face_result = face_detector.detect_for_video(mp_img, ts)

                # --- Face landmark extraction (app.py lines 243-252) ---
                m_pos, l_eye, r_eye, f_center, p_pos = None, None, None, None, None
                d_radius = 100

                if face_result.face_landmarks:
                    f = face_result.face_landmarks[0]
                    m_pos = (int(f[13].x * w), int(f[13].y * h))
                    l_eye = (int(f[33].x * w), int(f[33].y * h))
                    r_eye = (int(f[263].x * w), int(f[263].y * h))
                    f_center = (int(f[1].x * w), int(f[1].y * h))
                    d_radius = int(abs(f[454].x - f[234].x) * w * 0.7)

                # --- Hand landmark extraction + sign matching (app.py lines 254-298) ---
                if hand_result.hand_landmarks:
                    sorted_hands = sort_hands_by_x(hand_result.hand_landmarks)
                    p_pos = (int(sorted_hands[0][9].x * w), int(sorted_hands[0][9].y * h))

                    if len(sorted_hands) == 2:
                        raw = []
                        for hnd in sorted_hands:
                            for lm in hnd:
                                raw.extend([lm.x, lm.y])
                        norm = normalize_landmarks(raw)

                        if recognizer.is_ready and norm:
                            try:
                                result = recognizer.predict(norm)
                            except ValueError:
                                result = None
                            detected = result.name if result else None
                            current_sign_display = detected if detected else "None"

                            if detected and detected != self.last_detected_sign:
                                with self.state_lock:
                                    self.current_sequence.append(detected)
                                    self.last_detected_sign = detected
                                last_time = time.time()
                        else:
                            current_sign_display = "None"
                    else:
                        current_sign_display = "None"

                # --- 3.0 second combo timeout (app.py lines 300-302) ---
                if time.time() - last_time > 3.0:
                    with self.state_lock:
                        self.current_sequence = []

                # --- Jutsu recipe matching (app.py lines 304-307) ---
                for name, recipe in JUTSU_RECIPES.items():
                    with self.state_lock:
                        if (len(self.current_sequence) >= len(recipe) and
                                self.current_sequence[-len(recipe):] == recipe and
                                ENABLED_JUTSUS.get(name, True)):
                            self.active_jutsu = name
                            self.jutsu_timer = 100
                            self.current_sequence = []

                # --- VFX rendering (app.py lines 309-325) ---
                hand_anchor = p_pos or (w // 2, h // 2)
                face_anchor = f_center or (w // 2, h // 2)

                if self.jutsu_timer > 0 and self.vfx_enabled:
                    if self.active_jutsu == "FIREBALL":
                        frame = draw_fireball(frame, m_pos, d_radius)
                    elif self.active_jutsu == "CHIDORI":
                        frame = draw_chidori(frame, hand_anchor, d_radius)
                    elif self.active_jutsu == "RASENGAN":
                        frame = draw_rasengan(frame, hand_anchor, d_radius)
                    elif self.active_jutsu == "AMATERASU":
                        frame = draw_amaterasu(frame, l_eye, r_eye, d_radius)
                    elif self.active_jutsu == "WOOD_RELEASE":
                        frame = draw_wood_release(frame, hand_anchor, d_radius)
                    elif self.active_jutsu == "ICE_SHARDS":
                        frame = draw_ice_shards(frame, face_anchor, d_radius)
                    with self.state_lock:
                        self.jutsu_timer -= 1

                # --- Dynamic virtual camera creation/destruction ---
                if self.vcam_enabled and vcam is None and VCAM_AVAILABLE:
                    try:
                        vcam = pyvirtualcam.Camera(
                            width=VCAM_WIDTH, height=VCAM_HEIGHT, fps=VCAM_FPS,
                            fmt=pyvirtualcam.PixelFormat.BGR
                        )
                        print(f"[NarutoCam] Virtual camera started: {vcam.device}")
                    except Exception as e:
                        print(f"[NarutoCam] Virtual camera init failed: {e}")
                        vcam = None
                elif not self.vcam_enabled and vcam is not None:
                    try:
                        vcam.close()
                        print("[NarutoCam] Virtual camera stopped.")
                    except Exception:
                        pass
                    vcam = None

                # --- Virtual camera output (app.py lines 327-332) ---
                if self.vcam_enabled and vcam is not None:
                    try:
                        vcam.send(frame.copy())
                        vcam.sleep_until_next_frame()
                    except Exception:
                        pass

                # --- Emit frame + status to UI thread ---
                self.frame_ready.emit(frame)

                with self.state_lock:
                    self.status_updated.emit(
                        current_sign_display,
                        self.current_sequence.copy(),
                        self.active_jutsu if self.jutsu_timer > 0 else None,
                        self.jutsu_timer
                    )

            # Cleanup
            cap.release()
            if vcam is not None:
                try:
                    vcam.close()
                except Exception:
                    pass
            print("[NarutoCam] Camera worker stopped.")


# ---------------------------------------------------------------------------
# Dark Theme Stylesheet
# ---------------------------------------------------------------------------
DARK_STYLESHEET = """
QMainWindow {
    background-color: #0D0D0D;
}

QWidget#centralWidget {
    background-color: #0D0D0D;
}

QLabel#videoLabel {
    background-color: #111111;
    border: 2px solid #1A1A2E;
    border-radius: 8px;
}

QLabel#signLabel {
    color: #F0F0F0;
    font-size: 18px;
    font-weight: bold;
    padding: 6px 14px;
    background-color: #1A1A2E;
    border-radius: 6px;
    min-height: 32px;
}

QLabel#comboLabel {
    color: #FFB347;
    font-size: 16px;
    font-weight: bold;
    padding: 6px 14px;
    background-color: #1A1A2E;
    border-radius: 6px;
    min-height: 32px;
}

QLabel#jutsuLabel {
    color: #00E5FF;
    font-size: 24px;
    font-weight: bold;
    padding: 8px 18px;
    background-color: rgba(0, 229, 255, 30);
    border: 1px solid rgba(0, 229, 255, 80);
    border-radius: 8px;
    min-height: 36px;
}

QLabel#titleLabel {
    color: #FF6B35;
    font-size: 22px;
    font-weight: bold;
    padding: 4px;
}

QCheckBox {
    color: #C0C0C0;
    font-size: 14px;
    spacing: 8px;
    padding: 6px 10px;
}

QCheckBox::indicator {
    width: 20px;
    height: 20px;
    border-radius: 4px;
    border: 2px solid #555;
    background-color: #222;
}

QCheckBox::indicator:checked {
    background-color: #FF6B35;
    border-color: #FF6B35;
}

QCheckBox::indicator:hover {
    border-color: #FF6B35;
}

QFrame#controlBar {
    background-color: #111118;
    border-top: 1px solid #1A1A2E;
    padding: 6px;
    border-radius: 0px;
}

QFrame#statusBar {
    background-color: #0F0F18;
    border-top: 1px solid #1A1A2E;
    padding: 4px 10px;
}
"""


# ---------------------------------------------------------------------------
# MainWindow — PyQt6 UI
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """
    NarutoCam main window.
    Receives composited frames from CameraWorker via Qt signals,
    displays live preview with sign/combo/jutsu status overlays.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("NarutoCam")
        self.setMinimumSize(960, 600)
        self.resize(1280, 780)
        self.setStyleSheet(DARK_STYLESHEET)

        # --- Central widget ---
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 0)
        main_layout.setSpacing(0)

        # --- Header bar ---
        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 6)

        title_label = QLabel("NARUTOCAM")
        title_label.setObjectName("titleLabel")
        header.addWidget(title_label)

        header.addStretch()

        # Jutsu display (large, center-right)
        self.jutsu_label = QLabel("")
        self.jutsu_label.setObjectName("jutsuLabel")
        self.jutsu_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.jutsu_label.setVisible(False)
        header.addWidget(self.jutsu_label)

        header.addStretch()
        main_layout.addLayout(header)

        # --- Video preview ---
        self.video_label = QLabel()
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.video_label.setMinimumSize(640, 360)
        main_layout.addWidget(self.video_label, stretch=1)

        # --- Status bar (sign + combo) ---
        status_frame = QFrame()
        status_frame.setObjectName("statusBar")
        status_layout = QHBoxLayout(status_frame)
        status_layout.setContentsMargins(10, 6, 10, 6)
        status_layout.setSpacing(20)

        self.sign_label = QLabel("🤟  SCANNING...")
        self.sign_label.setObjectName("signLabel")
        status_layout.addWidget(self.sign_label)

        self.combo_label = QLabel("")
        self.combo_label.setObjectName("comboLabel")
        self.combo_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        status_layout.addWidget(self.combo_label, stretch=1)

        main_layout.addWidget(status_frame)

        # --- Control bar (toggles) ---
        control_frame = QFrame()
        control_frame.setObjectName("controlBar")
        control_layout = QHBoxLayout(control_frame)
        control_layout.setContentsMargins(10, 4, 10, 8)
        control_layout.setSpacing(24)

        self.vfx_checkbox = QCheckBox("✨ VFX Enabled")
        self.vfx_checkbox.setChecked(True)
        self.vfx_checkbox.toggled.connect(self._on_vfx_toggled)
        control_layout.addWidget(self.vfx_checkbox)

        self.vcam_checkbox = QCheckBox("📷 Virtual Camera")
        self.vcam_checkbox.setChecked(VCAM_AVAILABLE)
        self.vcam_checkbox.setEnabled(VCAM_AVAILABLE)
        if not VCAM_AVAILABLE:
            self.vcam_checkbox.setToolTip("pyvirtualcam not available — install OBS VirtualCam or UnityCapture")
        self.vcam_checkbox.toggled.connect(self._on_vcam_toggled)
        control_layout.addWidget(self.vcam_checkbox)

        control_layout.addStretch()

        # FPS indicator
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setStyleSheet("color: #666; font-size: 12px;")
        control_layout.addWidget(self.fps_label)

        main_layout.addWidget(control_frame)

        # --- Camera worker setup ---
        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self._on_frame_ready, Qt.ConnectionType.QueuedConnection)
        self.worker.status_updated.connect(self._on_status_updated, Qt.ConnectionType.QueuedConnection)

        # FPS tracking
        self._frame_count = 0
        self._fps_time = time.time()
        self._fps_timer = QTimer(self)
        self._fps_timer.timeout.connect(self._update_fps)
        self._fps_timer.start(1000)

        # Start the camera worker
        self.worker.start()

    # --- Slots ---

    def _on_frame_ready(self, frame: np.ndarray):
        """Convert BGR numpy array to QPixmap and display in QLabel."""
        try:
            h, w, ch = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bytes_per_line = ch * w
            q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

            # Scale to fit the QLabel while keeping aspect ratio
            label_size = self.video_label.size()
            pixmap = QPixmap.fromImage(q_img).scaled(
                label_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.video_label.setPixmap(pixmap)
            self._frame_count += 1
        except Exception:
            pass

    def _on_status_updated(self, sign: str, combo: list, jutsu: str, timer: int):
        """Update the status labels with current detection info."""
        # Sign display
        if sign and sign != "None":
            self.sign_label.setText(f"🤟  {sign.upper()}")
        else:
            self.sign_label.setText("🤟  SCANNING...")

        # Combo display
        if combo:
            combo_text = "  →  ".join(combo)
            self.combo_label.setText(f"📜  {combo_text}")
        else:
            self.combo_label.setText("")

        # Jutsu display
        if jutsu and timer > 0:
            emoji, display_name, color = JUTSU_DISPLAY.get(
                jutsu, ("✦", jutsu, "#FFFFFF")
            )
            self.jutsu_label.setText(f"{emoji}  {display_name}")
            self.jutsu_label.setStyleSheet(
                f"color: {color}; font-size: 24px; font-weight: bold; "
                f"padding: 8px 18px; background-color: rgba(0,0,0,120); "
                f"border: 2px solid {color}; border-radius: 8px; min-height: 36px;"
            )
            self.jutsu_label.setVisible(True)
        else:
            self.jutsu_label.setVisible(False)

    def _on_vfx_toggled(self, checked: bool):
        """Toggle VFX rendering in the camera worker."""
        self.worker.vfx_enabled = checked

    def _on_vcam_toggled(self, checked: bool):
        """Toggle virtual camera output in the camera worker."""
        self.worker.vcam_enabled = checked

    def _update_fps(self):
        """Update the FPS counter every second."""
        elapsed = time.time() - self._fps_time
        if elapsed > 0:
            fps = self._frame_count / elapsed
            self.fps_label.setText(f"FPS: {fps:.0f}")
        self._frame_count = 0
        self._fps_time = time.time()

    def closeEvent(self, event):
        """Clean shutdown: stop the camera worker and wait for it to finish."""
        print("[NarutoCam] Shutting down...")
        self.worker.stop()
        self.worker.wait(5000)  # Wait up to 5 seconds for thread to finish
        event.accept()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("NarutoCam")

    # Set app-wide font
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()

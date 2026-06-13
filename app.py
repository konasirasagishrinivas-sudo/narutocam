import cv2
import mediapipe as mp
import time
import csv
import os
import random
import re
import secrets
import threading
from flask import Flask, render_template, Response, jsonify, request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import normalize_landmarks, sort_hands_by_x
from vfx import (draw_fireball, draw_chidori, draw_rasengan, draw_amaterasu,
                 draw_wood_release, draw_ice_shards)
from recognizer import recognizer

app = Flask(__name__)

HAND_MODEL = 'models/hand_landmarker.task'
FACE_MODEL = 'models/face_landmarker.task'
CSV_PATH = 'hand_data.csv'

JUTSU_RECIPES = {
    "FIREBALL": ["Serpent", "Horse"],
    "CHIDORI": ["Ox", "Hare", "Monkey"],
    "RASENGAN": ["Tiger"],
    "AMATERASU": ["Ram"],
    "WOOD_RELEASE": ["Dog"],
    "ICE_SHARDS": ["Dragon"]
}
ENABLED_JUTSUS = {name: True for name in JUTSU_RECIPES}


def _build_known_signs():
    names = set()
    for recipe in JUTSU_RECIPES.values():
        names.update(recipe)
    if os.path.exists(CSV_PATH):
        try:
            with open(CSV_PATH, 'r', newline='') as f:
                for row in csv.reader(f):
                    if row:
                        names.add(row[0])
        except Exception as e:
            print(f"[NarutoCam] Failed to scan {CSV_PATH} for known signs: {e}")
    return names


KNOWN_SIGNS = _build_known_signs()
print(f"[NarutoCam] Known signs ({len(KNOWN_SIGNS)}): {sorted(KNOWN_SIGNS)}")

NARUTOCAM_TOKEN = secrets.token_urlsafe(24)
print(f"[NarutoCam] Local API token: {NARUTOCAM_TOKEN}")
print("[NarutoCam] (Required as X-NarutoCam-Token header on POST /save_sign and POST /set_* when called from outside the browser)")


current_sequence = []
last_sign_time = time.time()
active_jutsu = None
jutsu_timer = 0
last_detected_sign = None
pending_save_sign = None
save_status_message = 'Ready to record a sign.'
reload_needed = False  # Global reload trigger for the CSV file
vcam_enabled = True

latest_frame = None
frame_lock = threading.Lock()
state_lock = threading.Lock()

VCAM_WIDTH, VCAM_HEIGHT, VCAM_FPS = 1920, 1080, 30

try:
    import pyvirtualcam
    VCAM_AVAILABLE = True
except ImportError:
    VCAM_AVAILABLE = False
    vcam_enabled = False


def get_trained_data():
    """Loads CSV coordinate data and calculates the mean coordinate centroid vector for each sign."""
    import numpy as np
    from collections import defaultdict
    
    data_by_sign = defaultdict(list)
    if not os.path.exists(CSV_PATH):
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
        print(f"Error reading {CSV_PATH}: {e}")
        return []
        
    centroids = []
    for sign_name, coords_list in data_by_sign.items():
        if coords_list:
            mean_coords = np.mean(coords_list, axis=0).tolist()
            centroids.append({'name': sign_name, 'coords': mean_coords})
    return centroids


@app.before_request
def _require_token_for_writes():
    if request.method in ('POST', 'PUT', 'DELETE', 'PATCH'):
        if request.path in ('/save_sign', '/set_jutsu_enabled', '/set_vcam_enabled'):
            token = request.headers.get('X-NarutoCam-Token', '')
            if not token or token != NARUTOCAM_TOKEN:
                return jsonify({'success': False, 'error': 'Invalid or missing X-NarutoCam-Token'}), 401


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/get_jutsus')
def get_jutsus():
    return jsonify(JUTSU_RECIPES)


@app.route('/get_trained_signs')
def get_trained_signs():
    return jsonify([{'name': s['name']} for s in get_trained_data()])


@app.route('/get_jutsu_settings')
def get_jutsu_settings():
    return jsonify(ENABLED_JUTSUS)


@app.route('/get_known_signs')
def get_known_signs():
    return jsonify(sorted(KNOWN_SIGNS))


@app.route('/get_token')
def get_token():
    return jsonify({'token': NARUTOCAM_TOKEN})


@app.route('/set_jutsu_enabled', methods=['POST'])
def set_jutsu_enabled():
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({'success': False, 'error': 'Invalid JSON payload'}), 400

    name = payload.get('name')
    enabled = payload.get('enabled')
    if name not in ENABLED_JUTSUS:
        return jsonify({'success': False, 'error': 'Unknown jutsu'}), 400

    ENABLED_JUTSUS[name] = bool(enabled)
    return jsonify({'success': True, 'name': name, 'enabled': ENABLED_JUTSUS[name]})


@app.route('/save_sign', methods=['POST'])
def save_sign():
    global pending_save_sign, save_status_message
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({'success': False, 'error': 'Invalid JSON payload'}), 400

    sign_name = payload.get('name')
    if not sign_name:
        return jsonify({'success': False, 'error': 'Missing sign name'}), 400

    if not isinstance(sign_name, str) or not re.match(r'^[A-Za-z][A-Za-z0-9_-]{0,31}$', sign_name):
        return jsonify({'success': False, 'error': 'Invalid sign name format'}), 400

    if sign_name not in KNOWN_SIGNS:
        return jsonify({'success': False, 'error': f'Unknown sign: {sign_name}'}), 400

    with state_lock:
        pending_save_sign = sign_name
        save_status_message = f'Position your hands for {sign_name}, then hold still.'
    return jsonify({'success': True, 'message': save_status_message})


@app.route('/scan_status')
def scan_status():
    global current_sequence, active_jutsu, jutsu_timer, last_detected_sign, save_status_message
    with state_lock:
        return jsonify({
            'sign': last_detected_sign or 'SCANNING...',
            'combo': current_sequence.copy(),
            'active_jutsu': active_jutsu,
            'jutsu_timer': jutsu_timer,
            'save_status': save_status_message
        })


@app.route('/get_vcam_status')
def get_vcam_status():
    return jsonify({'enabled': vcam_enabled, 'available': VCAM_AVAILABLE})


@app.route('/set_vcam_enabled', methods=['POST'])
def set_vcam_enabled():
    global vcam_enabled
    if not VCAM_AVAILABLE:
        return jsonify({'success': False, 'error': 'Virtual camera not available'}), 400
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({'success': False, 'error': 'Invalid JSON payload'}), 400

    vcam_enabled = bool(payload.get('enabled', True))
    return jsonify({'success': True, 'enabled': vcam_enabled})


@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame_to_encode = None
            with frame_lock:
                if latest_frame is not None:
                    frame_to_encode = latest_frame.copy()
            
            if frame_to_encode is not None:
                ret, buffer = cv2.imencode('.jpg', frame_to_encode)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.03)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


def camera_thread():
    global latest_frame, current_sequence, last_sign_time, active_jutsu, jutsu_timer
    global last_detected_sign, pending_save_sign, save_status_message, reload_needed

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

        vcam = None
        if VCAM_AVAILABLE and vcam_enabled:
            try:
                vcam = pyvirtualcam.Camera(width=VCAM_WIDTH, height=VCAM_HEIGHT, fps=VCAM_FPS,
                                           fmt=pyvirtualcam.PixelFormat.BGR)
            except Exception as e:
                print(f"Virtual camera init failed: {e}")

        cap = cv2.VideoCapture(0)
        trained_signs = get_trained_data()
        current_sign_display = "None"
        last_time = time.time()

        while cap.isOpened():
            # Check if dynamically reloading CSV data is requested
            with state_lock:
                if reload_needed:
                    recognizer.reload()
                    reload_needed = False

            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(cv2.resize(frame, (VCAM_WIDTH, VCAM_HEIGHT)), 1)
            h, w = frame.shape[:2]
            ts = int(time.time() * 1000)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            hand_result = hand_detector.detect_for_video(mp_img, ts)
            face_result = face_detector.detect_for_video(mp_img, ts)

            m_pos, l_eye, r_eye, f_center, p_pos = None, None, None, None, None
            d_radius = 100

            if face_result.face_landmarks:
                f = face_result.face_landmarks[0]
                m_pos = (int(f[13].x * w), int(f[13].y * h))
                l_eye = (int(f[33].x * w), int(f[33].y * h))
                r_eye = (int(f[263].x * w), int(f[263].y * h))
                f_center = (int(f[1].x * w), int(f[1].y * h))
                d_radius = int(abs(f[454].x - f[234].x) * w * 0.7)

            if hand_result.hand_landmarks:
                sorted_hands = sort_hands_by_x(hand_result.hand_landmarks)
                p_pos = (int(sorted_hands[0][9].x * w), int(sorted_hands[0][9].y * h))

                if len(sorted_hands) == 2:
                    raw = []
                    for hnd in sorted_hands:
                        for lm in hnd:
                            raw.extend([lm.x, lm.y])
                    norm = normalize_landmarks(raw)

                    if pending_save_sign and norm:
                        try:
                            with open(CSV_PATH, 'a', newline='') as csv_file:
                                csv.writer(csv_file).writerow([pending_save_sign] + norm)
                            with state_lock:
                                save_status_message = f'Saved sign sample for {pending_save_sign}.'
                                reload_needed = True
                        except Exception as e:
                            with state_lock:
                                save_status_message = f'Failed to save sign: {e}'
                        with state_lock:
                            pending_save_sign = None

                    if recognizer.is_ready and norm:
                        result = recognizer.predict(norm)
                        detected = result.name if result else None
                        current_sign_display = detected if detected else "None"

                        if detected and detected != last_detected_sign:
                            with state_lock:
                                current_sequence.append(detected)
                                last_detected_sign = detected
                            last_time = time.time()
                    else:
                        current_sign_display = "None"
                else:
                    current_sign_display = "None"

            if time.time() - last_time > 3.0:
                with state_lock:
                    current_sequence = []

            for name, recipe in JUTSU_RECIPES.items():
                if len(current_sequence) >= len(recipe) and current_sequence[-len(recipe):] == recipe and ENABLED_JUTSUS.get(name, True):
                    with state_lock:
                        active_jutsu, jutsu_timer, current_sequence = name, 100, []

            hand_anchor = p_pos or (w // 2, h // 2)
            face_anchor = f_center or (w // 2, h // 2)

            if jutsu_timer > 0:
                if active_jutsu == "FIREBALL":
                    frame = draw_fireball(frame, m_pos, d_radius)
                elif active_jutsu == "CHIDORI":
                    frame = draw_chidori(frame, hand_anchor, d_radius)
                elif active_jutsu == "RASENGAN":
                    frame = draw_rasengan(frame, hand_anchor, d_radius)
                elif active_jutsu == "AMATERASU":
                    frame = draw_amaterasu(frame, l_eye, r_eye, d_radius)
                elif active_jutsu == "WOOD_RELEASE":
                    frame = draw_wood_release(frame, hand_anchor, d_radius)
                elif active_jutsu == "ICE_SHARDS":
                    frame = draw_ice_shards(frame, face_anchor, d_radius)
                jutsu_timer -= 1

            if vcam_enabled and vcam is not None:
                try:
                    vcam.send(frame.copy())
                    vcam.sleep_until_next_frame()
                except Exception:
                    pass

            with frame_lock:
                latest_frame = frame.copy()

    cap.release()


if __name__ == '__main__':
    threading.Thread(target=camera_thread, daemon=True).start()
    app.run(host='127.0.0.1', port=5000, threaded=True)

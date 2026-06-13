import cv2
import mediapipe as mp
import time
import csv
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import normalize_landmarks, sort_hands_by_x
from vfx import (draw_fireball, draw_chidori, draw_rasengan, draw_amaterasu,
                 draw_wood_release, draw_ice_shards)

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


def load_centroid_signs():
    """Loads coordinate sequences from the CSV file and computes a single average coordinate vector (centroid) per sign class."""
    import numpy as np
    from collections import defaultdict
    
    data_by_sign = defaultdict(list)
    if not os.path.exists(CSV_PATH):
        print(f"DEBUG: CSV file not found at {CSV_PATH}. No signs loaded.")
        return []
        
    try:
        with open(CSV_PATH, 'r', newline='') as f:
            for row in csv.reader(f):
                if not row or len(row) <= 40:
                    continue
                try:
                    raw = list(map(float, row[1:]))
                    norm = normalize_landmarks(raw)
                    if norm:
                        data_by_sign[row[0]].append(norm)
                except ValueError:
                    print(f"DEBUG: Skipping invalid row in {CSV_PATH}: {row}")
                    continue
    except Exception as e:
        print(f"DEBUG: Failed loading {CSV_PATH}: {e}")
        return []
        
    centroids = []
    for sign_name, coords_list in data_by_sign.items():
        if coords_list:
            mean_coords = np.mean(coords_list, axis=0).tolist()
            centroids.append({'name': sign_name, 'coords': mean_coords})
    return centroids


centroid_signs = load_centroid_signs()


def recognize_sign(current_raw):
    """Recognizes a sign by finding the nearest centroid signature in coordinate space."""
    if not centroid_signs:
        return None
    norm = normalize_landmarks(current_raw)
    if not norm:
        return None
        
    import numpy as np
    best_dist = 0.8
    detected = None
    for sign in centroid_signs:
        if len(norm) == len(sign['coords']):
            dist = float(np.linalg.norm(np.array(norm) - np.array(sign['coords'])))
            if dist < best_dist:
                best_dist = dist
                detected = sign['name']
    return detected


def main():
    h_opt = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )
    f_opt = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO
    )
    active_jutsu, timer, sequence, last_sign, last_time = None, 0, [], None, time.time()
    current_sign_display, width, height, fps = "None", 1920, 1080, 30

    with vision.HandLandmarker.create_from_options(h_opt) as h_track, \
         vision.FaceLandmarker.create_from_options(f_opt) as f_track:
        import pyvirtualcam
        
        vcam = None
        try:
            vcam = pyvirtualcam.Camera(width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR)
            print("Virtual camera initialized successfully.")
        except Exception as e:
            print(f"Virtual camera initialization failed: {e}. Outputting only to local window.")

        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(cv2.resize(frame, (width, height)), 1)
            h_im, w_im = frame.shape[:2]
            ts = int(time.time() * 1000)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            h_res, f_res = h_track.detect_for_video(mp_img, ts), f_track.detect_for_video(mp_img, ts)

            m_pos, l_eye, r_eye, f_center, d_radius = None, None, None, None, 100
            if f_res.face_landmarks:
                f = f_res.face_landmarks[0]
                m_pos = (int(f[13].x * w_im), int(f[13].y * h_im))
                l_eye = (int(f[33].x * w_im), int(f[33].y * h_im))
                r_eye = (int(f[263].x * w_im), int(f[263].y * h_im))
                f_center = (int(f[1].x * w_im), int(f[1].y * h_im))
                d_radius = int(abs(f[454].x - f[234].x) * w_im * 0.7)

            p_pos = None
            if h_res.hand_landmarks:
                sorted_hands = sort_hands_by_x(h_res.hand_landmarks)
                p_pos = (int(sorted_hands[0][9].x * w_im), int(sorted_hands[0][9].y * h_im))
                if len(sorted_hands) == 2:
                    raw = []
                    for hnd in sorted_hands:
                        for lm in hnd:
                            raw.extend([lm.x, lm.y])
                    s = recognize_sign(raw)
                    current_sign_display = s if s else "None"
                    if s and s != last_sign:
                        sequence.append(s)
                        last_sign = s
                        last_time = time.time()
                else:
                    current_sign_display = "None"

            if time.time() - last_time > 3.0:
                sequence = []

            for name, recipe in JUTSU_RECIPES.items():
                if sequence[-len(recipe):] == recipe and ENABLED_JUTSUS.get(name, True):
                    active_jutsu, timer, sequence = name, 100, []

            if timer <= 0 and (time.time() - last_time < 3.0):
                display_text = '/'.join(sequence).lower() if sequence else current_sign_display.lower()
                if display_text and display_text != "none":
                    cv2.putText(frame, f"/{display_text}/", (width - 350, height - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)

            if timer > 0:
                if active_jutsu == "FIREBALL":
                    frame = draw_fireball(frame, m_pos, d_radius)
                elif active_jutsu == "CHIDORI":
                    frame = draw_chidori(frame, p_pos, d_radius)
                elif active_jutsu == "RASENGAN":
                    frame = draw_rasengan(frame, p_pos, d_radius)
                elif active_jutsu == "AMATERASU":
                    frame = draw_amaterasu(frame, l_eye, r_eye, d_radius)
                elif active_jutsu == "WOOD_RELEASE":
                    frame = draw_wood_release(frame, p_pos, d_radius)
                elif active_jutsu == "ICE_SHARDS":
                    frame = draw_ice_shards(frame, f_center, d_radius)
                timer -= 1

            if vcam is not None:
                try:
                    vcam.send(frame.copy())
                    vcam.sleep_until_next_frame()
                except Exception:
                    pass

            ui = frame.copy()
            cv2.putText(ui, f"SIGN: {current_sign_display}", (50, 80), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 0), 3)
            cv2.putText(ui, f"COMBO: {'-'.join(sequence)}", (50, 140), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 3)
            cv2.imshow('NarutoCam Dashboard (Minimize Me)', ui)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

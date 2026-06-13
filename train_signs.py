import argparse
import cv2
import csv
import os
import re
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import normalize_landmarks, sort_hands_by_x

HAND_MODEL = 'models/hand_landmarker.task'
CSV_PATH = 'hand_data.csv'
SIGN_NAME_PATTERN = re.compile(r'^[A-Za-z][A-Za-z0-9_-]{0,31}$')


def _scan_known_signs():
    known = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'r', newline='') as f:
            for row in csv.reader(f):
                if row:
                    known.add(row[0])
    return known


def main():
    parser = argparse.ArgumentParser(description='Record hand-sign training samples.')
    parser.add_argument('--sign', required=True, help='Name of the sign to train (must exist in hand_data.csv unless --allow-new is set).')
    parser.add_argument('--allow-new', action='store_true', help='Allow introducing a brand-new sign name (warns).')
    args = parser.parse_args()
    target_sign = args.sign

    if not SIGN_NAME_PATTERN.match(target_sign):
        print(f"ERROR: '{target_sign}' is not a valid sign name. Use letters, digits, underscores, or hyphens. Max 32 chars.")
        return

    known = _scan_known_signs()
    if target_sign not in known:
        if not args.allow_new:
            print(f"ERROR: '{target_sign}' is not in {CSV_PATH}. Use --allow-new to introduce a new sign.")
            return
        print(f"WARNING: '{target_sign}' is new. The first sample will be added to the training set.")

    h_opt = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )

    print(f"--- TRAINING MODE: {target_sign} ---")
    print("Press 's' to save (Requires 2 hands). Press 'q' to quit.")

    with vision.HandLandmarker.create_from_options(h_opt) as h_track:
        cap = cv2.VideoCapture(0)
        saved_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            ts = int(time.time() * 1000)

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            h_res = h_track.detect_for_video(mp_img, ts)

            ui_frame = frame.copy()
            hands_detected = len(h_res.hand_landmarks) if h_res.hand_landmarks else 0

            if h_res.hand_landmarks:
                for hand in h_res.hand_landmarks:
                    for lm in hand:
                        cv2.circle(ui_frame, (int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])), 3, (0, 255, 0), -1)

            cv2.putText(ui_frame, f"Training: {target_sign} | Hands: {hands_detected}/2", (20, 50), 2, 0.8, (0, 255, 255), 2)
            cv2.imshow('Dojo Training', ui_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s') and hands_detected == 2:
                sorted_hands = sort_hands_by_x(h_res.hand_landmarks)
                raw = []
                for hnd in sorted_hands:
                    for lm in hnd: raw.extend([lm.x, lm.y])

                norm_data = normalize_landmarks(raw)
                with open(CSV_PATH, 'a', newline='') as f:
                    csv.writer(f).writerow([target_sign] + norm_data)

                saved_count += 1
                print(f"Saved SORTED snapshot {saved_count}")
            elif key == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
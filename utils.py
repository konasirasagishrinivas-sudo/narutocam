import cv2
import numpy as np

def normalize_landmarks(landmark_list):
    """Translates and scales landmark coordinates to make them distance- and position-invariant."""
    if not landmark_list or len(landmark_list) < 2:
        return []
    temp = []
    bx, by = landmark_list[0], landmark_list[1]
    for i in range(0, len(landmark_list), 2):
        temp.append(landmark_list[i] - bx)
        temp.append(landmark_list[i + 1] - by)
    m = max(map(abs, temp)) if temp else 0
    return [v / m for v in temp] if m != 0 else temp


def sort_hands_by_x(hand_landmarks):
    """Sorts hand landmarker lists by their x coordinates to ensure consistent classification mapping."""
    return sorted(hand_landmarks, key=lambda h: h[0].x)

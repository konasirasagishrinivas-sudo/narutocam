import csv
import os
import threading
from typing import NamedTuple, Optional

import numpy as np


CSV_PATH = 'hand_data.csv'
FEATURE_DIM = 84
KNN_NEIGHBORS = 5
MIN_CONFIDENCE = 0.35
MIN_MARGIN = 0.05


class Prediction(NamedTuple):
    name: str
    confidence: float
    margin: float


class SignRecognizer:
    def __init__(self, csv_path: str = CSV_PATH):
        self.csv_path = csv_path
        self._lock = threading.RLock()
        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._classes_array: Optional[np.ndarray] = None
        self.classes_: list[str] = []
        self._load()

    def _load(self):
        if not os.path.exists(self.csv_path):
            return

        samples = []
        labels = []
        with open(self.csv_path, 'r', newline='') as f:
            for row in csv.reader(f):
                if not row or len(row) <= 1:
                    continue
                try:
                    features = list(map(float, row[1:]))
                except ValueError:
                    continue
                if len(features) != FEATURE_DIM:
                    continue
                samples.append(features)
                labels.append(row[0])

        if not samples:
            return

        self._X = np.array(samples, dtype=np.float64)
        self._y = np.array(labels)
        self.classes_ = sorted(set(labels))
        self._classes_array = np.array(self.classes_)

    def reload(self):
        with self._lock:
            self._X = None
            self._y = None
            self._classes_array = None
            self.classes_ = []
            self._load()

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._X is not None and self._y is not None

    def predict(self, features: list[float]) -> Optional[Prediction]:
        with self._lock:
            X = self._X
            y = self._y
            classes = self._classes_array
        if X is None or y is None or classes is None:
            return None
        if len(features) != FEATURE_DIM:
            raise ValueError(f'Expected {FEATURE_DIM} features, got {len(features)}')

        query = np.asarray(features, dtype=np.float64)

        diff = X - query
        distances = np.sqrt(np.einsum('ij,ij->i', diff, diff))

        k = min(KNN_NEIGHBORS, len(distances))
        nearest_idx = np.argpartition(distances, k - 1)[:k]
        nearest_distances = distances[nearest_idx]
        nearest_labels = y[nearest_idx]

        with np.errstate(divide='ignore'):
            weights = 1.0 / nearest_distances
        weights[nearest_distances == 0.0] = 1.0

        proba = np.zeros(len(classes), dtype=np.float64)
        for i, c in enumerate(classes):
            mask = nearest_labels == c
            proba[i] = weights[mask].sum()

        total = proba.sum()
        if total <= 0.0:
            return None
        proba /= total

        top_idx = np.argsort(proba)[::-1]
        best = top_idx[0]
        second = top_idx[1] if len(top_idx) > 1 else -1

        best_name = str(classes[best])
        best_conf = float(proba[best])
        second_conf = float(proba[second]) if second >= 0 else 0.0
        margin = best_conf - second_conf

        if best_conf < MIN_CONFIDENCE or margin < MIN_MARGIN:
            return None

        return Prediction(name=best_name, confidence=best_conf, margin=margin)


recognizer = SignRecognizer()

"""common.py : fonctions partagées (PoseLandmarker, API Tasks)."""
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = str(Path(__file__).parent / "models" / "pose_landmarker_lite.task")
_landmarker = None
_last_ts = -1


def reset_detector():
    """À appeler au début de chaque nouvelle vidéo (les timestamps repartent de 0)."""
    global _landmarker, _last_ts
    if _landmarker is not None:
        _landmarker.close()
    _landmarker = None
    _last_ts = -1


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _landmarker = vision.PoseLandmarker.create_from_options(options)
    return _landmarker


def extract_keypoints(frame_bgr, timestamp_ms=None) -> np.ndarray | None:
    """Image BGR -> (33, 3) = x, y, visibilité, ou None si personne."""
    global _last_ts
    ts = _last_ts + 33 if timestamp_ms is None else int(timestamp_ms)
    ts = max(ts, _last_ts + 1)          # le timestamp doit être strictement croissant
    _last_ts = ts
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = _get_landmarker().detect_for_video(img, ts)
    if not res.pose_landmarks:
        return None
    lms = res.pose_landmarks[0]
    return np.array([[l.x, l.y, l.visibility if l.visibility is not None else 1.0]
                     for l in lms], dtype=np.float32)


def hip_center(kp: np.ndarray) -> tuple[float, float]:
    """Moyenne des points 23 et 24 -> (x, y)."""
    return float(kp[[23, 24], 0].mean()), float(kp[[23, 24], 1].mean())


def normalize(kp: np.ndarray) -> np.ndarray:
    """(33, 3) -> (33, 2) : centré sur les hanches, divisé par la taille du tronc."""
    hx, hy = hip_center(kp)
    sx, sy = float(kp[[11, 12], 0].mean()), float(kp[[11, 12], 1].mean())
    tronc = np.hypot(sx - hx, sy - hy)
    if not np.isfinite(tronc) or tronc < 1e-3:
        return np.full((33, 2), np.nan, dtype=np.float32)
    return ((kp[:, :2] - [hx, hy]) / tronc).astype(np.float32)
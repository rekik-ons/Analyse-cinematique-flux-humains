"""Extrait data/keypoints/*.npy depuis data/raw/*.mp4 et génère data/labels.csv."""
import csv
from pathlib import Path
import cv2
import numpy as np
import common

CLASSES = {"marche": 0, "course": 1, "immobile": 2, "chute": 3}
out_dir = Path("data/keypoints"); out_dir.mkdir(parents=True, exist_ok=True)
rows = []

def plage_detectee(kps, trou_max=5):
    """Premier et dernier indice du plus long passage où la personne est détectée."""
    idx = np.flatnonzero(~np.isnan(kps[:, :, 0]).all(axis=1))
    if len(idx) == 0:
        return None
    blocs = np.split(idx, np.flatnonzero(np.diff(idx) > trou_max + 1) + 1)
    bloc = max(blocs, key=len)
    return int(bloc[0]), int(bloc[-1])

for video in sorted(Path("data/raw").glob("*.mp4")):
    npy = out_dir / f"{video.stem}.npy"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not npy.exists():
        common.reset_detector()              # une seule fois par vidéo
        frames, idx = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            kp = common.extract_keypoints(f, timestamp_ms=idx * 1000 / fps)
            frames.append(kp if kp is not None else np.full((33, 3), np.nan, np.float32))
            idx += 1
        np.save(npy, np.stack(frames))
    n = len(np.load(npy))
    cap.release()

    classe = None
    for part in video.stem.lower().split("_"):
        for nom in CLASSES:
            if part.startswith(nom):
                classe = nom

    if classe is None:
        print(f"{video.name} : classe inconnue, ignorée")
    elif classe == "chute":
        print(f"{video.name} ({n} images) : à étiqueter à la main")
    else:
        plage = plage_detectee(np.load(npy))
        marge = 5                            # on retire l'entrée et la sortie du champ
        if plage is None or plage[1] - plage[0] + 1 - 2 * marge < 30:
            print(f"{video.name} : moins de 30 images utiles, ignorée")
        else:
            rows.append([video.stem, plage[0] + marge, plage[1] - marge, classe])
    print(video.name, n, "images")

with open("data/labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["video", "frame_debut", "frame_fin", "classe"])
    w.writerows(rows)
print(f"{len(rows)} lignes écrites dans data/labels.csv")
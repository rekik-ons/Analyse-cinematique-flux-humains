
import argparse
import hashlib
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

from pose import PoseDetector
from zones import ZoneManager
from annotation import draw_annotation
from alerts import draw_alert
from logger import EventLogger
from heatmap import Heatmap

try:
    from kinematics import KinematicsTracker
    from rules import RuleEngine

    B_AVAILABLE = True

except ImportError as error:
    B_AVAILABLE = False
    print("Modules B indisponibles :", error)
    print("Mode independant C active.")

PX_PER_M = 300

ROOT = Path(__file__).resolve().parent


def main():

    parser = argparse.ArgumentParser(
        description="Human Flow Analysis"
    )

    parser.add_argument("--video", default=None)
    parser.add_argument("--px-per-m", type=float, default=PX_PER_M)
    parser.add_argument("--no-b", action="store_true")

    args = parser.parse_args()

    if not np.isfinite(args.px_per_m) or args.px_per_m <= 0:
        parser.error("--px-per-m doit etre positif et fini")

    use_b = B_AVAILABLE and not args.no_b

    source = str(Path(args.video).resolve()) if args.video else 0

    source_id = hashlib.sha256(
        str(source).encode()
    ).hexdigest()[:16]

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        cap.release()
        print("Erreur : source video inaccessible.")
        return

    detector = None
    writer = None
    logger = None
    heat = None
    engine = None

    out = ROOT / "outputs" / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out.mkdir(parents=True, exist_ok=True)

    window_name = "Human Flow Analysis - Integration"

    try:

        detector = PoseDetector()

        zone = ZoneManager(
            ROOT / "config" / f"zones_{source_id}.json",
            source_id
        )

        logger = EventLogger(out / "events.csv")

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

        cv2.setMouseCallback(
            window_name,
            zone.mouse_callback
        )

        source_fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0

        start = time.perf_counter()
        previous = start

        last_ms = -1
        index = 0
        old_status = None
        processing_seconds = 0.0
        count_b_events = 0

        print("\n========== APPLICATION ==========")
        print("Personne C : ACTIVE")

        if use_b:
            print("Personne B : ACTIVE")
            print(f"Calibration provisoire : {args.px_per_m} px/m")
        else:
            print("Personne B : DESACTIVEE")

        print("Personne A : EN ATTENTE")

        print("\n========== COMMANDES ==========")
        print("Clic gauche : ajouter un sommet")
        print("Clic droit : supprimer un sommet")
        print("S : sauvegarder la zone")
        print("R : reinitialiser la zone")
        print("P : pause / reprise")
        print("Q : quitter")

        while True:

            begin = time.perf_counter()

            ret, frame = cap.read()

            if not ret:
                print("Fin de la source video.")
                break

            h, w = frame.shape[:2]

            if args.video:
                timestamp = int(index * 1000 / source_fps)
            else:
                timestamp = int((begin - start) * 1000)

            timestamp = max(timestamp, last_ms + 1)

            dt = (
                (timestamp - last_ms) / 1000
                if last_ms >= 0 else 0
            )

            last_ms = timestamp
            index += 1

            if heat is None:

                heat = Heatmap(w, h)

                if use_b:

                    tracker = KinematicsTracker(
                        px_per_m=args.px_per_m
                    )

                    engine = RuleEngine(tracker, (w, h))

                    print("Moteur de regles B initialise.")

                writer = cv2.VideoWriter(
                    str(out / "annotated_video.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps,
                    (w, h)
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        "Impossible de creer la video MP4."
                    )

            points = detector.extract_keypoints(
                frame,
                timestamp
            )

            hip = detector.get_hip_center(points)

            inside = zone.contains(hip)

            t_s = timestamp / 1000

            hip_px = None if hip is None else (
                float(hip[0]) * w,
                float(hip[1]) * h
            )

            res = {}

            if engine is not None:

                res = engine.update(
                    t_s,
                    hip_px,
                    inside,
                    points,
                    detector.visibility
                )

                for event in res["events"]:

                    event_name = (
                        f"{event['event']}_{event['phase']}"
                    )

                    logger.log(
                        t_s,
                        event_name,
                        "B",
                        event["details"]
                    )

                    count_b_events += 1

                    print(f"[B] {t_s:.2f}s : {event_name}")

            if points is None:
                status = "POSE ABSENTE"

            elif hip is None:
                status = "HANCHES NON VISIBLES"

            elif not zone.validated:
                status = "ZONE NON CONFIGUREE"

            elif inside:
                status = "DANS ZONE"

            else:
                status = "HORS ZONE"

            if status != old_status:

                logger.log(
                    t_s,
                    "zone_state",
                    "C",
                    status
                )

                old_status = status

            if hip is not None:
                heat.add(hip, dt)

            display = np.zeros_like(frame)

            zone.draw(display, inside)

            detector.draw_skeleton(display, points)

            current_time = time.perf_counter()

            fps = 1 / max(
                current_time - previous,
                1e-6
            )

            previous = current_time

            draw_annotation(
                display,
                points,
                detector.visibility,
                hip,
                status,
                fps
            )

            mode = "MODE C+B" if use_b else "MODE C"

            cv2.putText(
                display,
                mode,
                (max(5, w - 110), 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )

            draw_alert(
                display,
                "PRESENCE EN ZONE" if inside else None
            )

            writer.write(display)

            cv2.imshow(window_name, display)

            processing_seconds += (
                time.perf_counter() - begin
            )

            if args.video:

                delay = max(
                    1,
                    int(
                        1000 / source_fps
                        - (time.perf_counter() - begin) * 1000
                    )
                )

            else:
                delay = 1

            key = cv2.waitKey(delay) & 255

            if key == ord("p"):

                pause_start = time.perf_counter()

                while True:

                    paused = np.zeros_like(frame)

                    zone.draw(paused, zone.contains(hip))

                    detector.draw_skeleton(
                        paused,
                        points
                    )

                    draw_annotation(
                        paused,
                        points,
                        detector.visibility,
                        hip,
                        "PAUSE",
                        0
                    )

                    cv2.imshow(window_name, paused)

                    key = cv2.waitKey(30) & 255

                    if key == ord("s"):
                        zone.save()

                    elif key == ord("r"):
                        zone.reset()

                    elif key in (ord("p"), ord("q")):
                        break

                pause_duration = (
                    time.perf_counter() - pause_start
                )

                if not args.video:
                    start += pause_duration

                previous = time.perf_counter()

            if key == ord("q"):
                break

            elif key == ord("s"):
                zone.save()

            elif key == ord("r"):
                zone.reset()

        if index > 0:

            average_fps = index / max(
                processing_seconds,
                1e-6
            )

            print("\n========== RESULTATS ==========")
            print(f"Images traitees : {index}")
            print(f"FPS traitement moyen : {average_fps:.2f}")
            print(f"Evenements B enregistres : {count_b_events}")

            if average_fps >= 15:
                print("Objectif 15 FPS : ATTEINT")
            else:
                print("Objectif 15 FPS : NON ATTEINT")

    finally:

        cap.release()

        if writer is not None:
            writer.release()

        if detector is not None:
            detector.close()

        if logger is not None:
            logger.close()

        if heat is not None:
            heat.save(out / "heatmap.png")

        cv2.destroyAllWindows()

        print("\nResultats sauvegardes dans :", out)


if __name__ == "__main__":
    main()

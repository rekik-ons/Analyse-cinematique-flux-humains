import sys
import cv2
import common

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
if not cap.isOpened():
    sys.exit(f"Impossible d'ouvrir la caméra {index}. Essaie : python test_webcam.py 1")

common.reset_detector()
while True:
    ok, f = cap.read()
    if not ok:
        print("Lecture impossible (caméra occupée ?)")
        break
    kp = common.extract_keypoints(f)
    if kp is not None:
        h, w = f.shape[:2]
        for x, y, v in kp:
            if v > 0.5:
                cv2.circle(f, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
    cv2.imshow("webcam (q)", f)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
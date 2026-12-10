import numpy as np
from collections import deque

DEFAULT_CFG = {
    # unités de vitesse = celles du tracker (m/s si px_per_m est fourni)
    "v_course": 1.3,  "course_s": 0.5,
    "v_still": 0.10,  "still_s": 2.0, "still_only_in_zone": False,
    "intrusion_s": 0.5,
    "fall_angle": 60.0, "fall_drop": 0.5, "fall_window_s": 1.0, "fall_cooldown_s": 3.0,
    "min_visibility": 0.5,
}


class _Persist:
    """Condition vraie depuis au moins min_s secondes (mesuré en secondes, pas en images)."""
    def __init__(self, min_s):
        self.min_s, self.since = min_s, None

    def update(self, t, cond):
        if cond is None or not cond:      # faux OU inconnu : on repart de zéro
            self.since = None
            return False
        if self.since is None:
            self.since = t
        return (t - self.since) >= self.min_s


class RuleEngine:
    """Règles d'événements, appelées image par image (ou hors ligne sur un enregistrement).

    update(t_s, hip, inside, keypoints=None, visibility=None) renvoie un dict :
      events : liste de {'event','phase' ('debut'|'fin'),'details'} -> à journaliser
      active : événements actifs maintenant (pour l'affichage)
      speed, accel, direction, dwell_s
    hip : (x, y) en pixels ou None ; inside : booléen ; keypoints : (33, 2) normalisés ou None.
    reset() entre deux vidéos.
    """

    def __init__(self, tracker, frame_size, cfg=None):
        self.tracker, self.size = tracker, frame_size
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.reset()

    def reset(self):
        c = self.cfg
        self.tracker.reset()
        self._p = {"intrusion": _Persist(c["intrusion_s"]),
                   "course": _Persist(c["course_s"]),
                   "stationnement": _Persist(c["still_s"])}
        self._pose = deque()
        self._active = set()
        self._fall_until = -1e9
        self._inside_since = None

    # -- chute --------------------------------------------------------------
    def _push_pose(self, t, kp, vis):
        c = self.cfg
        if kp is None:
            return
        kp = np.asarray(kp, float)
        idx = [11, 12, 23, 24]
        if vis is not None and np.min(np.asarray(vis, float)[idx]) < c["min_visibility"]:
            return
        scale = np.array(self.size, float)               # (largeur, hauteur)
        self._pose.append((t, kp[[11, 12], :2].mean(0) * scale, kp[[23, 24], :2].mean(0) * scale))
        while self._pose and t - self._pose[0][0] > c["fall_window_s"]:
            self._pose.popleft()

    def _fall(self):
        c, P = self.cfg, self._pose
        if len(P) < 5 or P[-1][0] - P[0][0] < 0.6 * c["fall_window_s"]:
            return False
        sh = np.array([p[1] for p in P])
        hip = np.array([p[2] for p in P])
        torso = float(np.median(np.linalg.norm(sh - hip, axis=1)))
        if torso < 1:
            return False
        d = hip - sh
        angle = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))   # 0° debout, 90° couché
        drop = (hip[-1, 1] - hip[:, 1].min()) / torso                      # y augmente vers le bas
        end = max(len(angle) // 3, 1)
        return bool(angle[-end:].mean() > c["fall_angle"] and drop > c["fall_drop"])

    # -- mise à jour --------------------------------------------------------
    def update(self, t_s, hip, inside, keypoints=None, visibility=None):
        c = self.cfg
        kin = self.tracker.update(t_s, hip)
        v = kin["speed"]
        known = hip is not None

        if known and inside:
            if self._inside_since is None:
                self._inside_since = t_s
        elif known:
            self._inside_since = None
        dwell = 0.0 if self._inside_since is None else t_s - self._inside_since

        now = set()
        if self._p["intrusion"].update(t_s, bool(inside) if known else None):
            now.add("intrusion")
        if self._p["course"].update(t_s, None if v is None else v > c["v_course"]):
            now.add("course")
        still = None if v is None else (v < c["v_still"] and (bool(inside) or not c["still_only_in_zone"]))
        if self._p["stationnement"].update(t_s, still):
            now.add("stationnement")

        self._push_pose(t_s, keypoints, visibility)
        if t_s >= self._fall_until and self._fall():
            self._fall_until = t_s + c["fall_cooldown_s"]
        if t_s < self._fall_until:
            now.add("chute")
            now.discard("course")        # une chute est un mouvement rapide : elle prime sur la course

        events = [{"event": n, "phase": "debut", "details": self._details(n, kin, dwell)}
                  for n in sorted(now - self._active)]
        events += [{"event": n, "phase": "fin", "details": ""} for n in sorted(self._active - now)]
        self._active = now
        return {"events": events, "active": sorted(now), "dwell_s": dwell, **kin}

    @staticmethod
    def _details(name, kin, dwell):
        v = kin["speed"]
        s = "" if v is None else f"v={v:.2f}"
        return f"{s} dwell={dwell:.1f}s" if name == "intrusion" else s

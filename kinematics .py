import numpy as np
import pandas as pd


def smooth(values, window=5):
    #moyenne
    return (pd.Series(values)
            .rolling(window, center=True, min_periods=1)
            .mean()
            .values)


def compute_kinematics(traj, px_per_m=None, window=7):
    
    #Renvoie {'speed', 'accel', 'direction'}
    traj = np.asarray(traj, dtype=float)
    t = traj[:, 0]
    x = smooth(traj[:, 1], window)
    y = smooth(traj[:, 2], window)

    vx = np.gradient(x, t)
    vy = np.gradient(y, t)
    speed = np.hypot(vx, vy)
    if px_per_m:
        speed = speed / px_per_m

    accel = np.gradient(smooth(speed, window), t)
    direction = np.degrees(np.arctan2(vy, vx))
    return {"speed": speed, "accel": accel, "direction": direction}


# ---------------------------------------------------------------------------
# Version « flux » (temps réel) : appelée image par image, n'utilise que le passé
# ---------------------------------------------------------------------------
from collections import deque


def _slope(ts, vs):
    """Pente d'une régression linéaire vs(ts). None si impossible."""
    ts = np.asarray(ts, float)
    vs = np.asarray(vs, float)
    tc = ts - ts.mean()
    den = float((tc ** 2).sum())
    if den < 1e-9:
        return None
    return float((tc * (vs - vs.mean())).sum() / den)


class KinematicsTracker:
    """Vitesse, accélération et direction en flux.

    update(t_s, point) : t_s en secondes ; point = (x, y) en pixels, ou None.
    Les valeurs manquantes donnent None (jamais 0). Un trou de plus de gap_s
    vide l'historique. reset() à appeler entre deux vidéos.
    Vitesse en px/s, ou en m/s si px_per_m est fourni.
    Le résultat est la pente sur les window_s dernières secondes : il porte
    donc un retard d'environ window_s / 2 (le prix du calcul causal).
    """

    def __init__(self, px_per_m=None, window_s=0.3, accel_window_s=0.5,
                 gap_s=0.5, min_points=3, direction_min_speed=None):
        self.px_per_m = px_per_m
        self.window_s = window_s
        self.accel_window_s = accel_window_s
        self.gap_s = gap_s
        self.min_points = min_points
        self.direction_min_speed = direction_min_speed
        self.reset()

    def reset(self):
        self._pts = deque()      # (t, x, y)
        self._spd = deque()      # (t, vitesse)
        self._last_t = None

    def _none(self):
        return {"speed": None, "accel": None, "direction": None}

    def update(self, t_s, point):
        if self._last_t is not None and t_s <= self._last_t:
            return self._none()                      # horodatage non croissant : ignoré
        self._last_t = t_s

        valid = point is not None and np.all(np.isfinite(point))
        if not valid:
            if self._pts and t_s - self._pts[-1][0] > self.gap_s:
                self._pts.clear(); self._spd.clear()  # trou trop long
            return self._none()

        if self._pts and t_s - self._pts[-1][0] > self.gap_s:
            self._pts.clear(); self._spd.clear()
        self._pts.append((t_s, float(point[0]), float(point[1])))
        while self._pts and t_s - self._pts[0][0] > self.window_s:
            self._pts.popleft()
        if len(self._pts) < self.min_points:
            return self._none()

        a = np.array(self._pts)
        vx = _slope(a[:, 0], a[:, 1])
        vy = _slope(a[:, 0], a[:, 2])
        if vx is None or vy is None:
            return self._none()

        speed = float(np.hypot(vx, vy))
        direction = float(np.degrees(np.arctan2(vy, vx)))
        if self.px_per_m:
            speed /= self.px_per_m

        self._spd.append((t_s, speed))
        while self._spd and t_s - self._spd[0][0] > self.accel_window_s:
            self._spd.popleft()
        accel = None
        if len(self._spd) >= self.min_points:
            s = np.array(self._spd)
            accel = _slope(s[:, 0], s[:, 1])

        if self.direction_min_speed is not None and speed < self.direction_min_speed:
            direction = None
        return {"speed": speed, "accel": accel, "direction": direction}

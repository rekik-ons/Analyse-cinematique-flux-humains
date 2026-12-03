"""Construit data/sequences/{train,val,test}.npz à partir de data/labels.csv et data/keypoints/*.npy."""
import csv
from pathlib import Path
import cv2
import numpy as np
import common

CLASSES = {"marche": 0, "course": 1, "immobile": 2, "chute": 3}
TAILLE = 30          # images par séquence
PAS = 5              # décalage entre deux fenêtres
FPS_CIBLE = 30.0     # cadence fixe de toutes les séquences
SEUIL_VIS = 0.5      # en dessous, le point est considéré manquant
MAX_NAN = 0.20       # part de valeurs manquantes tolérée par fenêtre
SEED = 42

kp_dir = Path("data/keypoints")
out_dir = Path("data/sequences")


def preparer_image(kp):
    """Squelette (33, 3) ou None -> vecteur (66,), NaN pour les points manquants."""
    vide = np.full(66, np.nan, np.float32)
    if kp is None:
        return vide
    visible = kp[:, 2] >= SEUIL_VIS          # faux aussi si NaN
    if not visible[[11, 12, 23, 24]].all():  # épaules et hanches : base de la normalisation
        return vide
    norm = common.normalize(kp)              # même fonction que pour la démo
    if norm is None:
        return vide
    norm = np.array(norm, np.float32).reshape(33, 2)
    norm[~visible] = np.nan
    return norm.reshape(-1)


def preparer_fenetre(fenetre):
    """(30, 66) avec NaN -> interpolée dans le temps ; None si plus de 20 % de NaN."""
    ok = np.isfinite(fenetre)
    if (~ok).mean() > MAX_NAN:
        return None
    t = np.arange(len(fenetre))
    res = np.zeros_like(fenetre)             # point jamais visible : reste à 0
    for col in range(fenetre.shape[1]):
        m = ok[:, col]
        if m.any():
            res[:, col] = np.interp(t, t[m], fenetre[m, col])
    return res


def lire_fps(video):
    chemin = Path("data/raw") / f"{video}.mp4"
    cap = cv2.VideoCapture(str(chemin))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        raise RuntimeError(f"Impossible de lire la cadence de {chemin}")
    return fps


def reechantillonner(segment, fps):
    """Ramène un segment à FPS_CIBLE (image la plus proche)."""
    idx = np.round(np.arange(0, len(segment), fps / FPS_CIBLE)).astype(int)
    return segment[idx[idx < len(segment)]]


def repartir(videos_par_classe):
    """Associe chaque vidéo à train, val ou test, classe par classe."""
    rng = np.random.default_rng(SEED)
    split = {}
    for classe, videos in sorted(videos_par_classe.items()):
        videos = sorted(videos)
        rng.shuffle(videos)
        n = len(videos)
        n_test = max(1, round(0.2 * n)) if n >= 2 else 0
        n_val = max(1, round(0.2 * n)) if n >= 3 else 0
        for i, v in enumerate(videos):
            split[v] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        if n < 3:
            print(f"ATTENTION : seulement {n} vidéo(s) pour '{classe}', il en faut au moins 3")
    return split


def main():
    with open("data/labels.csv", newline="", encoding="utf-8-sig") as f:
        lignes = list(csv.DictReader(f))

    videos_par_classe = {}
    for r in lignes:
        r["classe"] = r["classe"].strip().lower()
        if r["classe"] not in CLASSES:
            raise ValueError(f"Classe inconnue dans labels.csv : {r}")
        videos_par_classe.setdefault(r["classe"], set()).add(r["video"])
    for classe in CLASSES:
        if classe not in videos_par_classe:
            print(f"ATTENTION : aucune vidéo pour '{classe}'")

    # Une vidéo avec plusieurs classes (ex. marche puis chute) ne va que dans un seul split :
    # on la range selon sa classe la plus rare.
    principale = {}
    for classe in sorted(videos_par_classe, key=lambda c: len(videos_par_classe[c])):
        for v in videos_par_classe[classe]:
            principale.setdefault(v, classe)
    groupes = {}
    for v, classe in principale.items():
        groupes.setdefault(classe, []).append(v)
    split = repartir(groupes)

    data = {s: {"X": [], "y": [], "vid": []} for s in ("train", "val", "test")}
    cache = {}
    for r in lignes:
        video = r["video"]
        if video not in cache:
            images = [preparer_image(kp) for kp in np.load(kp_dir / f"{video}.npy")]
            cache[video] = np.stack(images), lire_fps(video)
        # frame_fin est incluse
        images, fps = cache[video]
        segment = reechantillonner(images[int(r["frame_debut"]): int(r["frame_fin"]) + 1], fps)
        n_seq = 0
        for debut in range(0, len(segment) - TAILLE + 1, PAS):
            seq = preparer_fenetre(segment[debut: debut + TAILLE])
            if seq is None:
                continue
            d = data[split[video]]
            d["X"].append(seq)
            d["y"].append(CLASSES[r["classe"]])
            d["vid"].append(video)
            n_seq += 1
        print(f"{video:22s} {r['classe']:9s} {split[video]:5s} {n_seq} séquences")

    out_dir.mkdir(parents=True, exist_ok=True)
    bilan = [["split", *CLASSES, "total"]]
    for nom, d in data.items():
        X = np.array(d["X"], np.float32).reshape(-1, TAILLE, 66)
        y = np.array(d["y"], np.int64)
        np.savez_compressed(out_dir / f"{nom}.npz", X=X, y=y, vid=np.array(d["vid"], dtype=str))
        comptes = {c: int((y == i).sum()) for c, i in CLASSES.items()}
        print(f"{nom:5s} X={X.shape} {comptes}")
        bilan.append([nom, *comptes.values(), len(y)])
    with open(out_dir / "equilibre.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(bilan)


if __name__ == "__main__":
    main()

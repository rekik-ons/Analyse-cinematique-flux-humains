"""MLP from scratch (numpy) : entraîne sur data/sequences/{train,val,test}.npz.

L'entrée du modèle reste une séquence (30, 66) ; le MLP en extrait d'abord 135 caractéristiques
de mouvement (vitesses, amplitude, inclinaison du tronc), puis les classe.

Étapes :  1) train -> val/test   2) validation croisée, une vidéo mise de côté à chaque tour
          3) modèle final entraîné sur toutes les vidéos (c'est lui qui sert en démo).
Sorties :
  models/mlp.npz, models/mlp_config.json
  outputs/metrics_mlp.json, outputs/courbes_mlp.png, outputs/confusion_mlp.png

Utilisation en démo :
  from train_mlp import SequenceBuffer, load_model, predict_movement
"""
import json
from pathlib import Path
import numpy as np

CLASSES = ["marche", "course", "immobile", "chute"]   # 0, 1, 2, 3
SEQ_LEN, N_FEAT = 30, 66
N_POINTS = N_FEAT // 2
N_CARAC = 2 * N_POINTS + N_FEAT + 3             # 33 + 33 + 66 + 3 = 135
HIDDEN = (64, 32)
DROPOUT = 0.3
LR = 1e-3
L2 = 1e-3
EPOCHS = 150          # nombre fixe : la validation est trop petite pour arrêter l'entraînement
BATCH = 32
SEED = 42
AUG_ROT_DEG = 8.0     # rotation aléatoire maximale (degrés), la même pour toute la séquence
AUG_DECALAGE = 0.02   # décalage constant de chaque point sur la séquence (variation de posture)
AUG_ECHELLE = 0.05    # variation de taille (±5 %)

SEQ_DIR = Path("data/sequences")
MODEL_DIR = Path("models")
OUT_DIR = Path("outputs")


# --------------------------------------------------------------------- réseau
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes, rng=None):
        rng = rng or np.random.default_rng(SEED)
        self.sizes = list(sizes)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X, dropout=0.0, rng=None):
        acts, masks = [X], []
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if i < len(self.W) - 1:
                a = np.maximum(z, 0)
                if dropout > 0:
                    m = (rng.random(a.shape) >= dropout) / (1 - dropout)
                    a = a * m
                    masks.append(m)
                else:
                    masks.append(None)
                acts.append(a)
            else:
                a = z
        return a, acts, masks

    def predict_proba(self, X):
        return softmax(self.forward(X)[0])

    def backward(self, acts, masks, probs, y, sample_w):
        """Gradients de la perte (entropie croisée pondérée) + L2."""
        n = len(y)
        delta = probs.copy()
        delta[np.arange(n), y] -= 1
        delta *= (sample_w / n)[:, None]
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta + L2 * self.W[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = delta @ self.W[i].T
                delta = delta * (acts[i] > 0)
                if masks[i - 1] is not None:
                    delta = delta * masks[i - 1]
        return gW, gb


class Adam:
    def __init__(self, params, lr=LR, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


# ------------------------------------------------------------- données/métriques
def charger(nom):
    d = np.load(SEQ_DIR / f"{nom}.npz")
    return d["X"].reshape(len(d["X"]), -1).astype(np.float64), d["y"].astype(int), d["vid"].astype(str)


def caracteristiques(X):
    """(n, 1980) -> (n, 135) :
    - vitesse moyenne et maximale de chaque point (33 + 33) ;
    - amplitude du mouvement : écart-type de chaque coordonnée (66) ;
    - inclinaison du tronc par rapport à la verticale : moyenne, maximum, variation (3), utile pour la chute.
    On n'utilise pas les positions moyennes : elles permettraient de reconnaître la vidéo au lieu du mouvement."""
    n = len(X)
    pts = X.reshape(n, SEQ_LEN, N_POINTS, 2)
    vit = np.linalg.norm(np.diff(pts, axis=1), axis=-1)               # (n, 29, 33)
    epaules = (pts[:, :, 11] + pts[:, :, 12]) / 2                     # hanches = (0, 0) après normalisation
    angle = np.degrees(np.arctan2(epaules[..., 0], -epaules[..., 1]))  # 0 = debout, 90 = couché
    return np.concatenate([vit.mean(axis=1), vit.max(axis=1), pts.std(axis=1).reshape(n, -1),
                           np.abs(angle).mean(axis=1, keepdims=True) / 90,
                           np.abs(angle).max(axis=1, keepdims=True) / 90,
                           angle.std(axis=1, keepdims=True) / 90], axis=1)


def augmenter(X, rng):
    """Augmentation légère, identique pour toutes les images d'une séquence :
    petite rotation, variation de taille et décalage de posture.
    On n'ajoute pas de bruit image par image : il simulerait un mouvement qui n'existe pas."""
    n = len(X)
    pts = X.reshape(n, SEQ_LEN, N_POINTS, 2)
    ang = np.deg2rad(rng.uniform(-AUG_ROT_DEG, AUG_ROT_DEG, n))
    c, s = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    x, y = pts[..., 0], pts[..., 1]
    pts = np.stack([c * x - s * y, s * x + c * y], axis=-1)
    pts = pts * rng.uniform(1 - AUG_ECHELLE, 1 + AUG_ECHELLE, (n, 1, 1, 1))
    pts = pts + rng.normal(0, AUG_DECALAGE, (n, 1, N_POINTS, 2))
    return pts.reshape(n, -1)


def poids_classes(y):
    """Poids inversement proportionnels à la fréquence (classes présentes seulement)."""
    comptes = np.bincount(y, minlength=len(CLASSES))
    presentes = comptes > 0
    w = np.zeros(len(CLASSES))
    w[presentes] = len(y) / (presentes.sum() * comptes[presentes])
    return w


def perte(model, X, y, cw):
    p = model.predict_proba(X)
    return float(np.mean(-np.log(p[np.arange(len(y)), y] + 1e-12) * cw[y]))


def matrice_confusion(y, pred):
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    return cm


def metriques(y, pred):
    cm = matrice_confusion(y, pred)
    par_classe, f1s = {}, []
    for i, nom in enumerate(CLASSES):
        support = int(cm[i].sum())
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        par_classe[nom] = {"precision": round(prec, 3), "rappel": round(rec, 3),
                           "f1": round(f1, 3), "support": support}
        if support:
            f1s.append(f1)
    return {"accuracy": round(float((y == pred).mean()), 3),
            "f1_macro_classes_presentes": round(float(np.mean(f1s)), 3),
            "par_classe": par_classe, "confusion": cm.tolist()}


def afficher(nom, m):
    print(f"\n== {nom} : accuracy {m['accuracy']:.3f} | F1 macro (classes présentes) {m['f1_macro_classes_presentes']:.3f}")
    for c, v in m["par_classe"].items():
        print(f"  {c:9s} précision {v['precision']:.2f}  rappel {v['rappel']:.2f}  F1 {v['f1']:.2f}  (n={v['support']})")
    print("  matrice de confusion (lignes = vrai, colonnes = prédit) :")
    for c, ligne in zip(CLASSES, m["confusion"]):
        print(f"    {c:9s}", ligne)


# ----------------------------------------------------------------- entraînement
def predire(model, X):
    return model.predict_proba((caracteristiques(X) - model.mean) / model.std)


def ajuster(X, y, rng, suivi=None, epochs=EPOCHS):
    """Entraîne un MLP sur X (n, 1980). `suivi` = (Xval, yval) pour tracer les courbes."""
    F = caracteristiques(X)
    mean, std = F.mean(axis=0), F.std(axis=0)
    std[std < 1e-6] = 1.0
    cw = poids_classes(y)
    model = MLP([N_CARAC, *HIDDEN, len(CLASSES)], rng)
    model.mean, model.std = mean, std
    opt = Adam(model.W + model.b)
    Ftr = (F - mean) / std
    if suivi is not None:
        Fva = (caracteristiques(suivi[0]) - mean) / std
        cw_val = np.where(np.bincount(suivi[1], minlength=len(CLASSES)) > 0, cw, 0)
    historique = []
    for ep in range(epochs):
        ordre = rng.permutation(len(y))
        for k in range(0, len(ordre), BATCH):
            idx = ordre[k:k + BATCH]
            Fb = (caracteristiques(augmenter(X[idx], rng)) - mean) / std
            logits, acts, masks = model.forward(Fb, DROPOUT, rng)
            gW, gb = model.backward(acts, masks, softmax(logits), y[idx], cw[y[idx]])
            opt.step(gW + gb)
        if suivi is not None:
            historique.append((perte(model, Ftr, y, cw), perte(model, Fva, suivi[1], cw_val),
                               (model.predict_proba(Ftr).argmax(1) == y).mean(),
                               (model.predict_proba(Fva).argmax(1) == suivi[1]).mean()))
            if ep % 25 == 0:
                print(f"epoch {ep:3d} | perte train {historique[-1][0]:.3f} | perte val {historique[-1][1]:.3f}"
                      f" | acc train {historique[-1][2]:.3f} | acc val {historique[-1][3]:.3f}")
    return model, historique


def entrainer():
    rng = np.random.default_rng(SEED)
    Xtr, ytr, vtr = charger("train")
    Xva, yva, vva = charger("val")
    Xte, yte, vte = charger("test")

    print("== 1. Entraînement sur train, évaluation sur val et test")
    model, historique = ajuster(Xtr, ytr, rng, suivi=(Xva, yva))
    resultats = {}
    for nom, X, y in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)):
        resultats[nom] = metriques(y, predire(model, X).argmax(1))
        afficher(nom, resultats[nom])

    print("\n== 2. Validation croisée : une vidéo mise de côté à chaque tour")
    Xall, yall = np.concatenate([Xtr, Xva, Xte]), np.concatenate([ytr, yva, yte])
    vall = np.concatenate([vtr, vva, vte])
    preds = np.zeros(len(yall), int)
    for v in np.unique(vall):
        m = vall == v
        mod, _ = ajuster(Xall[~m], yall[~m], np.random.default_rng(SEED))
        preds[m] = predire(mod, Xall[m]).argmax(1)
        print(f"  {v:20s} ({CLASSES[yall[m][0]]:8s}) accuracy {(preds[m] == yall[m]).mean():.2f}")
    resultats["validation_croisee"] = metriques(yall, preds)
    afficher("validation croisée (toutes les vidéos)", resultats["validation_croisee"])

    print("\n== 3. Modèle final entraîné sur toutes les vidéos")
    final, _ = ajuster(Xall, yall, np.random.default_rng(SEED))
    sauver(final, resultats, historique)
    return final


def sauver(model, resultats, historique):
    MODEL_DIR.mkdir(exist_ok=True); OUT_DIR.mkdir(exist_ok=True)
    arrays = {"mean": model.mean, "std": model.std}
    for i, (W, b) in enumerate(zip(model.W, model.b)):
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    np.savez(MODEL_DIR / "mlp.npz", **arrays)
    config = {"format": "numpy npz (MLP from scratch)", "poids": "models/mlp.npz",
              "entree": "séquence (30, 66) -> 135 caractéristiques de mouvement",
              "input_dim": N_CARAC, "seq_len": SEQ_LEN, "n_features": N_FEAT,
              "layers": model.sizes, "activation": "relu", "classes": CLASSES}
    (MODEL_DIR / "mlp_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "metrics_mlp.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = np.array(historique)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(h[:, 0], label="train"); ax[0].plot(h[:, 1], label="val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("perte"); ax[0].set_title("Perte"); ax[0].legend()
        ax[1].plot(h[:, 2], label="train"); ax[1].plot(h[:, 3], label="val")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].set_title("Accuracy")
        ax[1].set_ylim(0, 1.02); ax[1].legend()
        fig.tight_layout(); fig.savefig(OUT_DIR / "courbes_mlp.png", dpi=150); plt.close(fig)

        cm = np.array(resultats["validation_croisee"]["confusion"])
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4), CLASSES, rotation=45); ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("prédit"); ax.set_ylabel("vrai"); ax.set_title("Validation croisée par vidéo")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        fig.tight_layout(); fig.savefig(OUT_DIR / "confusion_mlp.png", dpi=150); plt.close(fig)
    except ImportError:
        print("matplotlib absent : figure non créée")
    print(f"\nModèle sauvegardé dans {MODEL_DIR}/ ; métriques dans {OUT_DIR}/")


# -------------------------------------------------------- utilisation en démo
def load_model(chemin=MODEL_DIR / "mlp.npz"):
    d = np.load(chemin)
    n = sum(1 for k in d.files if k.startswith("W"))
    sizes = [d["W0"].shape[0]] + [d[f"W{i}"].shape[1] for i in range(n)]
    model = MLP(sizes)
    model.W = [d[f"W{i}"] for i in range(n)]
    model.b = [d[f"b{i}"] for i in range(n)]
    model.mean, model.std = d["mean"], d["std"]
    return model


class SequenceBuffer:
    """Fenêtre glissante pour la démo : 1 seconde, ré-échantillonnée à 30 images/s
    d'après les timestamps, puis préparée comme à l'entraînement (mêmes fonctions que
    build_sequences.py : visibilité < 0,5, normalisation, interpolation, rejet > 20 % de NaN).
    La cadence réelle de la caméra n'a donc pas d'importance."""
    MAX_MANQUANTES_CONSECUTIVES = 5
    TOLERANCE_MS = 100          # écart maximal entre l'instant voulu et l'image la plus proche

    def __init__(self):
        from collections import deque
        import build_sequences as bs          # import ici : l'entraînement n'a pas besoin d'OpenCV
        self.bs = bs
        self.buf = deque()                    # (timestamp_ms, vecteur (66,))
        self.missing = 0
        self._n = 0

    def reset(self):
        """À appeler au début d'une nouvelle vidéo / source."""
        self.buf.clear(); self.missing = 0; self._n = 0

    def push(self, kp, visibility=None, timestamp_ms=None):
        """kp : (33, 2) [x, y] avec `visibility` (33,), ou (33, 3) [x, y, visibilité], ou None si personne.
        timestamp_ms : instant de l'image en ms (s'il manque, on suppose 30 images/s).
        Renvoie (30, 66) quand la fenêtre est prête et exploitable, sinon None."""
        step = 1000.0 / self.bs.FPS_CIBLE
        if timestamp_ms is None:
            self._n += 1
            timestamp_ms = self._n * step
        if kp is None:
            self.missing += 1
            if self.missing > self.MAX_MANQUANTES_CONSECUTIVES:
                self.buf.clear()
                return None
            if not self.buf:
                return None
            ligne = np.full(N_FEAT, np.nan, np.float32)             # image manquante, interpolée ensuite
        else:
            self.missing = 0
            kp = np.asarray(kp, np.float32)
            if kp.shape[1] == 2:
                if visibility is None:
                    raise ValueError("kp (33, 2) fourni sans visibilité : passer visibility=detector.visibility")
                kp = np.column_stack([kp, np.asarray(visibility, np.float32)])
            ligne = self.bs.preparer_image(kp)
        self.buf.append((float(timestamp_ms), ligne))
        while self.buf[0][0] < timestamp_ms - 2000:                 # on garde 2 s d'historique
            self.buf.popleft()

        duree = (SEQ_LEN - 1) * step
        if timestamp_ms - self.buf[0][0] < duree - step / 2:
            return None                                             # pas encore 1 seconde d'historique
        ts = np.array([t for t, _ in self.buf])
        lignes = np.stack([v for _, v in self.buf])
        cibles = timestamp_ms - duree + np.arange(SEQ_LEN) * step
        idx = np.abs(ts[None, :] - cibles[:, None]).argmin(axis=1)
        fenetre = lignes[idx].copy()
        fenetre[np.abs(ts[idx] - cibles) > self.TOLERANCE_MS] = np.nan
        return self.bs.preparer_fenetre(fenetre)                    # None si plus de 20 % de NaN


def predict_movement(model, seq):
    """seq (30, 66), préparée comme à l'entraînement -> (classe, probabilité)."""
    proba = predire(model, np.asarray(seq, np.float64).reshape(1, -1))[0]
    return int(proba.argmax()), float(proba.max())


if __name__ == "__main__":
    entrainer()

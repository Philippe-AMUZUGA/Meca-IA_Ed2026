"""Jeu simulé « pièces 8 × 8 » : écrit MecaIA-Pieces_8x8.xlsx et sa fiche.

Une rondelle (disque percé) vue par une caméra de 8 × 8 pixels, avec cinq défauts de forme ou de dimension.
Chaque image est rendue par sur-échantillonnage 8 × 8 puis moyenne, avec position, éclairage et bruit variables.
Graine fixée : deux exécutions écrivent le même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Pieces_8x8", "type_defaut", 4000, 2041
DOSSIER = Path(__file__).parent / "donnees_refaites"
TYPES = ["aucun", "diametre", "decentrage", "ovalisation", "percage", "ebrechure"]
BRUIT, DECALAGE, ECH, SUR = 10, 1.3, 0.8, 8   # bruit du capteur (niveaux), décalage maximal (pixels), échelle de la pièce, sur-échantillonnage
R_NOM, H_NOM = 2.6 * ECH, 0.9 * ECH            # rayon extérieur et rayon du perçage nominaux, pixels
TOL = dict(R=0.20 * ECH, h=0.20 * ECH, exc=0.30 * ECH, ovale=1.07)   # tolérances de conformité (pixels, rapport d'axes)
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Type de défaut et paramètres géométriques de chaque pièce, en pixels
t = rng.choice(len(TYPES), size=N, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
signe, u = rng.choice([-1, 1], N), rng.uniform(0.0, 1.0, N)
R = R_NOM + rng.normal(0, 0.06 * ECH, N) + (t == 1) * signe * (0.35 + 0.25 * u) * ECH   # rayon extérieur
h = H_NOM + rng.normal(0, 0.05 * ECH, N)                                                  # rayon du perçage
h = np.where(t == 4, np.where(signe < 0, 0.25 + 0.25 * u, 1.35 + 0.25 * u) * ECH, h)      # perçage hors cote
exc = np.abs(rng.normal(0, 0.07 * ECH, N)) + (t == 2) * (0.45 + 0.30 * u) * ECH           # excentration du perçage
ovale = 1 + np.abs(rng.normal(0, 0.015, N)) + (t == 3) * (0.10 + 0.12 * u)                # rapport des demi-axes
echan = (t == 5) * (0.55 + 0.30 * u) * ECH                                                # rayon de l'ébréchure sur la rive
phi, psi, omega = rng.uniform(0, 2 * np.pi, (3, N))                  # directions de l'écart, de l'ovale, de l'ébréchure
cx, cy = 3.5 + rng.uniform(-DECALAGE, DECALAGE, N), 3.5 + rng.uniform(-DECALAGE, DECALAGE, N)   # position dans le champ

# 2. Rendu : disque (ellipse) percé et ébréché, moyenné par pixel, puis éclairage, fond et bruit du capteur
g = (np.arange(8 * SUR) + 0.5) / SUR
X, Y = np.meshgrid(g, g)


def rendre(i):
    """Taux de couverture de la pièce dans chacun des 8 × 8 pixels, pour les images i."""
    p = {k: v[i][:, None, None] for k, v in dict(cx=cx, cy=cy, R=R, h=h, exc=exc, ov=ovale, ec=echan, phi=phi, psi=psi, om=omega).items()}
    x, y = X[None] - p["cx"], Y[None] - p["cy"]
    a, b = p["R"] * np.sqrt(p["ov"]), p["R"] / np.sqrt(p["ov"])
    u_, v_ = x * np.cos(p["psi"]) + y * np.sin(p["psi"]), -x * np.sin(p["psi"]) + y * np.cos(p["psi"])
    dehors = (u_ / a) ** 2 + (v_ / b) ** 2 <= 1
    trou = (x - p["exc"] * np.cos(p["phi"])) ** 2 + (y - p["exc"] * np.sin(p["phi"])) ** 2 <= p["h"] ** 2
    cran = (x - p["R"] * np.cos(p["om"])) ** 2 + (y - p["R"] * np.sin(p["om"])) ** 2 <= p["ec"] ** 2
    return (dehors & ~trou & ~cran).reshape(len(i), 8, SUR, 8, SUR).mean(axis=(2, 4))


couverture = np.concatenate([rendre(np.arange(k, min(k + 500, N))) for k in range(0, N, 500)])
fond = rng.normal(25, 5, N)[:, None, None]
piece = 200 * rng.normal(1, 0.08, N)[:, None, None]                                  # éclairage variable
image = np.clip(fond + (piece - fond) * couverture + rng.normal(0, BRUIT, (N, 8, 8)), 0, 255).round().astype(int)

# 3. Tableau : 64 pixels en lecture ligne par ligne, conformité, type de défaut
df = pd.DataFrame(image.reshape(N, 64), columns=[f"p{k:02d}" for k in range(64)])
df["conforme"] = (t == 0).astype(int)
df[CIBLE] = np.array(TYPES)[t]

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("p00 à p63", "niveau de gris", "pixels de l'image 8 × 8, ligne par ligne : p00 en haut à gauche, p07 en haut à droite, p63 en bas à droite ; 0 noir, 255 blanc"),
    ("conforme", "0 ou 1", "1 si la pièce respecte toutes les tolérances"),
    (CIBLE, "catégorie", "aucun, diametre, decentrage, ovalisation, percage ou ebrechure"),
]
fr = lambda x: f"{x:.2f}".replace(".", ",")                                  # nombre à la française
e = lambda a, b: f"{fr(a * ECH)} à {fr(b * ECH)}"                           # longueur de défaut à l'échelle ECH, en pixels
i0 = int(np.argmax(t == 0))                                                  # première pièce conforme, montrée en exemple
ligne_md = lambda cellules: "| " + " | ".join(str(c) for c in cellules) + " |"
exemple = "\n".join([ligne_md(f"c{c}" for c in range(8)), ligne_md(["---"] * 8)] + [ligne_md(image[i0, r]) for r in range(8)])
verite = (
    f"Vérité connue : rondelle de rayon extérieur {fr(R_NOM)} pixels et de perçage {fr(H_NOM)} pixel, claire sur fond sombre "
    f"(fond 25, pièce 200 niveaux de gris, éclairage à 8 % près, bruit du capteur de {BRUIT} niveaux), position tirée à ±{DECALAGE} pixel "
    f"dans le champ, orientation quelconque. Tolérances : rayon et perçage ±{fr(0.2 * ECH)}, excentration {fr(0.3 * ECH)}, rapport des axes 1,07, "
    f"aucune ébréchure. Défauts : diametre (rayon écarté de {e(0.35, 0.60)}, en plus ou en moins), decentrage (perçage excentré de {e(0.45, 0.75)}), "
    f"ovalisation (rapport des axes de 1,10 à 1,22), percage (rayon de {e(0.25, 0.50)} ou de {e(1.35, 1.60)}), "
    f"ebrechure (disque de rayon {e(0.55, 0.85)} retiré sur la rive, à un angle quelconque). "
    "Répartition : 50 % de pièces conformes, 10 % pour chaque défaut. Jeu complet, sans case vide, 66 colonnes. "
    "Deux cibles : `conforme` (classification binaire) et `type_defaut` (six classes).\n\n"
    f"Exemple, ligne {i0 + 2} du classeur (pièce conforme), image 8 × 8 en niveaux de gris, une ligne du tableau par ligne de pixels :\n\n{exemple}"
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : type de défaut, six classes (seconde cible : `conforme`, 0 ou 1)",
             "classification d'images, conformité et type de défaut",
             f"jeu simulé, rendu géométrique d'une rondelle avec défauts de forme et de dimension, graine {GRAINE}",
             "Une ligne est l'image 8 × 8 d'une pièce vue par une caméra de contrôle.", colonnes, verite, avec_apercu=True)

# 5. Contrôle de la vérité : le type annoncé est celui que donnent les tolérances appliquées aux paramètres vrais
hors = [abs(R - R_NOM) > TOL["R"], exc > TOL["exc"], ovale > TOL["ovale"], abs(h - H_NOM) > TOL["h"], echan > 0]  # ordre de TYPES
type_loi = np.where(np.any(hors, axis=0), 1 + np.argmax(hors, axis=0), 0)
coherence = (type_loi == t).mean()
assert coherence > 0.99, f"types incohérents avec les tolérances : {coherence:.3f}"

# 6. Calibration (25 % en test, découpage stratifié sur le type) : réseau dense de scikit-learn sur les 64 pixels
X, y = df.iloc[:, :64], df[[CIBLE, "conforme"]]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y[CIBLE])
reseau = lambda: make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=1e-2, early_stopping=True, n_iter_no_change=15, max_iter=300, random_state=0))
exact = {c: accuracy_score(y_test[c], reseau().fit(X_app, y_app[c]).predict(X_test)) for c in (CIBLE, "conforme")}
print(f"{xlsx.name} : {df.shape[0]} lignes, {df.size} cellules, md5 {hashlib.md5(octets).hexdigest()}, conformes {df['conforme'].mean():.3f}")
print(f"Exactitude du modèle simple (réseau dense), type de défaut (test) : {exact[CIBLE]:.3f} ; conformité (test) : {exact['conforme']:.3f}")
print(f"Exactitude plafond de la loi sur les paramètres vrais (type) : {coherence:.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

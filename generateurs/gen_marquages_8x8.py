"""Jeu simulé « marquages 8 × 8 » : écrit MecaIA-Marquages_8x8.xlsx et sa fiche.

Un chiffre marqué sur une pièce en matrice de points 5 × 7 (micropercussion), vu par une caméra de lecture de 8 × 8 pixels.
Chaque image est rendue à partir des points du chiffre, avec position, rotation, inclinaison, pas de matrice, points
manquants, éclairage et bruit variables. Graine fixée : deux exécutions écrivent le même fichier.
"""
import hashlib, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

warnings.filterwarnings("ignore")                       # l'avertissement de convergence du réseau de calibration

NOM, CIBLE, N, GRAINE = "Marquages_8x8", "chiffre", 4000, 2052
DOSSIER = Path(__file__).parent / "donnees_refaites"
DECALAGE, ROTATION, BRUIT, MANQUANTS, PARASITES = 1.8, 0.20, 0.12, 0.08, 0.02   # pixels, radians, bruit (part du blanc), points absents, taches
CHIFFRES = [  # matrice de points 5 colonnes × 7 lignes de chaque chiffre : # point percuté, . fond
    [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."], ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"], ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."], ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."], ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."], [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."]]
NB_POINTS = [sum(ligne.count("#") for ligne in c) for c in CHIFFRES]   # points percutés de chaque chiffre
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Points de chaque chiffre, centrés sur la matrice, en pas de matrice
points, present = np.zeros((10, 35, 2)), np.zeros((10, 35), bool)
for c, lignes in enumerate(CHIFFRES):
    lit = [(j - 2, i - 3) for i, ligne in enumerate(lignes) for j, car in enumerate(ligne) if car == "#"]
    points[c, :len(lit)], present[c, :len(lit)] = lit, True

# 2. Tirage des chiffres (400 par classe) et des conditions de lecture de chaque image
chiffre = rng.permutation(np.repeat(np.arange(10), N // 10))
actif = present[chiffre] & (rng.random((N, 35)) > MANQUANTS)                # points percutés et présents
pas = rng.uniform(0.80, 1.00, N)                                            # pas de la matrice, pixels
theta, cisaille = rng.uniform(-ROTATION, ROTATION, N), rng.uniform(-0.15, 0.15, N)
rayon = rng.uniform(0.38, 0.62, N)                                          # rayon d'un point, pixels
cx, cy = 3.5 + rng.uniform(-DECALAGE, DECALAGE, (2, N))                     # position du centre du chiffre dans le champ

# 3. Rendu : chaque point est une tache gaussienne ; somme, éclairage, bruit du capteur et taches parasites
u, w = (points[chiffre][..., 0] + cisaille[:, None] * points[chiffre][..., 1]) * pas[:, None], points[chiffre][..., 1] * pas[:, None]
x = np.cos(theta)[:, None] * u - np.sin(theta)[:, None] * w + cx[:, None]
y = np.sin(theta)[:, None] * u + np.cos(theta)[:, None] * w + cy[:, None]
gx, gy = np.meshgrid(np.arange(8), np.arange(8))
d2 = (gx[None, None] - x[:, :, None, None]) ** 2 + (gy[None, None] - y[:, :, None, None]) ** 2
image = (actif[:, :, None, None] * np.exp(-d2 / (2 * rayon[:, None, None, None] ** 2))).sum(axis=1)
image = np.clip(image, 0, 1) * rng.uniform(0.6, 1.0, N)[:, None, None]
image = image + rng.normal(0, BRUIT, (N, 8, 8)) + (rng.random((N, 8, 8)) < PARASITES) * rng.uniform(0.2, 0.6, (N, 8, 8))
image = (np.clip(image, 0, 1) * 255).round().astype(int)

# 3 bis. Tableau : 64 pixels en lecture ligne par ligne, puis le chiffre
df = pd.DataFrame(image.reshape(N, 64), columns=[f"p{k:02d}" for k in range(64)])
df[CIBLE] = chiffre
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [("p00 à p63", "niveau de gris", "pixels de l'image 8 × 8, ligne par ligne : p00 en haut à gauche, p07 en haut à droite, p63 en bas à droite ; 0 noir, 255 blanc"),
            (CIBLE, "0 à 9", "chiffre marqué sur la pièce (cible)")]
fr = lambda x: f"{x:.2f}".replace(".", ",")                                  # nombre à la française
i0 = int(np.argmax(chiffre == 4))                                            # première image du chiffre 4, montrée en exemple
ligne_md = lambda cellules: "| " + " | ".join(str(c) for c in cellules) + " |"
exemple = "\n".join([ligne_md(f"c{c}" for c in range(8)), ligne_md(["---"] * 8)] + [ligne_md(image[i0, r]) for r in range(8)])
verite = (
    f"Vérité connue : chiffre en matrice de points 5 × 7 (35 emplacements, de {min(NB_POINTS)} à {max(NB_POINTS)} points percutés selon le chiffre), pas de matrice tiré "
    "entre 0,80 et 1,00 pixel, rotation de ±0,20 radian, inclinaison de ±0,15, rayon d'un point entre 0,38 et 0,62 pixel, centre du chiffre "
    f"tiré à ±{fr(DECALAGE)} pixel dans le champ. Chaque point manque avec une probabilité de 8 % ; l'éclairage est tiré entre 60 et 100 % du blanc, "
    f"le bruit du capteur est gaussien (écart type {fr(BRUIT)} du blanc) et 2 % des pixels portent une tache parasite. Répartition : 400 images par chiffre, jeu "
    f"complet, sans case vide, 65 colonnes.\n\nExemple, ligne {i0 + 2} du classeur (chiffre 4), image 8 × 8 en niveaux de gris, une ligne du tableau par ligne de pixels :\n\n{exemple}")
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : chiffre marqué sur la pièce, dix classes de 0 à 9", "classification d'images, lecture d'un marquage",
             f"jeu simulé, rendu d'un chiffre en matrice de points 5 × 7 (marquage par micropercussion), graine {GRAINE}",
             "Une ligne est l'image 8 × 8 d'un marquage vu par une caméra de lecture.", colonnes, verite, avec_apercu=True)

# 5. Calibration (25 % en test, stratifié) : réseau dense de scikit-learn sur les 64 pixels standardisés
X, y = df.iloc[:, :64], df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
reseau = make_pipeline(StandardScaler(), MLPClassifier(random_state=42)).fit(X_app, y_app)
exact = accuracy_score(y_test, reseau.predict(X_test))
# 6. Contrôles : classes équilibrées, pixels entiers de 0 à 255, plus d'encre sur un 8 que sur un 1 (image lisible)
assert (np.bincount(chiffre) == N // 10).all() and image.min() >= 0 and image.max() <= 255, "jeu mal formé"
assert image[chiffre == 8].mean() > image[chiffre == 1].mean(), "le 8 doit porter plus de points que le 1"
print(f"{xlsx.name} : {df.shape[0]} lignes, {df.size} cellules, md5 {hashlib.md5(octets).hexdigest()}")
print(f"Exactitude du modèle simple (réseau dense, pixels standardisés), test : {exact:.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

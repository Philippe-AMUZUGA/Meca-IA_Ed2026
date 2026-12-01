"""Jeu simulé « rugosité en tournage » : écrit MecaIA-Rugosite_Tournage.xlsx et sa fiche.

Profil théorique Ra = 1000 f^2 / (32 r) (f en mm/tr, r en mm), arête rapportée à basse vitesse, usure de l'outil,
lubrification, et 3 % de mesures aberrantes (copeau enroulé, vibration). Graine fixée : même fichier à chaque passage.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Rugosite_Tournage", "rugosite_Ra_um", 600, 2044
DOSSIER = Path(__file__).parent / "donnees_refaites"
LUBRIFICATION = {"sec": 1.0, "emulsion": 0.85, "huile": 0.72}    # facteur sur la rugosité
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Passes de finition : lubrification, vitesse de coupe, avance, rayon de bec, profondeur de passe, usure de l'outil
lub = rng.choice(list(LUBRIFICATION), size=N, p=[0.3, 0.4, 0.3])
Vc = rng.uniform(80, 400, N)                          # vitesse de coupe, m/min
f = np.exp(rng.uniform(np.log(0.05), np.log(0.30), N))   # avance par tour, mm/tr
r = rng.choice([0.4, 0.8, 1.2], size=N)               # rayon de bec de la plaquette, mm
ap = rng.uniform(0.2, 3.0, N)                         # profondeur de passe, mm, sans effet sur Ra en finition
VB = rng.uniform(0, 0.35, N)                          # usure en dépouille, mm

# 2. Loi : profil théorique, arête rapportée, plancher d'usure en quadrature, lubrification ; dispersion et aberrations
bue = 1 + 0.8 * np.exp(-(Vc - 60) / 45)               # arête rapportée : plus de rugosité à basse vitesse
Ra_loi = np.array([LUBRIFICATION[k] for k in lub]) * np.sqrt((31.25 * f**2 / r * bue) ** 2 + (0.15 + 1.5 * VB) ** 2)   # µm
aberrant = rng.random(N) < 0.03
Ra = Ra_loi * rng.lognormal(0, 0.06, N) * np.where(aberrant, rng.uniform(1.5, 2.3, N), 1.0)

# 3. Tableau au format du relevé de contrôle, quelques cases non relevées
df = pd.DataFrame({
    "lubrification": lub,
    "vitesse_coupe_m_min": Vc.round(0),
    "avance_mm_tr": f.round(3),
    "rayon_bec_mm": r,
    "profondeur_passe_mm": ap.round(2),
    "usure_VB_mm": VB.round(2),
    CIBLE: Ra.round(2),
})
df.loc[rng.random(N) < 0.04, "usure_VB_mm"] = np.nan
df.loc[rng.random(N) < 0.02, "profondeur_passe_mm"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("lubrification", "catégorie", "sec, emulsion ou huile"),
    ("vitesse_coupe_m_min", "m/min", "vitesse de coupe Vc"),
    ("avance_mm_tr", "mm/tr", "avance par tour f"),
    ("rayon_bec_mm", "mm", "rayon de bec r de la plaquette : 0,4, 0,8 ou 1,2"),
    ("profondeur_passe_mm", "mm", "profondeur de passe, sans effet sur Ra"),
    ("usure_VB_mm", "mm", "usure en dépouille de la plaquette"),
    (CIBLE, "µm", "rugosité arithmétique Ra mesurée au rugosimètre"),
]
verite = (
    "Vérité connue : Ra = k √((1000 f² / (32 r) · b)² + (0,15 + 1,5 VB)²), avec b = 1 + 0,8 exp(−(Vc − 60) / 45) (arête rapportée) "
    "et k = 1 (sec), 0,85 (émulsion) ou 0,72 (huile). Dispersion de la mesure : 6 % (log-normale). Aberrations : 3 % des lignes, "
    "rugosité multipliée par 1,5 à 2,3 (copeau enroulé, vibration). Cases non relevées : 4 % des usures, 2 % des profondeurs de passe."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : rugosité Ra de la surface tournée, µm", "régression non linéaire, mesures aberrantes",
             f"jeu simulé, rugosité théorique de tournage Ra = f² / (32 r) avec usure et arête rapportée, graine {GRAINE}",
             "Une ligne est une passe de finition au tour.", colonnes, verite)

# 5. Calibration : régression linéaire (25 % en test) ; machine à vecteurs de support en information
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
colonnes_x = make_column_transformer((OneHotEncoder(), ["lubrification"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, LinearRegression()).fit(X_app, y_app)
noyau = make_pipeline(colonnes_x, StandardScaler(), SVR(C=3, epsilon=0.1, gamma=0.1)).fit(X_app, y_app)
sain = ~aberrant[y_test.index]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, aberrantes {aberrant.mean():.3f}")
print(f"R2 du modèle simple (test) : {r2_score(y_test, simple.predict(X_test)):.3f}")
print(f"R2 plafond de la loi sans bruit (test) : {r2_score(y_test, Ra_loi[y_test.index]):.3f} ; hors aberrations : {r2_score(y_test[sain], Ra_loi[y_test.index][sain]):.3f}")
print(f"Pour information, SVR à noyau gaussien (test) : {r2_score(y_test, noyau.predict(X_test)):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

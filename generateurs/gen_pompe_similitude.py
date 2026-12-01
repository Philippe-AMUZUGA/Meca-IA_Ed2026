"""Jeu simulé « pompe centrifuge et similitude » : écrit MecaIA-Pompe_Similitude.xlsx et sa fiche.

Lois de similitude en coefficients sans dimension : psi = g H / (N D)^2 = psi0 (1 - (phi / phi_max)^2), phi = Q / (N D^3),
puissance P = rho g Q H / eta, avec effet d'échelle et fluide visqueux. Graine fixée : même fichier à chaque passage.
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
from sklearn.preprocessing import OneHotEncoder

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Pompe_Similitude", "puissance_kW", 800, 2045
DOSSIER = Path(__file__).parent / "donnees_refaites"
G, PSI0, PHI_MAX, PHI_BEP, ETA_MAX = 9.81, 4.4, 0.080, 0.045, 0.80   # pesanteur, coefficients de la roue de référence
FLUIDES = {"eau": (1000.0, 1.00, 1.00), "huile": (870.0, 0.95, 0.82)}  # masse volumique kg/m3, facteurs de hauteur et de rendement
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Points de fonctionnement : fluide, diamètre de roue, vitesse, débit réduit phi = Q / (N D^3)
fluide = rng.choice(list(FLUIDES), size=N, p=[0.6, 0.4])
D = rng.uniform(0.15, 0.32, N)                 # diamètre de la roue, m
n_tr_min = rng.uniform(1200, 3600, N)          # vitesse de rotation, tr/min
phi = rng.uniform(0.010, 0.065, N)             # coefficient de débit
rho, c_h, c_eta = np.array([FLUIDES[k] for k in fluide]).T

# 2. Lois : hauteur de la parabole, rendement en cloche avec effet d'échelle, puissance à l'arbre
n_s = n_tr_min / 60                              # vitesse, tr/s
Q = phi * n_s * D**3                             # débit, m3/s
H_loi = PSI0 * (1 - (phi / PHI_MAX) ** 2) * (n_s * D) ** 2 / G * c_h                   # m, meilleure prédiction possible
eta_loi = np.clip(ETA_MAX * (1 - ((phi - PHI_BEP) / 0.05) ** 2), 0.15, None)
eta_loi = (1 - (1 - eta_loi) * (0.25 / D) ** 0.2) * c_eta                              # effet d'échelle de Moody, fluide visqueux
P_loi = rho * G * Q * H_loi / eta_loi / 1000                                           # kW
usure = rng.normal(1, 0.02, N)                                                         # dispersion d'une pompe à l'autre
H = H_loi * usure * rng.normal(1, 0.015, N)                                            # capteur de pression, 1,5 %
P = P_loi * usure ** -1 * rng.normal(1, 0.02, N)                                       # couplemètre, 2 %

# 3. Tableau au format de la fiche d'essai sur banc, vitesses parfois non relevées
df = pd.DataFrame({
    "fluide": fluide,
    "diametre_roue_mm": (D * 1000).round(0),
    "vitesse_rpm": n_tr_min.round(0),
    "debit_m3_h": (Q * 3600).round(1),
    "hauteur_m": H.round(1),
    CIBLE: P.round(2),
})
df.loc[rng.random(N) < 0.03, "vitesse_rpm"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("fluide", "catégorie", "eau (1000 kg/m³) ou huile (870 kg/m³, visqueuse)"),
    ("diametre_roue_mm", "mm", "diamètre extérieur de la roue"),
    ("vitesse_rpm", "tr/min", "vitesse de rotation de l'arbre"),
    ("debit_m3_h", "m³/h", "débit traversant la pompe"),
    ("hauteur_m", "m", "hauteur manométrique mesurée (première cible)"),
    (CIBLE, "kW", "puissance absorbée à l'arbre (seconde cible)"),
]
verite = (
    "Vérité connue : similitude, ψ = g H / (N D)² = 4,4 (1 − (φ / 0,08)²) avec φ = Q / (N D³), N en tr/s, D en m ; "
    "H = ψ (N D)² / g, multipliée par 0,95 pour l'huile. Rendement η = 0,80 (1 − ((φ − 0,045) / 0,05)²) plancher 0,15, "
    "effet d'échelle 1 − (1 − η) (0,25 / D)^0,2, multiplié par 0,82 pour l'huile. Puissance P = ρ g Q H / η. "
    "Dispersion d'une pompe à l'autre : 2 % (usure, en sens inverse sur H et P) ; capteur de pression : 1,5 % ; couplemètre : 2 %. "
    "Deux cibles : `hauteur_m` puis `puissance_kW` (la puissance varie comme N³ D⁵ à débit réduit fixé). "
    "Cases non relevées : 3 % des vitesses."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`hauteur_m` (hauteur manométrique, m) et `{CIBLE}` (puissance à l'arbre, kW)",
             "régression à deux cibles, loi de similitude",
             f"jeu simulé, lois de similitude des pompes centrifuges (Rateau), graine {GRAINE}",
             "Une ligne est un point de fonctionnement mesuré sur un banc d'essai de pompe.", colonnes, verite)

# 5. Calibration : régression linéaire pour chaque cible (25 % en test) ; plafond de la loi sans dispersion
X, Y = df.drop(columns=["hauteur_m", CIBLE]), df[["hauteur_m", CIBLE]]
X_app, X_test, Y_app, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42)
colonnes_x = make_column_transformer((OneHotEncoder(), ["fluide"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, LinearRegression()).fit(X_app, Y_app)
r2 = [r2_score(Y_test[c], simple.predict(X_test)[:, j]) for j, c in enumerate(Y_test)]
loi = [r2_score(Y_test["hauteur_m"], H_loi[Y_test.index]), r2_score(Y_test[CIBLE], P_loi[Y_test.index])]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 du modèle simple, hauteur (test) : {r2[0]:.3f} ; puissance (test) : {r2[1]:.3f}")
print(f"R2 plafond de la loi sans bruit, hauteur (test) : {loi[0]:.3f} ; puissance (test) : {loi[1]:.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

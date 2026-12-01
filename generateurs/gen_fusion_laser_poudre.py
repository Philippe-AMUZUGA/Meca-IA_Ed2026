"""Jeu simulé « fusion laser sur lit de poudre » : écrit MecaIA-Fusion_Laser_Poudre.xlsx et sa fiche.

Densité relative d'éprouvettes cubiques selon les réglages du procédé : bain de fusion de Rosenthal, manque de fusion
par recouvrement insuffisant, porosité de keyhole par enthalpie normalisée, qualité de la poudre et du gaz.
Graine fixée : deux exécutions écrivent le même fichier.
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

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Fusion_Laser_Poudre", "densite_relative_pct", 8000, 2051
DOSSIER = Path(__file__).parent / "donnees_refaites"
# alliage : absorptivité du faisceau, masse volumique (kg/m3), capacité thermique (J/kg/K), conductivité (W/m/K), fusion (K)
ALLIAGES = {"316L": (0.40, 7900, 500, 20, 1700), "AlSi10Mg": (0.22, 2670, 900, 120, 870), "Ti6Al4V": (0.35, 4430, 610, 7, 1900)}
SIGMA, S_KEY, DISP, BRUIT, SAT = 50e-6, 18, 0.10, 0.08, 30   # rayon du faisceau (m), seuil de keyhole, dispersion de la porosité, bruit de mesure (%), porosité de saturation (%)
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Tirage des réglages, dans les plages usuelles du procédé
alliage = rng.choice(list(ALLIAGES), N, p=[0.4, 0.3, 0.3])
P = rng.uniform(150, 400, N)                        # puissance du laser, W
v = rng.uniform(400, 1600, N)                       # vitesse de balayage, mm/s
h = rng.uniform(0.05, 0.15, N)                      # écart entre deux passages (hachures), mm
t = rng.uniform(20, 60, N)                          # épaisseur de couche, µm
T0 = rng.uniform(25, 200, N)                        # température du plateau, °C
grain = rng.uniform(20, 50, N)                      # diamètre médian de la poudre, µm
o2 = np.exp(rng.uniform(np.log(50), np.log(1500), N))   # oxygène résiduel, ppm
px, py = rng.uniform(0, 250, (2, N))                # position de l'éprouvette sur le plateau, mm
gaz = rng.uniform(0.5, 3.0, N)                      # vitesse du gaz de balayage, m/s
cycles = rng.integers(0, 16, N)                     # nombre de réutilisations de la poudre
rot = rng.choice([0, 33, 67, 90], N)                # rotation de la stratégie de balayage entre couches, degrés

# 2. Loi : bain de fusion (Rosenthal), manque de fusion, keyhole, poudre, gaz et éclaboussures
eta, rho, cp, k, Tm = (np.array([ALLIAGES[a][i] for a in alliage]) for i in range(5))
eta = eta * (1 - 0.15 * (np.hypot(px - 125, py - 125) / 177) ** 2)   # absorption plus faible loin du centre du plateau
dT = Tm - (T0 + 273.15)
W = np.sqrt(8 * eta * P / (np.pi * np.e * rho * cp * (v / 1000) * dT)) * 1e6   # largeur du bain, µm
D = W / 2                                                                         # profondeur du bain, µm
NH = eta * P / (rho * cp * Tm * np.sqrt(np.pi * k / (rho * cp) * (v / 1000) * SIGMA ** 3))   # enthalpie normalisée
manque = 14 * np.clip((h * 1000 / W) ** 2 + (t / D) ** 2 - 1, 0, None) ** 0.8 * (1 - 0.25 * np.isin(rot, [33, 67]))
keyhole = 9 * np.clip(NH / S_KEY - 1, 0, None)
poudre = 0.35 * np.clip(1.6 * grain / t - 1, 0, None) + 0.25 * np.clip((25 - grain) / 5, 0, None)
gaz_res = 0.12 * (o2 / 500) ** 0.5 * (1 + 0.10 * cycles)
eclab = 1.2 * (P / 300) ** 1.5 * (py / 250) ** 2 * (v / 1000) ** -0.5 * np.exp(-gaz / 1.2)
porosite = 0.10 + gaz_res + poudre + manque + keyhole + eclab                   # porosité moyenne prévue, %
sature = lambda p: SAT * (1 - np.exp(-p / SAT))                              # la porosité plafonne : une pièce n'est jamais vide
densite_loi = 100 - sature(porosite)
densite = np.clip(100 - sature(porosite * rng.normal(1, DISP, N)) + rng.normal(0, BRUIT, N), 0, 99.99)

# 3. Tableau : relevé arrondi à la résolution de l'instrument, cible en dernière colonne, puis les cases vides
df = pd.DataFrame(dict(alliage=alliage, puissance_laser_W=P.round(0), vitesse_balayage_mm_s=v.round(0), ecart_hachures_mm=h.round(3),
                       epaisseur_couche_um=t.round(0), temperature_plateau_C=T0.round(0), diametre_poudre_um=grain.round(1),
                       oxygene_ppm=o2.round(0), position_x_mm=px.round(0), position_y_mm=py.round(0), debit_gaz_m_s=gaz.round(2),
                       reutilisations_poudre=cycles, rotation_couche_deg=rot, **{CIBLE: densite.round(2)}))
df.loc[rng.random(N) < 0.03, "oxygene_ppm"] = np.nan        # sonde d'oxygène hors service
df.loc[rng.random(N) < 0.02, "debit_gaz_m_s"] = np.nan      # débitmètre non relevé
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("alliage", "catégorie", "316L, AlSi10Mg ou Ti6Al4V"),
    ("puissance_laser_W", "W", "puissance du laser"), ("vitesse_balayage_mm_s", "mm/s", "vitesse de balayage du faisceau"),
    ("ecart_hachures_mm", "mm", "écart entre deux passages voisins du faisceau"), ("epaisseur_couche_um", "µm", "épaisseur d'une couche de poudre"),
    ("temperature_plateau_C", "°C", "température du plateau de fabrication"), ("diametre_poudre_um", "µm", "diamètre médian de la poudre"),
    ("oxygene_ppm", "ppm", "oxygène résiduel dans la chambre"), ("position_x_mm", "mm", "position de l'éprouvette sur le plateau, axe x"),
    ("position_y_mm", "mm", "position de l'éprouvette sur le plateau, axe y (le gaz circule vers les y croissants)"),
    ("debit_gaz_m_s", "m/s", "vitesse du gaz de balayage"), ("reutilisations_poudre", "cycles", "nombre de fabrications déjà faites avec la même poudre"),
    ("rotation_couche_deg", "degrés", "rotation de la direction de balayage entre deux couches : 0, 33, 67 ou 90"),
    (CIBLE, "%", "densité relative de l'éprouvette (cible)")]
verite = (
    "Vérité connue : largeur du bain de Rosenthal W = racine de 8 η P / (π e ρ cp v (Tf − T0)), profondeur W / 2 ; absorptivité η de 0,40 (316L), "
    "0,22 (AlSi10Mg), 0,35 (Ti6Al4V), réduite de 15 % au plus loin du centre du plateau. Porosité en points de densité : 0,10 de fond ; "
    "manque de fusion 14 max(0, (h / W)² + (t / D)² − 1)^0,8, réduit de 25 % pour une rotation de 33 ou 67 degrés ; keyhole 9 max(0, NH / 18 − 1) "
    "avec l'enthalpie normalisée NH ; poudre (couche trop fine devant le grain, grain trop fin) ; oxygène, accru de 10 % par réutilisation ; "
    "éclaboussures, croissantes avec la puissance et la position y, réduites par le gaz. Densité = 100 moins la porosité tirée avec 10 % de dispersion et saturée à 30 points, "
    "plus un bruit de mesure de 0,08 point. Seuils ajustés pour la démonstration. Cases non relevées : 3 % de l'oxygène, 2 % du débit de gaz.")
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : densité relative de l'éprouvette, %", "régression, réglage d'un procédé de fabrication additive",
             f"jeu simulé, fusion laser sur lit de poudre (bain de Rosenthal, critères de recouvrement et d'enthalpie), graine {GRAINE}",
             "Une ligne est une éprouvette cubique fabriquée sur la machine, avec ses réglages et sa densité mesurée.", colonnes, verite)

# 5. Calibration (25 % en test) : régression linéaire, et plafond de la loi sans bruit aléatoire
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
num = [c for c in X.columns if c != "alliage"]
simple = make_pipeline(make_column_transformer((OneHotEncoder(), ["alliage"]), (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)),
                       LinearRegression()).fit(X_app, y_app)
r2 = r2_score(y_test, simple.predict(X_test))
plafond = r2_score(y_test, densite_loi[y_test.index])
# 6. Contrôles : trois régimes présents, porosité de manque de fusion et de keyhole chacune sur au moins 15 % des éprouvettes
assert (manque > 0).mean() > 0.15 and (keyhole > 0).mean() > 0.15, "régimes insuffisants"
assert 0.5 * 100 < (densite > 99).mean() * 100 < 0.95 * 100, "part d'éprouvettes denses hors de la plage attendue"
print(f"{xlsx.name} : {df.shape[0]} lignes, {df.size} cellules, md5 {hashlib.md5(octets).hexdigest()}")
print(f"Modèle simple (régression linéaire) : R² {r2:.3f} ; plafond de la loi sans dispersion : R² {plafond:.3f}")
print(f"Éprouvettes avec manque de fusion {np.mean(manque > 0):.2f}, avec keyhole {np.mean(keyhole > 0):.2f}, denses (> 99 %) {np.mean(densite > 99):.2f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

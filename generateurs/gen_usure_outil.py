"""Jeu simulé « usure d'outil, loi de Taylor » : écrit MecaIA-Usure_Outil.xlsx et sa fiche.

Durée de vie T = (C / V)^(1/n) (f / 0,2)^(-0,5) et usure en dépouille VB(t) = 0,3 mm g(t / T). Chaque outil est
suivi chaque minute jusqu'à VB = 0,3 mm. Graine fixée : deux exécutions écrivent le même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Usure_Outil", "usure_VB_mm", 54, 2040        # N : nombre d'outils suivis
DOSSIER = Path(__file__).parent / "donnees_refaites"
N_TAYLOR, C_TAYLOR, VB_LIMITE = 0.25, 317.0, 0.30                      # exposant, constante (m/min), critère d'usure (mm)
REVETEMENT = {"nu": 1.0, "tialn": 1.7}                                 # gain de durée de vie du revêtement
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)


def g(u):
    """Forme de l'usure : rodage rapide, régime linéaire, accélération finale ; g(1) = 1."""
    return 0.10 * (1 - np.exp(-u / 0.05)) + 0.85 * u + 0.05 * u**6


# 1. Outils : revêtement, vitesse de coupe et avance tirées dans la plage d'un essai de tournage
revetement = rng.choice(list(REVETEMENT), size=N, p=[0.5, 0.5])
V = rng.uniform(160, 250, N)         # vitesse de coupe, m/min
f = rng.uniform(0.12, 0.28, N)       # avance, mm/tr

# 2. Loi de Taylor étendue, dispersion de 3 % d'un outil à l'autre, mesure au microscope
T_loi = (C_TAYLOR / V) ** (1 / N_TAYLOR) * (f / 0.2) ** -0.5 * np.array([REVETEMENT[r] for r in revetement])  # min
T_outil = T_loi * rng.lognormal(0, 0.03, N)
lignes, vb_loi = [], []
for i in range(N):
    t = np.arange(1.0, 200.0)                                                  # temps de coupe cumulé, min
    mesure = VB_LIMITE * g(t / T_outil[i]) * rng.normal(1, 0.03, t.size) + rng.normal(0, 0.008, t.size)
    fin = int(np.argmax(mesure >= VB_LIMITE)) + 1                             # outil retiré au critère d'usure
    lignes.append(pd.DataFrame({"outil": f"o{i + 1:02d}", "revetement": revetement[i], "vitesse_coupe_m_min": V[i].round(0),
                                "avance_mm_tr": f[i].round(2), "temps_coupe_min": t[:fin], CIBLE: mesure[:fin].round(2)}))
    vb_loi.append(VB_LIMITE * g(t[:fin] / T_loi[i]))                           # meilleure prédiction possible
df, vb_loi = pd.concat(lignes, ignore_index=True), np.concatenate(vb_loi)
df.loc[rng.random(len(df)) < 0.03, "avance_mm_tr"] = np.nan
df.loc[rng.random(len(df)) < 0.02, "vitesse_coupe_m_min"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 3. Fiche du jeu
colonnes = [
    ("outil", "identifiant", "o01 à o54, un outil par plaquette neuve"),
    ("revetement", "catégorie", "nu ou tialn"),
    ("vitesse_coupe_m_min", "m/min", "vitesse de coupe, constante pour un outil"),
    ("avance_mm_tr", "mm/tr", "avance par tour, constante pour un outil"),
    ("temps_coupe_min", "min", "temps de coupe cumulé depuis la plaquette neuve"),
    (CIBLE, "mm", "usure en dépouille VB mesurée au microscope, au centième de millimètre"),
]
verite = (
    "Vérité connue : loi de Taylor V T^n = C avec n = 0,25 et C = 317 m/min pour une durée de vie T de 20 min à 150 m/min "
    "(avance 0,2 mm/tr, outil nu) ; T varie comme f^(−0,5), le revêtement tialn multiplie T par 1,7, dispersion de 3 % "
    "d'un outil à l'autre. Usure VB(t) = 0,3 mm [0,10 (1 − e^(−u/0,05)) + 0,85 u + 0,05 u^6] avec u = t / T. Mesure : "
    "bruit relatif de 3 % et bruit absolu de 0,008 mm. Chaque outil est retiré à la première mesure d'au moins 0,3 mm. "
    "Cases non relevées : 3 % des avances, 2 % des vitesses."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : usure en dépouille, mm", "série temporelle par outil, durée de vie",
             f"jeu simulé, loi de Taylor de l'usure des outils de coupe, graine {GRAINE}",
             "Une ligne est une mesure d'usure sur une plaquette de tournage à un temps de coupe donné.", colonnes, verite)

# 4. Contrôle de la loi : durée de vie observée (passage à 0,3 mm) régressée sur ln V, ln f et le revêtement


def vie_observee(o):
    """Temps où l'usure franchit 0,3 mm, interpolé entre les deux dernières mesures (l'outil neuf vaut 0)."""
    t, vb = np.r_[0, o["temps_coupe_min"]][-2:], np.r_[0, o[CIBLE]][-2:]
    return np.interp(VB_LIMITE, vb, t)


vie = df.groupby("outil").apply(vie_observee, include_groups=False)
x = pd.DataFrame({"lnV": np.log(V), "lnf": np.log(f), "tialn": (revetement == "tialn").astype(float)})
pente_V = LinearRegression().fit(x, np.log(vie.to_numpy())).coef_[0]
n_mesure = -1 / pente_V
assert abs(n_mesure / N_TAYLOR - 1) < 0.05, f"exposant de Taylor hors tolérance : {n_mesure:.4f}"

# 5. Calibration : régression linéaire, découpage par outils (25 % en test)
X, y = df.drop(columns=[CIBLE, "outil"]), df[CIBLE]
app, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(df, groups=df["outil"]))
colonnes_x = make_column_transformer((OneHotEncoder(), ["revetement"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, LinearRegression()).fit(X.iloc[app], y.iloc[app])
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 du modèle simple (test) : {r2_score(y.iloc[test], simple.predict(X.iloc[test])):.3f}")
print(f"R2 plafond de la loi sans bruit (test) : {r2_score(y.iloc[test], vb_loi[test]):.3f}")
print(f"Exposant de Taylor : n = {n_mesure:.4f} (théorie {N_TAYLOR}), écart {abs(n_mesure / N_TAYLOR - 1):.1%}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

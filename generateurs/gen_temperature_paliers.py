"""Jeu simulé « température des paliers d'un parc de pompes » : écrit MecaIA-Temperature_Paliers.xlsx et sa fiche.

Dix pompes relevées chaque jour pendant 420 jours : la température du palier suit la charge, la vitesse et l'air ambiant, puis une usure
quadratique des heures de marche l'élève peu à peu (une dérive). Graine fixée : même fichier à chaque exécution.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, GRAINE = "Temperature_Paliers", "temperature_palier_C", 2055
DOSSIER = Path(__file__).parent / "donnees_refaites"
MACHINES, JOURS, DEBUT = 10, 420, pd.Timestamp("2025-01-06")
USURE, H_REF = 4.0, 10000.0                                 # °C d'échauffement pour 10 000 h de marche (usure quadratique)
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Dix pompes : température de base propre, taux de marche propre, air ambiant saisonnier commun
jour = np.arange(JOURS)
ambiant = 18 + 8 * np.sin(2 * np.pi * (jour - 100) / 365)            # °C, saisonnier, commun au parc
lignes = []
for m in range(MACHINES):
    base, marche, vitesse_m = rng.normal(30, 2.0), rng.uniform(17, 23), rng.uniform(1300, 1700)
    heures = np.cumsum(rng.uniform(0.7, 1.3, JOURS) * marche)        # heures de marche depuis la dernière révision
    charge = np.clip(rng.normal(70, 12, JOURS), 30, 100)             # % de la charge nominale
    vitesse = vitesse_m + rng.normal(0, 60, JOURS)                   # tr/min
    air = ambiant + rng.normal(0, 1.5, JOURS)
    # 2. Loi : température = base + air + effets de la charge et de la vitesse + usure quadratique des heures de marche + bruit
    temperature = base + 0.9 * (air - 18) + 0.22 * charge + 0.008 * (vitesse - 1500) + USURE * (heures / H_REF) ** 2 + rng.normal(0, 0.6, JOURS)
    for j in range(JOURS):
        lignes.append((DEBUT + pd.Timedelta(days=int(j)), f"p{m + 1:02d}", charge[j], vitesse[j], air[j], heures[j], temperature[j]))

# 3. Tableau au format du journal de supervision, cases vides sur la charge et l'air ambiant
df = pd.DataFrame(lignes, columns=["horodatage", "machine", "charge_pct", "vitesse_rpm", "temperature_ambiante_C",
                                   "heures_depuis_revision", CIBLE])
df = df.round({"charge_pct": 1, "vitesse_rpm": 0, "temperature_ambiante_C": 1, "heures_depuis_revision": 0, CIBLE: 1})
df.loc[rng.random(len(df)) < 0.03, "charge_pct"] = np.nan
df.loc[rng.random(len(df)) < 0.02, "temperature_ambiante_C"] = np.nan
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("horodatage", "date", "jour du relevé, 420 relevés par pompe"),
    ("machine", "catégorie", "p01 à p10, une pompe par identifiant"),
    ("charge_pct", "%", "charge moyenne de la journée (quelques cases vides)"),
    ("vitesse_rpm", "tr/min", "vitesse de rotation moyenne de la journée"),
    ("temperature_ambiante_C", "°C", "température de l'air de l'atelier (quelques cases vides)"),
    ("heures_depuis_revision", "h", "heures de marche cumulées depuis la dernière révision"),
    (CIBLE, "°C", "température du palier côté entraînement, relevée en fin de journée"),
]
verite = (
    "Vérité connue : température = base + 0,9 (air − 18) + 0,22 charge + 0,008 (vitesse − 1 500) + 4 (heures / 10 000)² + bruit de 0,6 °C, "
    "avec une base propre à chaque pompe (moyenne 30 °C, écart type 2 °C), un taux de marche propre (17 à 23 h par jour) et une vitesse "
    "moyenne propre (1 300 à 1 700 tr/min). L'air ambiant suit un cycle annuel, 18 + 8 sin(2π (jour − 100) / 365), plus un bruit de 1,5 °C. "
    "L'usure est donc nulle au départ et atteint environ 3 °C à la fin des 420 jours : le lien entre les mesures et la température "
    "du palier se déplace avec le temps. Cases vides : 3 % des charges, 2 % des températures ambiantes. Le fichier est rangé pompe par pompe."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : température du palier en fin de journée, °C",
             "série temporelle, régression par pompe, dérive d'un modèle en service",
             f"jeu simulé, dix pompes à usure de palier quadratique et air ambiant saisonnier, graine {GRAINE}",
             "Une ligne est le relevé journalier d'une pompe du parc.", colonnes, verite)

# 5. Calibration : dernier quart de chaque pompe en test ; modèle figé, modèle qui lit l'âge, persistance, moyenne
g = df.groupby("machine")
effectif, rang = g["horodatage"].transform("size"), g.cumcount(ascending=False)
test = (rang < np.ceil(0.25 * effectif)).to_numpy()
train = ~test
y = df[CIBLE]
X = df[["machine", "charge_pct", "vitesse_rpm", "temperature_ambiante_C", "heures_depuis_revision"]].copy()
X["heures_carre"] = (X["heures_depuis_revision"] / 1000) ** 2
mesures = ["charge_pct", "vitesse_rpm", "temperature_ambiante_C"]
prep = lambda cols: make_column_transformer((OneHotEncoder(), ["machine"]),
                                            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cols))
fige = make_pipeline(prep(mesures), LinearRegression()).fit(X[train], y[train])
age = make_pipeline(prep(mesures + ["heures_depuis_revision", "heures_carre"]), LinearRegression()).fit(X[train], y[train])
foret = make_pipeline(prep(mesures + ["heures_depuis_revision"]), RandomForestRegressor(200, random_state=42)).fit(X[train], y[train])
r2 = lambda p: r2_score(y[test], p)
s_ref, s_plafond = r2(fige.predict(X[test])), r2(age.predict(X[test]))
triviaux = {"persistance (veille)": r2(g[CIBLE].shift(1)[test].fillna(y[train].mean())),
            "moyenne de l'apprentissage": r2(np.full(int(test.sum()), y[train].mean()))}
assert 0.25 <= s_ref <= 0.9 and s_plafond - s_ref >= 0.05 and s_plafond - max(triviaux.values()) >= 0.05, "marges insuffisantes"
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, test {int(test.sum())} lignes")
print(f"R² : modèle figé {s_ref:.3f} ; modèle qui lit l'âge {s_plafond:.3f} ; forêt avec l'âge {r2(foret.predict(X[test])):.3f} ; triviaux {triviaux}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

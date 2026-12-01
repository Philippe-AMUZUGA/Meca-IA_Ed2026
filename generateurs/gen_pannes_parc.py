"""Jeu simulé « pannes d'un parc de machines » : écrit MecaIA-Pannes_Parc.xlsx et sa fiche.

Seize machines relevées heure par heure pendant 1 500 heures : un dommage cumulé croît avec la charge, fait monter la vibration et la
température, et déclenche une panne quand il atteint son seuil ; la machine est alors remise à neuf. Graine fixée : même fichier.
"""
import hashlib, math, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, GRAINE = "Pannes_Parc", "panne", 2053
DOSSIER = Path(__file__).parent / "donnees_refaites"
MACHINES, HEURES, DEBUT, HORIZON = 16, 1500, pd.Timestamp("2026-03-02 00:00"), 24
CASES_VIDES = {"charge_pct": 0.03, "temperature_C": 0.02}
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Seize machines : base de vibration propre, vitesse d'usure propre, charge quotidienne autocorrélée, dommage cumulé, panne au seuil
lignes = []
for m in range(MACHINES):
    base = rng.uniform(1.5, 3.5)                              # vibration de la machine saine, mm/s
    vitesse = rng.lognormal(np.log(1 / 300), 0.35)            # dommage par heure à charge moyenne
    dommage, depuis, seuil, ecart = 0.0, 0, rng.uniform(0.9, 1.1), 0.0
    for t in range(HEURES):
        ecart = 0.9 * ecart + rng.normal(0, 0.05)
        charge = float(np.clip(0.65 + 0.2 * np.sin(2 * np.pi * ((t % 24) - 14) / 24) + ecart, 0.2, 1.1))
        dommage += vitesse * (0.4 + charge ** 2) * rng.uniform(0.8, 1.2)
        depuis += 1
        vibration = base * (1 + 3 * dommage ** 2) + rng.normal(0, 0.12 * base)
        temperature = 45 + 25 * charge + 12 * dommage + rng.normal(0, 1.5)
        panne = int(dommage >= seuil)
        lignes.append((DEBUT + pd.Timedelta(hours=t), f"m{m + 1:02d}", round(100 * charge, 1), round(temperature, 1),
                       round(vibration, 2), depuis, panne))
        if panne:
            dommage, depuis, seuil = 0.0, 0, rng.uniform(0.9, 1.1)

# 2. Tableau au format du journal de supervision, cases vides sur la charge et la température
df = pd.DataFrame(lignes, columns=["horodatage", "machine", "charge_pct", "temperature_C", "vibration_mm_s",
                                   "heures_depuis_revision", CIBLE])
for colonne, part in CASES_VIDES.items():
    df.loc[rng.random(len(df)) < part, colonne] = np.nan
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 3. Fiche du jeu
colonnes = [
    ("horodatage", "date et heure", "heure pleine du relevé, 1 500 relevés par machine"),
    ("machine", "catégorie", "m01 à m16, une machine par identifiant"),
    ("charge_pct", "%", "charge de la machine pendant l'heure (quelques cases vides)"),
    ("temperature_C", "°C", "température de fonctionnement (quelques cases vides)"),
    ("vibration_mm_s", "mm/s", "vitesse de vibration efficace"),
    ("heures_depuis_revision", "h", "heures écoulées depuis la dernière remise à neuf (0 le relevé qui suit une panne)"),
    (CIBLE, "0 ou 1", "1 si la machine tombe en panne pendant l'heure"),
]
verite = (
    "Vérité connue : chaque machine a une vibration saine propre (de 1,5 à 3,5 mm/s) et une vitesse d'usure propre (dommage par heure à "
    "charge moyenne, de moyenne 1/300 et de dispersion log-normale de 0,35). Charge = 0,65 + 0,2 sin(2π (h − 14) / 24) + perturbation "
    "autocorrélée (0,9) d'écart type 0,05, bornée à [0,2 ; 1,1]. Le dommage cumulé croît de (0,4 + charge²) × v × U(0,8 ; 1,2) par heure ; "
    "vibration = base × (1 + 3 dommage²) + bruit de 12 % de la base ; température = 45 + 25 charge + 12 dommage + bruit de 1,5 °C. La machine "
    "tombe en panne quand le dommage atteint un seuil propre à chaque cycle, tiré dans [0,9 ; 1,1], puis repart à neuf : dommage et heures depuis la "
    "révision remis à zéro. Révision préventive recommandée : 300 heures. Cases vides : 3 % des charges, 2 % des températures. Le fichier "
    "est rangé machine par machine."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : 1 si la machine tombe en panne pendant l'heure, 0 sinon",
             "série temporelle, classification déséquilibrée : panne dans les vingt-quatre heures",
             f"jeu simulé, seize machines à dommage cumulé et pannes au seuil, graine {GRAINE}",
             "Une ligne est le relevé horaire d'une machine du parc.", colonnes, verite)

# 4. Calibration : dernier quart de chaque machine en test, panne dans les vingt-quatre heures suivantes
g = df.groupby("machine")
effectif, rang = g["horodatage"].transform("size"), g.cumcount(ascending=False)
test = (rang < np.ceil(0.25 * effectif)).to_numpy()
train = (rang >= np.ceil(0.25 * effectif) + HORIZON).to_numpy()          # la cible d'un relevé regarde HORIZON heures plus loin
y = pd.concat([g[CIBLE].shift(-k) for k in range(1, HORIZON + 1)], axis=1).max(axis=1).fillna(0).astype(int)
X = df[["charge_pct", "temperature_C", "vibration_mm_s", "heures_depuis_revision"]].copy()
X["panne_24h_passees"] = g[CIBLE].transform(lambda s: s.rolling(HORIZON, min_periods=1).max())
brut = list(X.columns)
X["vibration_relative"] = df["vibration_mm_s"] / g["vibration_mm_s"].transform(lambda s: s.expanding().min())
X["vibration_moy6"] = g["vibration_mm_s"].transform(lambda s: s.rolling(6, min_periods=1).mean())
X["vibration_moy24"] = g["vibration_mm_s"].transform(lambda s: s.rolling(24, min_periods=1).mean())
X["variation_vibration"] = X["vibration_moy6"] - X["vibration_moy24"]
f1 = lambda a: f1_score(y[test], np.asarray(a, dtype=int), average="macro")
imp = lambda m: make_pipeline(SimpleImputer(strategy="median"), m)
simple = imp(make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))).fit(X.loc[train, brut], y[train])
plafonds = [imp(m).fit(X[train], y[train]) for m in (HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
            RandomForestClassifier(class_weight="balanced", min_samples_leaf=5, random_state=42, n_jobs=-1))]
s_simple, s_plafond = f1(simple.predict(X.loc[test, brut])), max(f1(m.predict(X[test])) for m in plafonds)
triviaux = {"jamais d'alerte": f1(np.zeros(int(test.sum()))), "révision à 240 h": f1(X.loc[test, "heures_depuis_revision"] >= 240),
            **{f"vibration au-dessus de {s} mm/s": f1(X.loc[test, "vibration_mm_s"] > s) for s in range(3, 21)}}
assert y[test].sum() >= 5 and df[CIBLE][test].sum() >= 5, "au moins 5 cas rares au test"
assert s_plafond - s_simple >= 0.05 and s_plafond - max(triviaux.values()) >= 0.05, "marges insuffisantes"

print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, pannes {int(df[CIBLE].sum())}, au test {int(df[CIBLE][test].sum())}")
print(f"F-score macro, test chronologique par machine : référence {s_simple:.3f} ; plafond {s_plafond:.3f} ; triviaux {triviaux}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

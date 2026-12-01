"""Jeu simulé « diagnostic d'anomalies d'un parc de pompes en service » : écrit MecaIA-Diagnostic_Anomalies.xlsx et sa fiche.

Six pompes relevées heure par heure pendant 800 heures : des épisodes d'anomalie de quelques heures élèvent la vibration, le courant et
la température ; au bout de 540 heures, un changement de capteur décale la vibration de toutes les pompes. Graine fixée : même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, GRAINE = "Diagnostic_Anomalies", "anomalie", 2056
DOSSIER = Path(__file__).parent / "donnees_refaites"
MACHINES, HEURES, DEBUT = 6, 800, pd.Timestamp("2026-01-05 00:00")
H_CAPTEUR, DECALAGE = 540, 0.5                            # heure du changement de capteur, décalage de la vibration (mm/s)
P_EPISODE = 0.0095                                        # probabilité par heure qu'un épisode d'anomalie commence
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Six pompes : vibration saine propre, charge quotidienne autocorrélée, capteurs liés à la charge
lignes = []
for m in range(MACHINES):
    base, ecart, restant, force = rng.uniform(1.8, 3.2), 0.0, 0, 0.0
    for t in range(HEURES):
        ecart = 0.85 * ecart + rng.normal(0, 0.05)
        charge = float(np.clip(0.65 + 0.2 * np.sin(2 * np.pi * ((t % 24) - 14) / 24) + ecart, 0.2, 1.1))
        if restant == 0 and rng.random() < P_EPISODE:                     # début d'un épisode : durée et intensité propres
            restant, force = int(rng.integers(3, 9)), rng.uniform(0.5, 1.5)
        anomalie = int(restant > 0)
        restant = max(restant - 1, 0)
        # 2. Loi : capteurs liés à la charge, plus l'effet de l'anomalie, plus le décalage du capteur de vibration après H_CAPTEUR
        debit = 120 * charge + rng.normal(0, 2.5)
        pression = 4 + 3.0 * charge + rng.normal(0, 0.12)
        courant = 3 + 18 * charge + 1.5 * force * anomalie + rng.normal(0, 0.5)
        vibration = base + 1.4 * charge ** 2 + 1.1 * force * anomalie + (DECALAGE if t >= H_CAPTEUR else 0.0) + rng.normal(0, 0.18)
        temperature = 40 + 25 * charge + 4 * force * anomalie + rng.normal(0, 1.2)
        lignes.append((DEBUT + pd.Timedelta(hours=t), f"p{m + 1}", debit, pression, vibration, courant, temperature, anomalie))

# 3. Tableau au format du journal de supervision, cases vides sur la pression et la température
df = pd.DataFrame(lignes, columns=["horodatage", "machine", "debit_m3_h", "pression_bar", "vibration_mm_s", "courant_A",
                                   "temperature_C", CIBLE])
df = df.round({"debit_m3_h": 1, "pression_bar": 2, "vibration_mm_s": 2, "courant_A": 1, "temperature_C": 1})
df.loc[rng.random(len(df)) < 0.02, "pression_bar"] = np.nan
df.loc[rng.random(len(df)) < 0.02, "temperature_C"] = np.nan
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("horodatage", "date et heure", "heure pleine du relevé, 800 relevés par pompe"),
    ("machine", "catégorie", "p1 à p6, une pompe par identifiant"),
    ("debit_m3_h", "m³/h", "débit moyen de l'heure"),
    ("pression_bar", "bar", "pression de refoulement (quelques cases vides)"),
    ("vibration_mm_s", "mm/s", "vitesse de vibration efficace ; capteur changé à l'heure 540, avec un décalage"),
    ("courant_A", "A", "courant du moteur"),
    ("temperature_C", "°C", "température du carter (quelques cases vides)"),
    (CIBLE, "0 ou 1", "1 si l'équipe de maintenance a diagnostiqué une anomalie pendant l'heure"),
]
verite = (
    "Vérité connue : la charge vaut 0,65 + 0,2 sin(2π (h − 14) / 24) + une perturbation autocorrélée (0,85) d'écart type 0,05. Débit = 120 charge, "
    "pression = 4 + 3 charge, courant = 3 + 18 charge, vibration = base + 1,4 charge², température = 40 + 25 charge, avec des bruits de 2,5 m³/h, "
    "0,12 bar, 0,5 A, 0,18 mm/s et 1,2 °C ; la vibration de base de chaque pompe est tirée entre 1,8 et 3,2 mm/s. Un épisode d'anomalie commence "
    "avec une probabilité de 0,95 % par heure, dure de 3 à 8 heures et d'intensité f tirée entre 0,5 et 1,5 : il ajoute 1,1 f à la vibration, "
    "1,5 f au courant et 4 f à la température. À partir de l'heure 540, le capteur de vibration de chaque pompe est changé : toutes les vibrations "
    "sont décalées de 0,5 mm/s, anomalie ou non. Cases vides : 2 % des pressions, 2 % des températures. Le fichier est rangé pompe par pompe."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : 1 si une anomalie a été diagnostiquée pendant l'heure, 0 sinon",
             "série temporelle, classification déséquilibrée, détection d'anomalies en service avec dérive d'un capteur",
             f"jeu simulé, six pompes à épisodes d'anomalie et changement de capteur de vibration, graine {GRAINE}",
             "Une ligne est le relevé horaire d'une pompe du parc.", colonnes, verite)

# 5. Calibration : dernier quart de chaque pompe en test ; modèle sur les capteurs bruts, modèle relatif à la pompe, règles sans apprentissage
g = df.groupby("machine")
effectif, rang = g["horodatage"].transform("size"), g.cumcount(ascending=False)
test = (rang < np.ceil(0.25 * effectif)).to_numpy()
train = ~test
y = df[CIBLE]
capteurs = ["debit_m3_h", "pression_bar", "vibration_mm_s", "courant_A", "temperature_C"]
X = df[["machine"] + capteurs].copy()
for c in ("vibration_mm_s", "courant_A", "temperature_C"):
    X[c + "_ecart"] = df[c] - g[c].transform(lambda s: s.shift(1).rolling(48, min_periods=12).median())
relatif = [c for c in X.columns if c.endswith("_ecart")]
imp = lambda cols: make_column_transformer((OneHotEncoder(), ["machine"]), (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cols))
f1 = lambda p: f1_score(y[test], np.asarray(p, dtype=int), average="macro")
simple = make_pipeline(imp(capteurs), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[train], y[train])
plafond = make_pipeline(imp(capteurs + relatif), HistGradientBoostingClassifier(class_weight="balanced", random_state=42)).fit(X[train].dropna(subset=relatif), y[train][X[train][relatif].notna().all(axis=1)])
s_ref, s_plafond = f1(simple.predict(X[test])), f1(plafond.predict(X[test]))
seuil = df.loc[train & (y == 0), "vibration_mm_s"].mean() + 3 * df.loc[train & (y == 0), "vibration_mm_s"].std()
triviaux = {"jamais d'anomalie": f1(np.zeros(int(test.sum()))), "vibration au-dessus de la carte de contrôle de l'apprentissage": f1(df.loc[test, "vibration_mm_s"] > seuil),
            **{f"vibration au-dessus de {s:.1f} mm/s": f1(df.loc[test, "vibration_mm_s"] > s) for s in np.arange(3, 9, 0.5)}}
assert y[test].sum() >= 5, "au moins 5 cas rares au test"
assert s_plafond - s_ref >= 0.05 and s_plafond - max(triviaux.values()) >= 0.05, "marges insuffisantes"
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, anomalies {int(y.sum())}, au test {int(y[test].sum())}")
print(f"F-score macro : référence {s_ref:.3f} ; plafond {s_plafond:.3f} ; triviaux {triviaux}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

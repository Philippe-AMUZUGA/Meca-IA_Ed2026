"""Jeu simulé « risque de panne de réducteurs » : écrit MecaIA-Risque_Panne.xlsx et sa fiche.

Un parc de 1 600 réducteurs de trois types, relevés une fois : l'usure cachée croît avec l'âge, la charge, le temps depuis le graissage, la contamination de
l'huile et une bande de résonance en vitesse, et fixe la classe de risque (faible, moyen, élevé). Graine fixée : même fichier à chaque exécution.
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Risque_Panne", "classe_risque", 1600, 2054
DOSSIER = Path(__file__).parent / "donnees_refaites"
TYPES = {"standard": (0.50, 1.0, 400.0), "lourd": (0.30, 1.25, 900.0), "boite": (0.20, 0.85, 250.0)}  # part, fragilité, couple nominal Nm
PARTS = (0.62, 0.29)                                     # parts de risque faible et moyen ; le reste est élevé
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Réducteurs relevés : type, âge, charge, vitesse, graissage, contamination de l'huile
type_actif = rng.choice(list(TYPES), size=N, p=[v[0] for v in TYPES.values()])
fragilite = np.array([TYPES[t][1] for t in type_actif])
age = rng.uniform(0.5, 25, N)                              # années de service
charge = np.clip(rng.beta(4, 3, N), 0.1, 1.0)              # taux de charge, rapport à la charge nominale
vitesse = rng.uniform(600, 3600, N)                        # tr/min
graissage = rng.uniform(0, 4000, N)                        # heures depuis le dernier graissage
contamination = rng.lognormal(np.log(50), 0.4, N)          # particules de l'huile, ppm
couple = np.array([TYPES[t][2] for t in type_actif]) * charge * rng.normal(1, 0.04, N)

# 2. Usure cachée : produit de facteurs (âge, charge, graissage, contamination) plus une bande de résonance autour de 2 000 tr/min
usure = fragilite * ((age / 12) ** 0.9 * (0.25 + charge) ** 1.5 * (0.3 + graissage / 2000) * (0.5 + (contamination / 60) ** 2) ** 0.7
                     + 3.0 * np.exp(-((vitesse - 2000) / 300) ** 2) * (0.3 + charge))
usure_loi = usure
usure = usure + rng.normal(0, 0.12, N)
seuils = np.quantile(usure, [PARTS[0], PARTS[0] + PARTS[1]])
classe = np.array(["faible", "moyen", "eleve"])[np.searchsorted(seuils, usure)]

# 3. Capteurs : température d'huile et vibration (traces faibles de l'usure), puissance calculée ; cases vides sur deux colonnes
temperature = 40 + 28 * charge + 2 * usure_loi + rng.normal(0, 5.0, N)
vibration = 1.2 + 0.8 * np.log1p(usure_loi) + rng.normal(0, 1.0, N)
df = pd.DataFrame({
    "type_actif": type_actif, "age_annees": age.round(1), "taux_charge": charge.round(2), "vitesse_rpm": vitesse.round(0),
    "couple_Nm": couple.round(0), "puissance_kW": (couple * vitesse * 2 * np.pi / 60 / 1000).round(1),
    "heures_depuis_graissage": graissage.round(0), "contamination_ppm": contamination.round(0),
    "temperature_huile_C": temperature.round(1), "vibration_mm_s": np.clip(vibration, 0.3, None).round(2), CIBLE: classe})
df.loc[rng.random(N) < 0.04, "contamination_ppm"] = np.nan
df.loc[rng.random(N) < 0.03, "temperature_huile_C"] = np.nan
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("type_actif", "catégorie", "standard, lourd ou boite (boîte de vitesses)"),
    ("age_annees", "années", "durée de service depuis la mise en route"),
    ("taux_charge", "sans unité", "charge moyenne rapportée à la charge nominale"),
    ("vitesse_rpm", "tr/min", "vitesse de rotation moyenne de l'arbre"),
    ("couple_Nm", "N·m", "couple moyen transmis"),
    ("puissance_kW", "kW", "puissance calculée à partir du couple et de la vitesse (colonne redondante)"),
    ("heures_depuis_graissage", "h", "heures de marche depuis le dernier graissage"),
    ("contamination_ppm", "ppm", "particules dans l'huile (quelques cases vides)"),
    ("temperature_huile_C", "°C", "température de l'huile (quelques cases vides)"),
    ("vibration_mm_s", "mm/s", "vitesse de vibration efficace au carter"),
    (CIBLE, "catégorie", "faible, moyen ou eleve : classe de risque de panne, établie par l'équipe de maintenance"),
]
verite = (
    "Vérité connue : une usure cachée vaut f × ((âge/12)^0,9 × (0,25 + charge)^1,5 × (0,3 + graissage/2000) × (0,5 + (contamination/60)²)^0,7 "
    "+ 3 exp(−((vitesse − 2 000)/300)²) × (0,3 + charge)), avec une fragilité f de 1,0 (standard), 1,25 (lourd) et 0,85 (boite) : la seconde "
    "partie est une bande de résonance autour de 2 000 tr/min, qu'aucun effet monotone de la vitesse ne représente. L'usure reçoit un bruit de "
    "0,12. La classe de risque est faible pour 62 % des réducteurs, moyen pour 29 % et eleve pour les 9 % les plus usés. La température d'huile "
    "(40 + 28 charge + 2 usure, bruit de 5 °C) et la vibration (1,2 + 0,8 ln(1 + usure), bruit de 1 mm/s) n'en portent qu'une faible trace. "
    "La puissance est calculée : couple × vitesse. Cases vides : 4 % des contaminations, 3 % des températures."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : classe de risque de panne du réducteur, faible, moyen ou eleve",
             "classification multiclasse déséquilibrée, étude de bout en bout",
             f"jeu simulé, usure cachée de réducteurs et classe de risque de panne, graine {GRAINE}",
             "Une ligne est un réducteur du parc, relevé une fois.", colonnes, verite)

# 5. Calibration : découpage du défi (stratifié, graine 42), modèle simple, plafond, règles sans apprentissage
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
num = [c for c in X.columns if c != "type_actif"]
prep = make_column_transformer((OneHotEncoder(), ["type_actif"]), (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
f1 = lambda a, b: f1_score(a, b, average="macro")
simple = make_pipeline(prep, LogisticRegression(max_iter=2000)).fit(X_train, y_train)
plafond = make_pipeline(prep, HistGradientBoostingClassifier(random_state=42)).fit(X_train, y_train)
s_simple, s_plafond = f1(y_test, simple.predict(X_test)), f1(y_test, plafond.predict(X_test))
triviaux = {"toujours faible": f1(y_test, np.full(len(y_test), "faible")),
            "vibration en seuils": max(f1(y_test, np.where(X_test["vibration_mm_s"] > a, np.where(X_test["vibration_mm_s"] > b, "eleve", "moyen"), "faible"))
                                       for a in np.arange(1.5, 4, 0.25) for b in np.arange(2, 7, 0.5) if b > a),
            "âge en seuils": max(f1(y_test, np.where(X_test["age_annees"] > a, np.where(X_test["age_annees"] > b, "eleve", "moyen"), "faible"))
                                 for a in range(5, 20, 2) for b in range(10, 25, 2) if b > a)}
rares = int((y_test == "eleve").sum())
assert rares >= 5, "au moins 5 cas rares au test"
assert 0.55 <= s_simple <= 0.97 and s_plafond - s_simple >= 0.05 and s_plafond - max(triviaux.values()) >= 0.05, "marges insuffisantes"
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, classes {y.value_counts().to_dict()}, cas rares au test {rares}")
print(f"F-score macro : référence {s_simple:.3f} ; plafond {s_plafond:.3f} ; triviaux {triviaux}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

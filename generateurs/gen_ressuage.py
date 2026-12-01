"""Jeu simulé « ressuage, défaut rare » : écrit MecaIA-Ressuage.xlsx et sa fiche.

Amorçage de fissure en fatigue (loi de Basquin) puis contrôle par ressuage : environ 9 % de pièces
fissurées, détection imparfaite. Graine fixée : deux exécutions écrivent le même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Ressuage", "indication", 600, 2037
DOSSIER = Path(__file__).parent / "donnees_refaites"
LIMITE = {"soude": 106.0, "usine": 182.0, "forge": 154.0}  # limite d'endurance à 1e7 cycles, MPa
M_BASQUIN, N_REF = 6.0, 1.0e7                            # pente de la courbe S-N, cycles de référence
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Pièces contrôlées : procédé, contraintes en service, historique de chargement
procede = rng.choice(list(LIMITE), size=N, p=[0.35, 0.45, 0.20])
contrainte = rng.uniform(60, 180, N)                      # amplitude de contrainte nominale, MPa
cycles = np.exp(rng.uniform(np.log(50), np.log(3000), N)) # cycles subis, en milliers
rugosite = rng.uniform(0.4, 6.3, N)                       # rugosité Ra de la surface, µm
duree_pen = rng.uniform(5, 30, N)                         # temps de pénétration du ressuage, min, sans effet

# 2. Loi de Basquin : fissure si les cycles subis dépassent la durée de vie, dispersée de 30 % (ln)
limite = np.array([LIMITE[p] for p in procede]) * (1 - 0.04 * rugosite)
z_loi = np.log(cycles * 1e3 / N_REF) + M_BASQUIN * np.log(contrainte / limite)  # > 0 : durée de vie dépassée
fissure = z_loi + rng.normal(0, 0.3, N) > 0
indication_loi = z_loi > 0                                    # meilleure prédiction possible, sans dispersion
# Le ressuage détecte 97 % des fissures et signale à tort 0,2 % par µm de Ra des pièces saines
indic = np.where(fissure, rng.random(N) < 0.97, rng.random(N) < 0.002 * rugosite)

# 3. Tableau au format du registre de contrôle, quelques cases non renseignées
df = pd.DataFrame({
    "procede": procede,
    "contrainte_MPa": contrainte.round(0),
    "cycles_milliers": cycles.round(0),
    "rugosite_Ra_um": rugosite.round(1),
    "temps_penetration_min": duree_pen.round(0),
    CIBLE: indic.astype(int),
})
df.loc[rng.random(N) < 0.03, "rugosite_Ra_um"] = np.nan
df.loc[rng.random(N) < 0.04, "cycles_milliers"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("procede", "catégorie", "soude, usine ou forge"),
    ("contrainte_MPa", "MPa", "amplitude de contrainte nominale en service"),
    ("cycles_milliers", "milliers", "nombre de cycles subis depuis la fabrication"),
    ("rugosite_Ra_um", "µm", "rugosité Ra de la surface contrôlée"),
    ("temps_penetration_min", "min", "temps de pénétration du produit, sans effet sur la présence d'une fissure"),
    (CIBLE, "0 ou 1", "1 si le ressuage montre une indication relevante, 0 sinon"),
]
verite = (
    "Vérité connue : une fissure s'amorce quand les cycles subis dépassent la durée de vie de Basquin, "
    "N_f = 1e7 (limite / contrainte)^6, avec une dispersion de 30 % sur ln N_f ; limites d'endurance "
    "nominales : soudé 106 MPa, usiné 182 MPa, forgé 154 MPa, réduites de 4 % par µm de rugosité Ra. "
    "Environ 9 % des pièces montrent une indication. Le ressuage détecte 97 % des fissures et signale à tort "
    "0,2 % par µm de Ra des pièces saines. Cases non renseignées : 3 % des rugosités, 4 % des cycles."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : indication relevante au ressuage, 0 ou 1", "classification déséquilibrée",
             f"jeu simulé, fatigue de Basquin et contrôle par ressuage, graine {GRAINE}",
             "Une ligne est une pièce contrôlée au ressuage.", colonnes, verite)

# 5. Calibration : régression logistique sur le découpage du défi (stratifié, 25 % en test)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
colonnes_x = make_column_transformer((OneHotEncoder(), ["procede"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_app, y_app)
pred, plafond = simple.predict(X_test), indication_loi[y_test.index]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, indications {y.mean():.3f}")
print(f"f1_macro du modèle simple (test) : {f1_score(y_test, pred, average='macro'):.3f}, rappel {recall_score(y_test, pred):.3f}")
print(f"f1_macro plafond de la loi sans bruit (test) : {f1_score(y_test, plafond, average='macro'):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

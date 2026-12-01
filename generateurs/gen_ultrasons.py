"""Jeu simulé « ultrasons et coûts » : écrit MecaIA-Ultrasons_Couts.xlsx et sa fiche.

Écho d'un réflecteur disque (loi AVG) : A = 40 log10(d / 2) - 40 log10(s / 20) + biais de sonde. Une pièce
est refusée si le défaut dépasse 2,5 mm ; un défaut manqué coûte 20 fois une pièce écartée à tort. Graine fixée.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Ultrasons_Couts", "non_conforme", 500, 2030
DOSSIER = Path(__file__).parent / "donnees_refaites"
BIAIS = {"droite": 0.0, "angle_45": -2.0, "angle_70": -4.0}  # sensibilité de la sonde, dB
SEUIL_MM, COUT_FN, COUT_FP = 2.5, 20.0, 1.0                   # taille de refus, coûts relatifs d'une erreur
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Indications relevées : sonde, parcours du son, épaisseur de la pièce, taille réelle du défaut
sonde = rng.choice(list(BIAIS), size=N, p=[0.3, 0.4, 0.3])
s = rng.uniform(8, 80, N)                         # parcours du faisceau jusqu'au réflecteur, mm
epaisseur = rng.uniform(20, 100, N)               # épaisseur de la pièce, mm, sans effet sur l'écho
d_vrai = rng.lognormal(np.log(1.8), 0.45, N)      # diamètre équivalent du défaut, mm
refus = d_vrai >= SEUIL_MM

# 2. Loi de l'écho : amplitude en dB par rapport au trou de référence (2 mm à 20 mm), orientation et appareil
biais = np.array([BIAIS[k] for k in sonde])
A = 40 * np.log10(d_vrai / 2) - 40 * np.log10(s / 20) + biais + rng.normal(0, 1.5, N) + rng.normal(0, 0.5, N)
longueur = np.sqrt(d_vrai**2 + (0.10 * s) ** 2) * rng.lognormal(0, 0.12, N)   # longueur à -6 dB, étalement du faisceau
d_loi = 2 * 10 ** ((A.round(1) - biais + 40 * np.log10(s / 20)) / 40)           # diamètre déduit par la loi, sans bruit
refus_loi = d_loi >= SEUIL_MM                                                   # meilleure prédiction possible

# 3. Tableau au format du rapport de contrôle, quelques cases non relevées
df = pd.DataFrame({
    "sonde": sonde,
    "epaisseur_mm": epaisseur.round(0),
    "profondeur_mm": s.round(1),
    "amplitude_dB": A.round(1),
    "longueur_indication_mm": longueur.round(1),
    CIBLE: refus.astype(int),
})
df.loc[rng.random(N) < 0.03, "profondeur_mm"] = np.nan
df.loc[rng.random(N) < 0.04, "longueur_indication_mm"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("sonde", "catégorie", "droite, angle_45 ou angle_70"),
    ("epaisseur_mm", "mm", "épaisseur de la pièce, sans effet sur l'écho"),
    ("profondeur_mm", "mm", "parcours du faisceau jusqu'à l'indication"),
    ("amplitude_dB", "dB", "amplitude de l'écho par rapport au trou de référence de 2 mm à 20 mm"),
    ("longueur_indication_mm", "mm", "longueur de l'indication, chute de 6 dB"),
    (CIBLE, "0 ou 1", "1 si le défaut dépasse 2,5 mm, établi par découpe et radiographie"),
]
verite = (
    "Vérité connue : A = 40 log10(d / 2) − 40 log10(s / 20) + biais, avec d le diamètre équivalent du défaut, "
    "s le parcours du faisceau, biais = 0 dB (droite), −2 dB (angle 45) ou −4 dB (angle 70). Diamètres log-normaux "
    "de médiane 1,8 mm ; orientation : bruit de 1,5 dB ; appareil : 0,5 dB ; longueur = √(d² + (0,10 s)²) à 12 % près. "
    "Une pièce est refusée si d ≥ 2,5 mm (environ 23 % des lignes). Coûts relatifs : écarter à tort une bonne pièce "
    "vaut 1, laisser passer un défaut vaut 20. Cases non relevées : 3 % des profondeurs, 4 % des longueurs."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : défaut de plus de 2,5 mm, 0 ou 1", "classification avec matrice de coûts",
             f"jeu simulé, écho d'un réflecteur disque (loi AVG), graine {GRAINE}",
             "Une ligne est une indication relevée au contrôle ultrasonore d'une soudure.", colonnes, verite)

# 5. Calibration : régression logistique, découpage stratifié du défi (25 % en test)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
colonnes_x = make_column_transformer((OneHotEncoder(), ["sonde"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_app, y_app)
proba, plafond = simple.predict_proba(X_test)[:, 1], refus_loi[y_test.index]


def cout(classes_pred):
    """Coût total en test : COUT_FN par défaut manqué, COUT_FP par pièce écartée à tort."""
    vn, fp, fn, vp = confusion_matrix(y_test, classes_pred).ravel()
    return COUT_FN * fn + COUT_FP * fp


print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, refusés {y.mean():.3f}")
print(f"f1_macro du modèle simple (test) : {f1_score(y_test, proba > 0.5, average='macro'):.3f}, exactitude {accuracy_score(y_test, proba > 0.5):.3f}")
print(f"f1_macro plafond de la loi sans bruit (test) : {f1_score(y_test, plafond, average='macro'):.3f}")
print(f"Coût en test : seuil 0,5 : {cout(proba > 0.5):.0f} ; seuil de coût 1/21 : {cout(proba > 1 / 21):.0f} ; loi : {cout(plafond):.0f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

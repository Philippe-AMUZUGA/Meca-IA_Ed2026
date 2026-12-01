"""Jeu simulé « défauts de roulement » : écrit MecaIA-Defauts_Roulement.xlsx et sa fiche.

Roulement 6205 (9 billes) : fréquences de défaut BPFO, BPFI, BSF déduites de la géométrie. Les indicateurs
vibratoires sont tirés selon la classe, la sévérité et la vitesse. Graine fixée : même fichier à chaque passage.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Defauts_Roulement", "etat", 500, 2034
DOSSIER = Path(__file__).parent / "donnees_refaites"
Z, d_bille, D_pas = 9, 7.94, 39.04                           # nombre de billes, diamètre de bille et du cercle primitif, mm
RAPPORTS = {"BPFO": Z / 2 * (1 - d_bille / D_pas),           # fréquence de défaut / fréquence de rotation
            "BPFI": Z / 2 * (1 + d_bille / D_pas),
            "BSF": D_pas / (2 * d_bille) * (1 - (d_bille / D_pas) ** 2)}
CLASSES = ["sain", "bague_ext", "bague_int", "bille"]
POIDS = np.array([[0, 0, 0], [1.0, 0, 0.1], [0.1, 0.9, 0.1], [0, 0.1, 0.8]])  # raie excitée par chaque classe
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Mesures : état du roulement, vitesse de rotation, sévérité du défaut
c = rng.choice(len(CLASSES), size=N, p=[0.4, 0.2, 0.2, 0.2])
rpm = rng.uniform(500, 4000, N)
sev = rng.lognormal(np.log(2.8), 0.4, N) * (c > 0)              # sévérité : 0 pour un roulement sain
excitation = sev[:, None] * POIDS[c]                          # sévérité portée par chacune des trois raies

# 2. Loi : plancher de bruit de chaque raie selon la vitesse et la fréquence, surélevé par le défaut
f_raie = np.array(list(RAPPORTS.values())) * rpm[:, None] / 60                  # Hz
plancher = 0.05 * (rpm[:, None] / 1500) ** 3 * (100 / f_raie) ** 0.5          # mm/s
amplitude = plancher * (1 + excitation) * rng.lognormal(0, 0.2, (N, 3))        # raies mesurées, dispersion de 20 %
pire = (1 + excitation).max(axis=1)
rms = (rpm / 1500) * (1 + 0.08 * (pire - 1)) * rng.lognormal(0, 0.08, N)
kurtosis = 3 + 0.6 * np.log(pire) + rng.normal(0, 0.5, N)
crete = 3.5 + 0.5 * np.log(pire) + rng.normal(0, 0.6, N)
e = amplitude / plancher                                                         # excès de chaque raie sur le plancher
etat_loi = np.where(e.max(axis=1) > 1.7, e.argmax(axis=1) + 1, 0)               # règle : raie à plus de 4,6 dB du plancher

# 3. Tableau au format d'un relevé de maintenance conditionnelle, quelques valeurs absentes
df = pd.DataFrame({
    "vitesse_rpm": rpm.round(0),
    "rms_mm_s": rms.round(2),
    "kurtosis": kurtosis.round(2),
    "facteur_crete": crete.round(2),
    "amplitude_BPFO_mm_s": amplitude[:, 0].round(3),
    "amplitude_BPFI_mm_s": amplitude[:, 1].round(3),
    "amplitude_BSF_mm_s": amplitude[:, 2].round(3),
    CIBLE: np.array(CLASSES)[c],
})
df.loc[rng.random(N) < 0.03, "kurtosis"] = np.nan
df.loc[rng.random(N) < 0.02, "rms_mm_s"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("vitesse_rpm", "tr/min", "vitesse de rotation de l'arbre"),
    ("rms_mm_s", "mm/s", "vitesse vibratoire efficace globale"),
    ("kurtosis", "sans unité", "aplatissement du signal temporel (3 pour un bruit gaussien)"),
    ("facteur_crete", "sans unité", "rapport de la crête à la valeur efficace"),
    ("amplitude_BPFO_mm_s", "mm/s", "amplitude spectrale à la fréquence de défaut de bague extérieure"),
    ("amplitude_BPFI_mm_s", "mm/s", "amplitude spectrale à la fréquence de défaut de bague intérieure"),
    ("amplitude_BSF_mm_s", "mm/s", "amplitude spectrale à la fréquence de défaut de bille"),
    (CIBLE, "catégorie", "sain, bague_ext, bague_int ou bille"),
]
verite = (
    "Vérité connue : roulement de 9 billes (diamètre 7,94 mm, cercle primitif 39,04 mm), fréquences de défaut "
    "BPFO = 3,585 fr, BPFI = 5,415 fr, BSF = 2,357 fr, avec fr = vitesse / 60. Plancher de chaque raie : "
    "0,05 mm/s (vitesse / 1500)^3 (100 / fréquence)^0,5. Un défaut de sévérité s (log-normale, médiane 2,8) multiplie "
    "par 1 + s w la raie qu'il excite : w = 1,0 (BPFO), 0,9 (BPFI) ou 0,8 (BSF), avec 0,1 de fuite sur les raies voisines. "
    "Dispersion des raies : 20 % (environ 1,7 dB). Kurtosis, facteur de crête et valeur efficace croissent avec la sévérité sans "
    "distinguer le type de défaut. Classes : 40 % sain, 20 % pour chaque défaut. Cases vides : 3 % des kurtosis, 2 % des valeurs efficaces."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : état du roulement, quatre classes", "classification multiclasse",
             f"jeu simulé, fréquences cinématiques de défaut de roulement, graine {GRAINE}",
             "Une ligne est une mesure vibratoire sur le palier d'un roulement.", colonnes, verite)

# 5. Calibration : régression logistique multiclasse, découpage stratifié (25 % en test)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
simple = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_app, y_app)
pred, plafond = simple.predict(X_test), np.array(CLASSES)[etat_loi[y_test.index]]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"f1_macro du modèle simple (test) : {f1_score(y_test, pred, average='macro'):.3f}, exactitude {accuracy_score(y_test, pred):.3f}")
print(f"f1_macro plafond de la loi sans bruit (test) : {f1_score(y_test, plafond, average='macro'):.3f}")
print("Fréquences de défaut / fr : " + ", ".join(f"{k} {v:.3f}" for k, v in RAPPORTS.items()))
print(f"Durée : {time.perf_counter() - debut:.2f} s")

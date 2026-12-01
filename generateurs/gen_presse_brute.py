"""Jeu simulé « relevés de presse bruts » : écrit MecaIA-Presse_Brute.xlsx et sa fiche.

Refoulement d'un plot cylindrique de 20 à 350 °C : F = Rf A (1 + mu d / (3 h)) (loi de refoulement). Le relevé est
brut : unités mêlées, doublons, valeurs aberrantes, cases vides. Graine fixée, même fichier à chaque passage.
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

NOM, CIBLE, N, GRAINE = "Presse_Brute", "effort_max_kN", 500, 2029   # N : relevés distincts, avant doublons
DOSSIER = Path(__file__).parent / "donnees_refaites"
FROTTEMENT = {"graphite": 0.08, "graisse": 0.15, "sec": 0.35}          # coefficient de Coulomb, sans unité
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Plots refoulés : géométrie, température, vitesse de traverse, lubrifiant
lubrifiant = rng.choice(list(FROTTEMENT), size=N, p=[0.35, 0.40, 0.25])
d = rng.uniform(20, 60, N)           # diamètre du plot, mm
h = rng.uniform(15, 60, N)           # hauteur du plot, mm
T = rng.uniform(20, 350, N)          # température du plot, °C
v = rng.uniform(5, 50, N)            # vitesse de la traverse, mm/s

# 2. Loi de refoulement : contrainte d'écoulement décroissante avec T, sensible à la vitesse de déformation v/h
mu = np.array([FROTTEMENT[m] for m in lubrifiant])
Rf = 320 * (1 - 0.002 * (T - 20)) * (v / h) ** 0.08 * rng.normal(1, 0.02, N)      # MPa, dispersion du lot 2 %
F_loi = 320 * (1 - 0.002 * (T - 20)) * (v / h) ** 0.08 * np.pi * d**2 / 4 * (1 + mu * d / (3 * h)) / 1000
F = Rf * np.pi * d**2 / 4 * (1 + mu * d / (3 * h)) / 1000 * rng.normal(1, 0.015, N)  # capteur : 1,5 %, kN

# 3. Relevé brut : unités mêlées (pouces, °F), aberrations de capteur, cases vides, doublons
pouce, fahr = rng.random(N) < 0.18, rng.random(N) < 0.15
df = pd.DataFrame({
    "lubrifiant": lubrifiant,
    "diametre": np.where(pouce, d / 25.4, d).round(2),
    "unite_diametre": np.where(pouce, "in", "mm"),
    "hauteur_mm": h.round(1),
    "temperature": np.where(fahr, T * 1.8 + 32, T).round(0),
    "unite_temperature": np.where(fahr, "F", "C"),
    "vitesse_mm_s": v.round(1),
    CIBLE: F.round(0),
})
df.loc[rng.random(N) < 0.015, "temperature"] = 9999       # thermocouple ouvert
df.loc[rng.random(N) < 0.015, "vitesse_mm_s"] = 999       # codeur en défaut
df.loc[rng.random(N) < 0.010, "diametre"] = 0             # saisie oubliée
df.loc[rng.random(N) < 0.04, "hauteur_mm"] = np.nan
df.loc[rng.random(N) < 0.03, "vitesse_mm_s"] = np.nan
doublons = np.sort(rng.choice(N, size=24, replace=False))  # lignes enregistrées deux fois de suite
ordre = np.sort(np.concatenate([np.arange(N), doublons]))
df, F_loi = df.iloc[ordre].reset_index(drop=True), F_loi[ordre]

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("lubrifiant", "catégorie", "graphite, graisse ou sec"),
    ("diametre", "mm ou in", "diamètre du plot, dans l'unité de `unite_diametre`"),
    ("unite_diametre", "catégorie", "mm ou in"),
    ("hauteur_mm", "mm", "hauteur initiale du plot"),
    ("temperature", "°C ou °F", "température du plot, dans l'unité de `unite_temperature`"),
    ("unite_temperature", "catégorie", "C ou F"),
    ("vitesse_mm_s", "mm/s", "vitesse de la traverse"),
    (CIBLE, "kN", "effort maximal relevé sur le capteur de la presse"),
]
verite = (
    "Vérité connue : F = Rf (π d² / 4) (1 + μ d / (3 h)), avec Rf = 320 MPa (1 − 0,002 (T − 20 °C)) (v / h)^0,08 "
    "et μ = 0,08 (graphite), 0,15 (graisse) ou 0,35 (sec). Dispersion du lot 2 %, bruit du capteur d'effort 1,5 %. "
    "Défauts du relevé : 18 % des diamètres en pouces et 15 % des températures en °F ; thermocouple ouvert "
    "(9999) sur 1,5 % des températures, codeur en défaut (999) sur 1,5 % des vitesses, diamètre 0 sur 1 % des "
    "lignes ; 24 lignes enregistrées deux fois de suite ; cases vides : 4 % des hauteurs, 3 % des vitesses."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : effort maximal de la presse, kN", "régression, données à nettoyer",
             f"jeu simulé, loi de refoulement d'un plot de 20 à 350 °C, graine {GRAINE}",
             "Une ligne est un refoulement relevé sur la presse (certaines lignes sont enregistrées deux fois).",
             colonnes, verite)

# 5. Calibration : nettoyage puis régression linéaire (découpage du défi, 25 % en test)
net = df.drop_duplicates().copy()
net["diametre_mm"] = net["diametre"].where(net["unite_diametre"] == "mm", net["diametre"] * 25.4)
net["temperature_C"] = net["temperature"].where(net["unite_temperature"] == "C", (net["temperature"] - 32) / 1.8)
net.loc[~net["diametre_mm"].between(10, 80), "diametre_mm"] = np.nan
net.loc[~net["temperature_C"].between(0, 600), "temperature_C"] = np.nan
net.loc[net["vitesse_mm_s"] > 100, "vitesse_mm_s"] = np.nan
net = net.drop(columns=["diametre", "unite_diametre", "temperature", "unite_temperature"])


def score(tableau):
    """R2 en test d'un modèle linéaire (encodage, imputation médiane), 25 % en test, random_state=42."""
    X, y = tableau.drop(columns=CIBLE), tableau[CIBLE]
    X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    cat = list(X.select_dtypes(exclude="number").columns)
    colonnes_x = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cat), remainder=SimpleImputer(strategy="median"))
    pipe = make_pipeline(colonnes_x, LinearRegression()).fit(X_app, y_app)
    return r2_score(y_test, pipe.predict(X_test)), y_test.index


r2_net, indice = score(net)
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 du modèle simple après nettoyage (test) : {r2_net:.3f}")
print(f"R2 plafond de la loi sans bruit (test) : {r2_score(net.loc[indice, CIBLE], F_loi[indice]):.3f}")
print(f"R2 sans nettoyage (test) : {score(df)[0]:.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

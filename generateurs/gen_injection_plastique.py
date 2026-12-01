"""Jeu simulé « injection plastique » : écrit MecaIA-Injection_Plastique.xlsx et sa fiche.

Moulage par injection d'un boîtier à une cavité : pièce incomplète (pression de remplissage), bavure (force de fermeture
contre pression en cavité), retassure (impulsion de maintien), gauchissement (écart de température entre les deux
demi-moules). Le défaut dominant est le premier de la liste. Graine fixée : deux exécutions écrivent le même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Injection_Plastique", "type_defaut", 1000, 2046
DOSSIER = Path(__file__).parent / "donnees_refaites"
MATIERES = {"PP": (230.0, 1.0, 150.0), "ABS": (240.0, 1.3, 120.0), "PA66": (285.0, 0.8, 200.0)}  # T nominale °C, viscosité relative, impulsion de maintien MPa.s
SURFACE_MM2, RAPPORT_CAVITE, ECART_MAX, DISPERSION = 8400.0, 0.5, 6.0, 0.02   # surface projetée, pression en cavité / pression d'injection, écart admis entre demi-moules, °C
CLASSES = ["conforme", "incomplete", "bavure", "retassure", "gauchissement"]
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Relevés de production : matière, température du fondu, écart des demi-moules, pressions, temps de maintien, force de fermeture
matiere = rng.choice(list(MATIERES), size=N, p=[0.4, 0.35, 0.25])
t_nom, visc, impulsion = (np.array([MATIERES[m][k] for m in matiere]) for k in range(3))
T = (t_nom + rng.uniform(-25, 25, N)).round(0)             # température du fondu, °C
ecart = (rng.normal(0, 5.0, N) * 2).round(0) / 2           # température du demi-moule fixe moins celle du demi-moule mobile, °C
p_inj = rng.uniform(50, 150, N).round(0)                    # pression d'injection, MPa
p_mnt = rng.uniform(15, 90, N).round(0)                     # pression de maintien, MPa
t_mnt = rng.uniform(1.5, 12, N).round(1)                    # temps de maintien, s
force = rng.uniform(250, 850, N).round(-1)                  # force de fermeture, kN

# 2. Loi : quatre seuils, chacun dispersé de 2 % d'une pièce à l'autre ; défaut dominant : le premier de la liste des classes
p_remplissage = 55 * visc * np.exp(-0.025 * (T - t_nom))                           # MPa, viscosité décroissante avec la température
f_requise = SURFACE_MM2 * RAPPORT_CAVITE * p_inj * (1 + 0.003 * (T - t_nom)) / 1000   # kN, force qui s'oppose à l'ouverture du moule
dispersion = rng.lognormal(0, DISPERSION, (N, 4))
sans_dispersion = np.column_stack([p_inj < p_remplissage, force < f_requise, p_mnt * t_mnt < impulsion, np.abs(ecart) > ECART_MAX])
avec_dispersion = np.column_stack([p_inj < p_remplissage * dispersion[:, 0], force < f_requise * dispersion[:, 1],
                                   p_mnt * t_mnt < impulsion * dispersion[:, 2], np.abs(ecart) > ECART_MAX * dispersion[:, 3]])
classe = np.where(avec_dispersion.any(axis=1), 1 + avec_dispersion.argmax(axis=1), 0)
classe_loi = np.where(sans_dispersion.any(axis=1), 1 + sans_dispersion.argmax(axis=1), 0)   # meilleure prédiction possible

# 3. Tableau au format d'un relevé de presse, quelques cases non relevées
df = pd.DataFrame({
    "matiere": matiere,
    "temperature_fusion_C": T,
    "ecart_temperature_moule_C": ecart,
    "pression_injection_MPa": p_inj,
    "pression_maintien_MPa": p_mnt,
    "temps_maintien_s": t_mnt,
    "force_fermeture_kN": force,
    CIBLE: np.array(CLASSES)[classe],
})
df.loc[rng.random(N) < 0.03, "temperature_fusion_C"] = np.nan
df.loc[rng.random(N) < 0.02, "temps_maintien_s"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("matiere", "catégorie", "PP, ABS ou PA66"),
    ("temperature_fusion_C", "°C", "température du fondu à l'injection"),
    ("ecart_temperature_moule_C", "°C", "température du demi-moule fixe moins celle du demi-moule mobile"),
    ("pression_injection_MPa", "MPa", "pression d'injection"),
    ("pression_maintien_MPa", "MPa", "pression de maintien"),
    ("temps_maintien_s", "s", "durée du maintien en pression"),
    ("force_fermeture_kN", "kN", "force de fermeture de la presse"),
    (CIBLE, "catégorie", "conforme, incomplete, bavure, retassure ou gauchissement : défaut dominant de la pièce"),
]
verite = (
    "Vérité connue : moule à une cavité de 8 400 mm² de surface projetée, pression en cavité égale à la moitié de la pression d'injection. "
    "Pièce incomplète si la pression d'injection est inférieure à P = 55 η exp(−0,025 (T − Tn)) MPa, avec η = 1,0 (PP), 1,3 (ABS) ou 0,8 (PA66) "
    "et Tn = 230, 240 ou 285 °C. Bavure si la force de fermeture est inférieure à 4,2 p (1 + 0,003 (T − Tn)) kN, p étant la pression d'injection en MPa. "
    "Retassure si l'impulsion de maintien (pression par durée) est inférieure à 150 (PP), 120 (ABS) ou 200 (PA66) MPa·s. "
    "Gauchissement si l'écart de température entre les demi-moules dépasse 6 °C en valeur absolue, quel que soit son signe. "
    "Le défaut dominant est le premier de cette liste. Chaque seuil varie de 2 % d'une pièce à l'autre. "
    "Cases vides : 3 % des températures du fondu, 2 % des temps de maintien."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : défaut dominant de la pièce moulée, cinq classes", "classification multiclasse, seuils obliques et défaut en bande",
             f"jeu simulé, moulage par injection (pression de remplissage, force de fermeture, impulsion de maintien, écart des demi-moules), graine {GRAINE}",
             "Une ligne est une pièce moulée, avec les réglages de la presse qui l'ont produite.", colonnes, verite)

# 5. Contrôle de la loi : la loi sans dispersion retrouve au moins 95 % des classes, chaque classe pèse au moins 8 %
assert (classe_loi == classe).mean() >= 0.95, "la loi sans dispersion retrouve moins de 95 % des classes"
assert df[CIBLE].value_counts(normalize=True).min() >= 0.08, "une classe pèse moins de 8 % des pièces"

# 6. Calibration : régression logistique, découpage stratifié (25 % en test)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
colonnes_x = make_column_transformer((OneHotEncoder(), ["matiere"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_app, y_app)
pred, plafond = simple.predict(X_test), np.array(CLASSES)[classe_loi][X_test.index]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, classes {y.value_counts(normalize=True).round(3).to_dict()}")
print(f"Exactitude du modèle simple (test) : {accuracy_score(y_test, pred):.3f}, f1_macro {f1_score(y_test, pred, average='macro'):.3f}")
print(f"Exactitude plafond de la loi sans dispersion (test) : {accuracy_score(y_test, plafond):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

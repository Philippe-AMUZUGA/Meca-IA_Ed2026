"""Jeu simulé « flèche d'une poutre » : écrit MecaIA-Fleche_Poutre.xlsx et sa fiche.

Poutre rectangulaire sur deux appuis simples, chargée en son milieu : f = F L^3 / (48 E I),
I = b h^3 / 12. La graine est fixée : deux exécutions écrivent exactement le même fichier.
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

from _gen_commun import apercu, ecrire_xlsx

NOM, CIBLE, N, GRAINE = "Fleche_Poutre", "fleche_mm", 480, 2026
DOSSIER = Path(__file__).parent / "donnees_refaites"
MODULES = {"acier": 210_000.0, "titane": 114_000.0, "aluminium": 70_000.0}  # module d'Young, MPa
UNITES = [("materiau", "catégorie", ""), ("longueur_mm", "mm", ""), ("largeur_mm", "mm", ""), ("hauteur_mm", "mm", ""), ("charge_N", "N", ""), ("temperature_C", "°C", ""), (CIBLE, "mm", "")]  # unités des colonnes, pour l'aperçu de la fiche
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Éprouvettes et chargement, tirés dans les plages d'un banc de flexion
materiau = rng.choice(list(MODULES), size=N, p=[0.5, 0.2, 0.3])
L = rng.uniform(600, 1200, N)          # portée entre appuis, mm
b = rng.uniform(25, 40, N)             # largeur de la section, mm
h = rng.uniform(30, 50, N)             # hauteur de la section, mm
F = rng.uniform(400, 1500, N)          # charge au milieu, N
temperature = rng.normal(22, 3, N)     # ambiance du banc, sans effet mesurable

# 2. Loi physique, dispersion du matériau d'un lot à l'autre, bruit du comparateur
E_nominal = np.array([MODULES[m] for m in materiau])
E = E_nominal * rng.normal(1, 0.02, N)
f_mesuree = F * L**3 / (4 * E * b * h**3) * rng.normal(1, 0.03, N) + rng.normal(0, 0.01, N)
f_loi = F * L**3 / (4 * E_nominal * b * h**3)  # meilleure prédiction possible, sans bruit

# 3. Tableau au format du relevé d'essai, avec quelques cases non relevées
df = pd.DataFrame({
    "materiau": materiau,
    "longueur_mm": L.round(0),
    "largeur_mm": b.round(1),
    "hauteur_mm": h.round(1),
    "charge_N": F.round(0),
    "temperature_C": temperature.round(1),
    CIBLE: f_mesuree.round(3),
})
df.loc[rng.random(N) < 0.02, "largeur_mm"] = np.nan
df.loc[rng.random(N) < 0.04, "temperature_C"] = np.nan


DOSSIER.mkdir(exist_ok=True)
xlsx = DOSSIER / f"MecaIA-{NOM}.xlsx"
ecrire_xlsx(df, xlsx)
octets = xlsx.read_bytes()

# 4. Fiche du jeu, au gabarit des jeux du dépôt
manquants = ", ".join(f"`{c}` : {n}" for c, n in df.isna().sum().items() if n > 0)
fiche = f"""# MecaIA-{NOM}.xlsx

| Champ | Valeur |
|---|---|
| fichier | `MecaIA-{NOM}.xlsx`, une seule feuille |
| sha256 | `{hashlib.sha256(octets).hexdigest()}` |
| octets | {len(octets)} |
| lignes, colonnes | {df.shape[0]}, {df.shape[1]} |
| cible | `{CIBLE}` : flèche mesurée au milieu de la portée, mm |
| type_probleme | régression |
| origine_publique | jeu simulé, loi de flexion des poutres (Euler-Bernoulli), graine {GRAINE} |
| licence_origine | CC BY 4.0 |
| transformation | simulé |
| valeurs manquantes | {manquants} |

Une ligne est un essai de flexion trois points sur une barre rectangulaire.

| Colonne | Unité | Description |
|---|---|---|
| `materiau` | catégorie | acier, titane ou aluminium |
| `longueur_mm` | mm | portée entre les deux appuis |
| `largeur_mm` | mm | largeur b de la section |
| `hauteur_mm` | mm | hauteur h de la section, dans le sens de la charge |
| `charge_N` | N | charge ponctuelle appliquée au milieu |
| `temperature_C` | °C | température ambiante du banc, sans effet sur la flèche |
| `{CIBLE}` | mm | flèche mesurée au comparateur |

Aperçu : 6 lignes réelles du fichier, avec l'unité de chaque colonne.

{apercu(df, UNITES)}

Vérité connue : f = F L³ / (48 E I) avec I = b h³ / 12, soit f = F L³ / (4 E b h³). Modules nominaux :
acier 210 GPa, titane 114 GPa, aluminium 70 GPa, dispersés de 2 % d'un lot à l'autre. Mesure : bruit
relatif de 3 % et bruit absolu de 0,01 mm. Cases non relevées : 2 % des largeurs, 4 % des températures.
"""
(DOSSIER / f"MecaIA-{NOM}.md").write_text(fiche, encoding="utf-8")

# 5. Calibration : modèle simple sur le découpage du défi (25 % en test, random_state=42)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
colonnes = make_column_transformer((OneHotEncoder(), ["materiau"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes, LinearRegression()).fit(X_app, y_app)
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 du modèle simple (test) : {r2_score(y_test, simple.predict(X_test)):.3f}")
print(f"R2 plafond de la loi sans bruit (test) : {r2_score(y_test, f_loi[y_test.index]):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

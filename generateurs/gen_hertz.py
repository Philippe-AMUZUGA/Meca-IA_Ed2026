"""Jeu simulé « contact de Hertz » : écrit MecaIA-Contact_Hertz.xlsx et sa fiche.

Bille en acier sur un plan : p0 = (6 F E*^2 / (pi^3 R^2))^(1/3). Graine fixée ; exposant 1/3 vérifié à 5 %.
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

NOM, CIBLE, N, GRAINE = "Contact_Hertz", "pression_max_MPa", 400, 2027
DOSSIER = Path(__file__).parent / "donnees_refaites"
E_BILLE, NU_BILLE = 210_000.0, 0.30                      # bille en acier : MPa, sans unité
BIAIS = {"grossier": 0.94, "moyen": 0.98, "fin": 0.995}  # le maillage sous-estime le pic
UNITES = [("charge_N", "N", ""), ("rayon_bille_mm", "mm", ""), ("module_plan_GPa", "GPa", ""), ("poisson_plan", "sans unité", ""), ("maillage", "catégorie", ""), (CIBLE, "MPa", "")]  # unités des colonnes, pour l'aperçu de la fiche
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Plan de calcul : charge et rayon tirés sur une échelle logarithmique
F = np.exp(rng.uniform(np.log(10), np.log(1000), N))    # charge normale, N
R = np.exp(rng.uniform(np.log(5), np.log(25), N))       # rayon de la bille, mm
E_plan = rng.uniform(70_000, 210_000, N)                 # module du plan, MPa
nu_plan = rng.uniform(0.26, 0.34, N)                     # coefficient de Poisson du plan
maillage = rng.choice(list(BIAIS), size=N, p=[0.3, 0.4, 0.3])

# 2. Loi de Hertz, biais du maillage et petite dispersion numérique
E_etoile = 1 / ((1 - NU_BILLE**2) / E_BILLE + (1 - nu_plan**2) / E_plan)
p_vraie = (6 * F * E_etoile**2 / (np.pi**3 * R**2)) ** (1 / 3)
p_loi = p_vraie * np.array([BIAIS[m] for m in maillage])  # meilleure prédiction possible
p_calcul = p_loi * rng.normal(1, 0.015, N)

# 3. Tableau des résultats de calcul, quelques coefficients non renseignés
df = pd.DataFrame({
    "charge_N": F.round(1),
    "rayon_bille_mm": R.round(2),
    "module_plan_GPa": (E_plan / 1000).round(1),
    "poisson_plan": nu_plan.round(3),
    "maillage": maillage,
    CIBLE: p_calcul.round(1),
})
df.loc[rng.random(N) < 0.03, "poisson_plan"] = np.nan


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
| cible | `{CIBLE}` : pression maximale de contact calculée, MPa |
| type_probleme | régression, substitut de calcul |
| origine_publique | jeu simulé, théorie du contact de Hertz (sphère sur plan), graine {GRAINE} |
| licence_origine | CC BY 4.0 |
| transformation | simulé |
| valeurs manquantes | {manquants} |

Une ligne est un calcul élastique du contact entre une bille en acier (210 GPa, 0,30) et un plan.

| Colonne | Unité | Description |
|---|---|---|
| `charge_N` | N | charge normale appliquée à la bille |
| `rayon_bille_mm` | mm | rayon R de la bille |
| `module_plan_GPa` | GPa | module d'Young du plan |
| `poisson_plan` | sans unité | coefficient de Poisson du plan |
| `maillage` | catégorie | finesse du maillage : grossier, moyen ou fin |
| `{CIBLE}` | MPa | pression maximale au centre du contact |

Aperçu : 6 lignes réelles du fichier, avec l'unité de chaque colonne.

{apercu(df, UNITES)}

Vérité connue : p0 = (6 F E*² / (π³ R²))^(1/3), avec 1/E* = (1 − ν₁²)/E₁ + (1 − ν₂²)/E₂ : exposant 1/3
pour la charge, −2/3 pour le rayon. Le maillage sous-estime le pic de 6 % (grossier), 2 % (moyen) ou
0,5 % (fin) ; dispersion numérique de 1,5 % ; coefficient de Poisson non renseigné pour 3 % des calculs.
"""
(DOSSIER / f"MecaIA-{NOM}.md").write_text(fiche, encoding="utf-8")

# 5. Calibration sur le découpage du défi (25 % en test, random_state=42)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
colonnes = make_column_transformer((OneHotEncoder(), ["maillage"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes, LinearRegression()).fit(X_app, y_app)

# 6. Contrôle de la loi : régression de log p sur log F, log R, log E et le maillage
lois = np.log(X_app[["charge_N", "rayon_bille_mm", "module_plan_GPa"]]).join(pd.get_dummies(X_app["maillage"]))
a_F, a_R = LinearRegression().fit(lois, np.log(y_app)).coef_[:2]
assert abs(a_F / (1 / 3) - 1) < 0.05, f"exposant de la charge hors tolérance : {a_F:.4f}"
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 du modèle simple (test) : {r2_score(y_test, simple.predict(X_test)):.3f}")
print(f"R2 plafond de la loi sans bruit (test) : {r2_score(y_test, p_loi[y_test.index]):.3f}")
print(f"Exposants : charge {a_F:.4f} (théorie 1/3), rayon {a_R:.4f} (théorie -2/3)")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

"""Jeu simulé « contrôle dimensionnel », version à tolérances propres à chaque poste : écrit MecaIA-Controle_Dimensionnel.xlsx et sa fiche.

Arbres tournés puis rectifiés, contrôlés en fin de ligne. Les trois postes de rectification travaillent pour trois séries : la tolérance d'une
série est celle du plan multipliée par un facteur propre au poste (1,00, 0,90 ou 0,80). Une pièce est un rebut dès qu'une caractéristique vraie
sort de la tolérance de sa série ; l'usure de l'outil dégrade les caractéristiques. Même ordre de tirage que la version précédente. Graine fixée.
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

NOM, CIBLE, N, GRAINE = "Controle_Dimensionnel", "etat_piece", 1500, 2052
DOSSIER = Path(__file__).parent / "donnees_refaites"
CAPABILITE = {"A": 1.00, "B": 1.15, "C": 1.30}                        # facteur de dispersion de chaque poste de rectification
SERIE = {"A": 1.00, "B": 0.90, "C": 0.80}                             # facteur de la tolérance du plan propre à la série de chaque poste
TOLERANCES = np.array([5.0, 6.0, 1.8, 3.5])                          # plan : écart de cote µm, circularité µm, rugosité Ra µm, déficit de dureté HRC
BRUIT_RELATIF = 0.04                                                 # écart-type de l'instrument, en fraction de la tolérance du plan
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Tirage : poste de rectification, usure de l'outil, puis caractéristiques vraies de la pièce
poste = rng.choice(list(CAPABILITE), size=N, p=[0.4, 0.35, 0.25])
c = np.array([CAPABILITE[k] for k in poste])
u = rng.uniform(0, 1, N)                                             # usure de l'outil, fraction de sa durée de vie
cote = np.abs(rng.normal(0, 1, N)) * (1.3 + 2.0 * u) * c             # écart de cote vrai, en valeur absolue, µm
circ = rng.lognormal(np.log(1.1 + 1.5 * u), 0.45) * c                # défaut de circularité vrai, µm
ra = (0.35 + 0.85 * u) * rng.lognormal(0, 0.28, N) * c               # rugosité Ra vraie, µm
molle = rng.random(N) < 0.05 * (1 + u)                               # zone molle après le traitement thermique
durete = np.where(molle, rng.exponential(2.8, N), np.abs(rng.normal(0, 0.55, N)))   # déficit de dureté vrai, HRC

# 2. Loi : rebut dès qu'une caractéristique vraie dépasse la tolérance de sa série
vraies = np.column_stack([cote, circ, ra, durete])
tolerances_serie = TOLERANCES * np.array([SERIE[k] for k in poste])[:, None]
rebut = (vraies > tolerances_serie).any(axis=1)

# 3. Tableau au format d'un relevé de contrôle : bruit de l'instrument, lecture en valeur absolue, quelques rugosités non relevées
mesure = np.abs(vraies + rng.normal(0, 1, vraies.shape) * BRUIT_RELATIF * TOLERANCES)
df = pd.DataFrame({
    "poste": poste,
    "usure_outil_pct": (100 * u).round(0),
    "ecart_cote_um": mesure[:, 0].round(1),
    "circularite_um": mesure[:, 1].round(1),
    "rugosite_Ra_um": mesure[:, 2].round(2),
    "deficit_durete_HRC": mesure[:, 3].round(1),
    CIBLE: np.where(rebut, "rebut", "conforme"),
})
df.loc[rng.random(N) < 0.03, "rugosite_Ra_um"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("poste", "catégorie", "poste de rectification : A, B ou C ; chaque poste rectifie une série de pièces à tolérance propre"),
    ("usure_outil_pct", "%", "usure de l'outil au moment de la pièce, en pourcentage de sa durée de vie"),
    ("ecart_cote_um", "µm", "écart de cote mesuré, en valeur absolue, par rapport à la cote nominale"),
    ("circularite_um", "µm", "défaut de circularité mesuré"),
    ("rugosite_Ra_um", "µm", "rugosité arithmétique Ra mesurée"),
    ("deficit_durete_HRC", "HRC", "déficit de dureté mesuré par rapport au minimum exigé, en valeur absolue"),
    (CIBLE, "catégorie", "conforme ou rebut : état de la pièce au contrôle final"),
]
verite = (
    "Vérité connue : la pièce est un rebut dès qu'une caractéristique vraie dépasse la tolérance de sa série. Le plan donne écart de cote 5 µm, "
    "circularité 6 µm, rugosité Ra 1,8 µm, déficit de dureté 3,5 HRC ; le poste A rectifie la série à la tolérance du plan, le poste B une série "
    "dont les tolérances valent 90 % de celles du plan, le poste C une série à 80 %. Avec u l'usure de l'outil (0 à 1) et c = 1,00, 1,15 ou 1,30 "
    "selon le poste : écart de cote en valeur absolue d'une loi normale d'écart-type (1,3 + 2,0 u) c ; circularité log-normale de médiane "
    "(1,1 + 1,5 u) c et de dispersion 0,45 ; Ra = (0,35 + 0,85 u) c fois une log-normale de dispersion 0,28 ; zone molle avec la probabilité "
    "0,05 (1 + u), déficit exponentiel de moyenne 2,8 HRC (sinon valeur absolue d'une loi normale de 0,55). Chaque mesure ajoute un bruit "
    "d'instrument de 4 % de la tolérance du plan et se lit en valeur absolue. Coûts relatifs : arrêter à tort une bonne pièce vaut 1, expédier "
    "un rebut vaut 25 (retour, tri, arrêt de ligne chez le client). Cases non relevées : 3 % des rugosités."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : conforme ou rebut", "classification binaire, coûts asymétriques",
             f"jeu simulé, contrôle dimensionnel d'arbres usinés (tolérances de cote, de forme, de rugosité et de dureté propres à chaque série, usure de l'outil), graine {GRAINE}",
             "Une ligne est une pièce contrôlée en fin de ligne, avec le poste et l'usure de l'outil qui l'ont produite.", colonnes, verite)

# 5. Contrôles de la loi : part de rebuts réaliste, loi appliquée aux valeurs lues retrouvant au moins 95 % des états
assert 0.08 <= rebut.mean() <= 0.22, f"part de rebuts hors de 8 à 22 % : {rebut.mean():.3f}"
loi_lue = (mesure > tolerances_serie).any(axis=1)
assert (loi_lue == rebut).mean() >= 0.95, "la loi appliquée aux valeurs lues retrouve moins de 95 % des états"
plan_lu = (mesure > TOLERANCES).any(axis=1)
assert plan_lu[rebut].mean() <= 0.75, "la règle du plan, sans tolérance de série, doit laisser passer au moins un rebut sur quatre"

# 6. Calibration : régression logistique sur toutes les colonnes, découpage stratifié (25 % en test)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
colonnes_x = make_column_transformer((OneHotEncoder(), ["poste"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_app, y_app)
pred, plafond = simple.predict(X_test), np.where(loi_lue, "rebut", "conforme")[X_test.index]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, rebuts {rebut.mean():.3f}")
print(f"Exactitude du modèle simple (test) : {accuracy_score(y_test, pred):.3f}, f1_macro {f1_score(y_test, pred, average='macro'):.3f}")
print(f"Exactitude plafond de la loi sur les valeurs lues (test) : {accuracy_score(y_test, plafond):.3f}")
print(f"Exactitude de la règle du plan sans tolérance de série (test) : {accuracy_score(y_test, np.where(plan_lu, 'rebut', 'conforme')[X_test.index]):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

"""Jeu simulé « température de broche » : écrit MecaIA-Temperature_Broche.xlsx et sa fiche.

Échauffement du premier ordre d'une broche : T[k+1] = a T[k] + (1 - a) T_eq[k], avec T_eq = T_milieu + dT(vitesse).
8 machines suivies toutes les 5 min sur 5 h. Graine fixée : deux exécutions écrivent le même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Temperature_Broche", "temperature_broche_C", 480, 2031
DOSSIER = Path(__file__).parent / "donnees_refaites"
M, K, PAS, TAU, HORIZONS = 8, 60, 5.0, 30.0, (1, 3, 6)   # machines, relevés, pas (min), constante de temps (min), horizons en relevés
PALIERS = [0, 3000, 6000, 9000, 12000]                    # vitesses de consigne de la broche, tr/min
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Programme d'usinage : paliers de vitesse de 50 à 100 min, refroidissement et ambiance lentement variables
rpm = np.concatenate([np.repeat(rng.choice(PALIERS, 8, p=[0.15, 0.2, 0.25, 0.25, 0.15]), rng.integers(10, 21, 8))[:K][None] for _ in range(M)])
k = np.arange(K)
liquide = 20 + 1.5 * np.sin(2 * np.pi * k / 48 + rng.uniform(0, 6, (M, 1))) + rng.normal(0, 0.1, (M, K))   # °C
ambiant = 22 + rng.uniform(-2, 2, (M, 1)) + 0.02 * k + rng.normal(0, 0.1, (M, K))                          # °C
coef = rng.normal(1, 0.1, (M, 1))                          # pertes propres à chaque broche
a = np.exp(-PAS / (TAU * rng.normal(1, 0.1, (M, 1))))       # inertie thermique de chaque broche

# 2. Loi du premier ordre : l'équilibre dépend du refroidissement, de l'ambiance et des pertes (vitesse^1,5)
T_eq = 0.8 * liquide + 0.2 * ambiant + coef * 0.85 * (rpm / 1000) ** 1.5
T = np.empty((M, K))
T[:, 0] = ambiant[:, 0]                                    # départ à froid
for j in range(K - 1):
    T[:, j + 1] = a[:, 0] * T[:, j] + (1 - a[:, 0]) * T_eq[:, j]
decalage = rng.normal(0, 0.3, (M, 1))                      # biais propre à chaque sonde, °C
mesure = T + decalage + rng.normal(0, 0.3, (M, K))


def loi(h):
    """Prévision à h pas de la loi sans bruit aléatoire, partant de la mesure, avec le programme connu."""
    X = mesure - decalage
    prevu = np.full((M, K), np.nan)
    for t in range(K - h):
        x = X[:, t]
        for i in range(h):
            x = a[:, 0] * x + (1 - a[:, 0]) * T_eq[:, t + i]
        prevu[:, t] = x + decalage[:, 0]
    return prevu.ravel()


# 3. Tableau au format de l'historique machine, quelques valeurs non relevées
minutes = (np.arange(M)[:, None] * 1440 + k * PAS).ravel()   # un jour d'écart entre deux machines
horodatage = pd.Timestamp("2026-03-02 06:00") + pd.to_timedelta(minutes, unit="min")
df = pd.DataFrame({
    "machine": np.repeat([f"m{i + 1}" for i in range(M)], K),
    "horodatage": horodatage.strftime("%Y-%m-%d %H:%M"),
    "vitesse_rpm": rpm.ravel(),
    "temperature_liquide_C": liquide.round(1).ravel(),
    "temperature_ambiante_C": ambiant.round(1).ravel(),
    CIBLE: mesure.round(1).ravel(),
})
df.loc[rng.random(N) < 0.03, "vitesse_rpm"] = np.nan
df.loc[rng.random(N) < 0.04, "temperature_ambiante_C"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("machine", "catégorie", "m1 à m8, une broche par machine"),
    ("horodatage", "date et heure", "relevé toutes les 5 min, 60 relevés par machine"),
    ("vitesse_rpm", "tr/min", "vitesse de consigne de la broche"),
    ("temperature_liquide_C", "°C", "liquide de refroidissement à l'entrée de la broche"),
    ("temperature_ambiante_C", "°C", "air de l'atelier près de la machine"),
    (CIBLE, "°C", "température de la broche mesurée par la sonde du palier avant"),
]
verite = (
    "Vérité connue : T[k+1] = a T[k] + (1 − a) T_eq[k], a = exp(−5 / 30 min) à 10 % près selon la broche, "
    "T_eq = 0,8 T_liquide + 0,2 T_ambiante + c · 0,85 (vitesse / 1000)^1,5, c = 1 ± 10 % selon la broche. "
    "Départ à froid. Programme de vitesse : paliers de 0, 3000, 6000, 9000 ou 12 000 tr/min tenus de 50 à 100 min. "
    "Sonde : biais de 0,3 °C propre à chaque broche et bruit de 0,3 °C. Prévisions à 1, 3 et 6 relevés "
    "(5, 15 et 30 min). Cases non relevées : 3 % des vitesses, 4 % des températures ambiantes."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : température de la broche, °C", "série temporelle, prévision à plusieurs horizons",
             f"jeu simulé, échauffement thermique du premier ordre, graine {GRAINE}",
             "Une ligne est un relevé de cinq minutes sur une broche de machine-outil.", colonnes, verite)

# 5. Calibration : découpage par machines (25 % en test), horizon de 6 relevés ; persistance et régression sur décalages
g = df.groupby("machine")[CIBLE]
cible_h = {h: g.shift(-h) for h in HORIZONS}
retard = pd.DataFrame({"T": df[CIBLE], "T_1": g.shift(1).fillna(df[CIBLE]), "T_2": g.shift(2).fillna(df[CIBLE]),
                       "rpm": df["vitesse_rpm"], "liquide": df["temperature_liquide_C"], "air": df["temperature_ambiante_C"]})
app, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(df, groups=df["machine"]))
H = HORIZONS[1]                                          # horizon de référence : 3 relevés, 15 min
ok_app, ok_test = app[cible_h[H].iloc[app].notna()], test[cible_h[H].iloc[test].notna()]
regr = make_pipeline(SimpleImputer(strategy="median"), LinearRegression()).fit(retard.iloc[ok_app], cible_h[H].iloc[ok_app])
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 de la persistance, modèle simple, à {H * 5} min (test) : {r2_score(cible_h[H].iloc[ok_test], df[CIBLE].iloc[ok_test]):.3f}")
print(f"R2 plafond de la loi sans bruit à {H * 5} min (test) : {r2_score(cible_h[H].iloc[ok_test], loi(H)[ok_test]):.3f}")
for h in HORIZONS:
    ok = test[cible_h[h].iloc[test].notna()]
    print(f"Horizon {h * 5} min : persistance {r2_score(cible_h[h].iloc[ok], df[CIBLE].iloc[ok]):.3f}, loi {r2_score(cible_h[h].iloc[ok], loi(h)[ok]):.3f}")
print(f"R2 de la régression sur décalages à {H * 5} min (test) : {r2_score(cible_h[H].iloc[ok_test], regr.predict(retard.iloc[ok_test])):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

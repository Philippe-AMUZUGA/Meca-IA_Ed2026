"""Jeu simulé « lobes de stabilité » : écrit MecaIA-Lobes_Stabilite.xlsx et sa fiche.

Broutement en fraisage à grande vitesse (vibration régénérative, système à un degré de liberté) : profondeur limite
a = -1 / (2 K Re G(w)), vitesse n = 60 w / (N (theta + 2 pi j)). Graine fixée : deux exécutions écrivent le même fichier.
Plage de vitesses de 10 000 à 36 000 tr/min : trois lobes au plus, que la frontière dessine nettement.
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
from sklearn.svm import SVC

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Lobes_Stabilite", "instable", 600, 2042
DOSSIER = Path(__file__).parent / "donnees_refaites"
OUTILS = {"court": (900.0, 15000.0, 0.03), "long": (800.0, 9000.0, 0.04)}   # fréquence propre Hz, raideur N/mm, amortissement
MATIERES = {"acier": 1500.0, "aluminium": 1000.0, "titane": 1250.0}          # raideur de coupe effective K, N/mm²
DENTS = 2                                                                     # nombre de dents de la fraise
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)


def courbes(fn, k, zeta, K, lobes=14):
    """Courbes (n, a_lim) des lobes j = 0 à 13 : a = -1/(2 K Re G), n = 60 w / (N (theta + 2 pi j))."""
    w = 2 * np.pi * fn * np.linspace(1.0005, 2.5, 4000)
    G = 1 / (k * (1 - (w / (2 * np.pi * fn)) ** 2 + 2j * zeta * w / (2 * np.pi * fn)))   # compliance, mm/N
    theta = np.pi + 2 * np.arctan2(-G.imag, -G.real)                                      # déphasage de l'ondulation
    return [(60 * w / (DENTS * (theta + 2 * np.pi * j)), -1 / (2 * K * G.real)) for j in range(lobes)]


def limite(n, cs):
    """Profondeur limite à la vitesse n : enveloppe inférieure des lobes (stable en dessous)."""
    res = np.full(np.shape(n), np.inf)
    for nn, a in cs:
        o = np.argsort(nn)
        res = np.minimum(res, np.interp(n, nn[o], a[o], left=np.inf, right=np.inf))
    return res


# 1. Essais d'usinage : outil, matière, vitesse de broche, profondeur de passe, avance par dent
outil = rng.choice(list(OUTILS), size=N, p=[0.5, 0.5])
matiere = rng.choice(list(MATIERES), size=N, p=[0.4, 0.35, 0.25])
n_cde = rng.uniform(10000, 36000, N)          # vitesse de broche commandée, tr/min
a = rng.uniform(0.3, 2.5, N)                  # profondeur axiale de passe, mm
avance = rng.uniform(0.05, 0.15, N)           # avance par dent, mm, sans effet sur la stabilité

# 2. Loi des lobes ; vitesse réelle à 0,2 % près, variabilité du procédé de 4 % sur la profondeur limite
cs = {(o, m): courbes(*OUTILS[o], MATIERES[m]) for o in OUTILS for m in MATIERES}
a_nominale = np.array([limite(n_cde[i], cs[(outil[i], matiere[i])]) for i in range(N)]).ravel()   # limite pour la vitesse lue
n_reel = n_cde * (1 + rng.normal(0, 0.002, N))
a_reelle = np.array([limite(n_reel[i], cs[(outil[i], matiere[i])]) for i in range(N)]).ravel() * rng.lognormal(0, 0.04, N)
instable = a > a_reelle
instable_loi = a.round(2) > a_nominale                      # meilleure prédiction possible : la loi sur les valeurs lues

# 3. Tableau au format du rapport d'essais, quelques avances non consignées
df = pd.DataFrame({
    "outil": outil,
    "matiere": matiere,
    "vitesse_broche_tr_min": n_cde.round(-1),
    "profondeur_axiale_mm": a.round(2),
    "avance_dent_mm": avance.round(3),
    CIBLE: instable.astype(int),
})
df.loc[rng.random(N) < 0.03, "avance_dent_mm"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("outil", "catégorie", "court (900 Hz) ou long (800 Hz), selon le porte-à-faux de la fraise"),
    ("matiere", "catégorie", "acier, aluminium ou titane"),
    ("vitesse_broche_tr_min", "tr/min", "vitesse de broche commandée, de 10 000 à 36 000"),
    ("profondeur_axiale_mm", "mm", "profondeur axiale de passe a, de 0,3 à 2,5"),
    ("avance_dent_mm", "mm", "avance par dent, sans effet sur la stabilité"),
    (CIBLE, "0 ou 1", "1 si le microphone et l'état de surface révèlent du broutement"),
]
verite = (
    "Vérité connue : fraise de 2 dents, système à un degré de liberté de compliance G = 1 / (k (1 − r² + 2jζr)), r = ω / ω_n. "
    "Profondeur limite a = −1 / (2 K Re G) et vitesses n = 60 ω / (2 (θ + 2πj)), θ = π + 2 arctan(−Im G / −Re G), j = 0, 1, 2… ; "
    "la zone stable est sous l'enveloppe inférieure des lobes, de minimum 2 k ζ (1 + ζ) / K. Outil court : 900 Hz, 15 000 N/mm, ζ = 0,03 ; "
    "outil long : 800 Hz, 9 000 N/mm, ζ = 0,04. Raideur de coupe effective K : 1 500 N/mm² (acier), 1 000 (aluminium), 1 250 (titane). "
    "Vitesses tirées de 10 000 à 36 000 tr/min, profondeurs de 0,3 à 2,5 mm. Vitesse réelle à 0,2 % de la consigne, "
    "variabilité du procédé de 4 % sur la profondeur limite. Cases non consignées : 3 % des avances par dent."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : broutement constaté, 0 ou 1", "classification, frontière courbe",
             f"jeu simulé, lobes de stabilité de la coupe régénérative (Tlusty, Altintas), graine {GRAINE}",
             "Une ligne est un essai de fraisage en rainurage à vitesse de broche et profondeur de passe données.", colonnes, verite)

# 5. Contrôle de la loi : minimum de l'enveloppe égal à 2 k zeta (1 + zeta) / K, pour les six combinaisons
for (o, m), c in cs.items():
    fn, k, z = OUTILS[o]
    mini = limite(np.linspace(5000, 36000, 12001), c).min()
    assert abs(mini / (2 * k * z * (1 + z) / MATIERES[m]) - 1) < 0.03, f"minimum de l'enveloppe hors tolérance : {o} {m} {mini:.3f}"

# 6. Calibration : régression logistique, découpage stratifié (25 % en test) ; machine à noyau gaussien pour information
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
colonnes_x = make_column_transformer((OneHotEncoder(), ["outil", "matiere"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_app, y_app)
noyau = make_pipeline(colonnes_x, StandardScaler(), SVC(kernel="rbf", C=10, gamma=1)).fit(X_app, y_app)
pred, plafond = simple.predict(X_test), instable_loi[y_test.index]
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, instables {y.mean():.3f}")
print(f"Exactitude du modèle simple (test) : {accuracy_score(y_test, pred):.3f}, f1_macro {f1_score(y_test, pred, average='macro'):.3f}")
print(f"Exactitude plafond de la loi sans bruit (test) : {accuracy_score(y_test, plafond):.3f}")
print(f"Pour information, SVM à noyau gaussien (test) : {accuracy_score(y_test, noyau.predict(X_test)):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

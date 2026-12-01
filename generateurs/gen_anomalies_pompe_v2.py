"""Jeu simulé « cycles d'une pompe, version 2 » : écrit MecaIA-Anomalies_Pompe_V2.xlsx et sa fiche.

Deux régimes de pompage, débit q = 45 √p et vibration v = 2,5 p + 0,1 d, puis 24 cycles anormaux de combinaison dont chaque
valeur reste dans les bornes de Tukey de sa colonne. La colonne de référence ne sert qu'à noter. Graine fixée : même fichier.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Anomalies_Pompe_V2", "anomalie_reference", 600, 2026
DOSSIER = Path(__file__).parent / "donnees_refaites"
# régime : (part, durée moyenne min, variance, pression moyenne bar, variance, covariance)
REGIMES = {"court": (0.4, 30.0, 5.0, 5.5, 0.5, 0.2), "nominal": (0.6, 65.0, 8.0, 8.2, 0.4, 0.3)}
K_Q, A_V, B_V, SIGMA_Q, SIGMA_V = 45.0, 2.5, 0.1, 1.2, 2.0   # q = K_Q √p, v = A_V p + B_V d ; bruits en m3/h et en µm
N_NORMAUX, N_TYPE, DECALAGE = 576, 8, (8.0, 12.0)           # cycles normaux ; anomalies par type ; décalage à la loi (m3/h ou µm)
SEUIL_KHI2 = 18.47                                          # quantile à 99,9 % du khi-deux à 4 degrés de liberté (détecteur de la loi)
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)


def cycles(regime, n):                                         # durée et pression de n cycles d'un régime
    _, m_d, v_d, m_p, v_p, cov = REGIMES[regime]
    return rng.multivariate_normal([m_d, m_p], [[v_d, cov], [cov, v_p]], n)


def mesures(dp, delta_q=0.0, delta_v=0.0):                     # débit et vibration d'après la loi, bruits et décalages compris
    d, p = dp[:, 0], dp[:, 1]
    q = K_Q * np.sqrt(p) - delta_q + rng.normal(0, SIGMA_Q, len(p))
    return np.column_stack([d, p, q, A_V * p + B_V * d + delta_v + rng.normal(0, SIGMA_V, len(p))])


# 1. Cycles normaux : 40 % de cycles courts, 60 % de cycles nominaux ; bornes de Tukey de chaque colonne
n_court = int(REGIMES["court"][0] * N_NORMAUX)
normaux = mesures(np.vstack([cycles("court", n_court), cycles("nominal", N_NORMAUX - n_court)]))
q1, q3 = np.percentile(normaux, [25, 75], axis=0)
bas, haut = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


# 2. Anomalies de combinaison, tirage refait tant qu'une valeur sort des bornes de Tukey de sa colonne
def anomalie(type_):               # 0 : débit trop faible, 1 : vibration trop forte, 2 : cycle court à pression nominale
    while True:
        if type_ == 2:
            court, nominal = REGIMES["court"], REGIMES["nominal"]
            ligne = mesures(np.array([[rng.normal(court[1], court[2] ** 0.5), rng.normal(nominal[3], nominal[4] ** 0.5)]]))
        else:
            dp, delta = cycles("court" if rng.random() < REGIMES["court"][0] else "nominal", 1), rng.uniform(*DECALAGE)
            ligne = mesures(dp, delta * (type_ == 0), delta * (type_ == 1))
        if ((ligne > bas) & (ligne < haut)).all():
            return ligne[0]


anomalies = np.array([anomalie(t) for t in range(3) for _ in range(N_TYPE)])

# 3. Tableau au format du relevé de supervision, cycles dans le désordre, aucune case vide
ordre = rng.permutation(N)                                    # le mélange vient du même flux aléatoire
tout = np.vstack([normaux, anomalies])[ordre]
df = pd.DataFrame({"duree_cycle_min": tout[:, 0].round(1), "pression_bar": tout[:, 1].round(2),
                   "debit_m3_h": tout[:, 2].round(1), "vibration_um": tout[:, 3].round(1),
                   CIBLE: np.r_[np.zeros(N_NORMAUX, int), np.ones(len(anomalies), int)][ordre]})
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("duree_cycle_min", "min", "durée du cycle de charge"),
    ("pression_bar", "bar", "pression de refoulement"),
    ("debit_m3_h", "m³/h", "débit volumique"),
    ("vibration_um", "µm", "amplitude de vibration du palier"),
    (CIBLE, "0 ou 1", "1 pour un cycle anormal, relevé après coup ; sert à noter les détecteurs seulement, à exclure de l'apprentissage"),
]
verite = (
    "Vérité connue : 576 cycles normaux dans deux régimes de pompage, 40 % de cycles courts (durée de moyenne 30 min et de variance 5, "
    "pression de moyenne 5,5 bar et de variance 0,5, covariance 0,2) et 60 % de cycles nominaux (65 min, variance 8 ; 8,2 bar, variance 0,4 ; "
    "covariance 0,3). Débit q = 45 √p en m³/h (p en bar), bruit gaussien d'écart type 1,2 ; vibration v = 2,5 p + 0,1 d en µm (d en min), "
    "bruit d'écart type 2. Puis 24 cycles anormaux de combinaison, 8 par type : débit de 8 à 12 m³/h sous la loi (fuite interne) ; vibration "
    "de 8 à 12 µm au-dessus de la loi (cavitation) ; cycle court à la pression du régime nominal. Chaque valeur d'un cycle anormal reste "
    "dans les bornes de Tukey de sa colonne, de sorte qu'aucune mesure ne le trahit seule. Aucune case vide."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : cycle anormal (1) ou normal (0), relevé après coup, pour noter les détecteurs seulement",
             "détection d'anomalies (le jeu est étiqueté pour l'évaluation)",
             f"jeu simulé, pompe de procédé en deux régimes avec cycles de combinaison anormale, graine {GRAINE}",
             "Une ligne est un cycle de charge d'une pompe de procédé.", colonnes, verite)

# 5. Contrôles du défi : au moins 5 anomalies au test, aucune hors des bornes de Tukey, Tukey nettement battu
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
t1, t3 = X_app.quantile(0.25), X_app.quantile(0.75)
hors = lambda Z: ((Z < t1 - 1.5 * (t3 - t1)) | (Z > t3 + 1.5 * (t3 - t1))).any(axis=1)
score = lambda alerte: f1_score(y_test, np.asarray(alerte, dtype=int), average="macro")
simple = score(IsolationForest(random_state=0).fit(X_app).predict(X_test) == -1)
lof = score(make_pipeline(StandardScaler(), LocalOutlierFactor(novelty=True)).fit(X_app).predict(X_test) == -1)
assert y_test.sum() >= 5 and y.sum() == 3 * N_TYPE, f"{y_test.sum()} anomalies au test, 5 au moins attendues"
assert not hors(X[y == 1]).any(), "une anomalie sort des bornes de Tukey apprises sur l'apprentissage"
assert max(simple, lof) - score(hors(X_test)) >= 0.10, "la règle de Tukey n'est pas battue de 0,10"


# 6. Plafond : détecteur qui connaît la loi (résidus de débit et de vibration, distance au plus proche régime)
def loi(Z):
    d, p, q, v = Z.to_numpy().T
    t2 = ((q - K_Q * np.sqrt(p)) / SIGMA_Q) ** 2 + ((v - A_V * p - B_V * d) / SIGMA_V) ** 2
    e = lambda m_d, m_p: np.column_stack([d - m_d, p - m_p])
    m2 = [np.einsum("ij,jk,ik->i", e(m_d, m_p), np.linalg.inv([[v_d, c], [c, v_p]]), e(m_d, m_p)) for _, m_d, v_d, m_p, v_p, c in REGIMES.values()]
    return t2 + np.min(m2, axis=0)


print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, anomalies {y.sum()} dont {y_test.sum()} au test")
print(f"F-score macro du modèle simple (forêt par défaut, test) : {simple:.3f} ; LOF par défaut : {lof:.3f} ; Tukey : {score(hors(X_test)):.3f}")
print(f"F-score macro plafond du détecteur qui connaît la loi (test) : {score(loi(X_test) > SEUIL_KHI2):.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

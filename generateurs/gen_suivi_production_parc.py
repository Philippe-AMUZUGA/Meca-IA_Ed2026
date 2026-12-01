"""Jeu simulé « suivi de production d'un parc de machines » : écrit MecaIA-Suivi_Production_Parc.xlsx et sa fiche.

Cinq machines suivies heure par heure pendant huit semaines : cadence de base propre à chaque machine, effet d'équipe (matin,
après-midi, nuit), effet de fin de semaine, dérive d'usure remise à zéro toutes les deux semaines, perturbation autocorrélée et
arrêts aléatoires. Environ 2 % des relevés horaires manquent (coupures de liaison). Graine fixée : même fichier à chaque exécution.
"""
import hashlib, math, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, GRAINE = "Suivi_Production_Parc", "pieces_par_heure", 2052
DOSSIER = Path(__file__).parent / "donnees_refaites"
CADENCE = {"m1": 84, "m2": 76, "m3": 70, "m4": 64, "m5": 58}      # pièces par heure, cadence de base de chaque machine
EQUIPE, WEEKEND = (1.0, 0.9, 0.72), {5: 0.5, 6: 0.15}             # facteurs matin, après-midi, nuit ; samedi et dimanche
JOURS, DEBUT, PERTE_LIAISON, CASES_VIDES = 56, pd.Timestamp("2026-03-02 00:00"), 0.02, 0.03
HORIZON = 4                                                        # heures de prévision de la calibration
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Cinq machines suivies heure par heure : cadence, équipe, fin de semaine, dérive, perturbation, arrêts
lignes, heures = [], pd.date_range(DEBUT, periods=JOURS * 24, freq="h")
for machine, cadence in CADENCE.items():
    ecart, arret, age = 0.0, 0, 0
    for k, h in enumerate(heures):
        age = 0 if k % (14 * 24) == 0 else age + 1                 # remise à zéro de l'usure toutes les deux semaines
        equipe = EQUIPE[0] if 6 <= h.hour < 14 else EQUIPE[1] if 14 <= h.hour < 22 else EQUIPE[2]
        ecart = 0.6 * ecart + rng.normal(0, 2.6)                   # perturbation autocorrélée, en pièces par heure
        if arret == 0 and rng.random() < 0.012:
            arret = int(rng.integers(1, 4))                         # un arrêt dure de une à trois heures
        part = 0.0
        if arret > 0:
            part, arret = float(rng.uniform(0.35, 0.9)), arret - 1  # part de l'heure perdue
        cible = cadence * equipe * WEEKEND.get(h.weekday(), 1.0) * (1 - 0.00028 * age) * (1 - part) + ecart
        atelier = 19 + 4 * np.sin(2 * np.pi * (h.hour - 15) / 24) + rng.normal(0, 0.6)
        lignes.append((h, machine, round(atelier, 1), int(round(60 * part)), max(0, int(round(cible)))))

# 2. Tableau au format du journal de supervision : un relevé par heure et par machine, quelques relevés perdus
df = pd.DataFrame(lignes, columns=["horodatage", "machine", "temperature_atelier_C", "arret_min", CIBLE])
df = df.sort_values(["horodatage", "machine"]).reset_index(drop=True)
df = df.drop(index=df.index[rng.random(len(df)) < PERTE_LIAISON]).reset_index(drop=True)
df.loc[rng.random(len(df)) < CASES_VIDES, "temperature_atelier_C"] = np.nan
xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 3. Fiche du jeu
colonnes = [
    ("horodatage", "date et heure", "heure pleine du relevé"),
    ("machine", "catégorie", "m1 à m5, une machine par identifiant"),
    ("temperature_atelier_C", "°C", "température de l'air de l'atelier, sans effet sur la production"),
    ("arret_min", "min", "minutes d'arrêt dans l'heure, enregistrées en fin d'heure"),
    (CIBLE, "pièces/h", "pièces produites pendant l'heure"),
]
verite = (
    "Vérité connue : production = cadence × équipe × fin de semaine × (1 − 0,00028 × heures depuis la dernière remise à zéro) × (1 − part "
    "de l'heure perdue en arrêt) + perturbation. Cadences de base de 84, 76, 70, 64 et 58 pièces par heure (m1 à m5) ; équipe de 6 h à 14 h "
    "1,0, de 14 h à 22 h 0,9, de 22 h à 6 h 0,72 ; samedi 0,5 et dimanche 0,15 ; usure remise à zéro toutes les 336 heures ; perturbation "
    "e(t) = 0,6 e(t − 1) + bruit d'écart type 2,6 ; arrêts déclenchés avec une probabilité de 1,2 % par heure et par machine, de une à trois "
    "heures, qui font perdre de 35 à 90 % de l'heure. Huit semaines, du lundi 2 mars 2026 au dimanche 26 avril 2026. Environ 2 % des relevés "
    "horaires manquent (coupures de liaison : une ligne absente, non une case vide) ; 3 % des températures d'atelier sont vides. Le fichier "
    "est rangé par heure puis par machine, et non par machine."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : pièces produites pendant l'heure, en pièces par heure",
             "série temporelle, prévision de la production d'un parc de machines",
             f"jeu simulé, journal horaire de cinq machines avec effets d'équipe et de fin de semaine, graine {GRAINE}",
             "Une ligne est le relevé horaire d'une machine du parc.", colonnes, verite)

# 4. Calibration : base de test des derniers 25 % du calendrier, prévision à HORIZON heures
coupure = np.sort(df.horodatage.to_numpy(), kind="stable")[len(df) - math.ceil(0.25 * len(df))]
test = (df.horodatage >= coupure).to_numpy()


def decale(k):                                  # production k heures plus tôt, NaN si le relevé manque
    passe = df[["machine", "horodatage", CIBLE]].assign(horodatage=lambda d: d.horodatage + pd.Timedelta(hours=k))
    return df[["machine", "horodatage"]].merge(passe, on=["machine", "horodatage"], how="left")[CIBLE].to_numpy()


F = pd.DataFrame({f"p{k}": decale(k) for k in range(HORIZON, HORIZON + 3)})
y = df[CIBLE].to_numpy()
simple = make_pipeline(SimpleImputer(strategy="median"), LinearRegression()).fit(F[~test], y[~test])
calendrier = F.assign(heure=df.horodatage.dt.hour.to_numpy(), jour=df.horodatage.dt.weekday.to_numpy(),
                      machine=df.machine.str[1].astype(int).to_numpy(), semaine=decale(168))
plafond = HistGradientBoostingRegressor(random_state=0).fit(calendrier[~test], y[~test])
persistance = F[f"p{HORIZON}"].fillna(F[f"p{HORIZON}"].median()).to_numpy()
assert 0.01 < persistance[~np.isnan(persistance)].std(), "persistance dégénérée"
r2 = lambda pred: r2_score(y[test], pred)
s_simple, s_plafond, s_pers = r2(simple.predict(F[test])), r2(plafond.predict(calendrier[test])), r2(persistance[test])
assert s_plafond - s_simple >= 0.05 and s_simple > s_pers, "marge insuffisante ou modèle simple sous la persistance"

print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}, relevés de test {int(test.sum())}")
print(f"R² à {HORIZON} h sur le test chronologique : persistance {s_pers:.3f} ; autorégression {s_simple:.3f} ; plafond calendrier et semaine passée {s_plafond:.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

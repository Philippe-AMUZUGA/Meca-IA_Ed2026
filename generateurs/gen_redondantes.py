"""Jeu simulé « variables redondantes » : écrit MecaIA-Variables_Redondantes.xlsx et sa fiche.

Rugosité en tournage : Ra = 1000 f^2 / (32 r) (profil théorique), plus coupe à faible vitesse. Le relevé contient
des variables liées par construction (n = 1000 Vc / (pi D), Vf = f n). Graine fixée, même fichier à chaque passage.
"""
import hashlib, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

NOM, CIBLE, N, GRAINE = "Variables_Redondantes", "rugosite_Ra_um", 450, 2033
DOSSIER = Path(__file__).parent / "donnees_refaites"
FACTEUR = {"acier": 1.0, "inox": 1.25, "aluminium": 0.8}  # effet du matériau sur la rugosité (arrachement, adhérence)
debut = time.perf_counter()
rng = np.random.default_rng(GRAINE)

# 1. Passes de finition : matériau, vitesse de coupe, diamètre, avance par tour, rayon de bec
materiau = rng.choice(list(FACTEUR), size=N, p=[0.5, 0.25, 0.25])
Vc = rng.uniform(80, 300, N)                 # vitesse de coupe, m/min
D = rng.uniform(40, 60, N)                   # diamètre usiné, mm
f = rng.uniform(0.08, 0.30, N)               # avance par tour, mm/tr
r = rng.choice([0.4, 0.8, 1.2], size=N)      # rayon de bec de la plaquette, mm

# 2. Variables redondantes, puis loi de rugosité : profil théorique, arête rapportée à basse vitesse, dispersion
n = 1000 * Vc / (np.pi * D) * rng.normal(1, 0.01, N)         # vitesse de broche lue au tachymètre, tr/min
Vf = f * n                                                    # vitesse d'avance, mm/min
bue = 1 + 0.5 * np.exp(-(Vc - 80) / 60)                       # arête rapportée : plus de rugosité à basse vitesse
k = np.array([FACTEUR[m] for m in materiau])
Ra_loi = k * np.sqrt((31.25 * f**2 / r * bue) ** 2 + 0.2**2)  # µm, meilleure prédiction possible
Ra = Ra_loi * rng.lognormal(0, 0.08, N)                       # dispersion de 8 % de la mesure au rugosimètre

# 3. Tableau au format du relevé d'atelier, quelques cases vides
df = pd.DataFrame({
    "materiau": materiau,
    "vitesse_coupe_m_min": Vc.round(0),
    "vitesse_broche_tr_min": n.round(0),
    "diametre_mm": D.round(1),
    "avance_mm_tr": f.round(3),
    "avance_mm_min": Vf.round(0),
    "rayon_bec_mm": r,
    CIBLE: Ra.round(2),
})
df.loc[rng.random(N) < 0.04, "diametre_mm"] = np.nan
df.loc[rng.random(N) < 0.02, "rayon_bec_mm"] = np.nan

xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

# 4. Fiche du jeu
colonnes = [
    ("materiau", "catégorie", "acier, inox ou aluminium"),
    ("vitesse_coupe_m_min", "m/min", "vitesse de coupe Vc"),
    ("vitesse_broche_tr_min", "tr/min", "vitesse de broche n, liée à Vc et au diamètre"),
    ("diametre_mm", "mm", "diamètre usiné D"),
    ("avance_mm_tr", "mm/tr", "avance par tour f"),
    ("avance_mm_min", "mm/min", "vitesse d'avance, produit de f et de n"),
    ("rayon_bec_mm", "mm", "rayon de bec r de la plaquette : 0,4, 0,8 ou 1,2"),
    (CIBLE, "µm", "rugosité arithmétique Ra mesurée au rugosimètre"),
]
verite = (
    "Vérité connue : Ra = k √((1000 f² / (32 r) · b)² + 0,2²), avec b = 1 + 0,5 exp(−(Vc − 80) / 60) (arête rapportée) "
    "et k = 1 (acier), 1,25 (inox), 0,8 (aluminium). Colinéarités construites : n = 1000 Vc / (π D) (lecture à 1 % près) "
    "et Vf = f n. Seules Vc, f, r et le matériau agissent sur la rugosité ; D n'a pas d'effet propre. Dispersion de la "
    "mesure : 8 %. Cases vides : 4 % des diamètres, 2 % des rayons de bec."
)
ecrire_fiche(DOSSIER, NOM, df, octets, f"`{CIBLE}` : rugosité Ra de la surface tournée, µm", "régression, variables redondantes",
             f"jeu simulé, rugosité théorique de tournage Ra = f² / (32 r), graine {GRAINE}",
             "Une ligne est une passe de finition au tour.", colonnes, verite)

# 5. Contrôles de colinéarité : corrélation, facteur d'inflation de la variance (VIF), variance de l'ACP
num = df.drop(columns=[CIBLE, "materiau"]).fillna(df.median(numeric_only=True))
corr = num["vitesse_coupe_m_min"].corr(num["vitesse_broche_tr_min"])
vif = {c: 1 / (1 - LinearRegression().fit(num.drop(columns=c), num[c]).score(num.drop(columns=c), num[c])) for c in num}
ev = PCA().fit(StandardScaler().fit_transform(num)).explained_variance_ratio_
assert corr > 0.9 and max(vif.values()) > 10, f"colinéarité insuffisante : corr {corr:.3f}, VIF max {max(vif.values()):.1f}"

# 6. Calibration : régression linéaire sur toutes les variables (25 % en test)
X, y = df.drop(columns=CIBLE), df[CIBLE]
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
colonnes_x = make_column_transformer((OneHotEncoder(), ["materiau"]), remainder=SimpleImputer(strategy="median"))
simple = make_pipeline(colonnes_x, LinearRegression()).fit(X_app, y_app)
print(f"{xlsx.name} : {df.shape[0]} lignes, md5 {hashlib.md5(octets).hexdigest()}")
print(f"R2 du modèle simple (test) : {r2_score(y_test, simple.predict(X_test)):.3f}")
print(f"R2 plafond de la loi sans bruit (test) : {r2_score(y_test, Ra_loi[y_test.index]):.3f}")
print(f"Corrélation Vc et n : {corr:.3f} ; VIF maximal : {max(vif.values()):.1f} ; variance des 2 premières composantes : {ev[:2].sum():.3f}")
print(f"Durée : {time.perf_counter() - debut:.2f} s")

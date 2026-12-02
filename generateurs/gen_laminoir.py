"""Jeu simulé « cage de laminoir » : écrit MecaIA-Laminoir.xlsx et sa fiche (MecaIA-Laminoir_Premier_Ordre.xlsx
avec l'argument premier_ordre). 120 séquences de 4 min dont les consignes (écartement, pression, huile) changent en
cours de route : contraintes et déformations à l'alésage du vérin de serrage, torseur des efforts à l'embase.
Bascule MEMOIRE : jeu de la vis et plasticité (mémoire non linéaire), ou réponses du premier ordre seules. Graine fixée.
"""
import hashlib, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _gen_commun import ecrire_fiche, ecrire_jeu

MEMOIRE = "premier_ordre" not in sys.argv[1:]
NOM, S, K, DT, GRAINE = ("Laminoir" if MEMOIRE else "Laminoir_Premier_Ordre"), 120, 120, 2.0, 2040
DOSSIER = Path(__file__).parent / "donnees_refaites"
A_R, B_R, E, NU, ALPHA = 0.25, 0.30, 210_000.0, 0.30, 12e-6      # rayons du vérin (m), acier : MPa, -, 1/K
TAU_T, TAU_V, JEU, M_CAGE, SY0, H = 40.0, 6.0, 0.5, 5.0, 175.0, 20_000.0   # s, s, mm, MN/mm, MPa, MPa
TASSEMENT, COUPLE_VIS = 600.0, 60.0    # mm par unité de déformation plastique ; frottement de la vis, kN·m
NUANCES = {"doux": (14.0, 80.0), "mi_dur": (18.0, 120.0), "dur": (22.0, 160.0)}  # pression de base (MPa), traction (kN)
# Échelles de bruit fixées en amont par composante (1 % de l'écart type de calibration), indépendantes du suffixe.
ECHELLES = {
    True: (2.61, 14.66, 10.94, 10.71, 1.32, 2.29, 216.43, 423.89, 202.25,
           514.99, 8.19, 14.19, 75.37, 109.89, 821.26, 131.87, 22.84, 69.76),
    False: (3.03, 16.85, 11.94, 12.07, 0.85, 1.47, 117.21, 122.25, 101.64,
            74.74, 5.25, 9.10, 74.52, 42.58, 821.26, 51.09, 17.75, 44.71),
}


def simuler(consigne, p, huile, traction, bruit=None, memoire=True):
    """Calcule les 18 cibles de façon causale (différence arrière sur G, vitesse initiale nulle)."""
    n_seq, n_pas = consigne.shape
    paroi, vis, sens = np.empty((n_seq, n_pas)), np.empty((n_seq, n_pas)), np.zeros((n_seq, n_pas))
    paroi[:, 0], vis[:, 0], ref = huile[:, 0], consigne[:, 0], consigne[:, 0].copy()
    for k in range(1, n_pas):
        paroi[:, k] = paroi[:, k - 1] + (huile[:, k] - paroi[:, k - 1]) * DT / TAU_T
        ref = np.clip(ref, consigne[:, k] - JEU, consigne[:, k] + JEU) if memoire else consigne[:, k]
        vis[:, k] = vis[:, k - 1] + (ref - vis[:, k - 1]) * DT / TAU_V
        sens[:, k] = (ref - consigne[:, k]) / JEU if memoire else 0      # sens du dernier serrage, de -1 à 1
    cth = ALPHA * E * (huile - paroi) / (2 * (1 - NU))                          # contrainte thermique, MPa
    s_r, s_t = -p, p * (B_R**2 + A_R**2) / (B_R**2 - A_R**2) - cth              # Lamé à l'alésage
    sy = SY0 - 0.8 * (huile - 40)                                               # limite d'élasticité, MPa
    depasse = np.maximum.accumulate(np.clip(s_t - s_r - sy, 0, None), axis=1) if memoire else 0 * p
    eps_p = depasse / H                                                         # déformation plastique (écrouissage)
    Fz = 1000 * p * np.pi * A_R**2                                              # effort de laminage, kN
    G = vis + Fz / 1000 / M_CAGE + TASSEMENT * eps_p                            # écartement réel, mm
    vitesse = np.zeros_like(G)                                                  # vitesse initiale fixée à zéro
    vitesse[:, 1:] = np.diff(G, axis=1) / DT                                    # différence arrière, causale
    Fx = 0.06 * Fz + traction + 300 * vitesse
    Fy = 150 * (G - consigne)
    Mx, My, Mz = 1.2 * Fy, Fz * (0.02 + 0.004 * (G - 4.0)), 0.6 * Fx + COUPLE_VIS * sens
    I, J = np.pi * (B_R**4 - A_R**4) / 4, np.pi * (B_R**4 - A_R**4) / 2
    s_z = p * A_R**2 / (B_R**2 - A_R**2) - cth + My * A_R / I / 1000 - 0.25 * depasse
    s_t, tau = s_t - 0.5 * depasse, Mz * A_R / J / 1000                        # contraintes résiduelles, torsion
    tr, th = s_r + s_t + s_z, ALPHA * (huile - 20)
    e_r, e_t = (1 + NU) * s_r / E - NU * tr / E + th - 0.7 * eps_p, (1 + NU) * s_t / E - NU * tr / E + th + eps_p
    e_z, g_tz = (1 + NU) * s_z / E - NU * tr / E + th - 0.3 * eps_p, (1 + NU) * tau / E
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))                       # rosette tournée de 30°

    def repere(rr, tt, zz, tz):
        """Composantes xx, yy, zz, xy, xz, yz dans le repère de la rosette."""
        return [rr * c**2 + tt * s**2, rr * s**2 + tt * c**2, zz, (tt - rr) * c * s, s * tz, c * tz]

    Y_loi = np.stack(repere(s_r, s_t, s_z, tau) + [1e6 * e for e in repere(e_r, e_t, e_z, g_tz)]
                     + [Fx, Fy, Fz, Mx, My, Mz], axis=-1)
    if bruit is None:
        return Y_loi, Y_loi, depasse
    return Y_loi, Y_loi + bruit * np.array(ECHELLES[memoire]), depasse


if __name__ == "__main__":
    debut = time.perf_counter()
    rng = np.random.default_rng(GRAINE)

    # 1. Consignes : écartement par paliers de 40 à 120 s, surpression à chaque changement, huile qui dérive
    nuance = rng.choice(list(NUANCES), size=S)
    p0, traction = (np.array([NUANCES[n][j] for n in nuance])[:, None] for j in (0, 1))
    consigne, surpression = np.empty((S, K)), np.zeros((S, K))
    for i in range(S):
        k = 0
        while k < K:
            d = rng.integers(20, 61)
            consigne[i, k:k + d] = round(rng.uniform(2.0, 6.0), 2)
            surpression[i, k:] += rng.uniform(0, 0.45) * np.exp(-np.arange(K - k) * DT / 10.0)  # coup de bélier, 10 s
            k += d
    p = p0 * (1 + 0.12 * (4.0 - consigne)) * (1 + surpression)                # pression du vérin, MPa
    huile = 40 + rng.uniform(-5, 5, (S, 1)) + np.cumsum(rng.normal(0, 0.15, (S, K)), axis=1)
    for _ in range(2):                                                         # changements de refroidissement
        huile += rng.uniform(-15, 15, (S, 1)) * (np.arange(K) > rng.integers(20, K - 20, (S, 1)))

    # 2. Lois couplées causales et contrôle d'invariance du préfixe
    bruit = rng.normal(0, 0.01, (S, K, 18))
    Y_loi, Y, depasse = simuler(consigne, p, huile, traction, bruit, memoire=MEMOIRE)
    for coupure in (1, 21, 61, K - 1):
        consigne_mod = consigne.copy()
        consigne_mod[:, coupure:] += 1.0
        p_mod = p0 * (1 + 0.12 * (4.0 - consigne_mod)) * (1 + surpression)
        _, modifie, _ = simuler(consigne_mod, p_mod, huile, traction, bruit, memoire=MEMOIRE)
        np.testing.assert_array_equal(Y[:, :coupure], modifie[:, :coupure])
        _, tronque, _ = simuler(consigne[:, :coupure], p[:, :coupure],
                                huile[:, :coupure], traction, bruit[:, :coupure], memoire=MEMOIRE)
        np.testing.assert_array_equal(Y[:, :coupure], tronque)
    print("Contrôle de causalité : invariance exacte du préfixe aux quatre coupures", flush=True)
    Y_loi, Y = (a.reshape(S * K, 18) for a in (Y_loi, Y))

    # 3. Tableau : une ligne par pas de 2 s, séquences mises bout à bout, quelques relevés d'huile perdus
    comp = ["xx", "yy", "zz", "xy", "xz", "yz"]
    sorties = [f"sigma_{q}_MPa" for q in comp] + [f"eps_{q}_um_m" for q in comp] + \
              [f"force_{q}_kN" for q in "xyz"] + [f"moment_{q}_kNm" for q in "xyz"]
    df = pd.DataFrame({
        "sequence": np.repeat([f"s{i + 1:02d}" for i in range(S)], K),
        "temps_s": np.tile(np.arange(K) * DT, S),
        "nuance": np.repeat(nuance, K),
        "pression_MPa": (p + rng.normal(0, 0.1, (S, K))).round(2).ravel(),
        "temperature_huile_C": (huile + rng.normal(0, 0.2, (S, K))).round(1).ravel(),
        "consigne_ecartement_mm": consigne.ravel(),
    })
    df[sorties] = pd.DataFrame(Y, columns=sorties).round(dict(zip(sorties, [1] * 6 + [0] * 6 + [1] * 6)))
    df.loc[rng.random(S * K) < 0.02, "temperature_huile_C"] = np.nan
    xlsx, octets = ecrire_jeu(df, DOSSIER, NOM)

    # 4. Fiche du jeu, avec un aperçu de lignes réelles et les unités
    colonnes = [("sequence", "catégorie", f"s01 à s{S}, une séquence de laminage de {K * DT / 60:.0f} min"),
                ("temps_s", "s", "temps depuis le début de la séquence, pas de 2 s"),
                ("nuance", "catégorie", "nuance de la bande : doux, mi_dur ou dur"),
                ("pression_MPa", "MPa", "pression mesurée dans le vérin de serrage"),
                ("temperature_huile_C", "°C", "température mesurée de l'huile du vérin"),
                ("consigne_ecartement_mm", "mm", "consigne d'écartement des cylindres")]
    colonnes += [(f"sigma_{q}_MPa", "MPa", f"contrainte {q} à l'alésage du vérin, repère de la rosette") for q in comp]
    colonnes += [(f"eps_{q}_um_m", "µm/m", f"déformation {q} au même point") for q in comp]
    colonnes += [(f"force_{q}_kN", "kN", f"effort de réaction {q} à l'embase") for q in "xyz"]
    colonnes += [(f"moment_{q}_kNm", "kN·m", f"moment de réaction autour de {q} à l'embase") for q in "xyz"]
    plast = float(np.mean(depasse[:, -1] > 0)) if MEMOIRE else 0.0
    verite = (
        "Vérité connue. Pression p = p0 (1 + 0,12 (4 − consigne)) (1 + surpression), p0 de 14, 18 ou 22 MPa selon la "
        "nuance, coup de bélier de 0 à 45 % amorti en 10 s à chaque changement de consigne. Effort Fz = p π a² (a = 0,25 m, "
        "b = 0,30 m) ; écartement réel G = vis + Fz / (5 MN/mm)"
        + (" + 0,6 mm par 1000 µm/m de déformation plastique ; vis du premier ordre (6 s) derrière un jeu de 0,5 mm. "
           if MEMOIRE else " ; vis du premier ordre (6 s). ")
        + "Torseur : Fx = 0,06 Fz + traction (80, 120 ou 160 kN) + 300 dG/dt (différence arrière sur 2 s, vitesse initiale nulle), "
        "Fy = 150 (G − consigne), Mx = 1,2 Fy, "
        "My = Fz (0,02 + 0,004 (G − 4)), Mz = 0,6 Fx" + (" + 60 kN·m selon le sens du dernier serrage. " if MEMOIRE else ". ")
        + "Paroi du vérin à 40 s de l'huile, contrainte thermique α E ΔT / (2 (1 − ν)) ; Lamé à l'alésage (σr = −p, "
        "σθ = p (b² + a²)/(b² − a²)), flexion par My, torsion par Mz ; Hooke et dilatation α (T − 20), E = 210 GPa, "
        "ν = 0,30 ; rosette tournée de 30° autour de l'axe. "
        + ("Plasticité : dépassement de Tresca au-delà de σy(T) = 175 − 0,8 (T − 40) MPa ; déformation plastique égale au "
           "maximum passé du dépassement divisé par 20 GPa (θ : +1, r : −0,7, z : −0,3) ; contraintes résiduelles de 50 % "
           f"(σθ) et 25 % (σz) de ce maximum ; {plast * 100:.0f} % des séquences plastifiées. "
           if MEMOIRE else "Ni jeu ni plasticité : toutes les réponses sont des filtres du premier ordre. ")
        + "Bruit de 1 % d'une échelle fixée en amont sur chaque sortie ; 2 % des températures d'huile non relevées.")
    ecrire_fiche(DOSSIER, NOM, df, octets, "les 18 colonnes `sigma_*`, `eps_*`, `force_*`, `moment_*`, prévues pas à pas",
                 "série temporelle, régression multisortie séquence à séquence",
                 f"jeu simulé, cage de laminoir (Lamé, cédage, {'jeu et plasticité' if MEMOIRE else 'premier ordre'}), graine {GRAINE}",
                 "Une ligne est un pas de 2 s d'une séquence de laminage.", colonnes, verite)


    def fr(v):
        """Valeur écrite à la française, « vide » si elle n'a pas été relevée."""
        return "vide" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v)).replace(".", ",")


    vues = [0, 30, 60, K - 1]                                                   # lignes réelles de la séquence s01
    apercu = [f"| Colonne | Unité | {' | '.join(f'index {i}' for i in vues)} |", "|---|---|" + "---|" * len(vues)]
    apercu += [f"| `{n}` | {u} | {' | '.join(fr(v) for v in df[n].iloc[vues])} |" for n, u, _ in colonnes]
    with open(DOSSIER / f"MecaIA-{NOM}.md", "a", encoding="utf-8") as fiche:
        fiche.write("\nAperçu : quatre lignes réelles de la séquence s01, à 0, 60, 120 et 238 s (une colonne du classeur "
                    "par ligne du tableau).\n\n" + "\n".join(apercu) + "\n")

    # 5. Calibration : découpage par séquences (25 % en test) ; Ridge sur 64 décalages des trois entrées
    signaux = ["pression_MPa", "temperature_huile_C", "consigne_ecartement_mm"]
    app, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(df, groups=df["sequence"]))
    depart = df.iloc[app][signaux].median()
    entrees = df.groupby("sequence")[signaux].ffill().fillna(depart).to_numpy().reshape(S, K, 3)
    retards = [np.concatenate([np.repeat(entrees[:, :1], L, 1), entrees[:, :K - L]], 1) for L in range(64)]
    X = np.concatenate(retards + [np.repeat(pd.get_dummies(nuance).to_numpy(float)[:, None], K, 1)], 2).reshape(S * K, -1)
    Yf = df[sorties].to_numpy()                                                 # sorties telles qu'écrites dans le classeur
    app, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X, groups=df["sequence"]))
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[app], Yf[app])
    print(f"{xlsx.name} : {df.shape[0]} lignes, {df.size} cellules, md5 {hashlib.md5(octets).hexdigest()}")
    print(f"R2 de Ridge sur décalages, modèle simple (test) : {r2_score(Yf[test], ridge.predict(X[test])):.3f}")
    print(f"R2 plafond de la loi sans bruit (test) : {r2_score(Yf[test], Y_loi[test]):.3f}")
    print(f"Séquences plastifiées : {plast * 100:.0f} %")
    print(f"Durée : {time.perf_counter() - debut:.2f} s")

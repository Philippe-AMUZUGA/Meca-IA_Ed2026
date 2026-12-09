# SPDX-License-Identifier: MIT
"""Jeu synthétique de fatigue, à partir d'une loi de Basquin."""

from pathlib import Path

import numpy as np
import pandas as pd

FICHIER = "MecaIA-Joints_Soudes_Fatigue.xlsx"
ENTREES = ["F_N_mm", "FAT_MPa", "t_mm", "angle_deg"]
CIBLE = "log10_N"


def generer(graine=19):
    rng = np.random.default_rng(graine)
    classes = [36, 50, 63, 80, 100, 125, 160]
    plans = [("Ajustement", 900, 25, 68), ("Test", 300, 25, 68),
             ("Usage", 80, 25, 68), ("Usage", 40, 68, 75)]
    jeux = []
    for role, n, angle_min, angle_max in plans:
        # Tirer dans le plan, puis retenir la fenêtre de durée étudiée.
        taille = 8 * n
        f = rng.uniform(300, 2500, taille).round(1)
        fat = rng.choice(classes, taille)
        t = rng.uniform(4, 24, taille).round(2)
        angle = rng.uniform(angle_min, angle_max, taille).round(2)
        mince = np.maximum(0, (9 - t) / 5)
        a = (angle - 45) / 30
        facteur = 1.15 + 0.30 * a + 0.25 * a**2 + 0.65 * mince**2
        sigma_pc = facteur * f / t
        dispersion = rng.normal(0, 0.18 + 0.20 * mince, taille)
        y = (np.log10(2e6) + 3 * np.log10(fat / sigma_pc) + dispersion).round(5)
        jeu = pd.DataFrame(dict(zip(ENTREES + [CIBLE], [f, fat, t, angle, y])))
        if role == "Usage":
            jeu[CIBLE] = np.nan
        else:
            jeu = jeu.loc[jeu[CIBLE].between(4, 7)]
        if role == "Test":
            ajuste = jeux[0][ENTREES]
            jeu = jeu.loc[(jeu[ENTREES].ge(ajuste.min()) & jeu[ENTREES].le(ajuste.max())).all(axis=1)]
        jeu = jeu.head(n).assign(Ensemble=role)
        if len(jeu) != n:
            raise ValueError(f"Effectif insuffisant pour {role}")
        jeux.append(jeu)
    return pd.concat(jeux, ignore_index=True)


if __name__ == "__main__":
    generer().to_excel(Path(__file__).with_name(FICHIER), sheet_name="Donnees", index=False, freeze_panes=(1, 0))

# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""Construit le classeur MecaIA-Reduction_Rebuts.xlsx à partir du jeu public Tips.

Le dépôt ne distribue pas ce classeur : le jeu d'origine est diffusé avec la bibliothèque seaborn (Bryant et Smith,
1995, Practical Data Analysis, Irwin ; 244 additions de restaurant), et sa licence n'est pas précisée par la source.
Ce script télécharge le jeu par `seaborn.load_dataset("tips")`, puis applique les transformations ci-dessous pour
obtenir le classeur du notebook E04-1. Le script est publié sous licence MIT ; les données téléchargées restent soumises
aux droits de leurs détenteurs. Citez toujours la source d'origine avec le jeu.

Transformations. Jour, repas, sexe et fumeur deviennent machine, régime, équipe, opérateur et fumée d'huile. La note
devient un temps de cycle réparti de 20 à 180 min, la taille de table une taille de lot de 10 à 250 pièces. Le nombre de
pièces rebutées, le taux de rebuts, l'énergie spécifique, la température moyenne, l'indice de performance et la classe
de qualité (A à D, seuils fixes à 2, 5 et 8 %) sont construits par des formules déterministes, sans tirage aléatoire.
Les colonnes d'origine sont retirées avant l'écriture.

Usage, depuis la racine du dépôt :

    python generateurs/construire_reduction_rebuts.py            # écrit donnees/MecaIA-Reduction_Rebuts.xlsx
    python generateurs/construire_reduction_rebuts.py mon_dossier

Le script contrôle les valeurs clés du classeur (nombre de lignes et de colonnes, effectifs des classes, extrêmes du
taux de rebuts) avant de l'écrire. Sans connexion, il s'arrête avec un message clair et n'écrit rien.
Bibliothèques : numpy, pandas, scikit-learn, seaborn, openpyxl.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

NOM_FICHIER = "MecaIA-Reduction_Rebuts.xlsx"
EFFECTIFS_CLASSES = {"A": 60, "B": 103, "C": 73, "D": 8}


def telecharger_tips():
    """Télécharge le jeu Tips depuis la bibliothèque seaborn ; message clair sans connexion."""
    try:
        return sns.load_dataset("tips").dropna()
    except OSError as erreur:
        raise SystemExit(
            "Connexion impossible : le jeu Tips est téléchargé par seaborn au moment de la construction.\n"
            "Rétablissez l'accès au réseau puis relancez ce script. Aucun fichier n'a été écrit.\n"
            f"Détail : {erreur}"
        )


def classer_qualite(taux):
    """Classe de qualité selon des seuils fixes sur le taux de rebuts (en %)."""
    if taux <= 2.0:
        return "A"
    if taux <= 5.0:
        return "B"
    if taux <= 8.0:
        return "C"
    return "D"


def transformer(source):
    """Applique les transformations au jeu Tips et rend le tableau du classeur."""
    df = source.rename(columns={
        "total_bill": "temps_cycle_min", "tip": "signal_process", "size": "taille_lot",
        "day": "jour_production", "time": "periode_equipe", "smoker": "fumee_huile", "sex": "operateur_genre",
    })

    # Temps de cycle de 20 à 180 min, taille de lot de 10 à 250 pièces.
    tmin, tmax = df["temps_cycle_min"].min(), df["temps_cycle_min"].max()
    df["temps_cycle_min"] = 20 + (df["temps_cycle_min"] - tmin) * (160 / (tmax - tmin))
    smin, smax = df["taille_lot"].min(), df["taille_lot"].max()
    df["taille_lot"] = (10 + (df["taille_lot"] - smin) * (240 / (smax - smin))).round(0).astype(int)
    df["taille_lot"] = df["taille_lot"].clip(lower=10)

    fumee = (df["fumee_huile"] == "Yes").astype(int)
    equipe = (df["periode_equipe"] == "Dinner").astype(int)
    genre = (df["operateur_genre"] == "Male").astype(int)
    cycle_norm = (df["temps_cycle_min"] - df["temps_cycle_min"].min()) / (
        df["temps_cycle_min"].max() - df["temps_cycle_min"].min())

    # Variation déterministe construite sur les deux grandeurs d'origine (pas de tirage aléatoire).
    variation = (0.010 * np.sin(source["total_bill"].to_numpy() * 0.85)
                 + 0.008 * np.cos(source["tip"].to_numpy() * 1.35))
    taux_defaut_brut = (0.008 + 0.060 * cycle_norm.to_numpy() + 0.015 * fumee.to_numpy()
                        + 0.007 * equipe.to_numpy() + 0.004 * genre.to_numpy() + variation)
    taux_defaut = np.clip(taux_defaut_brut, 0.0, 0.18)

    attendu = taux_defaut * df["taille_lot"].to_numpy()
    decalage = (np.sin(df["temps_cycle_min"].to_numpy() * 0.17) + 1.0) / 2.0
    rebutees = np.clip(np.floor(attendu + decalage).astype(int), 0, df["taille_lot"].to_numpy())

    df["pieces_rebutees"] = rebutees.astype(int)
    df["taux_rebuts_pct"] = (df["pieces_rebutees"] / df["taille_lot"] * 100).round(2)
    df["energie_specifique_kwh_kg"] = (
        (0.6 + 0.018 * df["temps_cycle_min"]) * np.where(df["fumee_huile"] == "Yes", 1.12, 0.92)).round(2)
    df["temperature_moy_°C"] = (
        28 + 0.28 * df["temps_cycle_min"] + np.where(df["periode_equipe"] == "Dinner", 6, 0)).round(1)
    df["indice_performance_qualite"] = (1 - MinMaxScaler().fit_transform(df[["taux_rebuts_pct"]])).round(3)
    df["classe_qualite"] = df["taux_rebuts_pct"].apply(classer_qualite)

    df["regime_production"] = np.where(df["jour_production"].isin(["Thur", "Fri"]), "semaine", "weekend")
    df["type_machine"] = df["jour_production"].map(
        {"Thur": "tour_CNC", "Fri": "centre_US", "Sat": "rectifieuse", "Sun": "fraiseuse"})
    df["fumee_active"] = (df["fumee_huile"] == "Yes").astype(int)

    return df[[
        "type_machine", "regime_production", "periode_equipe", "operateur_genre", "fumee_huile", "fumee_active",
        "temps_cycle_min", "taille_lot", "pieces_rebutees", "taux_rebuts_pct", "energie_specifique_kwh_kg",
        "temperature_moy_°C", "indice_performance_qualite", "classe_qualite",
    ]]


def controler(tableau):
    """Vérifie les valeurs clés du classeur ; une alerte signale que la source a changé."""
    effectifs = tableau["classe_qualite"].value_counts().to_dict()
    assert tableau.shape == (244, 14), f"dimensions inattendues : {tableau.shape}"
    assert effectifs == EFFECTIFS_CLASSES, f"effectifs des classes inattendus : {effectifs}"
    assert (tableau["taux_rebuts_pct"].min(), tableau["taux_rebuts_pct"].max()) == (0.0, 10.0)
    assert round(float(tableau["taux_rebuts_pct"].median()), 2) == 3.45


def construire(dossier):
    """Télécharge, transforme, contrôle, puis écrit le classeur dans le dossier."""
    tableau = transformer(telecharger_tips())
    controler(tableau)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / NOM_FICHIER
    tableau.to_excel(chemin, index=False, engine="openpyxl")
    return chemin, tableau


if __name__ == "__main__":
    sortie = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "donnees"
    chemin, tableau = construire(sortie)
    print(f"Jeu construit : {chemin.name} ({tableau.shape[0]} lignes, {tableau.shape[1]} colonnes), "
          f"classes {tableau['classe_qualite'].value_counts().sort_index().to_dict()}")

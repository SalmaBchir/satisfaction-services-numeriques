"""
explicabilite.py : explique les prédictions du modèle retenu pour la note de satisfaction globale (méthode SHAP).

La méthode SHAP répartit l'écart entre la note de satisfaction globale prédite pour une observation et la valeur de référence entre les
variables d'entrée : la contribution d'une variable est positive quand elle fait monter la note prédite, négative quand elle la fait baisser.
La note expliquée est celle que le modèle prédit (predict) : la même que celle affichée par l'application et évaluée par l'erreur absolue moyenne.
Le module sert au notebook 07 et à l'application ; il n'entraîne aucun modèle et ne lit aucun texte de commentaire.
"""

import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# SHAP charge tqdm, qui prévient quand ipywidgets est absent (barres de progression que le calcul n'affiche pas, voir silent=True) :
# l'avertissement ne dit rien d'utile et pollue la sortie des notebooks.
warnings.filterwarnings("ignore", message="IProgress not found")
import shap  # noqa: E402

from sources.analyse_descriptive import NOMS_VARIABLES_PHRASES
from sources.config import (
    CODES_REPONSES,
    GRAINE_EXPLICATION,
    NB_PERMUTATIONS,
    ORDRE_ORDINAL,
    VARIABLES_QUALITATIVES,
)

logger = logging.getLogger(__name__)


def nom_variable(variable: str) -> str:
    """Donne le nom d'une variable pour un graphique ou un tableau (« Fréquence d'utilisation »), sans l'article des phrases."""
    nom = NOMS_VARIABLES_PHRASES[variable]
    for article in ("le ", "la ", "l'"):
        if nom.startswith(article):
            nom = nom[len(article):]
            break
    return nom[0].upper() + nom[1:]


def note_predite(modele: Any, observations: pd.DataFrame) -> np.ndarray:
    """Donne la note de satisfaction globale prédite par le modèle (un entier de 1 à 5 par observation), en nombres décimaux pour le calcul.

    C'est la note renvoyée par modele.predict : la médiane de la distribution des probabilités prédites, c'est-à-dire la première note dont
    la probabilité cumulée atteint 50 %.
    """
    return np.asarray(modele.predict(observations), dtype=float)


# ----------------------------------------------------------------------------------------
# 1. CODAGE NUMÉRIQUE DES VARIABLES QUALITATIVES
# ----------------------------------------------------------------------------------------
# La méthode SHAP remplace des valeurs entre elles : elle travaille sur des nombres. Une variable qualitative est donc remplacée par
# le rang de sa modalité, puis retrouvée avant chaque prédiction : le modèle reçoit toujours les variables d'entrée d'origine.

def _modalites(variable: str) -> list[str]:
    """Donne les modalités d'une variable qualitative : l'ordre naturel d'une variable ordinale, sinon l'ordre des codes de config.py."""
    return ORDRE_ORDINAL.get(variable, list(CODES_REPONSES[variable].values()))


def coder(variables: list[str], observations: pd.DataFrame) -> pd.DataFrame:
    """Rend numériques les variables d'entrée : une variable qualitative est remplacée par le rang de sa modalité (à partir de 0).

    Le rang suit l'ordre naturel pour une variable ordinale ; pour une variable nominale, il n'a pas de sens d'ordre.
    """
    codes = observations[list(variables)].copy()
    for variable in variables:
        if variable in VARIABLES_QUALITATIVES:
            modalites = _modalites(variable)
            inconnues = sorted(set(codes[variable].dropna()) - set(modalites))
            if inconnues:
                raise ValueError(f"Modalités inconnues pour {variable} : {inconnues} (attendues : {modalites}).")
            codes[variable] = codes[variable].map(modalites.index)
    return codes.astype(float)


def _decoder(variables: list[str], codes: np.ndarray) -> pd.DataFrame:
    """Retrouve les variables d'entrée d'origine à partir de leurs codes (opération inverse de coder)."""
    observations = pd.DataFrame(codes, columns=list(variables))
    for variable in variables:
        if variable in VARIABLES_QUALITATIVES:
            observations[variable] = np.array(_modalites(variable), dtype=object)[observations[variable].to_numpy().astype(int)]
    return observations


# ----------------------------------------------------------------------------------------
# 2. CONTRIBUTIONS DES VARIABLES
# ----------------------------------------------------------------------------------------

def calculer_contributions(
    modele: Any,
    variables: list[str],
    reference: pd.DataFrame,
    observations: pd.DataFrame,
    graine: int = GRAINE_EXPLICATION,
    nb_permutations: int = NB_PERMUTATIONS,
) -> tuple[pd.DataFrame, float]:
    """Calcule la contribution de chaque variable d'entrée à la note de satisfaction globale prédite pour chaque observation.

    modele : modèle complet (préparation puis modèle), qui prédit à partir des variables d'entrée d'origine ; variables : leurs noms,
    dans l'ordre du modèle ; reference : observations de référence (celles d'apprentissage), dont les valeurs remplacent celles d'une
    observation pour mesurer l'effet de chaque variable ; observations : observations à expliquer.
    Renvoie un tableau de contributions (une ligne par observation, une colonne par variable) et la valeur de référence du modèle, qui est la moyenne
    des notes prédites par le modèle pour les observations de reference : valeur de référence + somme des contributions = note prédite.
    """
    def predire(codes: np.ndarray) -> np.ndarray:
        return note_predite(modele, _decoder(variables, codes))

    logger.info(
        "Calcul SHAP : %d observation(s) à expliquer, %d variable(s), %d permutation(s), graine %d",
        len(observations), len(variables), nb_permutations, graine,
    )
    masqueur = shap.maskers.Independent(coder(variables, reference).to_numpy(), max_samples=len(reference))
    explicateur = shap.PermutationExplainer(predire, masqueur, seed=graine)
    # SHAP règle le calcul par un nombre maximal d'évaluations du modèle (max_evals) : une permutation en demande 2 × (nombre de variables) + 1.
    resultat = explicateur(
        coder(variables, observations).to_numpy(), max_evals=nb_permutations * (2 * len(variables) + 1), silent=True
    )

    contributions = pd.DataFrame(resultat.values, index=observations.index, columns=list(variables))
    return contributions, float(resultat.base_values[0])


# ----------------------------------------------------------------------------------------
# 3. RÉFÉRENCE DE L'EXPLICATION
# ----------------------------------------------------------------------------------------

def enregistrer_reference(fichier: Path, variables: list[str], reference: pd.DataFrame) -> None:
    """Enregistre (joblib) les variables d'entrée des observations de référence, dans l'ordre du modèle ; le dossier du fichier est créé s'il manque."""
    fichier.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"variables": list(variables), "reference": reference[list(variables)].reset_index(drop=True)}, fichier)
    logger.info("Référence de l'explication enregistrée dans %s", fichier)


def charger_reference(fichier: Path) -> dict[str, Any]:
    """Recharge ce qu'enregistre enregistrer_reference : un dictionnaire (clés « variables » et « reference »)."""
    if not fichier.exists():
        raise FileNotFoundError(f"Référence introuvable : {fichier}. Elle est enregistrée par le notebook 07 (explicabilité).")
    return joblib.load(fichier)

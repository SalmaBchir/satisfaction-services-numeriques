"""
preparation_ml.py : prépare les observations nettoyées pour le machine learning (variables, découpage, transformations).

Les valeurs apprises (médianes, minimums et maximums, indicateurs de thèmes gardés) viennent des seules données
d'ajustement : le jeu d'apprentissage, ou la partie d'apprentissage d'un pli de la validation croisée.
Aucun modèle n'est entraîné ici, et le texte des commentaires n'est jamais renvoyé.
"""

import math
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder

from sources.analyse_descriptive import recence_derniere_commande, trouver_themes, valeurs_numeriques_valides
from sources.collecte import convertir_reponses_en_codes
from sources.config import (
    CODES_REPONSES,
    COLONNE_A_NOTE_ASSISTANCE,
    COLONNE_CIBLE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    COLONNE_SATISFACTION_ELEVEE,
    ECHELLE_MAX,
    ECHELLE_MIN,
    EFFECTIF_MINIMAL_INDICATEUR_THEME,
    EFFECTIF_REFERENCE_INDICATEUR_THEME,
    GRAINE_DECOUPAGE,
    NOMS_COURTS_THEMES,
    ORDRE_ORDINAL,
    PART_TEST,
    PREFIXES_INDICATEURS_THEMES,
    SEUIL_SATISFACTION,
    VALEUR_NOTE_ASSISTANCE_ABSENTE,
    VARIABLES_A_ENCODER_NUMERIQUEMENT,
    VARIABLES_COMPLETEES_PAR_LA_MEDIANE,
    VARIABLES_QUALITATIVES,
    VARIABLES_QUALITATIVES_NOMINALES,
    VARIABLES_QUALITATIVES_ORDINALES,
    VARIABLES_SCENARIO_A,
    VARIABLES_SCENARIO_B,
    VARIABLES_TRANSFORMEES_PAR_LOG,
)

# Les 24 indicateurs de thèmes : nom de l'indicateur -> (question ouverte, thème).
INDICATEURS_THEMES = {
    prefixe + nom_court: (question, theme)
    for question, prefixe in PREFIXES_INDICATEURS_THEMES.items()
    for theme, nom_court in NOMS_COURTS_THEMES.items()
}

# Les deux encodages préparés pour les variables ordinales (zone_residence, frequence_utilisation).
ENCODAGES_ORDINAUX = ("ordinal", "one_hot")


# ----------------------------------------------------------------------------------------
# 1. VARIABLES ET CIBLES
# ----------------------------------------------------------------------------------------

def construire_variables(soumissions: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables explicatives : celles du scénario B et les indicateurs de thèmes.

    Rien n'est appris ici : les valeurs manquantes le restent, la préparation les complète ensuite.
    """
    numeriques = [variable for variable in VARIABLES_SCENARIO_B if variable in VARIABLES_A_ENCODER_NUMERIQUEMENT]
    variables = valeurs_numeriques_valides(soumissions, numeriques).astype("float64")

    for variable in VARIABLES_QUALITATIVES:
        variables[variable] = convertir_reponses_en_codes(soumissions, variable)

    variables[COLONNE_RECENCE_DERNIERE_COMMANDE] = recence_derniere_commande(soumissions)
    variables[COLONNE_A_NOTE_ASSISTANCE] = variables["note_assistance"].notna().astype(int)

    reperes = {
        question: soumissions[question].fillna("").map(trouver_themes) for question in PREFIXES_INDICATEURS_THEMES
    }
    for indicateur, (question, theme) in INDICATEURS_THEMES.items():
        variables[indicateur] = [int(theme in themes) for themes in reperes[question]]

    return variables[VARIABLES_SCENARIO_B + list(INDICATEURS_THEMES)]


def construire_donnees(soumissions: pd.DataFrame) -> pd.DataFrame:
    """Ajoute aux variables les deux cibles : satisfaction_globale (1 à 5) et satisfaction_elevee (0 ou 1)."""
    notes = valeurs_numeriques_valides(soumissions, [COLONNE_CIBLE])[COLONNE_CIBLE]

    if notes.isna().any():
        raise ValueError("Une note de satisfaction globale est manquante ou invalide : la cible doit être complète.")

    donnees = construire_variables(soumissions)
    donnees[COLONNE_CIBLE] = notes.astype(int)
    donnees[COLONNE_SATISFACTION_ELEVEE] = (notes >= SEUIL_SATISFACTION).astype(int)
    return donnees


# ----------------------------------------------------------------------------------------
# 2. DÉCOUPAGE EN JEUX D'APPRENTISSAGE ET DE TEST
# ----------------------------------------------------------------------------------------

def separer_apprentissage_test(donnees: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare les observations en apprentissage et test, avec la même répartition des notes de satisfaction globale."""
    apprentissage, test = train_test_split(
        donnees, test_size=PART_TEST, random_state=GRAINE_DECOUPAGE, stratify=donnees[COLONNE_CIBLE]
    )
    return apprentissage, test


def repartition_notes_par_jeu(apprentissage: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compte les observations de chaque note de satisfaction globale dans chaque jeu."""
    notes = list(range(ECHELLE_MIN, ECHELLE_MAX + 1))
    return pd.DataFrame(
        {
            "note": notes,
            "effectif_apprentissage": [int((apprentissage[COLONNE_CIBLE] == note).sum()) for note in notes],
            "effectif_test": [int((test[COLONNE_CIBLE] == note).sum()) for note in notes],
        }
    )


# ----------------------------------------------------------------------------------------
# 3. INDICATEURS DE THÈMES ET SCÉNARIOS
# ----------------------------------------------------------------------------------------

def seuil_indicateur_theme(effectif: int) -> int:
    """Donne le nombre minimal de 1 pour garder un indicateur parmi « effectif » observations (10 sur 350)."""
    return math.ceil(EFFECTIF_MINIMAL_INDICATEUR_THEME * effectif / EFFECTIF_REFERENCE_INDICATEUR_THEME)


class SelectionIndicateursThemes(TransformerMixin, BaseEstimator):
    """Garde les indicateurs de thèmes assez fréquents dans les données d'ajustement, sans recompter ensuite."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        effectifs = X.sum()
        self.gardes_ = effectifs.index[effectifs >= seuil_indicateur_theme(len(X))].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.gardes_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.gardes_, dtype=object)


def compter_indicateurs_themes(apprentissage: pd.DataFrame) -> pd.DataFrame:
    """Compte les observations d'apprentissage où chaque indicateur de thème vaut 1, et dit s'il est gardé."""
    gardes = SelectionIndicateursThemes().fit(apprentissage[list(INDICATEURS_THEMES)]).gardes_
    lignes = []

    for indicateur, (question, theme) in INDICATEURS_THEMES.items():
        lignes.append(
            {
                "indicateur": indicateur,
                "question": question,
                "theme": theme,
                "effectif": int(apprentissage[indicateur].sum()),
                "garde": indicateur in gardes,
            }
        )

    return pd.DataFrame(lignes)


def variables_des_scenarios() -> dict[str, list[str]]:
    """Donne les variables d'entrée des scénarios A, B et C ; C reçoit les 24 indicateurs, que la préparation filtre."""
    return {
        "A": list(VARIABLES_SCENARIO_A),
        "B": list(VARIABLES_SCENARIO_B),
        "C": VARIABLES_SCENARIO_B + list(INDICATEURS_THEMES),
    }


# ----------------------------------------------------------------------------------------
# 4. PRÉPARATION (À AJUSTER SUR L'APPRENTISSAGE SEUL)
# ----------------------------------------------------------------------------------------

def _encodeur_one_hot(modalites: list[str]) -> OneHotEncoder:
    """Fabrique l'encodeur one-hot d'une variable ; deux modalités donnent une seule colonne."""
    return OneHotEncoder(categories=[modalites], drop="if_binary", sparse_output=False)


def _preparer_variable(variable: str, encodage: str) -> Pipeline | OneHotEncoder | str:
    """Donne les transformations d'une variable."""
    if variable in VARIABLES_QUALITATIVES_NOMINALES:
        modalites = list(CODES_REPONSES[variable].values())
        # Deux modalités : la colonne unique vaut 1 pour la première réponse du questionnaire (« Oui » pour Prime).
        return _encodeur_one_hot(modalites[::-1] if len(modalites) == 2 else modalites)

    if variable in VARIABLES_QUALITATIVES_ORDINALES:
        if encodage == "one_hot":
            return _encodeur_one_hot(ORDRE_ORDINAL[variable])
        return make_pipeline(OrdinalEncoder(categories=[ORDRE_ORDINAL[variable]]), MinMaxScaler())

    # Déjà en 0 ou 1.
    if variable == COLONNE_A_NOTE_ASSISTANCE:
        return "passthrough"

    etapes = []
    if variable in VARIABLES_COMPLETEES_PAR_LA_MEDIANE:
        etapes.append(SimpleImputer(strategy="median"))
    elif variable == "note_assistance":
        etapes.append(SimpleImputer(strategy="constant", fill_value=VALEUR_NOTE_ASSISTANCE_ABSENTE))
    if variable in VARIABLES_TRANSFORMEES_PAR_LOG:
        etapes.append(FunctionTransformer(np.log1p, feature_names_out="one-to-one"))
    etapes.append(MinMaxScaler())
    return make_pipeline(*etapes)


def construire_preparation(variables: list[str], encodage: str) -> ColumnTransformer:
    """Construit la préparation, non ajustée, des variables d'un scénario.

    encodage : « ordinal » ou « one_hot », pour les deux variables ordinales. Placée devant un modèle dans un Pipeline,
    la préparation s'ajuste sur les seules données d'entraînement, à chaque pli, et y choisit les indicateurs de thèmes.
    """
    if encodage not in ENCODAGES_ORDINAUX:
        raise ValueError(f"Encodage inconnu : {encodage!r} (attendu : {' ou '.join(ENCODAGES_ORDINAUX)}).")

    autorisees = set(VARIABLES_SCENARIO_B) | set(INDICATEURS_THEMES)
    refusees = [variable for variable in variables if variable not in autorisees]
    if refusees:
        raise ValueError(f"Variables qui ne peuvent pas entrer dans un modèle : {refusees}.")

    indicateurs = [variable for variable in variables if variable in INDICATEURS_THEMES]
    etapes = [
        (variable, _preparer_variable(variable, encodage), [variable])
        for variable in variables
        if variable not in INDICATEURS_THEMES
    ]
    if indicateurs:
        etapes.append(("indicateurs_themes", SelectionIndicateursThemes(), indicateurs))

    preparation = ColumnTransformer(etapes, verbose_feature_names_out=False)
    return preparation.set_output(transform="pandas")


# ----------------------------------------------------------------------------------------
# 5. BILANS DE LA PRÉPARATION
# ----------------------------------------------------------------------------------------

def bilan_valeurs_manquantes(apprentissage: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compte les valeurs manquantes de chaque jeu et donne la valeur qui les remplace."""
    variables = VARIABLES_COMPLETEES_PAR_LA_MEDIANE + ["note_assistance"]
    preparation = construire_preparation(variables, "ordinal").fit(apprentissage[variables])

    return pd.DataFrame(
        [
            {
                "variable": variable,
                "manquantes_apprentissage": int(apprentissage[variable].isna().sum()),
                "manquantes_test": int(test[variable].isna().sum()),
                "valeur_de_remplacement": float(preparation.named_transformers_[variable]["simpleimputer"].statistics_[0]),
            }
            for variable in variables
        ]
    )


def asymetries_avant_apres_log(apprentissage: pd.DataFrame) -> pd.DataFrame:
    """Mesure l'asymétrie des variables transformées, avant et après log(1 + x), sur l'apprentissage."""
    return pd.DataFrame(
        [
            {
                "variable": variable,
                "asymetrie_avant": apprentissage[variable].skew(),
                "asymetrie_apres": np.log1p(apprentissage[variable]).skew(),
            }
            for variable in VARIABLES_TRANSFORMEES_PAR_LOG
        ]
    )


def controler_preparation(apprentissage: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Prépare chaque scénario avec les deux encodages et compte les variables retenues, les colonnes, les lignes
    et les valeurs manquantes."""
    lignes = []

    for scenario, variables in variables_des_scenarios().items():
        for encodage in ENCODAGES_ORDINAUX:
            preparation = construire_preparation(variables, encodage)
            prepare_apprentissage = preparation.fit_transform(apprentissage[variables])
            prepare_test = preparation.transform(test[variables])
            lignes.append(
                {
                    "scenario": scenario,
                    "encodage": encodage,
                    # Un indicateur de thème écarté par la préparation ne compte pas.
                    "variables": sum(
                        variable not in INDICATEURS_THEMES or variable in prepare_apprentissage.columns
                        for variable in variables
                    ),
                    "colonnes": prepare_apprentissage.shape[1],
                    "lignes_apprentissage": len(prepare_apprentissage),
                    "lignes_test": len(prepare_test),
                    "valeurs_manquantes": int(prepare_apprentissage.isna().sum().sum() + prepare_test.isna().sum().sum()),
                }
            )

    return pd.DataFrame(lignes)

"""
modelisation.py : modèles de prédiction de la satisfaction, validation croisée répétée et mesure des résultats.

Deux tâches : la note de satisfaction globale (1 à 5) et la satisfaction élevée ou non (cible binaire).
Chaque modèle est un Pipeline : la préparation des variables (construire_preparation) est placée devant lui et s'ajuste de
nouveau à chaque entraînement, sur les seules observations d'entraînement, avec le choix des indicateurs de thèmes.
Les hyperparamètres ont des valeurs fixes ; un réglage par GridSearchCV reste possible pour comparer des alternatives.
Le jeu de test n'intervient qu'une seule fois, dans ajuster_et_evaluer_sur_test.
Les modèles retenus s'enregistrent avec tout ce qu'il faut pour les recharger (enregistrer_modele, charger_modele).
"""

import importlib.metadata
import logging
import platform
import time
import warnings
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mord import LogisticAT
from scipy.optimize import OptimizeWarning
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from sources.config import (
    COLONNE_CIBLE,
    COLONNE_SATISFACTION_ELEVEE,
    ECHELLE_MAX,
    ECHELLE_MIN,
    GRAINE_CIBLE_PERMUTEE,
    GRAINE_MODELISATION,
    NB_ARBRES,
    NB_ERREURS_TYPES_MARGE,
    NB_PERMUTATIONS_CIBLE,
    NB_PLIS_REGLAGE,
    NB_PLIS_VALIDATION,
    NB_REPETITIONS_VALIDATION,
    PENALITE,
    PROFONDEUR_FORET,
    SEUIL_SATISFACTION,
)
from sources.preparation_ml import construire_preparation

logger = logging.getLogger(__name__)

# mord (0.7) transmet à scipy l'option « disp », qui commande l'affichage de la progression de l'optimiseur (paramètre verbose de
# mord, 0 par défaut). Scipy 1.18 ne la connaît plus et le signale à chaque ajustement : « Unknown solver options: disp ». Elle
# n'a aucun effet sur le résultat (mêmes coefficients, seuils et prédictions avec ou sans elle) : seul ce message est masqué, les
# autres avertissements restent visibles.


def masquer_avertissement_mord() -> None:
    """Masque « Unknown solver options: disp » (appelée à l'import ; pytest remet à zéro les filtres, les tests la rappellent)."""
    warnings.filterwarnings("ignore", message=r"Unknown solver options: disp$", category=OptimizeWarning)


masquer_avertissement_mord()

TACHE_NOTE = "note"
TACHE_BINAIRE = "binaire"

# Colonne à prédire et critère qui choisit les réglages, fixé à l'avance pour chaque tâche :
# l'erreur absolue moyenne (MAE) pour la note, l'exactitude équilibrée pour la satisfaction élevée.
CIBLES = {TACHE_NOTE: COLONNE_CIBLE, TACHE_BINAIRE: COLONNE_SATISFACTION_ELEVEE}
CRITERES_CHOIX = {TACHE_NOTE: "neg_mean_absolute_error", TACHE_BINAIRE: "balanced_accuracy"}

# Le même critère dans les métriques de calculer_metriques, avec le signe qui rend un gain positif : une MAE plus petite est
# meilleure (-1), une exactitude équilibrée plus grande est meilleure (+1).
METRIQUES_CHOIX = {TACHE_NOTE: ("mae", -1), TACHE_BINAIRE: ("exactitude_equilibree", 1)}

# Réglages que remplace une alternative : ceux de construire_modeles, puis ceux de predire_par_validation_croisee.
REGLAGES_MODELE = ("penalite", "profondeur", "nb_arbres", "nb_plis_reglage")
REGLAGES_VALIDATION = ("nb_plis", "nb_repetitions", "stratifie")


# ----------------------------------------------------------------------------------------
# 1. MODÈLES
# ----------------------------------------------------------------------------------------

class NoteEntiere(RegressorMixin, BaseEstimator):
    """Rend entière, et bornée à l'échelle de 1 à 5, la prédiction d'un modèle de régression."""

    def __init__(self, regresseur: Any) -> None:
        self.regresseur = regresseur

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | list[Any]) -> Self:
        self.regresseur_ = clone(self.regresseur).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        # Arrondi à l'entier le plus proche, 0,5 vers le haut.
        notes = np.floor(self.regresseur_.predict(X) + 0.5)
        return np.clip(notes, ECHELLE_MIN, ECHELLE_MAX).astype(int)


def _verifier_tache(tache: str) -> None:
    if tache not in CIBLES:
        raise ValueError(f"Tâche inconnue : {tache!r} (attendue : {' ou '.join(CIBLES)}).")


def construire_modeles(
    tache: str,
    variables: list[str],
    encodage: str,
    penalite: float | list[float] = PENALITE,
    profondeur: int | list[int | None] | None = PROFONDEUR_FORET,
    nb_arbres: int = NB_ARBRES,
    nb_plis_reglage: int = NB_PLIS_REGLAGE,
) -> dict[str, Any]:
    """Construit, non ajustés, les modèles d'une tâche : nom du modèle -> modèle.

    variables : variables d'entrée (scénario A, B ou C) ; encodage : « ordinal » ou « one_hot ».
    La référence n'utilise aucune variable. Les autres modèles sont des Pipeline : la préparation des variables, puis le
    modèle ; la préparation s'ajuste de nouveau à chaque entraînement, sur les seules observations d'entraînement.
    Les réglages ont pour valeurs celles de config.py ; les passer en paramètres permet de comparer des alternatives.
    Pour la pénalité (Ridge, LogisticAT, régression logistique) et la profondeur des forêts, un nombre fixe la valeur du modèle,
    et une liste de valeurs fait régler le modèle par GridSearchCV, sur nb_plis_reglage plis de chaque entraînement, stratifiés sur la
    cible du modèle (les cinq notes pour la tâche « note », les deux classes pour la tâche « binaire »). GridSearchCV n'est pas lui-même
    parallélisé : le parallélisme se limite aux plis de la validation croisée (predire_par_validation_croisee).
    """
    _verifier_tache(tache)

    def construire(modele: Any, hyperparametre: str, valeur: Any) -> Pipeline | GridSearchCV:
        preparation = construire_preparation(variables, encodage)
        if not isinstance(valeur, list):
            return Pipeline([("preparation", preparation), ("modele", modele.set_params(**{hyperparametre: valeur}))])
        return GridSearchCV(
            Pipeline([("preparation", preparation), ("modele", modele)]),
            {f"modele__{hyperparametre}": valeur},
            scoring=CRITERES_CHOIX[tache],
            cv=StratifiedKFold(nb_plis_reglage, shuffle=True, random_state=GRAINE_MODELISATION),
            error_score="raise",
        )

    if tache == TACHE_NOTE:
        return {
            "Référence": NoteEntiere(DummyRegressor(strategy="median")),
            "Ridge": construire(NoteEntiere(Ridge()), "regresseur__alpha", penalite),
            "LogisticAT": construire(LogisticAT(), "alpha", penalite),
            "Forêt peu profonde": construire(
                NoteEntiere(RandomForestRegressor(n_estimators=nb_arbres, random_state=GRAINE_MODELISATION)),
                "regresseur__max_depth",
                profondeur,
            ),
        }

    return {
        "Référence": DummyClassifier(strategy="most_frequent"),
        "Régression logistique pondérée": construire(LogisticRegression(class_weight="balanced"), "C", penalite),
        "Forêt peu profonde pondérée": construire(
            RandomForestClassifier(n_estimators=nb_arbres, class_weight="balanced", random_state=GRAINE_MODELISATION),
            "max_depth",
            profondeur,
        ),
    }


# ----------------------------------------------------------------------------------------
# 2. MÉTRIQUES
# ----------------------------------------------------------------------------------------

def calculer_metriques(
    tache: str,
    valeurs_reelles: pd.Series | np.ndarray | list[Any],
    valeurs_predites: pd.Series | np.ndarray | list[Any],
) -> dict[str, float]:
    """Calcule les métriques d'une tâche.

    Note de 1 à 5 : MAE (elle choisit) et RMSE. Satisfaction élevée : exactitude équilibrée (elle choisit), exactitude,
    puis précision, rappel et F1 de la classe « faible à modérée » (valeur 0 de satisfaction_elevee).
    """
    _verifier_tache(tache)

    if tache == TACHE_NOTE:
        return {
            "mae": mean_absolute_error(valeurs_reelles, valeurs_predites),
            "rmse": root_mean_squared_error(valeurs_reelles, valeurs_predites),
        }

    # Un modèle qui ne prédit jamais « faible à modérée » a une précision de 0, pas indéfinie : zero_division=0.
    return {
        "exactitude_equilibree": balanced_accuracy_score(valeurs_reelles, valeurs_predites),
        "exactitude": accuracy_score(valeurs_reelles, valeurs_predites),
        "precision": precision_score(valeurs_reelles, valeurs_predites, pos_label=0, zero_division=0),
        "rappel": recall_score(valeurs_reelles, valeurs_predites, pos_label=0, zero_division=0),
        "f1": f1_score(valeurs_reelles, valeurs_predites, pos_label=0, zero_division=0),
    }


# ----------------------------------------------------------------------------------------
# 3. VALIDATION CROISÉE ET ÉVALUATION SUR LE JEU DE TEST
# ----------------------------------------------------------------------------------------

def decouper_en_plis(
    apprentissage: pd.DataFrame,
    nb_plis: int,
    repetition: int,
    stratifie: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Répartit les observations d'apprentissage en plis, pour une répétition de la validation croisée.

    Les plis sont stratifiés sur la note de satisfaction globale (1 à 5) quand stratifie vaut True, et ne dépendent que de la
    graine, du numéro de la répétition et des observations. Renvoie la liste des (positions d'entraînement, positions de validation).
    """
    decoupage = StratifiedKFold if stratifie else KFold
    plis = decoupage(nb_plis, shuffle=True, random_state=GRAINE_MODELISATION + repetition)
    return list(plis.split(apprentissage, apprentissage[COLONNE_CIBLE]))


def predire_par_validation_croisee(
    tache: str,
    modele: Any,
    apprentissage: pd.DataFrame,
    variables: list[str],
    nb_plis: int = NB_PLIS_VALIDATION,
    nb_repetitions: int = NB_REPETITIONS_VALIDATION,
    stratifie: bool = True,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Prédit chaque observation d'apprentissage hors pli, à chaque répétition de la validation croisée.

    Les plis sont stratifiés sur la note de satisfaction globale (1 à 5) et ne dépendent que de la graine, du numéro de la
    répétition et des observations : ils sont les mêmes pour tous les modèles et pour les deux tâches.
    Les valeurs par défaut sont celles de config.py ; stratifie=False, un autre nombre de plis ou de répétitions servent à
    comparer des alternatives (notebook 06). n_jobs répartit les plis sur plusieurs processeurs, sans changer les résultats.
    Renvoie un tableau d'une ligne par répétition et d'une colonne par observation d'apprentissage.
    """
    _verifier_tache(tache)
    entrees = apprentissage[variables]
    cible = apprentissage[CIBLES[tache]]
    predictions = []

    for repetition in range(nb_repetitions):
        plis = decouper_en_plis(apprentissage, nb_plis, repetition, stratifie)
        predictions.append(cross_val_predict(modele, entrees, cible, cv=plis, n_jobs=n_jobs))

    return pd.DataFrame(predictions, columns=apprentissage.index)


def metriques_par_repetition(tache: str, apprentissage: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Calcule les métriques de chaque répétition, d'après les prédictions de predire_par_validation_croisee.

    Les plis d'une répétition sont regroupés : chaque métrique est calculée une fois, sur l'ensemble des prédictions hors pli de la
    répétition (une par observation), et non en faisant la moyenne des métriques de chaque pli. Les répétitions ne sont jamais
    cumulées : la moyenne et l'écart-type se calculent sur leurs métriques.
    """
    cible = apprentissage[CIBLES[tache]]
    return pd.DataFrame([calculer_metriques(tache, cible, predictions.loc[repetition]) for repetition in predictions.index])


def ajuster_et_evaluer_sur_test(
    tache: str,
    modele: Any,
    apprentissage: pd.DataFrame,
    test: pd.DataFrame,
    variables: list[str],
) -> tuple[Any, dict[str, float]]:
    """Ajuste une copie du modèle sur tout le jeu d'apprentissage (réglage compris), puis la mesure sur le jeu de test.

    À n'appeler qu'une fois par modèle, à la fin, pour le modèle choisi par la validation croisée et sa référence.
    Renvoie le modèle ajusté et ses métriques.
    """
    _verifier_tache(tache)
    cible = CIBLES[tache]
    logger.info("Évaluation sur le jeu de test (%d observations) : une seule fois par modèle", len(test))
    modele_ajuste = clone(modele).fit(apprentissage[variables], apprentissage[cible])
    return modele_ajuste, calculer_metriques(tache, test[cible], modele_ajuste.predict(test[variables]))


# ----------------------------------------------------------------------------------------
# 4. COMPARAISON D'ALTERNATIVES DE RÉGLAGE ET DE CONFIGURATIONS
# ----------------------------------------------------------------------------------------

def _mesurer(
    tache: str,
    modele: Any,
    apprentissage: pd.DataFrame,
    variables: list[str],
    n_jobs: int | None,
    **reglages_validation: Any,
) -> tuple[pd.DataFrame, float, pd.DataFrame, float]:
    """Mesure un modèle par validation croisée répétée : prédictions hors pli, durée, métriques par répétition, erreur-type du critère."""
    debut = time.perf_counter()
    predictions = predire_par_validation_croisee(tache, modele, apprentissage, variables, n_jobs=n_jobs, **reglages_validation)
    duree = time.perf_counter() - debut
    return (
        predictions,
        duree,
        metriques_par_repetition(tache, apprentissage, predictions),
        incertitude_sur_les_soumissions(tache, apprentissage, predictions),
    )


def comparer_alternatives(
    tache: str,
    nom_modele: str,
    alternatives: dict[str, dict[str, Any]],
    apprentissage: pd.DataFrame,
    variables: list[str],
    encodage: str,
    n_jobs: int | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, pd.DataFrame]]:
    """Mesure par validation croisée répétée un même modèle, réglé de plusieurs façons (jeu d'apprentissage seul).

    alternatives : libellé -> réglages qui remplacent ceux de config.py (noms de REGLAGES_MODELE et REGLAGES_VALIDATION).
    Les alternatives sont mesurées sur les mêmes observations et avec les mêmes répétitions. Les plis ne dépendent que de la graine et
    du numéro de la répétition : à nombre de plis égal et stratification égale, les découpages sont aussi les mêmes.
    Renvoie les métriques de chaque alternative à chaque répétition (index « alternative », « repetition »), la durée de chaque
    alternative en secondes, l'erreur-type de son critère (incertitude_sur_les_soumissions) et ses prédictions hors pli
    (libellé -> tableau de predire_par_validation_croisee), qui servent à comparer deux alternatives (resumer_alternatives).
    """
    _verifier_tache(tache)
    metriques, durees, incertitudes, toutes_predictions = {}, {}, {}, {}

    for libelle, reglages in alternatives.items():
        inconnus = set(reglages) - set(REGLAGES_MODELE) - set(REGLAGES_VALIDATION)
        if inconnus:
            raise ValueError(f"Réglage inconnu pour {libelle!r} : {sorted(inconnus)}.")
        modele = construire_modeles(
            tache, variables, encodage, **{nom: valeur for nom, valeur in reglages.items() if nom in REGLAGES_MODELE}
        )[nom_modele]
        toutes_predictions[libelle], durees[libelle], metriques[libelle], incertitudes[libelle] = _mesurer(
            tache, modele, apprentissage, variables, n_jobs, **{nom: valeur for nom, valeur in reglages.items() if nom in REGLAGES_VALIDATION}
        )

    return pd.concat(metriques, names=["alternative", "repetition"]), pd.Series(durees), pd.Series(incertitudes), toutes_predictions


def comparer_configurations(
    tache: str,
    configurations: dict[str, tuple[str, list[str], str]],
    apprentissage: pd.DataFrame,
    n_jobs: int | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, pd.DataFrame]]:
    """Mesure par validation croisée répétée plusieurs configurations (modèle, variables d'entrée, encodage) à réglages fixes.

    configurations : libellé -> (nom du modèle de construire_modeles, variables d'entrée, encodage). Les réglages sont ceux de
    config.py. Les configurations sont mesurées sur les mêmes observations et les mêmes plis : leurs prédictions sont comparables
    observation par observation. Renvoie les mêmes éléments que comparer_alternatives, qui servent à choisir_configuration.
    """
    _verifier_tache(tache)
    metriques, durees, incertitudes, toutes_predictions = {}, {}, {}, {}

    for libelle, (nom_modele, variables, encodage) in configurations.items():
        modeles = construire_modeles(tache, variables, encodage)
        if nom_modele not in modeles:
            raise ValueError(f"Modèle inconnu pour {libelle!r} : {nom_modele!r} (attendu : {', '.join(modeles)}).")
        toutes_predictions[libelle], durees[libelle], metriques[libelle], incertitudes[libelle] = _mesurer(
            tache, modeles[nom_modele], apprentissage, variables, n_jobs
        )

    return pd.concat(metriques, names=["alternative", "repetition"]), pd.Series(durees), pd.Series(incertitudes), toutes_predictions


# Verdicts de resumer_alternatives, tels qu'ils s'affichent dans les tableaux de comparaison du notebook 06.
VERDICT_RETENUE = "Configuration retenue"
VERDICT_MEILLEURE = "Meilleure que la configuration retenue"
VERDICT_MOINS_BONNE = "Moins bonne que la configuration retenue"
VERDICT_NON_CONCLUANT = "Écart non concluant par rapport à la configuration retenue"


def resumer_alternatives(
    tache: str,
    apprentissage: pd.DataFrame,
    metriques: pd.DataFrame,
    durees: pd.Series,
    predictions: dict[str, pd.DataFrame],
    retenue: str,
) -> pd.DataFrame:
    """Résume comparer_alternatives : une ligne par alternative, d'après le critère de choix de la tâche.

    La ligne de la configuration « retenue » vient en premier, suivie des autres alternatives dans l'ordre où elles ont été données.
    Colonnes : moyenne et écart-type du critère sur les répétitions ; gain moyen par rapport à la configuration retenue (positif
    quand l'alternative fait mieux) ; marge d'incertitude du gain (vide pour la retenue) ; durée en secondes ; verdict.
    Marge : NB_ERREURS_TYPES_MARGE erreurs-types du gain, calculées sur les différences de résultat entre l'alternative et la
    retenue, observation par observation (incertitude_du_gain).
    Verdict, règle fixée avant les essais : VERDICT_MEILLEURE si le gain dépasse la marge, VERDICT_MOINS_BONNE si la perte la
    dépasse, VERDICT_NON_CONCLUANT sinon : l'écart ne se distingue pas de l'incertitude, ce qui ne prouve pas que les deux
    configurations se valent. La retenue reçoit VERDICT_RETENUE.
    """
    nom, signe = METRIQUES_CHOIX[tache]
    critere = metriques[nom].unstack("repetition")
    gain = signe * critere.sub(critere.loc[retenue], axis=1)
    resultats = pd.DataFrame({libelle: resultats_par_soumission(tache, apprentissage, p) for libelle, p in predictions.items()})
    marge = pd.Series(
        {
            libelle: np.nan
            if libelle == retenue
            else NB_ERREURS_TYPES_MARGE
            * incertitude_du_gain(tache, apprentissage, signe * (resultats[libelle] - resultats[retenue]))
            for libelle in resultats
        }
    )
    resume = pd.DataFrame(
        {
            "moyenne": critere.mean(axis=1),
            "ecart_type": critere.std(axis=1),
            "gain": gain.mean(axis=1),
            "marge": marge,
            "duree": durees,
        }
    )
    resume["verdict"] = np.select(
        [resume["gain"] > resume["marge"], resume["gain"] < -resume["marge"]],
        [VERDICT_MEILLEURE, VERDICT_MOINS_BONNE],
        VERDICT_NON_CONCLUANT,
    )
    resume.loc[retenue, "verdict"] = VERDICT_RETENUE
    return resume.loc[[retenue, *(libelle for libelle in resume.index if libelle != retenue)]]


def choisir_configuration(
    tache: str,
    apprentissage: pd.DataFrame,
    metriques: pd.DataFrame,
    durees: pd.Series,
    predictions: dict[str, pd.DataFrame],
    candidats: list[str],
) -> tuple[str, pd.DataFrame]:
    """Choisit une configuration parmi les candidats, par la règle fixée avant les essais (resumer_alternatives).

    candidats : libellés des configurations éligibles, du plus simple au plus complexe. Les autres configurations mesurées (la
    référence, un scénario de comparaison) ne sont jamais choisies : elles servent de points de comparaison dans le résumé.
    On part du premier candidat, le plus simple. S'il existe des candidats « Meilleure que la configuration retenue », le meilleur
    d'entre eux (critère moyen) devient la configuration retenue et les comparaisons sont refaites autour de lui, jusqu'à ce
    qu'aucun candidat ne soit meilleur. Un candidat plus complexe ne remplace donc le plus simple que si l'écart est conclusif.
    Renvoie le libellé retenu et le résumé de resumer_alternatives calculé autour de lui.
    """
    _verifier_tache(tache)
    nom, signe = METRIQUES_CHOIX[tache]
    moyennes = signe * metriques[nom].groupby("alternative").mean()
    retenue = candidats[0]

    while True:
        resume = resumer_alternatives(tache, apprentissage, metriques, durees, predictions, retenue)
        meilleures = [candidat for candidat in candidats if resume.loc[candidat, "verdict"] == VERDICT_MEILLEURE]
        if not meilleures:
            return retenue, resume
        retenue = max(meilleures, key=lambda candidat: moyennes[candidat])


def resumer_test(tache: str, test: pd.DataFrame, predictions: dict[str, pd.Series], retenue: str) -> pd.DataFrame:
    """Compare sur le jeu de test le modèle retenu et sa référence, par la règle de resumer_alternatives (une seule « répétition »).

    predictions : libellé -> prédictions du jeu de test (série indexée comme test), pour le modèle « retenu » et la référence.
    Mêmes colonnes que resumer_alternatives, sans l'écart-type entre répétitions ni la durée, avec l'erreur-type du critère sur
    le jeu de test (incertitude_sur_les_soumissions). Le gain et sa marge sont calculés sur les mêmes observations de test : la
    marge est NB_ERREURS_TYPES_MARGE erreurs-types du gain apparié. La ligne de la référence dit si l'amélioration du modèle
    retenu est établie (VERDICT_MOINS_BONNE : la référence fait moins bien que le modèle) ou non (VERDICT_NON_CONCLUANT).
    """
    _verifier_tache(tache)
    cible = test[CIBLES[tache]]
    predictions_test = {libelle: pd.DataFrame([predites.to_numpy()], columns=test.index) for libelle, predites in predictions.items()}
    metriques = pd.concat(
        {libelle: pd.DataFrame([calculer_metriques(tache, cible, predites)]) for libelle, predites in predictions.items()},
        names=["alternative", "repetition"],
    )
    resume = resumer_alternatives(tache, test, metriques, pd.Series(np.nan, index=list(predictions)), predictions_test, retenue)
    resume["erreur_type"] = pd.Series(
        {libelle: incertitude_sur_les_soumissions(tache, test, predites) for libelle, predites in predictions_test.items()}
    )
    return resume.drop(columns=["ecart_type", "duree"])


def matrice_de_confusion_moyenne(tache: str, apprentissage: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Matrice de confusion moyenne sur les répétitions de la validation croisée : effectifs moyens (réel en ligne, prédit en colonne).

    Chaque répétition donne une matrice, sur les prédictions hors pli de ses 350 observations ; les répétitions ne sont pas cumulées,
    leur moyenne sert à illustrer les erreurs. Classes : les notes de 1 à 5, ou 0 (faible à modérée) et 1 (élevée).
    """
    _verifier_tache(tache)
    cible = apprentissage[CIBLES[tache]]
    classes = list(range(ECHELLE_MIN, ECHELLE_MAX + 1)) if tache == TACHE_NOTE else [0, 1]
    matrices = [
        pd.crosstab(cible, predictions.loc[repetition]).reindex(index=classes, columns=classes, fill_value=0)
        for repetition in predictions.index
    ]
    moyenne = sum(matrices) / len(matrices)
    moyenne.index.name, moyenne.columns.name = "réelle", "prédite"
    return moyenne


LIGNE_MACRO = "Moyenne macro"


def niveau_deduit(notes: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Niveau de satisfaction déduit d'une note : 1 (élevée) si la note est au moins SEUIL_SATISFACTION, 0 (faible à modérée) sinon.

    C'est la règle de la variable satisfaction_elevee, appliquée à une note prédite : ni nouveau modèle, ni réglage du seuil.
    Accepte une série ou un tableau de prédictions (une ligne par répétition) et renvoie la même forme, en entiers.
    """
    return (notes >= SEUIL_SATISFACTION).astype(int)


def metriques_par_classe(
    classes: list[int],
    valeurs_reelles: pd.Series | np.ndarray | list[Any],
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Effectif, précision, rappel et F1 de chaque classe, moyens sur les répétitions, puis leur moyenne macro (ligne LIGNE_MACRO).

    predictions : une ligne par répétition (une seule pour le jeu de test) et une colonne par observation, comme
    predire_par_validation_croisee. Chaque répétition donne ses indicateurs, calculés sur l'ensemble de ses prédictions ; les
    répétitions ne sont jamais cumulées, leur moyenne est renvoyée. Une classe jamais prédite a une précision de 0
    (zero_division=0), comme dans calculer_metriques. La moyenne macro est la moyenne non pondérée des classes : chacune pèse
    autant, quel que soit son effectif ; son rappel est l'exactitude équilibrée. L'effectif de la ligne macro est vide (NaN).
    """
    reelles = np.asarray(valeurs_reelles)
    par_repetition = []
    for repetition in predictions.index:
        precision, rappel, f1, _ = precision_recall_fscore_support(reelles, predictions.loc[repetition], labels=classes, zero_division=0)
        par_repetition.append(pd.DataFrame({"precision": precision, "rappel": rappel, "f1": f1}, index=classes))

    moyennes = sum(par_repetition) / len(par_repetition)
    moyennes.insert(0, "effectif", [int((reelles == classe).sum()) for classe in classes])
    moyennes.loc[LIGNE_MACRO] = [np.nan, *moyennes[["precision", "rappel", "f1"]].mean()]
    return moyennes


def resultats_par_soumission(tache: str, apprentissage: pd.DataFrame, predictions: pd.DataFrame) -> pd.Series:
    """Résultat de chaque observation pour le critère de choix, moyenné sur les répétitions (une valeur par observation).

    Note : erreur absolue de la prédiction (plus petite = meilleure). Satisfaction élevée : part des répétitions où la prédiction
    est juste (plus grande = meilleure). La moyenne de ces valeurs est la MAE, ou l'exactitude, moyennée sur les répétitions.
    """
    _verifier_tache(tache)
    cible = apprentissage[CIBLES[tache]]
    if tache == TACHE_NOTE:
        return predictions.sub(cible, axis=1).abs().mean()
    return predictions.eq(cible, axis=1).mean()


def incertitude_du_gain(tache: str, apprentissage: pd.DataFrame, gains: pd.Series) -> float:
    """Erreur-type du gain d'une alternative sur la référence, d'après ses gains observation par observation (comparaison appariée).

    gains : un gain par observation (positif quand l'alternative fait mieux), de resultats_par_soumission.
    Note : écart-type des gains divisé par la racine du nombre d'observations. Satisfaction élevée : le gain de l'exactitude
    équilibrée est la moyenne des gains de rappel des deux classes ; son erreur-type est la moitié de la racine de la somme des
    variances des gains de chaque classe, divisées par leur effectif.
    Estimation indicative : les prédictions de validation croisée ne sont pas indépendantes, car les modèles partagent des
    observations d'entraînement, ce qui tend à sous-estimer l'incertitude.
    """
    _verifier_tache(tache)
    if tache == TACHE_NOTE:
        return float(gains.std() / np.sqrt(len(gains)))
    cible = apprentissage[CIBLES[tache]]
    return float(np.sqrt(sum(gains[cible == classe].var() / (cible == classe).sum() for classe in (0, 1))) / 2)


def incertitude_sur_les_soumissions(tache: str, apprentissage: pd.DataFrame, predictions: pd.DataFrame) -> float:
    """Erreur-type du critère de choix d'une alternative, due au nombre limité d'observations (moyenne des répétitions).

    Note : écart-type des erreurs absolues divisé par la racine du nombre d'observations (erreur-type d'une moyenne).
    Satisfaction élevée : l'exactitude équilibrée est la moyenne des deux rappels (un par classe) ; son erreur-type est la
    moitié de la racine de la somme de leurs variances, p(1 - p) divisé par l'effectif de la classe.
    Elle caractérise un critère pris seul. Pour comparer deux alternatives, c'est l'incertitude de leur différence
    (incertitude_du_gain) qui compte.
    """
    _verifier_tache(tache)
    cible = apprentissage[CIBLES[tache]]
    erreurs_types = []

    for repetition in predictions.index:
        predites = predictions.loc[repetition]
        if tache == TACHE_NOTE:
            erreurs_absolues = (cible - predites).abs()
            erreurs_types.append(erreurs_absolues.std() / np.sqrt(len(erreurs_absolues)))
        else:
            variance = 0.0
            for classe in (0, 1):
                dans_la_classe = cible == classe
                rappel = (predites[dans_la_classe] == classe).mean()
                variance += rappel * (1 - rappel) / dans_la_classe.sum()
            erreurs_types.append(np.sqrt(variance) / 2)

    return float(np.mean(erreurs_types))


def scores_par_valeur(
    tache: str,
    nom_modele: str,
    apprentissage: pd.DataFrame,
    variables: list[str],
    encodage: str,
    **reglages: Any,
) -> pd.Series:
    """Critère de choix de chaque valeur de l'hyperparamètre réglé, mesuré par le réglage sur tout le jeu d'apprentissage.

    reglages : ceux de construire_modeles, dont une liste de valeurs pour la pénalité ou la profondeur du modèle. Renvoie une
    série indexée par ces valeurs, dans l'ordre de la liste ; le critère est la MAE ou l'exactitude équilibrée.
    """
    modele = construire_modeles(tache, variables, encodage, **reglages)[nom_modele]
    modele.fit(apprentissage[variables], apprentissage[CIBLES[tache]])
    (hyperparametre,) = modele.param_grid
    signe = 1 if tache == TACHE_BINAIRE else -1
    return pd.Series(
        signe * modele.cv_results_["mean_test_score"],
        index=pd.Index(modele.param_grid[hyperparametre], dtype=object),
        name=METRIQUES_CHOIX[tache][0],
    )


# ----------------------------------------------------------------------------------------
# 5. SURAPPRENTISSAGE
# ----------------------------------------------------------------------------------------

def _predire_un_pli(
    modele: Any,
    entrees: pd.DataFrame,
    cible: pd.Series,
    entrainement: np.ndarray,
    validation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ajuste une copie du modèle sur les observations d'entraînement d'un pli ; prédit ces observations, puis celles du pli."""
    modele_du_pli = clone(modele).fit(entrees.iloc[entrainement], cible.iloc[entrainement])
    return modele_du_pli.predict(entrees.iloc[entrainement]), modele_du_pli.predict(entrees.iloc[validation])


def mesurer_surapprentissage(
    tache: str,
    modele: Any,
    apprentissage: pd.DataFrame,
    variables: list[str],
    nb_plis: int = NB_PLIS_VALIDATION,
    nb_repetitions: int = NB_REPETITIONS_VALIDATION,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Mesure le critère de choix d'un modèle sur les observations d'entraînement et sur celles de validation, à chaque répétition.

    Mêmes plis que predire_par_validation_croisee. Pour chaque pli, le modèle est ajusté sur les plis d'entraînement, puis prédit
    ces observations d'entraînement et celles du pli de validation. À chaque répétition, le critère « apprentissage » est calculé
    une fois sur les prédictions de toutes les observations d'entraînement des plis (une par observation et par pli où elle sert à
    l'entraînement), et le critère « validation » une fois sur les prédictions hors pli (une par observation) : c'est celui de
    metriques_par_repetition. Aucun nouveau modèle, aucune nouvelle méthode de validation : seule la mesure sur l'entraînement
    s'ajoute. Renvoie un tableau d'une ligne par répétition (index « repetition ») et de deux colonnes, « apprentissage » et
    « validation » : la MAE pour la note, l'exactitude équilibrée pour le niveau de satisfaction.
    """
    _verifier_tache(tache)
    nom, _ = METRIQUES_CHOIX[tache]
    entrees = apprentissage[variables]
    cible = apprentissage[CIBLES[tache]]
    mesures = []

    for repetition in range(nb_repetitions):
        plis = decouper_en_plis(apprentissage, nb_plis, repetition)
        resultats = Parallel(n_jobs=n_jobs)(
            delayed(_predire_un_pli)(modele, entrees, cible, entrainement, validation) for entrainement, validation in plis
        )
        predites_validation = np.empty(len(apprentissage), dtype=int)
        for (_, validation), (_, predites) in zip(plis, resultats):
            predites_validation[validation] = predites
        reelles_entrainement = np.concatenate([cible.iloc[entrainement] for entrainement, _ in plis])
        predites_entrainement = np.concatenate([predites for predites, _ in resultats])
        mesures.append(
            {
                "apprentissage": calculer_metriques(tache, reelles_entrainement, predites_entrainement)[nom],
                "validation": calculer_metriques(tache, cible, predites_validation)[nom],
            }
        )

    return pd.DataFrame(mesures).rename_axis("repetition")


# Lectures de resumer_surapprentissage.
VERDICT_REFERENCE = "Référence"
VERDICT_SURAPPRENTISSAGE = "Signe de surapprentissage"
VERDICT_SANS_AMELIORATION = "Pas d'amélioration nette par rapport à la référence sur l'entraînement"
VERDICT_SANS_SIGNE = "Pas de signe net de surapprentissage"


def resumer_surapprentissage(
    tache: str,
    mesures: dict[str, pd.DataFrame],
    incertitudes: dict[str, float] | pd.Series,
    reference: str,
) -> pd.DataFrame:
    """Résume mesurer_surapprentissage : une ligne par modèle, la « référence » en premier.

    mesures : libellé -> tableau de mesurer_surapprentissage ; incertitudes : libellé -> erreur-type du critère de validation du
    modèle (incertitude_sur_les_soumissions). Colonnes : moyenne sur les répétitions du critère sur l'entraînement et sur la
    validation ; écart (positif quand le modèle fait mieux sur l'entraînement que sur la validation) ; marge : NB_ERREURS_TYPES_MARGE
    erreurs-types du critère de validation ; lecture.
    Lecture, règle fixée avant le calcul : VERDICT_SURAPPRENTISSAGE si l'écart dépasse la marge (l'entraînement fait nettement
    mieux que la validation) ; sinon VERDICT_SANS_AMELIORATION si, sur l'entraînement, le modèle ne fait pas mieux que la référence de plus
    que la marge ; sinon VERDICT_SANS_SIGNE. La référence reçoit VERDICT_REFERENCE. Cette fonction ne fait que lire les résultats : la décision
    d'écarter une configuration qui présente un signe de surapprentissage est prise dans le notebook.
    """
    _verifier_tache(tache)
    _, signe = METRIQUES_CHOIX[tache]
    libelles = [reference, *(libelle for libelle in mesures if libelle != reference)]
    moyennes = pd.DataFrame({libelle: mesures[libelle].mean() for libelle in libelles}).T
    resume = pd.DataFrame(
        {
            "apprentissage": moyennes["apprentissage"],
            "validation": moyennes["validation"],
            "ecart": signe * (moyennes["apprentissage"] - moyennes["validation"]),
            "marge": pd.Series({libelle: NB_ERREURS_TYPES_MARGE * incertitudes[libelle] for libelle in libelles}),
        }
    )
    resume.loc[reference, "marge"] = np.nan
    gain_sur_reference = signe * (resume["apprentissage"] - resume.loc[reference, "apprentissage"])
    resume["lecture"] = np.select(
        [resume["ecart"] > resume["marge"], gain_sur_reference <= resume["marge"]],
        [VERDICT_SURAPPRENTISSAGE, VERDICT_SANS_AMELIORATION],
        VERDICT_SANS_SIGNE,
    )
    resume.loc[reference, "lecture"] = VERDICT_REFERENCE
    return resume


# ----------------------------------------------------------------------------------------
# 5 bis. CONTRÔLE PAR CIBLE PERMUTÉE
# ----------------------------------------------------------------------------------------

def controler_cible_permutee(
    tache: str,
    modele: Any,
    reference: Any,
    apprentissage: pd.DataFrame,
    variables: list[str],
    nb_permutations: int = NB_PERMUTATIONS_CIBLE,
    graine: int = GRAINE_CIBLE_PERMUTEE,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Évalue un modèle et sa référence quand la cible est réattribuée au hasard : un contrôle de la procédure d'évaluation.

    À chaque permutation, la note de satisfaction globale et le niveau de satisfaction des observations d'apprentissage sont
    réattribués ensemble au hasard : le lien entre les variables et la cible est détruit, sans modifier les variables ni la
    répartition des notes. Le modèle et la référence sont alors évalués par la validation croisée de predire_par_validation_croisee
    (nombre de plis et stratification de config.py, une seule répétition par permutation, plis stratifiés sur la note mélangée).
    Si l'évaluation de départ vient de l'information des variables, aucune permutation ne doit l'égaler ; un critère qui reste
    bon sur une cible mélangée révèle une fuite dans la procédure (préparation, sélection ou découpage) ou un hasard favorable.
    Ce contrôle ne détecte pas une variable qui serait elle-même une copie de la cible : cela relève du choix des variables.
    Renvoie un tableau d'une ligne par permutation (index « permutation ») avec le critère de choix du modèle et celui de la
    référence (colonnes « modele » et « reference ») : la MAE pour la note, l'exactitude équilibrée pour le niveau de satisfaction.
    """
    _verifier_tache(tache)
    nom, _ = METRIQUES_CHOIX[tache]
    colonnes_cibles = [COLONNE_CIBLE, COLONNE_SATISFACTION_ELEVEE]
    tirage = np.random.default_rng(graine)
    mesures = []

    for _ in range(nb_permutations):
        ordre = tirage.permutation(len(apprentissage))
        melangees = apprentissage.copy()
        melangees[colonnes_cibles] = apprentissage[colonnes_cibles].to_numpy()[ordre]
        criteres = {}
        for libelle, estimateur in (("modele", modele), ("reference", reference)):
            predictions = predire_par_validation_croisee(tache, estimateur, melangees, variables, nb_repetitions=1, n_jobs=n_jobs)
            criteres[libelle] = metriques_par_repetition(tache, melangees, predictions)[nom].iloc[0]
        mesures.append(criteres)

    return pd.DataFrame(mesures).rename_axis("permutation")


def resumer_cible_permutee(tache: str, critere_reel: float, mesures: pd.DataFrame) -> dict[str, float]:
    """Résume controler_cible_permutee : le critère réel du modèle comparé à celui des cibles mélangées.

    critere_reel : critère de choix du modèle sur la vraie cible (moyenne de la validation croisée répétée). Renvoie le nombre de
    permutations, la moyenne, le minimum et le maximum du critère du modèle sur cibles mélangées, la moyenne de celui de la
    référence, le nombre de permutations où le modèle fait au moins aussi bien que sur la vraie cible, et la probabilité empirique
    (1 + ce nombre) / (1 + le nombre de permutations) : le « 1 + » compte la vraie cible comme une permutation possible, de sorte
    que la probabilité n'est jamais nulle. Plus elle est petite, moins le critère réel s'explique par le hasard.
    """
    _verifier_tache(tache)
    _, signe = METRIQUES_CHOIX[tache]
    nb_permutations = len(mesures)
    au_moins_aussi_bon = int((signe * (mesures["modele"] - critere_reel) >= 0).sum())
    return {
        "nb_permutations": nb_permutations,
        "critere_reel": critere_reel,
        "moyenne_modele": mesures["modele"].mean(),
        "minimum_modele": mesures["modele"].min(),
        "maximum_modele": mesures["modele"].max(),
        "moyenne_reference": mesures["reference"].mean(),
        "nb_au_moins_aussi_bon": au_moins_aussi_bon,
        "probabilite_empirique": (1 + au_moins_aussi_bon) / (1 + nb_permutations),
    }


# ----------------------------------------------------------------------------------------
# 6. ENREGISTREMENT DES MODÈLES RETENUS
# ----------------------------------------------------------------------------------------

BIBLIOTHEQUES_ENREGISTREES = ("scikit-learn", "mord", "pandas", "numpy", "joblib")


def enregistrer_modele(
    fichier: Path,
    tache: str,
    nom_modele: str,
    scenario: str,
    encodage: str,
    variables: list[str],
    modele_ajuste: Any,
    metriques_test: dict[str, float],
) -> None:
    """Enregistre un modèle ajusté (joblib) avec ce qu'il faut pour le recharger, l'utiliser et savoir d'où il vient.

    Le fichier contient un dictionnaire : l'objectif de prédiction, le nom du modèle, le scénario et l'encodage, les variables d'entrée
    dans l'ordre où le modèle les attend, les hyperparamètres (valeurs de config.py), le modèle ajusté (la préparation des variables
    puis le modèle : une seule étape de prédiction à partir des variables brutes), les métriques sur le jeu de test et les versions de
    Python et des bibliothèques (un modèle se recharge avec les mêmes versions). Le dossier du fichier est créé s'il manque.
    """
    _verifier_tache(tache)
    contenu = {
        "objectif": tache,
        "nom_modele": nom_modele,
        "scenario": scenario,
        "encodage": encodage,
        "variables": list(variables),
        "hyperparametres": {
            "penalite": PENALITE,
            "profondeur": PROFONDEUR_FORET,
            "nb_arbres": NB_ARBRES,
            "graine": GRAINE_MODELISATION,
        },
        "metriques_test": dict(metriques_test),
        "versions": {
            "python": platform.python_version(),
            **{bibliotheque: importlib.metadata.version(bibliotheque) for bibliotheque in BIBLIOTHEQUES_ENREGISTREES},
        },
        "modele": modele_ajuste,
    }
    fichier.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(contenu, fichier)
    logger.info("Modèle « %s » enregistré dans %s", nom_modele, fichier)


def charger_modele(fichier: Path) -> dict[str, Any]:
    """Recharge un fichier de enregistrer_modele : le dictionnaire enregistré (clés : voir enregistrer_modele)."""
    if not fichier.exists():
        raise FileNotFoundError(f"Modèle introuvable : {fichier}. Il est enregistré par le notebook 06 (modélisation).")
    logger.info("Modèle rechargé depuis %s", fichier)
    return joblib.load(fichier)

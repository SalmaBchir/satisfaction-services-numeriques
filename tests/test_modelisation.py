"""
test_modelisation.py : vérifie le fonctionnement de sources/modelisation.py.

Les contrôles sur des cas construits fonctionnent partout : les résultats attendus sont calculés à la main.
Ceux sur le CSV réel ne sont lancés que si donnees/raw/soumissions_brutes.csv est présent (il n'est pas dans Git).
Le texte des commentaires n'est jamais utilisé.
"""

import io
import platform
import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

import joblib
import mord
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from sources.collecte import (  # noqa: E402
    charger_soumissions_brutes,
    convertir_dates,
    renommer_colonnes_dataframe,
)
from sources.config import (  # noqa: E402
    COLONNE_CIBLE,
    COLONNE_SATISFACTION_ELEVEE,
    ECHELLE_MAX,
    ECHELLE_MIN,
    FICHIER_SOUMISSIONS_BRUTES,
    GRAINE_MODELISATION,
    NB_ARBRES,
    NB_PLIS_REGLAGE,
    NB_PLIS_VALIDATION,
    NB_REPETITIONS_VALIDATION,
    ORDRE_ORDINAL,
    PENALITE,
    PROFONDEUR_FORET,
    SEUIL_SATISFACTION,
)
from sources.modelisation import (  # noqa: E402
    CIBLES,
    CRITERES_CHOIX,
    TACHE_BINAIRE,
    TACHE_NOTE,
    VERDICT_MEILLEURE,
    VERDICT_MOINS_BONNE,
    VERDICT_NON_CONCLUANT,
    LIGNE_MACRO,
    VERDICT_REFERENCE,
    VERDICT_RETENUE,
    VERDICT_SANS_AMELIORATION,
    VERDICT_SANS_SIGNE,
    VERDICT_SURAPPRENTISSAGE,
    NoteEntiere,
    ajuster_et_evaluer_sur_test,
    calculer_metriques,
    charger_modele,
    choisir_configuration,
    comparer_alternatives,
    comparer_configurations,
    construire_modeles,
    controler_cible_permutee,
    decouper_en_plis,
    enregistrer_modele,
    incertitude_du_gain,
    incertitude_sur_les_soumissions,
    matrice_de_confusion_moyenne,
    mesurer_surapprentissage,
    metriques_par_classe,
    metriques_par_repetition,
    niveau_deduit,
    predire_par_validation_croisee,
    resultats_par_soumission,
    resumer_alternatives,
    resumer_cible_permutee,
    resumer_surapprentissage,
    resumer_test,
    scores_par_valeur,
)
from sources.nettoyage import nettoyer_soumissions  # noqa: E402
from sources.preparation_ml import (  # noqa: E402
    construire_donnees,
    construire_preparation,
    separer_apprentissage_test,
    variables_des_scenarios,
)
from test_collecte import exiger_erreur  # noqa: E402
from test_preparation_ml import cent_soumissions  # noqa: E402

NOMS_MODELES = {
    TACHE_NOTE: ["Référence", "Ridge", "LogisticAT", "Forêt peu profonde"],
    TACHE_BINAIRE: ["Référence", "Régression logistique pondérée", "Forêt peu profonde pondérée"],
}


# ----------------------------------------------------------------------------------------
# OUTILS DE FABRICATION DES JEUX DE TEST
# ----------------------------------------------------------------------------------------

class Enregistreur(ClassifierMixin, BaseEstimator):
    """Modèle de test : prédit toujours 1 et note les observations qu'il voit à l'entraînement et à la prédiction."""

    journal = []

    def fit(self, X, y):
        Enregistreur.journal.append(("entrainement", tuple(X.index)))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        Enregistreur.journal.append(("prediction", tuple(X.index)))
        return np.ones(len(X), dtype=int)


class Controleur(ClassifierMixin, BaseEstimator):
    """Modèle de test, placé après la préparation : prédit toujours 1 et note les valeurs préparées de age."""

    journal = []

    def __init__(self, parametre=0):
        self.parametre = parametre

    def fit(self, X, y):
        Controleur.journal.append(("entrainement", X["age"].min(), X["age"].max()))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        Controleur.journal.append(("prediction", X["age"].min(), X["age"].max()))
        return np.ones(len(X), dtype=int)


def cent_donnees():
    """100 observations préparées (10, 10, 20, 30 et 30 pour les notes 1 à 5) et les variables du scénario A."""
    return construire_donnees(cent_soumissions()), variables_des_scenarios()["A"]


def plis_enregistres(journal, nombre_repetitions, nb_plis=NB_PLIS_VALIDATION):
    """Regroupe le journal d'un Enregistreur : pour chaque répétition, la liste des observations prédites à chaque pli."""
    predictions = [soumissions for action, soumissions in journal if action == "prediction"]
    return [predictions[i * nb_plis:(i + 1) * nb_plis] for i in range(nombre_repetitions)]


# ----------------------------------------------------------------------------------------
# 1. MODÈLES
# ----------------------------------------------------------------------------------------

def test_note_entiere():
    """La prédiction d'un modèle de régression est arrondie (0,5 vers le haut) puis bornée entre 1 et 5."""
    entrees = pd.DataFrame({"x": [0, 1, 2]})

    for constante, attendue in ((-3.0, 1), (0.4, 1), (1.49, 1), (2.5, 3), (3.5, 4), (4.5, 5), (4.51, 5), (7.0, 5)):
        modele = NoteEntiere(DummyRegressor(strategy="constant", constant=constante)).fit(entrees, [1, 2, 3])
        predictions = modele.predict(entrees)
        assert predictions.tolist() == [attendue] * 3, f"Prédiction {constante} -> {predictions.tolist()} (attendu {attendue})."
        assert predictions.dtype.kind == "i", "Les notes prédites sont des entiers."

    assert (ECHELLE_MIN, ECHELLE_MAX) == (1, 5), "Les bornes de l'échelle sont celles de la note de 1 à 5."

    print("OK : prédictions d'un modèle de régression arrondies (0,5 vers le haut) puis bornées entre 1 et 5.")


def test_metriques():
    """MAE, RMSE, exactitudes, précision, rappel et F1 de « faible à modérée », calculés à la main."""
    # Erreurs absolues 0, 1, 0, 1 et 3 : MAE = 5 / 5, RMSE = racine de (0 + 1 + 0 + 1 + 9) / 5.
    note = calculer_metriques(TACHE_NOTE, [1, 2, 3, 4, 5], [1, 3, 3, 5, 2])
    assert list(note) == ["mae", "rmse"], f"Métriques de la note : {list(note)}."
    assert abs(note["mae"] - 1.0) < 1e-12 and abs(note["rmse"] - np.sqrt(2.2)) < 1e-12, f"MAE et RMSE : {note}."

    # Classe 0 (faible à modérée) : 1 bien trouvée, 1 trouvée à tort, 1 manquée.
    reelles, predites = [1, 1, 1, 0, 0], [1, 1, 0, 0, 1]
    binaire = calculer_metriques(TACHE_BINAIRE, reelles, predites)
    assert list(binaire) == ["exactitude_equilibree", "exactitude", "precision", "rappel", "f1"], f"Métriques : {list(binaire)}."
    attendues = {
        "exactitude_equilibree": (2 / 3 + 1 / 2) / 2,
        "exactitude": 3 / 5,
        "precision": 1 / 2,
        "rappel": 1 / 2,
        "f1": 1 / 2,
    }
    for nom, valeur in attendues.items():
        assert abs(binaire[nom] - valeur) < 1e-12, f"{nom} : {binaire[nom]} (attendu {valeur})."

    # Toujours « élevée » : exactitude 73 %, exactitude équilibrée 0,5, précision et rappel de 0 (sans avertissement).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reference = calculer_metriques(TACHE_BINAIRE, [1] * 73 + [0] * 27, [1] * 100)
    assert reference == {"exactitude_equilibree": 0.5, "exactitude": 0.73, "precision": 0.0, "rappel": 0.0, "f1": 0.0}, reference

    exiger_erreur(lambda: calculer_metriques("autre", [1], [1]), ValueError, "Tâche inconnue", "Tâche inconnue")

    print("OK : MAE, RMSE, exactitudes, précision, rappel et F1 de « faible à modérée » (calculés à la main, référence sans avertissement).")


def test_modeles():
    """Les modèles de chaque tâche : valeurs fixes de config.py, réglage par liste de valeurs, préparation devant eux."""
    variables = variables_des_scenarios()["B"]

    assert CIBLES == {TACHE_NOTE: COLONNE_CIBLE, TACHE_BINAIRE: COLONNE_SATISFACTION_ELEVEE}, "Cible de chaque tâche."
    assert CRITERES_CHOIX == {TACHE_NOTE: "neg_mean_absolute_error", TACHE_BINAIRE: "balanced_accuracy"}, "Critère de chaque tâche."

    for tache, noms in NOMS_MODELES.items():
        modeles = construire_modeles(tache, variables, "ordinal")
        assert list(modeles) == noms, f"Modèles de la tâche {tache} : {list(modeles)}."

        for nom, modele in modeles.items():
            if nom == "Référence":
                assert not isinstance(modele, (GridSearchCV, Pipeline)), "La référence n'a ni préparation ni réglage."
                continue
            assert isinstance(modele, Pipeline) and list(modele.named_steps) == ["preparation", "modele"], f"{nom} : préparation puis modèle."
            assert not hasattr(modele["preparation"], "transformers_"), f"{nom} : préparation non ajustée."

    # Valeurs fixes de config.py.
    note = construire_modeles(TACHE_NOTE, variables, "ordinal")
    binaire = construire_modeles(TACHE_BINAIRE, variables, "one_hot")
    assert note["Ridge"]["modele"].regresseur.alpha == PENALITE, "Ridge : pénalité fixe."
    assert note["LogisticAT"]["modele"].alpha == PENALITE, "LogisticAT : pénalité fixe."
    assert binaire["Régression logistique pondérée"]["modele"].C == PENALITE, "Logistique : C fixe."
    assert note["Forêt peu profonde"]["modele"].regresseur.max_depth == PROFONDEUR_FORET, "Forêt : profondeur fixe."
    assert binaire["Forêt peu profonde pondérée"]["modele"].max_depth == PROFONDEUR_FORET, "Forêt : profondeur fixe."
    assert isinstance(note["LogisticAT"]["modele"], mord.LogisticAT), "LogisticAT vient de mord."

    for modele in (note["Forêt peu profonde"]["modele"].regresseur, binaire["Forêt peu profonde pondérée"]["modele"]):
        assert (modele.n_estimators, modele.random_state) == (NB_ARBRES, GRAINE_MODELISATION), "Forêt : arbres et graine."
    for nom in ("Régression logistique pondérée", "Forêt peu profonde pondérée"):
        assert binaire[nom]["modele"].class_weight == "balanced", f"{nom} : poids recalculés à chaque ajustement."

    # Une liste de valeurs fait régler le modèle par GridSearchCV : critère fixé à l'avance, préparation refaite à chaque ajustement.
    for tache, noms in NOMS_MODELES.items():
        reglables = construire_modeles(tache, variables, "ordinal", penalite=[0.1, 1], profondeur=[2, None])
        for nom, modele in reglables.items():
            if nom == "Référence":
                continue
            assert isinstance(modele, GridSearchCV) and not hasattr(modele, "best_params_"), f"{nom} : réglage non ajusté."
            assert modele.scoring == CRITERES_CHOIX[tache], f"{nom} : critère de choix {modele.scoring}."
            assert modele.error_score == "raise", f"{nom} : une erreur d'ajustement doit arrêter le calcul."
            assert isinstance(modele.cv, StratifiedKFold), f"{nom} : plis du réglage stratifiés."
            assert (modele.cv.n_splits, modele.cv.shuffle, modele.cv.random_state) == (NB_PLIS_REGLAGE, True, GRAINE_MODELISATION), nom
            assert list(modele.estimator.named_steps) == ["preparation", "modele"], f"{nom} : préparation puis modèle."
            assert not hasattr(modele.estimator["preparation"], "transformers_"), f"{nom} : préparation non ajustée."
    reglables_note = construire_modeles(TACHE_NOTE, variables, "ordinal", penalite=[0.1, 1], profondeur=[2, None])
    reglables_binaire = construire_modeles(TACHE_BINAIRE, variables, "ordinal", penalite=[0.1, 1], profondeur=[2, None])
    assert reglables_note["Ridge"].param_grid == {"modele__regresseur__alpha": [0.1, 1]}, "Ridge : grille de la pénalité."
    assert reglables_note["LogisticAT"].param_grid == {"modele__alpha": [0.1, 1]}, "LogisticAT : grille de la pénalité."
    assert reglables_note["Forêt peu profonde"].param_grid == {"modele__regresseur__max_depth": [2, None]}, "Forêt : profondeurs."
    assert reglables_binaire["Régression logistique pondérée"].param_grid == {"modele__C": [0.1, 1]}, "Logistique : grille de C."
    assert reglables_binaire["Forêt peu profonde pondérée"].param_grid == {"modele__max_depth": [2, None]}, "Forêt : profondeurs."

    # L'encodage choisi est celui de la préparation.
    ordinal = construire_modeles(TACHE_NOTE, variables, "ordinal")["Ridge"]["preparation"]
    one_hot = construire_modeles(TACHE_NOTE, variables, "one_hot")["Ridge"]["preparation"]
    assert [nom for nom, _, _ in ordinal.transformers] == [nom for nom, _, _ in one_hot.transformers], "Mêmes variables."
    assert str(ordinal.transformers) != str(one_hot.transformers), "Les deux encodages diffèrent."

    # Les références : médiane arrondie (3,5 -> 4) pour la note, classe majoritaire pour la satisfaction élevée.
    entrees = pd.DataFrame({"x": [0, 1, 2, 3]})
    reference_note = note["Référence"].fit(entrees, [3, 3, 4, 4])
    assert reference_note.predict(entrees).tolist() == [4] * 4, "Référence de la note : médiane."
    reference_binaire = binaire["Référence"].fit(entrees, [1, 1, 1, 0])
    assert reference_binaire.predict(entrees).tolist() == [1] * 4, "Référence binaire : classe majoritaire."

    # Refus : tâche inconnue, encodage inconnu et variable interdite (la préparation les refuse).
    exiger_erreur(lambda: construire_modeles("autre", variables, "ordinal"), ValueError, "Tâche inconnue", "Tâche inconnue")
    exiger_erreur(lambda: construire_modeles(TACHE_NOTE, variables, "autre"), ValueError, "Encodage inconnu", "Encodage inconnu")
    exiger_erreur(
        lambda: construire_modeles(TACHE_NOTE, [*variables, COLONNE_CIBLE], "ordinal"), ValueError, "ne peuvent pas entrer", "Cible"
    )

    print("OK : modèles de chaque tâche (références, valeurs fixes, réglage par liste de valeurs, critère de choix, poids des classes, préparation devant le modèle).")


# ----------------------------------------------------------------------------------------
# 2. VALIDATION CROISÉE
# ----------------------------------------------------------------------------------------

def test_plis():
    """Plis stratifiés sur la note, une prédiction par observation et par répétition, mêmes plis pour les deux tâches."""
    donnees, variables = cent_donnees()
    plis_par_tache = {}
    # 100 soumissions de 10, 10, 20, 30 et 30 pour les notes 1 à 5 : chaque pli stratifié en reprend la même part.
    assert all(effectif % NB_PLIS_VALIDATION == 0 for effectif in (10, 10, 20, 30, 30)), "NB_PLIS_VALIDATION doit diviser 10 pour ce test."
    repartition_par_pli = [effectif // NB_PLIS_VALIDATION for effectif in (10, 10, 20, 30, 30)]

    for tache in (TACHE_NOTE, TACHE_BINAIRE):
        Enregistreur.journal = []
        predictions = predire_par_validation_croisee(tache, Enregistreur(), donnees, variables, nb_repetitions=3)

        assert predictions.shape == (3, 100) and predictions.columns.equals(donnees.index), "Une ligne par répétition."
        assert (predictions.to_numpy() == 1).all(), "Les prédictions du modèle sont renvoyées."

        plis = plis_enregistres(Enregistreur.journal, 3)
        plis_par_tache[tache] = plis
        for repetition in plis:
            vus = [soumission for pli in repetition for soumission in pli]
            assert sorted(vus) == sorted(donnees.index), "Chaque observation est prédite une fois par répétition."
            for pli in repetition:
                notes = donnees.loc[list(pli), COLONNE_CIBLE]
                assert notes.value_counts().sort_index().tolist() == repartition_par_pli, "Plis stratifiés sur la note de 1 à 5."

        entrainements = [soumissions for action, soumissions in Enregistreur.journal if action == "entrainement"]
        assert all(len(soumissions) == 100 - 100 // NB_PLIS_VALIDATION for soumissions in entrainements), "Taille de l'entraînement de chaque pli."

    assert plis_par_tache[TACHE_NOTE] == plis_par_tache[TACHE_BINAIRE], "Mêmes plis pour les deux tâches."
    assert plis_par_tache[TACHE_NOTE][0] != plis_par_tache[TACHE_NOTE][1], "Les plis changent à chaque répétition."

    Enregistreur.journal = []
    predire_par_validation_croisee(TACHE_NOTE, Enregistreur(), donnees, variables, nb_repetitions=3)
    assert plis_enregistres(Enregistreur.journal, 3) == plis_par_tache[TACHE_NOTE], "Plis reproductibles."

    exiger_erreur(
        lambda: predire_par_validation_croisee("autre", Enregistreur(), donnees, variables), ValueError, "Tâche inconnue", "Tâche"
    )

    print("OK : validation croisée (plis stratifiés sur la note, une prédiction par observation, mêmes plis pour tous, reproductibles).")


def test_alternatives():
    """Les réglages de config.py peuvent être remplacés par paramètres, pour comparer des alternatives (notebook 06)."""
    donnees, variables = cent_donnees()

    # Modèles : valeurs fixes, ou listes de valeurs réglées sur 5 plis, et nombre d'arbres remplacés ; config.py donne les valeurs par défaut.
    fixes = {tache: construire_modeles(tache, variables, "ordinal", penalite=0.5, profondeur=None, nb_arbres=7) for tache in NOMS_MODELES}
    assert fixes[TACHE_NOTE]["Ridge"]["modele"].regresseur.alpha == 0.5, "Ridge : pénalité 0,5."
    assert fixes[TACHE_NOTE]["LogisticAT"]["modele"].alpha == 0.5, "LogisticAT : pénalité 0,5."
    assert fixes[TACHE_BINAIRE]["Régression logistique pondérée"]["modele"].C == 0.5, "Logistique : C = 0,5."
    assert fixes[TACHE_NOTE]["Forêt peu profonde"]["modele"].regresseur.max_depth is None, "Forêt : sans limite."
    assert fixes[TACHE_BINAIRE]["Forêt peu profonde pondérée"]["modele"].max_depth is None, "Forêt : sans limite."
    assert fixes[TACHE_NOTE]["Forêt peu profonde"]["modele"].regresseur.n_estimators == 7, "Forêt : 7 arbres."
    assert fixes[TACHE_BINAIRE]["Forêt peu profonde pondérée"]["modele"].n_estimators == 7, "Forêt : 7 arbres."

    reglables = construire_modeles(TACHE_NOTE, variables, "ordinal", penalite=[0.5, 1], nb_plis_reglage=5)
    assert reglables["Ridge"].cv.n_splits == 5 and reglables["Ridge"].param_grid == {"modele__regresseur__alpha": [0.5, 1]}, "Ridge réglé."
    assert isinstance(reglables["Forêt peu profonde"], Pipeline), "La profondeur reste fixe quand seule la pénalité est réglée."

    # Validation croisée : 10 plis non stratifiés, soit exactement les plis de KFold avec la graine de la répétition.
    Enregistreur.journal = []
    predictions = predire_par_validation_croisee(
        TACHE_NOTE, Enregistreur(), donnees, variables, nb_plis=10, nb_repetitions=2, stratifie=False
    )
    assert predictions.shape == (2, 100), "Deux répétitions."
    plis = plis_enregistres(Enregistreur.journal, 2, nb_plis=10)
    compositions = set()
    for repetition, plis_repetition in enumerate(plis):
        attendus = KFold(10, shuffle=True, random_state=GRAINE_MODELISATION + repetition).split(donnees)
        for pli, (_, validation) in zip(plis_repetition, attendus):
            assert list(pli) == list(donnees.index[validation]), "Plis non stratifiés : ceux de KFold."
            compositions.add(tuple(donnees.loc[list(pli), COLONNE_CIBLE].value_counts().sort_index().tolist()))
    assert compositions != {(1, 1, 2, 3, 3)}, "Sans stratification, la répartition des notes varie d'un pli à l'autre."

    # 10 plis stratifiés : chaque pli reprend la répartition des notes (1, 1, 2, 3, 3 pour 10 soumissions).
    Enregistreur.journal = []
    predire_par_validation_croisee(TACHE_NOTE, Enregistreur(), donnees, variables, nb_plis=10, nb_repetitions=1)
    for pli in plis_enregistres(Enregistreur.journal, 1, nb_plis=10)[0]:
        assert donnees.loc[list(pli), COLONNE_CIBLE].value_counts().sort_index().tolist() == [1, 1, 2, 3, 3], "10 plis stratifiés."
    attendus = StratifiedKFold(10, shuffle=True, random_state=GRAINE_MODELISATION).split(donnees, donnees[COLONNE_CIBLE])
    assert [list(pli) for pli in plis_enregistres(Enregistreur.journal, 1, nb_plis=10)[0]] == [
        list(donnees.index[validation]) for _, validation in attendus
    ], "Plis stratifiés : ceux de StratifiedKFold."

    print("OK : alternatives (plis de réglage, grilles, arbres, nombre de plis et de répétitions, plis non stratifiés).")


@pytest.mark.slow
def test_comparaison_alternatives():
    """comparer_alternatives mesure chaque alternative comme le ferait un appel direct ; resumer_alternatives compte à la main."""
    donnees, variables = cent_donnees()
    alternatives = {
        "retenue": {"nb_repetitions": 2},
        "5 plis": {"nb_plis": 5, "nb_repetitions": 2},
        "réglée, non stratifiée": {"penalite": [1, 10], "stratifie": False, "nb_repetitions": 2},
    }
    metriques, durees, incertitudes, predictions_alternatives = comparer_alternatives(
        TACHE_NOTE, "Ridge", alternatives, donnees, variables, "ordinal"
    )

    assert list(metriques.index.names) == ["alternative", "repetition"], "Index."
    assert list(metriques.index.get_level_values("alternative").unique()) == list(alternatives), "Alternatives dans l'ordre donné."
    assert metriques.shape == (6, 2) and list(metriques.columns) == ["mae", "rmse"], "Deux répétitions, MAE et RMSE."
    assert list(durees.index) == list(alternatives) and (durees > 0).all(), "Une durée par alternative."
    assert list(incertitudes.index) == list(alternatives) and (incertitudes > 0).all(), "Une incertitude par alternative."
    assert list(predictions_alternatives) == list(alternatives), "Les prédictions de chaque alternative, dans l'ordre donné."
    assert all(p.shape == (2, 100) for p in predictions_alternatives.values()), "Une prédiction par répétition et par observation."

    attendu = {
        "retenue": ({}, {"nb_repetitions": 2}),
        "5 plis": ({}, {"nb_plis": 5, "nb_repetitions": 2}),
        "réglée, non stratifiée": ({"penalite": [1, 10]}, {"stratifie": False, "nb_repetitions": 2}),
    }
    for libelle, (reglages_modele, reglages_validation) in attendu.items():
        modele = construire_modeles(TACHE_NOTE, variables, "ordinal", **reglages_modele)["Ridge"]
        predictions = predire_par_validation_croisee(TACHE_NOTE, modele, donnees, variables, **reglages_validation)
        direct = metriques_par_repetition(TACHE_NOTE, donnees, predictions)
        assert np.allclose(metriques.loc[libelle].to_numpy(), direct.to_numpy(), atol=1e-12), f"{libelle} : mêmes résultats qu'en direct."
        assert np.isclose(incertitudes[libelle], incertitude_sur_les_soumissions(TACHE_NOTE, donnees, predictions)), f"{libelle} : incertitude."
        assert predictions_alternatives[libelle].equals(predictions), f"{libelle} : mêmes prédictions qu'en direct."
    assert not np.allclose(metriques.loc["retenue"], metriques.loc["5 plis"]), "Les réglages sont bien pris en compte."

    exiger_erreur(
        lambda: comparer_alternatives(TACHE_NOTE, "Ridge", {"x": {"nb_plis_externes": 5}}, donnees, variables, "ordinal"),
        ValueError, "Réglage inconnu", "Réglage inconnu",
    )

    # Résumé : 20 soumissions (4 par note, de 1 à 5), une seule répétition ; chaque alternative est une ligne de prédictions.
    # Gain, marge (2 erreurs-types des gains soumission par soumission) et verdict sont recalculés à la main.
    cible = np.array([1, 2, 3, 4, 5] * 4)
    petit = pd.DataFrame({COLONNE_CIBLE: cible, COLONNE_SATISFACTION_ELEVEE: (cible >= 4).astype(int)})
    durees = pd.Series({"A": 10.0, "B": 20.0, "C": 30.0})

    def en_tableau(valeurs):
        return pd.DataFrame([valeurs], columns=petit.index)

    def mesurer(tache, listes):
        predictions = {libelle: en_tableau(valeurs) for libelle, valeurs in listes.items()}
        metriques = pd.concat(
            {libelle: metriques_par_repetition(tache, petit, p) for libelle, p in predictions.items()}, names=["alternative", "repetition"]
        )
        return metriques, predictions

    # Note : A prédit toujours 3, B prédit juste, C est A avec une seule soumission changée (1 prédite 2 au lieu de 3).
    trois = np.full(20, 3)
    presque_trois = trois.copy()
    presque_trois[0] = 2
    metriques, predictions = mesurer(TACHE_NOTE, {"A": trois, "B": cible, "C": presque_trois})
    resume = resumer_alternatives(TACHE_NOTE, petit, metriques, durees, predictions, "A")

    gains = np.abs(cible - 3) - np.abs(cible - cible)           # erreur de A moins erreur de B, soumission par soumission
    assert np.isclose(resume.loc["B", "gain"], gains.mean()), "B : gain = baisse de la MAE (1,2)."
    assert np.isclose(resume.loc["B", "marge"], 2 * gains.std(ddof=1) / np.sqrt(20)), "B : marge d'après les différences d'erreur."
    gains = np.abs(cible - 3) - np.abs(cible - presque_trois)
    assert np.isclose(resume.loc["C", "gain"], 0.05) and np.isclose(resume.loc["C", "marge"], 2 * gains.std(ddof=1) / np.sqrt(20)), "C : gain 0,05."
    assert np.isclose(resume.loc["C", "marge"], 0.1), "C : marge 0,1 (une observation sur 20 change)."
    assert np.allclose(resume.loc["A", ["moyenne", "duree"]].astype(float), [1.2, 10.0]) and np.isnan(resume.loc["A", "ecart_type"]), "Retenue : MAE 1,2."
    assert np.isnan(resume.loc["A", "marge"]) and resume.loc["A", "gain"] == 0, "La retenue n'a ni marge ni gain."
    assert resume["verdict"].tolist() == [VERDICT_RETENUE, VERDICT_MEILLEURE, VERDICT_NON_CONCLUANT], f"Verdicts : {resume['verdict'].tolist()}."
    assert resume.index.tolist() == ["A", "B", "C"], "La retenue est déjà en premier : l'ordre donné est conservé."
    inverse = resumer_alternatives(TACHE_NOTE, petit, metriques, durees, predictions, "B")
    assert inverse.index.tolist() == ["B", "A", "C"], "La retenue vient en premier, les autres alternatives gardent leur ordre."
    assert inverse["verdict"].tolist() == [VERDICT_RETENUE, VERDICT_MOINS_BONNE, VERDICT_MOINS_BONNE], "Par rapport à B : A et C font plus d'erreur."
    assert np.isclose(inverse.loc["B", "moyenne"], 0.0) and np.isclose(inverse.loc["A", "moyenne"], 1.2), "Les valeurs suivent leur libellé après le changement d'ordre."
    assert list(resume.columns) == ["moyenne", "ecart_type", "gain", "marge", "duree", "verdict"], "Colonnes."

    # Satisfaction élevée (8 soumissions de la classe 1, 12 de la classe 0) : A prédit toujours 1, B prédit juste, C est A avec
    # une seule soumission de la classe 0 corrigée. Exactitude équilibrée : gain = moyenne des gains de rappel des deux classes.
    classe = petit[COLONNE_SATISFACTION_ELEVEE].to_numpy()
    toujours_un = np.ones(20, dtype=int)
    un_corrige = toujours_un.copy()
    un_corrige[0] = 0
    metriques, predictions = mesurer(TACHE_BINAIRE, {"A": toujours_un, "B": classe, "C": un_corrige})
    resume = resumer_alternatives(TACHE_BINAIRE, petit, metriques, durees, predictions, "A")
    for libelle in ("B", "C"):
        differences = (predictions[libelle].iloc[0].to_numpy() == classe).astype(float) - (toujours_un == classe)
        gain = (differences[classe == 0].mean() + differences[classe == 1].mean()) / 2
        variance = sum(differences[classe == c].var(ddof=1) / (classe == c).sum() for c in (0, 1))
        assert np.isclose(resume.loc[libelle, "gain"], gain), f"{libelle} : gain de l'exactitude équilibrée."
        assert np.isclose(resume.loc[libelle, "marge"], 2 * np.sqrt(variance) / 2), f"{libelle} : marge par classe."
    assert np.isclose(resume.loc["B", "gain"], 0.5) and np.isclose(resume.loc["C", "gain"], 1 / 24), "Gains de 0,5 et de 1/24."
    assert resume["verdict"].tolist() == [VERDICT_RETENUE, VERDICT_MEILLEURE, VERDICT_NON_CONCLUANT], f"Verdicts binaires : {resume['verdict'].tolist()}."

    # Résultat de chaque soumission : erreur absolue moyenne pour la note, part de bonnes prédictions pour la satisfaction élevée.
    petit_cible = pd.DataFrame({COLONNE_CIBLE: [1, 2, 3], COLONNE_SATISFACTION_ELEVEE: [0, 1, 1]})
    deux = pd.DataFrame([[1, 2, 3], [2, 2, 1]])
    assert np.allclose(resultats_par_soumission(TACHE_NOTE, petit_cible, deux), [0.5, 0.0, 1.0]), "Erreur absolue moyenne par observation."
    assert np.allclose(resultats_par_soumission(TACHE_BINAIRE, petit_cible, pd.DataFrame([[0, 1, 0], [1, 1, 0]])), [0.5, 1.0, 0.0]), "Part de bonnes prédictions."

    print("OK : comparaison d'alternatives (mesures identiques à un appel direct, réglage inconnu refusé, résumé calculé à la main).")


def petit_jeu():
    """20 observations (4 par note, de 1 à 5) et la satisfaction élevée correspondante : cas calculés à la main."""
    cible = np.array([1, 2, 3, 4, 5] * 4)
    return pd.DataFrame({COLONNE_CIBLE: cible, COLONNE_SATISFACTION_ELEVEE: (cible >= 4).astype(int)})


@pytest.mark.slow
def test_comparaison_de_configurations():
    """comparer_configurations mesure chaque configuration comme un appel direct ; choisir_configuration applique la règle à la main."""
    donnees, variables = cent_donnees()
    # Les cent soumissions ont toutes la même zone et la même fréquence : on les fait varier pour que l'encodage compte.
    donnees = donnees.copy()
    for variable, pas in (("zone_residence", 1), ("frequence_utilisation", 2)):
        modalites = ORDRE_ORDINAL[variable]
        donnees[variable] = [modalites[(position // pas) % len(modalites)] for position in range(len(donnees))]
    configurations = {
        "Ridge, ordinal": ("Ridge", variables, "ordinal"),
        "Ridge, one-hot": ("Ridge", variables, "one_hot"),
        "Référence": ("Référence", variables, "ordinal"),
    }
    metriques, durees, incertitudes, predictions = comparer_configurations(TACHE_NOTE, configurations, donnees)

    assert list(metriques.index.names) == ["alternative", "repetition"], "Index."
    assert list(metriques.index.get_level_values("alternative").unique()) == list(configurations), "Configurations dans l'ordre donné."
    assert metriques.shape == (3 * NB_REPETITIONS_VALIDATION, 2), "Une ligne par configuration et par répétition."
    assert list(durees.index) == list(configurations) and list(incertitudes.index) == list(configurations), "Durées et incertitudes."
    assert all(p.shape == (NB_REPETITIONS_VALIDATION, 100) for p in predictions.values()), "Une prédiction par répétition et par observation."

    for libelle, (nom_modele, variables_modele, encodage) in configurations.items():
        modele = construire_modeles(TACHE_NOTE, variables_modele, encodage)[nom_modele]
        direct = predire_par_validation_croisee(TACHE_NOTE, modele, donnees, variables_modele)
        assert predictions[libelle].equals(direct), f"{libelle} : mêmes prédictions qu'en direct."
        assert np.allclose(metriques.loc[libelle], metriques_par_repetition(TACHE_NOTE, donnees, direct), atol=1e-12), f"{libelle} : métriques."
        assert np.isclose(incertitudes[libelle], incertitude_sur_les_soumissions(TACHE_NOTE, donnees, direct)), f"{libelle} : incertitude."
    assert not np.allclose(metriques.loc["Ridge, ordinal"], metriques.loc["Ridge, one-hot"]), "L'encodage est bien pris en compte."

    exiger_erreur(
        lambda: comparer_configurations(TACHE_NOTE, {"x": ("Forêt inconnue", variables, "ordinal")}, donnees),
        ValueError, "Modèle inconnu", "Modèle inconnu",
    )

    # Choix, sur 20 soumissions : A prédit toujours 3 (MAE 1,2), B prédit juste (MAE 0), C est A avec une soumission changée,
    # D prédit juste pour les notes 1 et 5 et 3 ailleurs (MAE 0,4). Le critère de chaque configuration est une MAE moyennée sur
    # les répétitions, une seule ici.
    petit = petit_jeu()
    cible = petit[COLONNE_CIBLE].to_numpy()
    trois = np.full(20, 3)
    presque_trois = trois.copy()
    presque_trois[0] = 2
    extremes = np.where(np.isin(cible, (1, 5)), cible, 3)
    durees = pd.Series({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0})
    listes = {"A": trois, "B": cible, "C": presque_trois, "D": extremes}
    predictions = {libelle: pd.DataFrame([valeurs], columns=petit.index) for libelle, valeurs in listes.items()}
    metriques = pd.concat(
        {libelle: metriques_par_repetition(TACHE_NOTE, petit, p) for libelle, p in predictions.items()}, names=["alternative", "repetition"]
    )

    # B et D sont meilleures que A, B a la plus petite MAE : B remplace A, puis les comparaisons sont refaites autour de B.
    retenue, resume = choisir_configuration(TACHE_NOTE, petit, metriques, durees, predictions, ["A", "C", "D", "B"])
    assert retenue == "B", f"B a la plus petite MAE des candidats meilleurs que A : {retenue}."
    assert resume.index[0] == "B" and resume.loc["B", "verdict"] == VERDICT_RETENUE, "Le résumé est calculé autour de la retenue."
    assert resume.loc[["A", "C", "D"], "verdict"].tolist() == [VERDICT_MOINS_BONNE] * 3, "Autour de B, les autres font plus d'erreur."
    assert np.isclose(resume.loc["B", "moyenne"], 0.0) and np.isclose(resume.loc["D", "gain"], -0.4), "Valeurs autour de B."

    # Un candidat dont l'écart avec le plus simple est non concluant ne le remplace pas. Une configuration qui n'est pas candidate
    # (la référence, un scénario de comparaison) n'est jamais choisie, même meilleure : B et D sont mesurées, leur verdict est donné.
    retenue, resume = choisir_configuration(TACHE_NOTE, petit, metriques, durees, predictions, ["A", "C"])
    assert retenue == "A" and resume.loc["C", "verdict"] == VERDICT_NON_CONCLUANT, "C ne se distingue pas de A : A reste."
    assert resume.loc["B", "verdict"] == VERDICT_MEILLEURE and resume.loc["D", "verdict"] == VERDICT_MEILLEURE, "Verdict des non-candidates."

    # Satisfaction élevée : A prédit toujours 1, B prédit juste ; B remplace A.
    classe = petit[COLONNE_SATISFACTION_ELEVEE].to_numpy()
    predictions = {"A": pd.DataFrame([np.ones(20, dtype=int)], columns=petit.index), "B": pd.DataFrame([classe], columns=petit.index)}
    metriques = pd.concat(
        {libelle: metriques_par_repetition(TACHE_BINAIRE, petit, p) for libelle, p in predictions.items()}, names=["alternative", "repetition"]
    )
    retenue, resume = choisir_configuration(TACHE_BINAIRE, petit, metriques, durees[["A", "B"]], predictions, ["A", "B"])
    assert retenue == "B" and np.isclose(resume.loc["A", "gain"], -0.5), "Exactitude équilibrée : 1 contre 0,5."
    exiger_erreur(
        lambda: choisir_configuration("autre", petit, metriques, durees, predictions, ["A"]), ValueError, "Tâche inconnue", "Tâche"
    )

    print("OK : configurations (mesures identiques à un appel direct, modèle inconnu refusé, choix calculé à la main, non-candidates jamais choisies).")


def test_matrice_de_confusion():
    """La matrice de confusion moyenne est la moyenne des matrices des répétitions, calculée à la main."""
    petit = pd.DataFrame({COLONNE_CIBLE: [1, 2, 3, 3, 4, 5], COLONNE_SATISFACTION_ELEVEE: [0, 0, 0, 0, 1, 1]})
    predictions = pd.DataFrame([[1, 2, 3, 4, 4, 5], [1, 3, 3, 3, 4, 4]])
    matrice = matrice_de_confusion_moyenne(TACHE_NOTE, petit, predictions)

    attendu = pd.DataFrame(0.0, index=range(1, 6), columns=range(1, 6))
    for reelle, predite, effectif in ((1, 1, 1), (2, 2, 0.5), (2, 3, 0.5), (3, 3, 1.5), (3, 4, 0.5), (4, 4, 1), (5, 5, 0.5), (5, 4, 0.5)):
        attendu.loc[reelle, predite] = effectif
    assert np.allclose(matrice.to_numpy(), attendu.to_numpy()), f"Matrice moyenne de la note :\n{matrice}"
    assert matrice.index.name == "réelle" and matrice.columns.name == "prédite", "Noms des axes."
    assert np.allclose(matrice.sum(axis=1), [1, 1, 2, 1, 1]), "Chaque ligne totalise l'effectif de sa note."

    # Classes jamais prédites : leur colonne existe, à zéro. Satisfaction élevée : classes 0 et 1.
    matrice = matrice_de_confusion_moyenne(TACHE_BINAIRE, petit, pd.DataFrame([[0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 1, 1]]))
    assert matrice.index.tolist() == [0, 1] and matrice.columns.tolist() == [0, 1], "Classes 0 et 1."
    assert np.allclose(matrice.to_numpy(), [[3.5, 0.5], [1.0, 1.0]]), f"Matrice moyenne du niveau :\n{matrice}"
    exiger_erreur(lambda: matrice_de_confusion_moyenne("autre", petit, predictions), ValueError, "Tâche inconnue", "Tâche")

    print("OK : matrice de confusion moyenne (moyenne des matrices des répétitions, classes jamais prédites à zéro).")


def test_niveau_deduit_et_metriques_par_classe():
    """Le niveau déduit applique le seuil à la note prédite ; les indicateurs par classe sont calculés à la main."""
    # Niveau déduit : 0 sous le seuil, 1 à partir du seuil, pour une série comme pour un tableau de répétitions.
    assert SEUIL_SATISFACTION == 4, "Le contrôle suppose un seuil de 4."
    assert niveau_deduit(pd.Series([1, 2, 3, 4, 5])).tolist() == [0, 0, 0, 1, 1], "Seuil de la note prédite."
    deux_repetitions = niveau_deduit(pd.DataFrame([[1, 4, 5], [3, 3, 4]]))
    assert deux_repetitions.to_numpy().tolist() == [[0, 1, 1], [0, 0, 1]], "Tableau de répétitions."
    assert deux_repetitions.shape == (2, 3) and deux_repetitions.dtypes.eq("int64").all(), "Même forme, en entiers."

    # Notes : 6 soumissions, 2 répétitions. Précision, rappel et F1 de chaque note, moyennés sur les répétitions.
    reelles = pd.Series([1, 2, 3, 3, 4, 5])
    predictions = pd.DataFrame([[1, 2, 3, 4, 4, 5], [1, 3, 3, 3, 4, 4]])
    tableau = metriques_par_classe(list(range(1, 6)), reelles, predictions)
    assert tableau.index.tolist() == [1, 2, 3, 4, 5, LIGNE_MACRO], "Une ligne par note, puis la moyenne macro."
    assert tableau.columns.tolist() == ["effectif", "precision", "rappel", "f1"], "Colonnes."
    # Répétition 1 : note 3 précision 1, rappel 1/2, F1 2/3 ; note 4 précision 1/2, rappel 1, F1 2/3 ; les autres notes : 1, 1, 1.
    # Répétition 2 : notes 2 et 5 jamais prédites (précision 0 par convention) ; note 3 précision 2/3, rappel 1, F1 4/5 ; note 4 : 1/2, 1, 2/3.
    attendu = pd.DataFrame(
        {
            "effectif": [1, 1, 2, 1, 1, np.nan],
            "precision": [1, 1 / 2, (1 + 2 / 3) / 2, 1 / 2, 1 / 2, (1 + 1 / 2 + (1 + 2 / 3) / 2 + 1 / 2 + 1 / 2) / 5],
            "rappel": [1, 1 / 2, 3 / 4, 1, 1 / 2, (1 + 1 / 2 + 3 / 4 + 1 + 1 / 2) / 5],
            "f1": [1, 1 / 2, (2 / 3 + 4 / 5) / 2, 2 / 3, 1 / 2, (1 + 1 / 2 + (2 / 3 + 4 / 5) / 2 + 2 / 3 + 1 / 2) / 5],
        },
        index=tableau.index,
    )
    assert np.allclose(tableau.to_numpy(dtype=float), attendu.to_numpy(dtype=float), equal_nan=True), f"Indicateurs par note :\n{tableau}"

    # Une seule répétition (jeu de test) : mêmes indicateurs que ceux de scikit-learn, et le rappel macro est l'exactitude équilibrée.
    niveau_reel = niveau_deduit(reelles)
    niveau_predit = niveau_deduit(predictions.iloc[[1]])
    tableau = metriques_par_classe([0, 1], niveau_reel, niveau_predit)
    assert tableau.index.tolist() == [0, 1, LIGNE_MACRO] and tableau["effectif"].iloc[:2].tolist() == [4, 2], "Classes 0 et 1."
    # Niveau réel [0, 0, 0, 0, 1, 1], déduit [0, 0, 0, 0, 1, 1] : prédiction exacte.
    assert np.allclose(tableau.loc[[0, 1, LIGNE_MACRO], ["precision", "rappel", "f1"]], 1.0), "Prédiction exacte."
    niveau_predit = niveau_deduit(predictions.iloc[[0]].replace({5: 3}))  # [1, 2, 3, 4, 4, 3] -> [0, 0, 0, 1, 1, 0]
    tableau = metriques_par_classe([0, 1], niveau_reel, niveau_predit)
    # Classe 0 : 4 réelles, 4 prédites dont 3 justes ; classe 1 : 2 réelles, 2 prédites, 1 juste.
    assert np.allclose(tableau.loc[0, ["precision", "rappel"]], [3 / 4, 3 / 4]) and np.allclose(tableau.loc[1, ["precision", "rappel"]], [1 / 2, 1 / 2]), "Deux classes."
    assert np.isclose(tableau.loc[LIGNE_MACRO, "rappel"], 5 / 8), "Rappel macro."
    exactitude_equilibree = calculer_metriques(TACHE_BINAIRE, niveau_reel, niveau_predit.iloc[0])["exactitude_equilibree"]
    assert np.isclose(tableau.loc[LIGNE_MACRO, "rappel"], exactitude_equilibree), "Le rappel macro est l'exactitude équilibrée."

    # Une classe jamais prédite : précision de 0, pas d'erreur.
    tableau = metriques_par_classe([0, 1], niveau_reel, pd.DataFrame([[0] * 6]))
    assert tableau.loc[1, ["precision", "rappel", "f1"]].tolist() == [0, 0, 0], "Classe jamais prédite."
    assert np.isclose(tableau.loc[0, "precision"], 4 / 6) and tableau.loc[0, "rappel"] == 1, "Classe toujours prédite."

    print("OK : niveau déduit de la note prédite et indicateurs par classe (moyenne des répétitions, moyenne macro).")


@pytest.mark.slow
def test_surapprentissage():
    """La mesure sur l'entraînement et sur la validation suit les mêmes plis ; le résumé et sa lecture sont calculés à la main."""
    donnees, variables = cent_donnees()

    # Un modèle de test voit, à chaque pli, l'entraînement (ajustement, puis prédiction) et le pli de validation, jamais l'inverse.
    Enregistreur.journal = []
    mesurer_surapprentissage(TACHE_BINAIRE, Enregistreur(), donnees, variables, nb_plis=5, nb_repetitions=2)
    plis = [pli for repetition in range(2) for pli in decouper_en_plis(donnees, 5, repetition)]
    assert [action for action, _ in Enregistreur.journal] == ["entrainement", "prediction", "prediction"] * 10, "Trois appels par pli."
    for (entrainement, validation), (ajuste, predit_entrainement, predit_validation) in zip(plis, zip(*[iter(Enregistreur.journal)] * 3)):
        assert ajuste[1] == predit_entrainement[1] == tuple(donnees.index[entrainement]), "Ajusté, puis prédit sur l'entraînement."
        assert predit_validation[1] == tuple(donnees.index[validation]), "Pli de validation prédit à part."
        assert not set(donnees.index[validation]) & set(ajuste[1]), "Aucune observation de validation à l'entraînement."

    # Mesure à la main avec la référence de la note (médiane arrondie des notes d'entraînement du pli).
    modele = construire_modeles(TACHE_NOTE, variables, "ordinal")["Référence"]
    mesures = mesurer_surapprentissage(TACHE_NOTE, modele, donnees, variables, nb_plis=5, nb_repetitions=2)
    assert list(mesures.columns) == ["apprentissage", "validation"] and mesures.index.tolist() == [0, 1], "Tableau d'une ligne par répétition."
    cible = donnees[COLONNE_CIBLE].to_numpy()
    for repetition in range(2):
        erreurs_entrainement, erreurs_validation = [], []
        for entrainement, validation in decouper_en_plis(donnees, 5, repetition):
            mediane = int(np.clip(np.floor(np.median(cible[entrainement]) + 0.5), 1, 5))
            erreurs_entrainement += list(np.abs(cible[entrainement] - mediane))
            erreurs_validation += list(np.abs(cible[validation] - mediane))
        assert np.isclose(mesures.loc[repetition, "apprentissage"], np.mean(erreurs_entrainement)), "MAE sur l'entraînement."
        assert np.isclose(mesures.loc[repetition, "validation"], np.mean(erreurs_validation)), "MAE de validation."
        assert len(erreurs_entrainement) == 4 * 100 and len(erreurs_validation) == 100, "Cumul des plis : 4 x 80 et 100 observations."

    # La validation est le critère de la validation croisée habituelle, pour les deux objectifs.
    for tache, nom_modele, nom_critere in (
        (TACHE_NOTE, "Ridge", "mae"),
        (TACHE_BINAIRE, "Forêt peu profonde pondérée", "exactitude_equilibree"),
    ):
        modele = construire_modeles(tache, variables, "ordinal")[nom_modele]
        mesures = mesurer_surapprentissage(tache, modele, donnees, variables, nb_plis=5, nb_repetitions=2)
        predictions = predire_par_validation_croisee(tache, modele, donnees, variables, nb_plis=5, nb_repetitions=2)
        habituel = metriques_par_repetition(tache, donnees, predictions)[nom_critere]
        assert np.allclose(mesures["validation"], habituel, atol=1e-12), f"{tache} : critère de validation identique."
        assert (mesures["apprentissage"] > 0).all(), f"{tache} : critère sur l'entraînement."
        en_parallele = mesurer_surapprentissage(tache, modele, donnees, variables, nb_plis=5, nb_repetitions=2, n_jobs=2)
        assert np.allclose(mesures, en_parallele, atol=1e-12), f"{tache} : mêmes résultats en parallèle."

    exiger_erreur(
        lambda: mesurer_surapprentissage("autre", modele, donnees, variables), ValueError, "Tâche inconnue", "Tâche"
    )

    # Lecture, calculée à la main. Note (une MAE plus petite est meilleure) : marge de 2 x 0,05 = 0,1 pour les trois modèles.
    def deux_repetitions(apprentissage, validation):
        return pd.DataFrame({"apprentissage": apprentissage, "validation": validation}).rename_axis("repetition")

    mesures = {
        "Référence": deux_repetitions([1.1, 1.3], [1.2, 1.2]),                 # moyennes 1,2 et 1,2
        "surajusté": deux_repetitions([0.4, 0.6], [0.88, 0.92]),               # entraînement 0,5, validation 0,9 : écart 0,4
        "correct": deux_repetitions([0.86, 0.9], [0.88, 0.9]),                 # entraînement 0,88, validation 0,89 : écart 0,01
        "faible": deux_repetitions([1.19, 1.19], [1.2, 1.2]),                  # entraînement 1,19 : 0,01 mieux que la référence
    }
    resume = resumer_surapprentissage(TACHE_NOTE, mesures, {nom: 0.05 for nom in mesures}, "Référence")
    assert resume.index.tolist() == ["Référence", "surajusté", "correct", "faible"], "Référence en premier."
    assert list(resume.columns) == ["apprentissage", "validation", "ecart", "marge", "lecture"], "Colonnes."
    assert np.allclose(resume.loc["surajusté", ["apprentissage", "validation", "ecart", "marge"]].astype(float), [0.5, 0.9, 0.4, 0.1]), "Valeurs."
    assert np.isclose(resume.loc["correct", "ecart"], 0.01) and np.isnan(resume.loc["Référence", "marge"]), "Écart et marge."
    assert resume["lecture"].tolist() == [VERDICT_REFERENCE, VERDICT_SURAPPRENTISSAGE, VERDICT_SANS_SIGNE, VERDICT_SANS_AMELIORATION], resume["lecture"].tolist()

    # Satisfaction élevée (une exactitude équilibrée plus grande est meilleure) : le signe de l'écart change.
    mesures = {
        "Référence": deux_repetitions([0.5, 0.5], [0.5, 0.5]),
        "surajusté": deux_repetitions([0.95, 0.85], [0.6, 0.6]),               # entraînement 0,9, validation 0,6 : écart 0,3
        "correct": deux_repetitions([0.7, 0.7], [0.68, 0.68]),                 # entraînement 0,7, validation 0,68 : écart 0,02
    }
    resume = resumer_surapprentissage(TACHE_BINAIRE, mesures, {nom: 0.05 for nom in mesures}, "Référence")
    assert np.isclose(resume.loc["surajusté", "ecart"], 0.3) and np.isclose(resume.loc["correct", "ecart"], 0.02), "Écarts."
    assert resume["lecture"].tolist() == [VERDICT_REFERENCE, VERDICT_SURAPPRENTISSAGE, VERDICT_SANS_SIGNE], resume["lecture"].tolist()
    exiger_erreur(
        lambda: resumer_surapprentissage("autre", mesures, {}, "Référence"), ValueError, "Tâche inconnue", "Tâche"
    )

    print("OK : surapprentissage (mêmes plis, entraînement jamais vu en validation, critères calculés à la main, lecture fixée à l'avance).")


def test_resume_sur_le_test():
    """Le résumé sur le jeu de test compare le modèle retenu et sa référence observation par observation, calculé à la main."""
    petit = petit_jeu()
    cible = petit[COLONNE_CIBLE].to_numpy()
    classe = petit[COLONNE_SATISFACTION_ELEVEE].to_numpy()

    # Note : le modèle retenu prédit juste, la référence prédit toujours 3 (erreurs 2, 1, 0, 1, 2 ; MAE 1,2).
    predictions = {"Référence": pd.Series(np.full(20, 3), index=petit.index), "Modèle": pd.Series(cible, index=petit.index)}
    resume = resumer_test(TACHE_NOTE, petit, predictions, "Modèle")
    assert resume.index.tolist() == ["Modèle", "Référence"], "Le modèle retenu vient en premier."
    assert list(resume.columns) == ["moyenne", "gain", "marge", "verdict", "erreur_type"], list(resume.columns)
    assert np.allclose(resume["moyenne"], [0.0, 1.2]) and np.isclose(resume.loc["Référence", "gain"], -1.2), "MAE et gain."
    erreurs = np.abs(cible - 3)
    assert np.isclose(resume.loc["Référence", "marge"], 2 * erreurs.std(ddof=1) / np.sqrt(20)), "Marge : 2 erreurs-types des différences."
    assert np.isclose(resume.loc["Référence", "erreur_type"], erreurs.std(ddof=1) / np.sqrt(20)), "Erreur-type de la MAE."
    assert np.isclose(resume.loc["Modèle", "erreur_type"], 0.0) and np.isnan(resume.loc["Modèle", "marge"]), "Modèle sans erreur, sans marge."
    assert resume["verdict"].tolist() == [VERDICT_RETENUE, VERDICT_MOINS_BONNE], "Amélioration établie : la référence fait moins bien."
    assert np.isclose(resume.loc["Référence", "moyenne"], calculer_metriques(TACHE_NOTE, cible, np.full(20, 3))["mae"]), "Même MAE que calculer_metriques."

    # Une amélioration qui ne dépasse pas la marge n'est pas établie : verdict « non concluant ».
    proche = np.where(np.arange(20) < 1, 2, cible)                              # la référence est ce modèle, une soumission changée
    resume = resumer_test(
        TACHE_NOTE, petit, {"Référence": pd.Series(proche, index=petit.index), "Modèle": pd.Series(cible, index=petit.index)}, "Modèle"
    )
    assert resume.loc["Référence", "verdict"] == VERDICT_NON_CONCLUANT, "Une observation sur 20 : écart non concluant."

    # Satisfaction élevée : le modèle prédit juste, la référence prédit toujours 1 (exactitude équilibrée 1 contre 0,5).
    predictions = {"Référence": pd.Series(np.ones(20, dtype=int), index=petit.index), "Modèle": pd.Series(classe, index=petit.index)}
    resume = resumer_test(TACHE_BINAIRE, petit, predictions, "Modèle")
    assert np.allclose(resume["moyenne"], [1.0, 0.5]) and np.isclose(resume.loc["Référence", "gain"], -0.5), "Exactitude équilibrée."
    assert resume["verdict"].tolist() == [VERDICT_RETENUE, VERDICT_MOINS_BONNE], "Amélioration établie."
    exiger_erreur(lambda: resumer_test("autre", petit, predictions, "Modèle"), ValueError, "Tâche inconnue", "Tâche")

    print("OK : résumé sur le test (modèle et référence sur les mêmes observations, gain, marge et erreur-type calculés à la main).")


def test_enregistrement_du_modele():
    """Le modèle enregistré se recharge avec sa préparation, ses variables dans l'ordre, ses réglages, ses métriques et ses versions."""
    donnees, variables = cent_donnees()
    apprentissage, test = separer_apprentissage_test(donnees)
    modele = construire_modeles(TACHE_NOTE, variables, "ordinal")["Ridge"]
    ajuste, metriques = ajuster_et_evaluer_sur_test(TACHE_NOTE, modele, apprentissage, test, variables)

    with tempfile.TemporaryDirectory() as dossier:
        fichier = Path(dossier) / "sous_dossier" / "modele.joblib"
        enregistrer_modele(fichier, TACHE_NOTE, "Ridge", "A", "ordinal", variables, ajuste, metriques)
        assert fichier.exists(), "Le dossier manquant est créé."
        contenu = charger_modele(fichier)

        exiger_erreur(lambda: charger_modele(Path(dossier) / "absent.joblib"), FileNotFoundError, "notebook 06", "Fichier absent")
        exiger_erreur(
            lambda: enregistrer_modele(fichier, "autre", "Ridge", "A", "ordinal", variables, ajuste, metriques), ValueError, "Tâche inconnue", "Tâche"
        )

    assert list(contenu) == [
        "objectif", "nom_modele", "scenario", "encodage", "variables", "hyperparametres", "metriques_test", "versions", "modele"
    ], list(contenu)
    assert contenu["objectif"] == TACHE_NOTE and contenu["nom_modele"] == "Ridge", "Objectif et modèle."
    assert contenu["scenario"] == "A" and contenu["encodage"] == "ordinal", "Scénario et encodage."
    assert contenu["variables"] == list(variables), "Variables d'entrée, dans l'ordre."
    assert contenu["hyperparametres"] == {
        "penalite": PENALITE, "profondeur": PROFONDEUR_FORET, "nb_arbres": NB_ARBRES, "graine": GRAINE_MODELISATION
    }, "Hyperparamètres de config.py."
    assert contenu["metriques_test"] == metriques, "Métriques sur le test."
    assert contenu["versions"]["python"] == platform.python_version(), "Version de Python."
    assert list(contenu["versions"])[1:] == ["scikit-learn", "mord", "pandas", "numpy", "joblib"], "Bibliothèques."
    assert all(version and version[0].isdigit() for version in contenu["versions"].values()), "Versions lisibles."
    assert contenu["modele"].predict(test[variables]).tolist() == ajuste.predict(test[variables]).tolist(), "Mêmes prédictions."
    assert not hasattr(modele["preparation"], "transformers_") and hasattr(contenu["modele"]["preparation"], "transformers_"), "Préparation ajustée."

    print("OK : enregistrement (dossier créé, contenu complet, modèle rechargé avec sa préparation et mêmes prédictions, fichier absent signalé).")


def test_justification_des_reglages():
    """Plis communs, incertitude due aux observations, scores par valeur et mesure sans imbrication, contrôlés sur des cas simples."""
    donnees, variables = cent_donnees()

    # Plis : ceux de StratifiedKFold (ou KFold) avec la graine de la répétition, en positions.
    plis = decouper_en_plis(donnees, 5, 3)
    attendus = StratifiedKFold(5, shuffle=True, random_state=GRAINE_MODELISATION + 3).split(donnees, donnees[COLONNE_CIBLE])
    assert all(np.array_equal(v, a[1]) and np.array_equal(e, a[0]) for (e, v), a in zip(plis, attendus)), "Plis stratifiés."
    assert len(plis) == 5 and sorted(np.concatenate([v for _, v in plis])) == list(range(100)), "Chaque observation valide une fois."
    plis_simples = decouper_en_plis(donnees, 5, 3, stratifie=False)
    assert all(np.array_equal(v, a[1]) for (_, v), a in zip(plis_simples, KFold(5, shuffle=True, random_state=GRAINE_MODELISATION + 3).split(donnees))), "KFold."

    # Incertitude : note, d'après l'écart-type des erreurs absolues ; satisfaction élevée, d'après les deux rappels (calculs à la main).
    petit = pd.DataFrame({COLONNE_CIBLE: [1, 2, 3, 4, 5, 5], COLONNE_SATISFACTION_ELEVEE: [0, 0, 0, 1, 1, 1]})
    predictions = pd.DataFrame([[1, 2, 3, 4, 5, 5], [2, 2, 1, 4, 5, 3]])
    attendu = np.mean([0.0, np.std([1, 0, 2, 0, 0, 2], ddof=1) / np.sqrt(6)])
    assert np.isclose(incertitude_sur_les_soumissions(TACHE_NOTE, petit, predictions), attendu), "Incertitude de la MAE."
    predictions = pd.DataFrame([[0, 0, 1, 1, 1, 0]])
    attendu = np.sqrt(2 * (2 / 3) * (1 / 3) / 3) / 2
    assert np.isclose(incertitude_sur_les_soumissions(TACHE_BINAIRE, petit, predictions), attendu), "Incertitude de l'exactitude équilibrée."

    # Incertitude d'un gain : note, écart-type des gains divisé par la racine de l'effectif ; satisfaction élevée, moitié de la racine
    # de la somme, sur les deux classes, de la variance des gains divisée par l'effectif de la classe (calculs à la main).
    gains = pd.Series([1.0, 0.0, -1.0, 2.0, 0.0, 0.0])               # moyenne 1/3 ; somme des carrés des écarts 48/9
    assert np.isclose(incertitude_du_gain(TACHE_NOTE, petit, gains), np.sqrt(48 / 9 / 5) / np.sqrt(6)), "Incertitude du gain de la MAE."
    gains = pd.Series([1.0, 0.0, -1.0, 0.0, 0.0, 1.0])               # classe 0 : 1, 0, -1 (variance 1) ; classe 1 : 0, 0, 1 (variance 1/3)
    attendu = np.sqrt(1 / 3 + (1 / 3) / 3) / 2
    assert np.isclose(incertitude_du_gain(TACHE_BINAIRE, petit, gains), attendu), "Incertitude du gain de l'exactitude équilibrée."

    # Scores par valeur : ceux du réglage, dans l'ordre de la grille ; MAE positive, exactitude équilibrée entre 0 et 1.
    scores = scores_par_valeur(TACHE_NOTE, "Ridge", donnees, variables, "ordinal", penalite=[0.1, 1, 10])
    direct = construire_modeles(TACHE_NOTE, variables, "ordinal", penalite=[0.1, 1, 10])["Ridge"]
    direct.fit(donnees[variables], donnees[COLONNE_CIBLE])
    assert scores.index.tolist() == [0.1, 1, 10] and scores.name == "mae", "Valeurs de la grille."
    assert np.allclose(scores, -direct.cv_results_["mean_test_score"]) and (scores > 0).all(), "Scores du réglage (MAE)."
    scores = scores_par_valeur(TACHE_BINAIRE, "Forêt peu profonde pondérée", donnees, variables, "ordinal", profondeur=[2, None])
    assert scores.index.tolist() == [2, None] and scores.between(0, 1).all(), "Profondeurs, dont « sans limite »."

    print("OK : justification des réglages (plis communs, incertitude d'un critère et d'un gain, scores par valeur).")


@pytest.mark.slow
def test_preparation_par_pli():
    """La préparation est ajustée de nouveau, sur les seules observations d'entraînement, à chaque pli (et à chaque réglage)."""
    donnees, variables = cent_donnees()
    # Un âge de 99 ans, seul au-dessus de 59 : il fixe le maximum du Min-Max quand cette soumission est apprise.
    donnees.loc[donnees.index[0], "age"] = 99.0

    # Même structure que les modèles réels, avec un modèle de test à la place de la régression logistique : à valeur fixe, puis réglé.
    fixe = construire_modeles(TACHE_BINAIRE, variables, "ordinal")["Régression logistique pondérée"].set_params(modele=Controleur())
    regle = construire_modeles(TACHE_BINAIRE, variables, "ordinal", penalite=[0.1, 1])["Régression logistique pondérée"]
    regle.set_params(estimator__modele=Controleur(), param_grid={"modele__parametre": [0, 1]})

    for modele, ajustements_par_pli in ((fixe, 1), (regle, 2 * NB_PLIS_REGLAGE + 1)):
        Controleur.journal = []
        predire_par_validation_croisee(TACHE_BINAIRE, modele, donnees, variables, nb_repetitions=1)

        entrainements = [(minimum, maximum) for action, minimum, maximum in Controleur.journal if action == "entrainement"]
        predictions = [maximum for action, _, maximum in Controleur.journal if action == "prediction"]

        assert len(entrainements) == NB_PLIS_VALIDATION * ajustements_par_pli, f"{len(entrainements)} ajustements par répétition."
        for minimum, maximum in entrainements:
            assert abs(minimum) < 1e-12 and abs(maximum - 1) < 1e-12, (
                f"L'âge préparé doit aller de 0 à 1 sur les observations d'entraînement (appris sur elles seules) : {minimum}, {maximum}."
            )
        assert max(predictions) > 1 + 1e-9, "Le Min-Max appris à l'entraînement ne borne pas les observations de validation (99 ans)."

    print("OK : préparation ajustée de nouveau à chaque pli (et à chaque réglage), sur les seules observations d'entraînement.")


def test_reglage_sur_entrainement_seul():
    """GridSearchCV ne reçoit, à chaque pli externe, que les observations d'entraînement de ce pli ; la préparation en fait autant."""
    donnees, variables = cent_donnees()
    nb_plis = 5
    reglage_vu, preparation_vue = [], []
    ajuster_reglage = GridSearchCV.fit
    ajuster_preparation = ColumnTransformer.fit_transform

    def espionner_reglage(self, X, y=None, **parametres):
        reglage_vu.append(set(X.index))
        return ajuster_reglage(self, X, y, **parametres)

    def espionner_preparation(self, X, y=None, **parametres):
        preparation_vue.append(set(X.index))
        return ajuster_preparation(self, X, y, **parametres)

    modele = construire_modeles(TACHE_BINAIRE, variables, "ordinal", penalite=[0.5, 1])["Régression logistique pondérée"]
    assert isinstance(modele.estimator, Pipeline) and modele.estimator.steps[0][0] == "preparation", "La préparation est dans le pipeline réglé."
    with mock.patch.object(GridSearchCV, "fit", espionner_reglage), mock.patch.object(ColumnTransformer, "fit_transform", espionner_preparation):
        predire_par_validation_croisee(TACHE_BINAIRE, modele, donnees, variables, nb_plis=nb_plis, nb_repetitions=1)

    ajustements = 2 * NB_PLIS_REGLAGE + 1                  # 2 valeurs x plis internes, puis le réajustement sur tout l'entraînement
    assert len(reglage_vu) == nb_plis and len(preparation_vue) == nb_plis * ajustements, "Un réglage par pli externe, 7 préparations chacun."
    for numero, (entrainement, validation) in enumerate(decouper_en_plis(donnees, nb_plis, 0)):
        entrainees, validees = set(donnees.index[entrainement]), set(donnees.index[validation])
        assert reglage_vu[numero] == entrainees, f"Pli {numero} : le réglage ne voit que les observations d'entraînement."
        preparations = preparation_vue[numero * ajustements:(numero + 1) * ajustements]
        assert all(vues <= entrainees and not vues & validees for vues in preparations), f"Pli {numero} : préparation sans observation de validation."
        assert preparations[-1] == entrainees and all(len(vues) < len(entrainees) for vues in preparations[:-1]), (
            f"Pli {numero} : plis internes plus petits que l'entraînement, puis réajustement sur tout l'entraînement."
        )

    print("OK : réglage par GridSearchCV et préparation ajustés sur les seules observations d'entraînement de chaque pli externe.")


def test_parallelisme_sans_imbrication():
    """Seule la validation croisée est parallélisée (n_jobs) : ni GridSearchCV, ni les forêts, ni les modèles ne le sont."""
    donnees, variables = cent_donnees()
    for tache in NOMS_MODELES:
        modeles = construire_modeles(tache, variables, "ordinal", penalite=[0.5, 1], profondeur=[2, 3])
        for nom, modele in modeles.items():
            parametres = {cle: valeur for cle, valeur in modele.get_params(deep=True).items() if cle.split("__")[-1] == "n_jobs"}
            assert all(valeur is None for valeur in parametres.values()), f"{nom} : n_jobs interne {parametres}."
            if "Forêt" in nom:
                assert len(parametres) >= 2, f"{nom} : GridSearchCV et la forêt ont un paramètre n_jobs, laissé à None."

    # Les processeurs ne sont donnés qu'à cross_val_predict, qui répartit les plis : mêmes résultats qu'en série.
    modele = construire_modeles(TACHE_BINAIRE, variables, "ordinal")["Régression logistique pondérée"]
    en_serie = predire_par_validation_croisee(TACHE_BINAIRE, modele, donnees, variables, nb_plis=5, nb_repetitions=1)
    en_parallele = predire_par_validation_croisee(TACHE_BINAIRE, modele, donnees, variables, nb_plis=5, nb_repetitions=1, n_jobs=2)
    assert en_serie.equals(en_parallele), "Le parallélisme des plis ne change pas les résultats."

    print("OK : parallélisme limité aux plis de la validation croisée (aucun n_jobs imbriqué, mêmes résultats qu'en série).")


def test_avertissement_mord():
    """Seul l'avertissement « Unknown solver options: disp » de mord est masqué ; les autres options inconnues restent signalées."""
    donnees, variables = cent_donnees()
    with warnings.catch_warnings(record=True) as enregistres:
        warnings.warn("Unknown solver options: disp", OptimizeWarning)
        warnings.warn("Unknown solver options: maxiter_inconnue", OptimizeWarning)
        warnings.warn("Unknown solver options: disp", UserWarning)
        construire_modeles(TACHE_NOTE, variables, "ordinal")["LogisticAT"].fit(donnees[variables], donnees[COLONNE_CIBLE])
    messages = [(avertissement.category.__name__, str(avertissement.message)) for avertissement in enregistres]
    assert messages == [
        ("OptimizeWarning", "Unknown solver options: maxiter_inconnue"),
        ("UserWarning", "Unknown solver options: disp"),
    ], f"Avertissements restants : {messages}."

    # L'option disp (affichage de la progression, verbose=0 par défaut dans mord) ne change aucun résultat de LogisticAT.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 4))
    y = np.clip(np.round(3 + X[:, 0] + rng.normal(size=120)), 1, 5).astype(int)
    avec = mord.LogisticAT(alpha=1).fit(X, y)
    optimiser = mord.threshold_based.optimize.minimize

    def sans_disp(*arguments, **options_nommees):
        options_nommees["options"] = {cle: valeur for cle, valeur in options_nommees["options"].items() if cle != "disp"}
        return optimiser(*arguments, **options_nommees)

    with mock.patch.object(mord.threshold_based.optimize, "minimize", sans_disp):
        sans = mord.LogisticAT(alpha=1).fit(X, y)
    assert mord.LogisticAT().verbose == 0, "verbose vaut 0 par défaut : disp n'affiche rien."
    assert np.array_equal(avec.coef_, sans.coef_) and np.array_equal(avec.theta_, sans.theta_), "Mêmes coefficients et seuils sans disp."

    print("OK : seul l'avertissement « Unknown solver options: disp » est masqué ; l'option disp est sans effet sur LogisticAT.")


# ----------------------------------------------------------------------------------------
# 3. ÉVALUATION SUR LE JEU DE TEST
# ----------------------------------------------------------------------------------------

def test_evaluation_sur_test():
    """Le modèle est ajusté sur l'apprentissage seul, mesuré sur le test, et enregistrable avec sa préparation."""
    donnees, variables = cent_donnees()
    apprentissage, test = separer_apprentissage_test(donnees)

    # Un modèle de test voit l'apprentissage à l'entraînement et le test à la prédiction, rien d'autre.
    Enregistreur.journal = []
    modele = Enregistreur()
    ajuste, metriques = ajuster_et_evaluer_sur_test(TACHE_BINAIRE, modele, apprentissage, test, variables)
    assert [action for action, _ in Enregistreur.journal] == ["entrainement", "prediction"], "Un ajustement, une prédiction."
    assert Enregistreur.journal[0][1] == tuple(apprentissage.index), "Ajusté sur tout le jeu d'apprentissage."
    assert Enregistreur.journal[1][1] == tuple(test.index), "Mesuré sur le jeu de test."
    assert not hasattr(modele, "classes_") and hasattr(ajuste, "classes_"), "Le modèle reçu n'est pas modifié : une copie est ajustée."
    assert metriques == calculer_metriques(TACHE_BINAIRE, test[COLONNE_SATISFACTION_ELEVEE], np.ones(len(test))), metriques
    part_elevee = test[COLONNE_SATISFACTION_ELEVEE].mean()
    assert abs(metriques["exactitude"] - part_elevee) < 1e-12 and metriques["exactitude_equilibree"] == 0.5, "Toujours « élevée »."

    # Un vrai modèle, à valeur fixe puis réglé : il s'ajuste sur une copie et s'enregistre avec sa préparation ; le réglage choisit
    # une valeur de sa grille.
    fixe = construire_modeles(TACHE_NOTE, variables, "ordinal")["LogisticAT"]
    ajuste, _ = ajuster_et_evaluer_sur_test(TACHE_NOTE, fixe, apprentissage, test, variables)
    assert not hasattr(fixe["preparation"], "transformers_") and hasattr(ajuste["preparation"], "transformers_"), "Copie ajustée."

    note = construire_modeles(TACHE_NOTE, variables, "ordinal", penalite=[0.1, 1, 10])["LogisticAT"]
    ajuste, metriques = ajuster_et_evaluer_sur_test(TACHE_NOTE, note, apprentissage, test, variables)
    assert not hasattr(note, "best_params_") and ajuste.best_params_["modele__alpha"] in [0.1, 1, 10], "Réglage sur la grille."
    assert list(metriques) == ["mae", "rmse"] and 0 <= metriques["mae"] <= 4, f"Métriques de la note : {metriques}."

    tampon = io.BytesIO()
    joblib.dump(ajuste, tampon)
    tampon.seek(0)
    relu = joblib.load(tampon)
    assert relu.predict(test[variables]).tolist() == ajuste.predict(test[variables]).tolist(), "Modèle enregistrable avec sa préparation."
    assert set(relu.predict(test[variables])) <= set(range(ECHELLE_MIN, ECHELLE_MAX + 1)), "Notes prédites entre 1 et 5."

    exiger_erreur(
        lambda: ajuster_et_evaluer_sur_test("autre", note, apprentissage, test, variables), ValueError, "Tâche inconnue", "Tâche"
    )

    print("OK : évaluation sur le test (ajusté sur l'apprentissage seul, copie du modèle, réglage sur la grille, enregistrement joblib).")


# ----------------------------------------------------------------------------------------
# 4. CSV RÉEL
# ----------------------------------------------------------------------------------------

def test_cible_permutee():
    """Le contrôle mélange les cibles ensemble, sans toucher aux variables ; le résumé et la probabilité sont calculés à la main."""
    donnees, variables = cent_donnees()
    avant = donnees.copy()
    modeles = construire_modeles(TACHE_NOTE, variables, "ordinal")
    vues = []
    reel = predire_par_validation_croisee

    def espion(tache, estimateur, apprentissage, variables_utilisees, **options):
        vues.append(apprentissage.copy())
        return reel(tache, estimateur, apprentissage, variables_utilisees, **options)

    # Deux appels par permutation (le modèle, puis la référence), sur les mêmes cibles mélangées.
    with mock.patch("sources.modelisation.predire_par_validation_croisee", side_effect=espion):
        mesures = controler_cible_permutee(TACHE_NOTE, modeles["Ridge"], modeles["Référence"], donnees, variables, nb_permutations=4, graine=7)
    assert len(vues) == 8 and all(vue.equals(vues[2 * i]) for i, vue in enumerate(vues[1::2])), "Modèle et référence : mêmes cibles mélangées."
    assert donnees.equals(avant), "Le jeu d'apprentissage n'est jamais modifié."
    melanges = vues[::2]
    for vue in melanges:
        assert vue[variables].equals(donnees[variables]), "Les variables ne sont pas touchées."
        assert sorted(vue[COLONNE_CIBLE]) == sorted(donnees[COLONNE_CIBLE]), "La répartition des notes est conservée."
        assert (vue[COLONNE_SATISFACTION_ELEVEE] == (vue[COLONNE_CIBLE] >= SEUIL_SATISFACTION).astype(int)).all(), "Note et niveau restent liés."
        assert (vue[COLONNE_CIBLE] != donnees[COLONNE_CIBLE]).sum() > 40, "La cible est bien réattribuée au hasard."
    assert len({tuple(vue[COLONNE_CIBLE]) for vue in melanges}) == 4, "Quatre permutations différentes."
    assert list(mesures.columns) == ["modele", "reference"] and mesures.index.tolist() == [0, 1, 2, 3] and mesures.index.name == "permutation", "Tableau."

    # Valeurs calculées à la main pour la référence (médiane arrondie des notes d'entraînement de chaque pli) sur la première permutation.
    cible = melanges[0][COLONNE_CIBLE].to_numpy()
    erreurs = []
    for entrainement, validation in decouper_en_plis(melanges[0], NB_PLIS_VALIDATION, 0):
        mediane = int(np.clip(np.floor(np.median(cible[entrainement]) + 0.5), 1, 5))
        erreurs += list(np.abs(cible[validation] - mediane))
    assert np.isclose(mesures.loc[0, "reference"], np.mean(erreurs)) and len(erreurs) == 100, "MAE de la référence sur cible mélangée."

    # Même graine : mêmes résultats ; autre graine : autres mélanges ; en parallèle : mêmes résultats.
    memes = controler_cible_permutee(TACHE_NOTE, modeles["Ridge"], modeles["Référence"], donnees, variables, nb_permutations=4, graine=7, n_jobs=2)
    assert np.allclose(mesures, memes, atol=1e-12), "Mêmes résultats avec la même graine, en série ou en parallèle."
    autres = controler_cible_permutee(TACHE_NOTE, modeles["Ridge"], modeles["Référence"], donnees, variables, nb_permutations=4, graine=8)
    assert not np.allclose(mesures["modele"], autres["modele"]), "Une autre graine donne d'autres mélanges."

    # Satisfaction élevée : le critère est l'exactitude équilibrée, comprise entre 0 et 1.
    binaires = construire_modeles(TACHE_BINAIRE, variables, "ordinal")
    mesures_binaires = controler_cible_permutee(TACHE_BINAIRE, binaires["Régression logistique pondérée"], binaires["Référence"], donnees, variables, nb_permutations=2)
    assert mesures_binaires["modele"].between(0, 1).all() and np.allclose(mesures_binaires["reference"], 0.5), "Exactitude équilibrée de la référence : 0,5."
    exiger_erreur(
        lambda: controler_cible_permutee("autre", modeles["Ridge"], modeles["Référence"], donnees, variables, nb_permutations=1),
        ValueError, "Tâche inconnue", "Tâche",
    )

    # Résumé, calculé à la main. Note : une MAE plus petite est meilleure ; 0,8 réel ; deux permutations au moins aussi bonnes (0,7 et 0,8).
    permutees = pd.DataFrame({"modele": [0.9, 1.0, 0.7, 0.8], "reference": [1.0, 1.0, 1.0, 1.0]}).rename_axis("permutation")
    resume = resumer_cible_permutee(TACHE_NOTE, 0.8, permutees)
    assert resume["nb_permutations"] == 4 and resume["nb_au_moins_aussi_bon"] == 2, resume
    assert np.isclose(resume["probabilite_empirique"], 3 / 5) and np.isclose(resume["moyenne_modele"], 0.85), resume
    assert (resume["minimum_modele"], resume["maximum_modele"], resume["moyenne_reference"]) == (0.7, 1.0, 1.0), resume
    # Satisfaction élevée : une exactitude équilibrée plus grande est meilleure ; 0,65 réel ; une permutation au moins aussi bonne (0,7).
    permutees = pd.DataFrame({"modele": [0.5, 0.6, 0.7], "reference": [0.5, 0.5, 0.5]})
    resume = resumer_cible_permutee(TACHE_BINAIRE, 0.65, permutees)
    assert resume["nb_au_moins_aussi_bon"] == 1 and np.isclose(resume["probabilite_empirique"], 2 / 4), resume
    # Aucune permutation aussi bonne : la probabilité vaut 1 / (1 + 100), jamais zéro.
    cent = pd.DataFrame({"modele": [1.0] * 100, "reference": [1.0] * 100})
    assert np.isclose(resumer_cible_permutee(TACHE_NOTE, 0.5, cent)["probabilite_empirique"], 1 / 101), "Minimum : 1 / 101."
    exiger_erreur(lambda: resumer_cible_permutee("autre", 0.5, cent), ValueError, "Tâche inconnue", "Tâche")

    print("OK : cible permutée (mélange conjoint note et niveau, variables intactes, résultats reproductibles, résumé calculé à la main).")


# Totaux attendus pour l'export connu (501 soumissions avant nettoyage) : notes d'apprentissage de 1 à 5.
TOTAUX_ATTENDUS = {501: {"notes_apprentissage": [16, 21, 57, 113, 143]}}


def test_csv_reel():
    """Contrôles sur le CSV réel : références calculées à la main, modèles ajustés, convergence de LogisticAT."""
    if not FICHIER_SOUMISSIONS_BRUTES.exists():
        pytest.skip(f"IGNORÉ : {FICHIER_SOUMISSIONS_BRUTES} est absent (il n'est pas dans Git) : contrôles sur le CSV réel non lancés.")

    soumissions, _ = convertir_dates(renommer_colonnes_dataframe(charger_soumissions_brutes(FICHIER_SOUMISSIONS_BRUTES)))
    nettoyees, _ = nettoyer_soumissions(soumissions)
    apprentissage, test = separer_apprentissage_test(construire_donnees(nettoyees))
    scenarios = variables_des_scenarios()
    notes = apprentissage[COLONNE_CIBLE]
    elevees = apprentissage[COLONNE_SATISFACTION_ELEVEE]

    # Références : toujours la médiane des notes d'apprentissage, toujours la classe majoritaire. Leurs résultats se calculent
    # directement sur l'apprentissage et ne changent ni d'un pli ni d'une répétition (la médiane vaut 4 dans chaque pli).
    for tache, cle in ((TACHE_NOTE, "mae"), (TACHE_BINAIRE, "exactitude")):
        reference = construire_modeles(tache, scenarios["A"], "ordinal")["Référence"]
        predictions = predire_par_validation_croisee(tache, reference, apprentissage, scenarios["A"], nb_repetitions=2)
        resultats = metriques_par_repetition(tache, apprentissage, predictions)
        attendu = (notes - notes.median()).abs().mean() if tache == TACHE_NOTE else elevees.mean()
        assert np.allclose(resultats[cle], attendu, atol=1e-12), f"Référence ({tache}) : {resultats[cle].tolist()} (attendu {attendu})."
        if tache == TACHE_BINAIRE:
            assert (resultats["exactitude_equilibree"] == 0.5).all(), "Toujours la classe majoritaire : exactitude équilibrée de 0,5."
    assert notes.median() == 4, "La référence de la note prédit 4."

    if len(soumissions) in TOTAUX_ATTENDUS:
        comptes = notes.value_counts().sort_index().tolist()
        assert comptes == TOTAUX_ATTENDUS[len(soumissions)]["notes_apprentissage"], f"Notes en apprentissage : {comptes}."
        erreur_attendue = sum(abs(note - 4) * effectif for note, effectif in zip(range(1, 6), comptes)) / sum(comptes)
        assert abs((notes - 4).abs().mean() - erreur_attendue) < 1e-12, "MAE de la référence calculée à la main."
        bilan = f"totaux attendus de l'export de {len(soumissions)} observations retrouvés"
    else:
        bilan = f"totaux attendus non contrôlés ({len(soumissions)} observations, export inconnu)"

    # Tous les modèles s'ajustent sur les vraies données (scénario le plus petit et le plus grand, encodage de chacun).
    for scenario, encodage in (("A", "ordinal"), ("C", "one_hot")):
        variables = scenarios[scenario]
        for tache in (TACHE_NOTE, TACHE_BINAIRE):
            for nom, modele in construire_modeles(tache, variables, encodage).items():
                ajuste, metriques = ajuster_et_evaluer_sur_test(tache, modele, apprentissage, test, variables)
                predites = set(ajuste.predict(test[variables]))
                attendues = set(range(ECHELLE_MIN, ECHELLE_MAX + 1)) if tache == TACHE_NOTE else {0, 1}
                assert predites <= attendues, f"{nom} ({scenario}, {encodage}) : valeurs prédites {sorted(predites)}."
                assert all(np.isfinite(valeur) for valeur in metriques.values()), f"{nom} ({scenario}, {encodage}) : métriques finies."

    # LogisticAT converge : avec beaucoup plus d'itérations, mêmes prédictions et mêmes coefficients.
    variables = scenarios["C"]
    prepare = construire_preparation(variables, "one_hot").fit_transform(apprentissage[variables])
    for alpha in (0.1, 1, 10):
        court = mord.LogisticAT(alpha=alpha).fit(prepare, notes)
        long = mord.LogisticAT(alpha=alpha, max_iter=20000).fit(prepare, notes)
        assert court.predict(prepare).tolist() == long.predict(prepare).tolist(), f"LogisticAT (alpha = {alpha}) : prédictions stables."
        assert np.abs(court.coef_ - long.coef_).max() < 1e-6, f"LogisticAT (alpha = {alpha}) : coefficients stables."

    print(
        f"OK : CSV réel ({len(apprentissage)} observations d'apprentissage, {len(test)} de test) : références retrouvées à la main, "
        f"tous les modèles ajustés (scénarios A et C), LogisticAT converge ; {bilan}."
    )

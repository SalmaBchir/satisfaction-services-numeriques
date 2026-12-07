"""
verifier_explicabilite.py : vérifie le fonctionnement de src/explicabilite.py.

Les contrôles utilisent 100 soumissions construites (celles de verifier_preparation_ml) et un petit nombre de permutations : ils
fonctionnent partout et ne lisent ni le CSV réel ni le modèle enregistré. Le texte des commentaires n'est jamais utilisé.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from src.config import COLONNE_CIBLE, ORDRE_ORDINAL  # noqa: E402
from src.explicabilite import (  # noqa: E402
    calculer_contributions,
    charger_reference,
    coder,
    enregistrer_reference,
    note_attendue,
)
from src.modelisation import TACHE_NOTE, construire_modeles  # noqa: E402
from src.preparation_ml import construire_donnees, separer_apprentissage_test, variables_des_scenarios  # noqa: E402
from verifier_collecte import exiger_erreur  # noqa: E402
from verifier_preparation_ml import cent_soumissions  # noqa: E402

NB_PERMUTATIONS_TEST = 3


def modele_et_donnees():
    """Ajuste LogisticAT (scénario B, encodage ordinal) sur les 70 soumissions d'apprentissage ; donne aussi trois soumissions de test."""
    apprentissage, test = separer_apprentissage_test(construire_donnees(cent_soumissions()))
    variables = variables_des_scenarios()["B"]
    modele = construire_modeles(TACHE_NOTE, variables, "ordinal")["LogisticAT"]
    modele.fit(apprentissage[variables], apprentissage[COLONNE_CIBLE])
    return modele, variables, apprentissage, test.head(3)


class ProbabilitesFixes:
    """Modèle de test : donne toujours les mêmes probabilités pour les notes 1 à 5."""

    classes_ = np.arange(1, 6)

    def __init__(self, probabilites):
        self.probabilites = np.array(probabilites, dtype=float)

    def predict_proba(self, soumissions):
        return np.tile(self.probabilites, (len(soumissions), 1))


# ----------------------------------------------------------------------------------------
# 1. VARIABLES ATTENDUES PAR LE MODÈLE
# ----------------------------------------------------------------------------------------

def verifier_variables_attendues():
    """Les variables du modèle sont présentes dans les soumissions et gardent l'ordre du modèle ; les modalités sont codées par leur rang."""
    modele, variables, apprentissage, a_expliquer = modele_et_donnees()
    assert set(variables) <= set(apprentissage.columns), "Les variables du scénario B sont dans les soumissions."

    # Colonnes mélangées : coder rend les variables dans l'ordre demandé, comme le modèle les attend.
    melangees = a_expliquer[list(reversed(variables))]
    assert list(coder(variables, melangees).columns) == list(variables), "Ordre des variables du modèle."
    contributions, _ = calculer_contributions(modele, variables, apprentissage, melangees, nb_permutations=NB_PERMUTATIONS_TEST)
    assert list(contributions.columns) == list(variables), "Une colonne de contributions par variable, dans l'ordre du modèle."
    assert contributions.index.equals(a_expliquer.index), "Une ligne par soumission expliquée, avec le même index."

    # Rang d'une modalité : ordre naturel pour les variables ordinales, ordre des codes de config.py pour les nominales.
    soumissions = pd.DataFrame(
        {
            "zone_residence": ["rural", "ville_moyenne", "grande_ville"],
            "frequence_utilisation": ["quotidienne", "occasionnelle", "mensuelle"],
            "statut_professionnel": ["etudiant", "emploi", "sans_emploi_autre"],
            "age": [20, 30, 40],
        }
    )
    codes = coder(list(soumissions.columns), soumissions)
    assert codes["zone_residence"].tolist() == [0, 1, 2], "Rang de la zone de résidence."
    assert codes["frequence_utilisation"].tolist() == [3, 0, 1], f"Rang de la fréquence d'utilisation : {ORDRE_ORDINAL['frequence_utilisation']}."
    assert codes["statut_professionnel"].tolist() == [0, 1, 2], "Rang du statut professionnel (ordre des codes de config.py)."
    assert codes["age"].tolist() == [20, 30, 40], "Une variable numérique garde sa valeur."
    exiger_erreur(
        lambda: coder(["zone_residence"], pd.DataFrame({"zone_residence": ["village"]})), ValueError, "Modalités inconnues", "Modalité inconnue"
    )

    print("OK : variables attendues (présentes, ordre du modèle même avec des colonnes mélangées, rang des modalités, modalité inconnue refusée).")


# ----------------------------------------------------------------------------------------
# 2. NOTE ATTENDUE
# ----------------------------------------------------------------------------------------

def verifier_note_attendue():
    """La note attendue est la somme de chaque note par sa probabilité (calcul à la main) et reste entre 1 et 5."""
    soumissions = pd.DataFrame({"age": [20, 30]})
    # 0,1 x 1 + 0,2 x 2 + 0,3 x 3 + 0,2 x 4 + 0,2 x 5 = 3,2
    np.testing.assert_allclose(note_attendue(ProbabilitesFixes([0.1, 0.2, 0.3, 0.2, 0.2]), soumissions), [3.2, 3.2])
    assert note_attendue(ProbabilitesFixes([0, 0, 0, 0, 1]), soumissions).tolist() == [5, 5], "Toute la probabilité sur la note 5."
    assert note_attendue(ProbabilitesFixes([1, 0, 0, 0, 0]), soumissions).tolist() == [1, 1], "Toute la probabilité sur la note 1."

    modele, variables, apprentissage, a_expliquer = modele_et_donnees()
    notes = note_attendue(modele, pd.concat([apprentissage, a_expliquer])[variables])
    assert ((notes >= 1) & (notes <= 5)).all(), f"Note attendue entre 1 et 5 : {notes.min()} à {notes.max()}."

    print(f"OK : note attendue (3,2 à la main ; notes extrêmes 1 et 5 ; {len(notes)} notes du modèle comprises entre 1 et 5).")


# ----------------------------------------------------------------------------------------
# 3. ADDITIVITÉ
# ----------------------------------------------------------------------------------------

def verifier_additivite():
    """Note attendue de référence + somme des contributions = note attendue de la soumission ; la référence est la moyenne de la référence."""
    modele, variables, apprentissage, a_expliquer = modele_et_donnees()
    contributions, valeur_reference = calculer_contributions(
        modele, variables, apprentissage, a_expliquer, nb_permutations=NB_PERMUTATIONS_TEST
    )

    np.testing.assert_allclose(valeur_reference, note_attendue(modele, apprentissage[variables]).mean(), atol=1e-9)
    np.testing.assert_allclose(
        valeur_reference + contributions.sum(axis=1).to_numpy(), note_attendue(modele, a_expliquer[variables]), atol=1e-9
    )

    print("OK : additivité (référence = moyenne des notes attendues d'apprentissage ; référence + contributions = note attendue de chaque soumission).")


# ----------------------------------------------------------------------------------------
# 4. REPRODUCTIBILITÉ
# ----------------------------------------------------------------------------------------

def verifier_reproductibilite():
    """Deux calculs avec la même graine donnent exactement les mêmes contributions ; le nombre de permutations modifie le calcul."""
    modele, variables, apprentissage, a_expliquer = modele_et_donnees()
    premier, base_premier = calculer_contributions(modele, variables, apprentissage, a_expliquer, graine=7, nb_permutations=NB_PERMUTATIONS_TEST)
    second, base_second = calculer_contributions(modele, variables, apprentissage, a_expliquer, graine=7, nb_permutations=NB_PERMUTATIONS_TEST)

    pd.testing.assert_frame_equal(premier, second, check_exact=True)
    assert base_premier == base_second, "Même note attendue de référence."

    # Le nombre de permutations est bien transmis à SHAP : avec davantage de permutations, les contributions changent.
    plus, _ = calculer_contributions(modele, variables, apprentissage, a_expliquer, graine=7, nb_permutations=NB_PERMUTATIONS_TEST + 2)
    assert not np.allclose(plus.to_numpy(), premier.to_numpy()), "Le nombre de permutations n'a aucun effet sur le calcul."

    print("OK : reproductibilité (même graine, mêmes contributions ; le nombre de permutations modifie le calcul).")


# ----------------------------------------------------------------------------------------
# 5. RÉFÉRENCE ENREGISTRÉE
# ----------------------------------------------------------------------------------------

def verifier_reference():
    """La référence se recharge à l'identique, avec les seules variables d'entrée dans l'ordre du modèle."""
    _, variables, apprentissage, _ = modele_et_donnees()

    with tempfile.TemporaryDirectory() as dossier:
        fichier = Path(dossier) / "sous_dossier" / "reference.joblib"
        enregistrer_reference(fichier, variables, apprentissage)
        assert fichier.exists(), "Le dossier manquant est créé."
        contenu = charger_reference(fichier)
        exiger_erreur(lambda: charger_reference(Path(dossier) / "absente.joblib"), FileNotFoundError, "notebook 07", "Fichier absent")

    assert list(contenu) == ["variables", "reference"], list(contenu)
    assert contenu["variables"] == list(variables), "Variables d'entrée, dans l'ordre du modèle."
    assert list(contenu["reference"].columns) == list(variables), "Seules les variables d'entrée sont enregistrées (ni la cible ni les commentaires)."
    pd.testing.assert_frame_equal(contenu["reference"], apprentissage[variables].reset_index(drop=True), check_exact=True)

    print("OK : référence enregistrée (dossier créé, mêmes valeurs après rechargement, variables d'entrée seules, fichier absent signalé).")


# ----------------------------------------------------------------------------------------
# LANCEMENT DE TOUS LES CONTRÔLES
# ----------------------------------------------------------------------------------------

def verifier_explicabilite():
    """Lance tous les contrôles."""
    verifier_variables_attendues()
    verifier_note_attendue()
    verifier_additivite()
    verifier_reproductibilite()
    verifier_reference()


if __name__ == "__main__":
    verifier_explicabilite()

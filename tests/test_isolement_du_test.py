"""
test_isolement_du_test.py : vérifie que le jeu de test reste à part jusqu'à l'évaluation finale.

Le README affirme que le jeu de test n'intervient qu'une seule fois, pour l'évaluation finale. Ces contrôles le vérifient dans le code :
- le découpage est fixe (graine, part de test, stratification par la note de satisfaction globale) et ne mélange pas les deux jeux ;
- seules des fonctions connues de sources/ reçoivent le jeu de test, et celles qui ajustent un modèle ne le lui donnent jamais ;
- le modèle ne dépend pas de la note réelle des observations de test ;
- dans les notebooks 05, 06 et 07, aucun ajustement (fit) n'utilise le jeu de test, et le notebook 06 n'y touche qu'une fois, à la fin.
"""

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from sources.config import COLONNE_CIBLE, GRAINE_DECOUPAGE, PART_TEST  # noqa: E402
from sources.modelisation import TACHE_NOTE, ajuster_et_evaluer_sur_test, construire_modeles  # noqa: E402
from sources.preparation_ml import separer_apprentissage_test  # noqa: E402
from test_modelisation import cent_donnees  # noqa: E402

DOSSIER_SRC = RACINE / "sources"
DOSSIER_NOTEBOOKS = RACINE / "notebooks"
# Fonctions de sources/ qui reçoivent le jeu de test dans un paramètre nommé « test » ou « *_test ».
FONCTIONS_RECEVANT_LE_TEST = {
    ("modelisation.py", "ajuster_et_evaluer_sur_test"),  # ajuste sur l'apprentissage seul, puis mesure sur le test
    ("modelisation.py", "resumer_test"),                 # compare les prédictions déjà faites sur le test
    ("modelisation.py", "enregistrer_modele"),           # enregistre les métriques de test déjà calculées
    ("preparation_ml.py", "repartition_notes_par_jeu"),  # compte les notes de chaque jeu
    ("preparation_ml.py", "bilan_valeurs_manquantes"),   # compte les valeurs manquantes de chaque jeu
    ("preparation_ml.py", "controler_preparation"),      # vérifie que la préparation apprise sur l'apprentissage s'applique au test
}
APPELS_QUI_AJUSTENT = {"fit", "fit_transform", "fit_predict"}
IDENTIFIANT_DE_TEST = re.compile(r"(^|_)test($|_)")


def parametres_de_test(fonction):
    return [argument.arg for argument in fonction.args.args + fonction.args.kwonlyargs if IDENTIFIANT_DE_TEST.search(argument.arg)]


def noms_du_code(code):
    """Identifiants (variables et fonctions) du code qui désignent le jeu de test."""
    return {noeud.id for noeud in ast.walk(ast.parse(code)) if isinstance(noeud, ast.Name) and IDENTIFIANT_DE_TEST.search(noeud.id)}


def cellules_de_code(nom_notebook):
    """(numéro, code) de chaque cellule de code d'un notebook ; les lignes magiques (%, !) sont retirées."""
    cellules = json.loads((DOSSIER_NOTEBOOKS / f"{nom_notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
    resultat = []
    for numero, cellule in enumerate(cellules):
        if cellule["cell_type"] == "code":
            code = "".join(ligne for ligne in cellule["source"] if not ligne.lstrip().startswith(("%", "!")))
            resultat.append((numero, code))
    return resultat


def appels_qui_ajustent_avec_le_test(code):
    """Appels fit / fit_transform / fit_predict du code dont les arguments citent le jeu de test."""
    fautifs = []
    for noeud in ast.walk(ast.parse(code)):
        if isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Attribute) and noeud.func.attr in APPELS_QUI_AJUSTENT:
            arguments = ast.Module(body=[ast.Expr(a) for a in noeud.args + [k.value for k in noeud.keywords]], type_ignores=[])
            if any(isinstance(n, ast.Name) and IDENTIFIANT_DE_TEST.search(n.id) for n in ast.walk(arguments)):
                fautifs.append(ast.unparse(noeud)[:80])
    return fautifs


# ----------------------------------------------------------------------------------------
# Découpage
# ----------------------------------------------------------------------------------------


def test_decoupage_fixe_et_stratifie():
    """Le découpage donne 70 % / 30 %, sans observation commune, avec la même répartition des notes, et se reproduit à l'identique."""
    donnees, _ = cent_donnees()
    apprentissage, test = separer_apprentissage_test(donnees)
    assert (PART_TEST, GRAINE_DECOUPAGE) == (0.30, 42), "Part de test et graine annoncées dans le README."
    assert len(test) == round(len(donnees) * PART_TEST) and len(apprentissage) + len(test) == len(donnees), "Effectifs des deux jeux."
    assert not set(apprentissage.index) & set(test.index), "Aucune observation dans les deux jeux."
    assert set(apprentissage.index) | set(test.index) == set(donnees.index), "Toutes les observations sont dans un jeu."

    autre_apprentissage, autre_test = separer_apprentissage_test(donnees)
    assert apprentissage.index.tolist() == autre_apprentissage.index.tolist(), "Même découpage à chaque appel (graine fixe)."
    assert test.index.tolist() == autre_test.index.tolist()

    part_apprentissage = apprentissage[COLONNE_CIBLE].value_counts(normalize=True).sort_index()
    part_test = test[COLONNE_CIBLE].value_counts(normalize=True).reindex(part_apprentissage.index, fill_value=0)
    assert (part_apprentissage - part_test).abs().max() <= 0.1, "Répartition des notes proche dans les deux jeux (stratification)."


def test_decoupage_declare_dans_le_code():
    """separer_apprentissage_test appelle train_test_split avec la part de test, la graine et la stratification de config.py."""
    arbre = ast.parse((DOSSIER_SRC / "preparation_ml.py").read_text(encoding="utf-8"))
    fonction = next(n for n in ast.walk(arbre) if isinstance(n, ast.FunctionDef) and n.name == "separer_apprentissage_test")
    appel = next(n for n in ast.walk(fonction) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "train_test_split")
    arguments = {mot.arg: ast.unparse(mot.value) for mot in appel.keywords}
    assert arguments["test_size"] == "PART_TEST" and arguments["random_state"] == "GRAINE_DECOUPAGE", arguments
    assert arguments["stratify"].endswith("[COLONNE_CIBLE]"), "Stratification par la note de satisfaction globale."


# ----------------------------------------------------------------------------------------
# Fonctions de sources/
# ----------------------------------------------------------------------------------------


def test_fonctions_recevant_le_test():
    """Aucune nouvelle fonction de sources/ ne reçoit le jeu de test sans que la liste de ce fichier soit revue."""
    trouvees = set()
    for fichier in sorted(DOSSIER_SRC.glob("*.py")):
        for noeud in ast.walk(ast.parse(fichier.read_text(encoding="utf-8"))):
            if isinstance(noeud, ast.FunctionDef) and parametres_de_test(noeud):
                trouvees.add((fichier.name, noeud.name))
    assert trouvees == FONCTIONS_RECEVANT_LE_TEST, (
        f"Nouvelles : {sorted(trouvees - FONCTIONS_RECEVANT_LE_TEST)} ; disparues : {sorted(FONCTIONS_RECEVANT_LE_TEST - trouvees)}."
    )


def test_aucun_ajustement_avec_le_test_dans_src():
    """Dans sources/, aucun appel fit / fit_transform ne reçoit le jeu de test."""
    for fichier in sorted(DOSSIER_SRC.glob("*.py")):
        fautifs = appels_qui_ajustent_avec_le_test(fichier.read_text(encoding="utf-8"))
        assert not fautifs, f"{fichier.name} : ajustement avec le jeu de test : {fautifs}."


def test_le_modele_ne_depend_pas_de_la_note_reelle_du_test():
    """Changer les notes réelles du jeu de test ne change ni le modèle ajusté ni ses prédictions : seules les métriques changent."""
    donnees, variables = cent_donnees()
    apprentissage, test = separer_apprentissage_test(donnees)
    modele = construire_modeles(TACHE_NOTE, variables, "ordinal")["Ridge"]

    ajuste, metriques = ajuster_et_evaluer_sur_test(TACHE_NOTE, modele, apprentissage, test, variables)
    test_modifie = test.copy()
    test_modifie[COLONNE_CIBLE] = np.random.default_rng(0).permutation(test[COLONNE_CIBLE].to_numpy())
    ajuste_modifie, metriques_modifiees = ajuster_et_evaluer_sur_test(TACHE_NOTE, modele, apprentissage, test_modifie, variables)

    assert ajuste.predict(test[variables]).tolist() == ajuste_modifie.predict(test[variables]).tolist(), "Mêmes prédictions."
    assert metriques != metriques_modifiees, "Les métriques, elles, dépendent bien des notes réelles du test."
    assert not hasattr(modele["preparation"], "transformers_"), "Le modèle d'origine n'est pas modifié : l'ajustement se fait sur une copie."


# ----------------------------------------------------------------------------------------
# Notebooks
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("nom_notebook", ["05_preparation_ml", "06_modelisation", "07_explicabilite"])
def test_aucun_ajustement_avec_le_test_dans_les_notebooks(nom_notebook):
    """Aucune cellule de code n'ajuste un modèle, une préparation ou un explicateur avec le jeu de test."""
    for numero, code in cellules_de_code(nom_notebook):
        fautifs = appels_qui_ajustent_avec_le_test(code)
        assert not fautifs, f"{nom_notebook}, cellule {numero} : ajustement avec le jeu de test : {fautifs}."


def test_notebook_de_modelisation_ne_touche_au_test_qu_a_la_fin():
    """Dans le notebook 06, le jeu de test n'est utilisé qu'après le choix du modèle, par une seule cellule d'évaluation finale."""
    cellules = cellules_de_code("06_modelisation")
    evaluations = [numero for numero, code in cellules if "ajuster_et_evaluer_sur_test" in noms_du_code(code)]
    assert len(evaluations) == 1, f"Une seule cellule doit évaluer sur le test : {evaluations}."
    decoupages = [numero for numero, code in cellules if "separer_apprentissage_test" in noms_du_code(code)]
    assert len(decoupages) == 1 and decoupages[0] < evaluations[0], "Le découpage vient avant l'évaluation, dans une seule cellule."
    for numero, code in cellules:
        if numero >= evaluations[0]:
            break
        utilises = noms_du_code(code) - {"separer_apprentissage_test"}
        autorises = {"test"} if numero == decoupages[0] else set()
        assert utilises <= autorises, f"Cellule {numero} (avant l'évaluation finale) : le jeu de test est utilisé ({sorted(utilises)})."


def test_notebook_de_preparation_apprend_sur_l_apprentissage():
    """Dans le notebook 05, la préparation est ajustée sur l'apprentissage puis appliquée au test, jamais l'inverse."""
    ajustements = 0
    for numero, code in cellules_de_code("05_preparation_ml"):
        for noeud in ast.walk(ast.parse(code)):
            if isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Attribute) and noeud.func.attr == "fit":
                ajustements += 1
                assert "apprentissage" in ast.unparse(noeud), f"Cellule {numero} : ajustement sans le jeu d'apprentissage : {ast.unparse(noeud)}."
    assert ajustements >= 2, "Le notebook ajuste la préparation (au moins deux cellules)."


def test_notebook_d_explicabilite_n_apprend_pas_sur_le_test():
    """Dans le notebook 07, la valeur de référence de SHAP vient des observations d'apprentissage."""
    code = "\n".join(code for _, code in cellules_de_code("07_explicabilite"))
    assert re.search(r"valeur_reference\s*=\s*notes_apprentissage\.mean\(\)", code), "La valeur de référence vient de l'apprentissage."

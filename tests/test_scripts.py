"""
test_scripts.py : vérifie les trois scripts du dossier scripts/ (bilan_collecte.py, generer_rapports.py, verifier_projet.py).

- bilan_collecte : le bilan est calculé sans rien afficher, affiché ensuite, et signale une condition de collecte non respectée ;
- generer_rapports : les fichiers de rapports/synthese/ viennent des sorties des notebooks et du modèle enregistré, sont à jour, et le script
  s'arrête avec un message clair quand un résultat manque ou ne concorde pas ;
- verifier_projet : ses fonctions de lecture et d'affichage sont justes, et chaque mutation de la liste vise un texte qui existe encore dans sources/
  (sans quoi les tests de mutation deviendraient muets sans que personne le voie).

Les étapes longues de verifier_projet.py (tests relancés, mypy, mutations) ne sont pas rejouées ici : elles le sont par la commande elle-même.
Si les fichiers de rapports/synthese/ sont périmés : python scripts/generer_rapports.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "scripts"))

import bilan_collecte  # noqa: E402
import generer_rapports  # noqa: E402
import verifier_projet  # noqa: E402

FICHIER_ANONYMISE = RACINE / "donnees" / "raw" / "soumissions_anonymisees.csv"


# ----------------------------------------------------------------------------------------
# bilan_collecte.py
# ----------------------------------------------------------------------------------------

def test_bilan_collecte(capsys):
    """Le bilan est calculé sans affichage, puis affiché ; le DataFrame lu n'est pas modifié ; les conditions de la collecte sont respectées."""
    bilan = bilan_collecte.calculer_bilan_collecte(FICHIER_ANONYMISE)
    assert capsys.readouterr().out == "", "calculer_bilan_collecte ne doit rien afficher."
    assert bilan["nb_observations"] == bilan["taille"]["taille_collecte"] > 0
    assert bilan["brut_inchange"] is True, "Le DataFrame lu doit rester inchangé par le bilan."
    assert bilan["conditions_non_respectees"] == [], f"Conditions de la collecte non respectées : {bilan['conditions_non_respectees']}"

    assert bilan_collecte.afficher_bilan_collecte(FICHIER_ANONYMISE) is True
    sortie = capsys.readouterr().out
    assert f"Observations lues dans le CSV : {bilan['nb_observations']}" in sortie
    assert "Conditions de la collecte : toutes respectées." in sortie


def test_bilan_collecte_signale_une_condition_non_respectee(tmp_path, capsys):
    """Un fichier de dix observations n'atteint pas la taille minimale : le bilan le dit et le script se termine avec le code 1."""
    petit = tmp_path / "petit.csv"
    pd.read_csv(FICHIER_ANONYMISE, dtype=str, keep_default_na=False).head(10).to_csv(petit, index=False)
    bilan = bilan_collecte.calculer_bilan_collecte(petit)
    assert any("taille minimale non atteinte" in condition for condition in bilan["conditions_non_respectees"]), bilan["conditions_non_respectees"]
    assert bilan_collecte.main([str(petit)]) == 1
    assert "NON respectées" in capsys.readouterr().out


def test_bilan_collecte_fichier_absent(tmp_path, capsys):
    """Un fichier introuvable donne un message et le code 2, sans trace d'erreur."""
    assert bilan_collecte.main([str(tmp_path / "absent.csv")]) == 2
    assert "Fichier absent" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------
# generer_rapports.py
# ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def resultats():
    return generer_rapports.lire_resultats()


def test_synthese_des_resultats(resultats):
    """La synthèse contient les tableaux des notebooks, le modèle enregistré et les figures qui existent ; le JSON reprend les mêmes nombres."""
    fichiers = generer_rapports.construire_fichiers(resultats)
    noms = {chemin.name for chemin in fichiers}
    assert {"synthese_resultats.md", "metriques.json"} <= noms
    assert {f"{specification['cle']}.csv" for specification in generer_rapports.TABLEAUX} <= noms

    synthese = next(texte for chemin, texte in fichiers.items() if chemin.name == "synthese_resultats.md")
    modele = resultats["modele"]
    assert f"MAE de {str(round(modele['mae_test'], 3)).replace('.', ',').ljust(5, '0')}" in synthese, "La MAE de test du modèle enregistré figure dans la synthèse."
    for specification in generer_rapports.TABLEAUX:
        assert f"## {specification['titre']}" in synthese, f"Tableau absent de la synthèse : {specification['titre']}"
    for fichier, _ in generer_rapports.FIGURES_DE_LA_SYNTHESE:
        assert (RACINE / "rapports" / "figures" / fichier).is_file(), f"La synthèse cite une figure absente : {fichier}."
        assert f"(../figures/{fichier})" in synthese
    assert "soumission" not in synthese.lower(), "La synthèse parle d'observations, pas de soumissions."

    contenu = json.loads(next(texte for chemin, texte in fichiers.items() if chemin.name == "metriques.json"))
    ligne = next(l for l in contenu["tableaux"]["jeu_de_test_note"]["lignes"] if l["Modèle"] == modele["nom_modele"])
    mae = next(valeur for cle, valeur in ligne.items() if cle.startswith("MAE sur le jeu de test"))
    assert mae == round(modele["mae_test"], 3), "Le JSON porte la MAE de test du modèle enregistré."


def test_synthese_a_jour(resultats):
    """Les fichiers de rapports/synthese/ sont ceux que les notebooks donneraient aujourd'hui."""
    obsoletes = generer_rapports.fichiers_obsoletes(generer_rapports.construire_fichiers(resultats))
    assert not obsoletes, (
        f"{len(obsoletes)} fichier(s) de rapports/synthese/ absent(s) ou périmé(s), par exemple {obsoletes[0].name}. "
        "Après avoir rejoué des notebooks : python rapports/exporter_notebooks.py, puis python scripts/generer_rapports.py."
    )


def test_generer_rapports_ecrit_puis_verifie(tmp_path, monkeypatch, capsys):
    """Sans --verifier le script écrit tout ; avec --verifier il n'écrit rien, dit si tout est à jour, et signale un fichier modifié."""
    dossier = tmp_path / "synthese"
    monkeypatch.setattr(generer_rapports, "DOSSIER_SYNTHESE", dossier)
    assert generer_rapports.main(["--verifier", "--sans-figures"]) == 1 and not dossier.exists(), "--verifier n'écrit rien."
    assert generer_rapports.main(["--sans-figures"]) == 0
    ecrits = sorted(chemin for chemin in dossier.rglob("*") if chemin.is_file())
    assert len(ecrits) == len(generer_rapports.TABLEAUX) + 2, f"Fichiers écrits : {[c.name for c in ecrits]}"
    assert generer_rapports.main(["--verifier", "--sans-figures"]) == 0
    csv = dossier / "tableaux" / "jeu_de_test_note.csv"
    csv.write_text(csv.read_text(encoding="utf-8") + "ligne ajoutée à la main\n", encoding="utf-8")
    capsys.readouterr()
    assert generer_rapports.main(["--verifier", "--sans-figures"]) == 1
    assert "jeu_de_test_note.csv" in capsys.readouterr().out
    assert generer_rapports.main(["--sans-figures"]) == 0 and generer_rapports.main(["--verifier", "--sans-figures"]) == 0, "Le script remet le fichier à jour."


def test_generer_rapports_notebook_sans_resultats(tmp_path, monkeypatch, capsys):
    """Un notebook jamais exécuté arrête le script avec un message qui dit quoi faire, sans trace d'erreur."""
    (tmp_path / "06_modelisation.ipynb").write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    monkeypatch.setattr(generer_rapports, "DOSSIER_NOTEBOOKS", tmp_path)
    assert generer_rapports.main(["--sans-figures"]) == 1
    assert "ERREUR" in capsys.readouterr().out


def test_generer_rapports_modele_et_notebook_differents(resultats):
    """Un modèle enregistré qui ne donne pas la MAE de test du notebook 06 est refusé : les deux ne viennent pas de la même exécution."""
    modele = {**resultats["modele"], "mae_test": resultats["modele"]["mae_test"] + 0.01}
    with pytest.raises(generer_rapports.ResultatIntrouvable, match="MAE de test"):
        generer_rapports.controler_coherence(modele, resultats["tables"])
    modele = {**resultats["modele"], "rmse_test": resultats["modele"]["rmse_test"] + 0.01}
    with pytest.raises(generer_rapports.ResultatIntrouvable, match="RMSE de test"):
        generer_rapports.controler_coherence(modele, resultats["tables"])


# ----------------------------------------------------------------------------------------
# verifier_projet.py
# ----------------------------------------------------------------------------------------

def test_versions_et_exigences():
    """Lecture des versions et des lignes de requirements.txt."""
    assert verifier_projet.version_en_nombres("1.9.1") == (1, 9, 1) and verifier_projet.version_en_nombres("3.1.1rc1+local") == (3, 1, 1)
    for installee, operateur, demandee, attendu in [
        ("3.1.1", ">=", "3.1", True), ("3.2.0", "<", "3.2", False), ("3.1.9", "<", "3.2", True), ("0.7", "==", "0.7.0", True), ("0.8", "==", "0.7", False),
        ("1.10", ">=", "1.9", True),
    ]:
        assert verifier_projet.respecte(installee, operateur, demandee) is attendu, (installee, operateur, demandee)
    exigences = dict(verifier_projet.lire_exigences(RACINE / "requirements.txt"))
    assert exigences["pandas"] == [(">=", "3.1"), ("<", "3.2")], exigences["pandas"]
    assert exigences["mord"] == [("==", "0.7")]
    assert "pytest" in dict(verifier_projet.lire_exigences(RACINE / "requirements-dev.txt")), "Les lignes « -r » sont ignorées, pytest est lu."


def test_verifications_de_l_environnement():
    """Les contrôles de versions et de collecte rendent un verdict expliqué (les versions installées dépendent de chaque poste : pas de verdict imposé)."""
    options = argparse.Namespace(rapide=True)
    versions = verifier_projet.verifier_versions(options)
    assert versions.statut in (verifier_projet.OK, verifier_projet.ATTENTION, verifier_projet.ECHEC)
    assert versions.statut != verifier_projet.ECHEC or (versions.lignes and versions.conseil), "Un écart de version doit être expliqué et accompagné d'un conseil."
    collecte = verifier_projet.verifier_collecte(options)
    assert collecte.statut == verifier_projet.OK, f"{collecte.detail} {collecte.lignes}"


def test_verdict_de_pytest():
    """Lecture du bilan de pytest : réussite, échec avec la liste des tests échoués, aucun test lancé."""
    reussite = verifier_projet.verdict_pytest(0, "....\n175 passed, 5 skipped, 8 deselected in 33.20s\n")
    assert reussite.statut == verifier_projet.OK and "175 réussi(s)" in reussite.detail and "5 ignoré(s)" in reussite.detail
    echec = verifier_projet.verdict_pytest(1, "FAILED tests/test_x.py::test_a - assert 1 == 2\n1 failed, 3 passed in 1.00s\n", "relancer")
    assert echec.statut == verifier_projet.ECHEC and echec.lignes == ["FAILED tests/test_x.py::test_a - assert 1 == 2"] and echec.conseil == "relancer"
    assert verifier_projet.verdict_pytest(5, "no tests ran in 0.01s\n").statut == verifier_projet.OK
    assert verifier_projet.verdict_pytest(124, "Délai de 1800 s dépassé.").statut == verifier_projet.ECHEC


def test_bilan_de_la_verification(capsys):
    """Le verdict final dit TOUT EST BON (code 0) ou ÉCHEC avec les étapes en cause (code 1)."""
    ok = [("A", verifier_projet.Resultat(verifier_projet.OK, "bien"), 1.0), ("B", verifier_projet.Resultat(verifier_projet.IGNORE, "option"), 0.0)]
    assert verifier_projet.afficher_bilan(ok) == 0
    assert "TOUT EST BON" in capsys.readouterr().out
    ko = ok + [("C", verifier_projet.Resultat(verifier_projet.ECHEC, "mal", ["FAILED x"], "corriger"), 2.0)]
    assert verifier_projet.afficher_bilan(ko) == 1
    sortie = capsys.readouterr().out
    assert "RÉSULTAT : ÉCHEC" in sortie and "FAILED x" in sortie and "corriger" in sortie and "C" in sortie


def test_mutations_visent_du_code_existant():
    """Chaque mutation remplace un texte qui existe exactement une fois dans son fichier, et est testée par un fichier de tests qui existe."""
    assert len(verifier_projet.MUTATIONS) >= 10
    for mutation in verifier_projet.MUTATIONS:
        texte = (RACINE / mutation.fichier).read_text(encoding="utf-8")
        assert texte.count(mutation.avant) == 1, f"« {mutation.avant} » : {texte.count(mutation.avant)} occurrence(s) dans {mutation.fichier} (1 attendue) : mettre à jour MUTATIONS."
        assert mutation.avant != mutation.apres
        compile(texte.replace(mutation.avant, mutation.apres), mutation.fichier, "exec")  # la mutation reste du Python valide
        assert (RACINE / mutation.tests).is_file(), f"Fichier de tests absent : {mutation.tests}"

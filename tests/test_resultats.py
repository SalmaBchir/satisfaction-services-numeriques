"""
test_resultats.py : vérifie que les résultats présentés hors des notebooks restent cohérents avec eux.

- chaque notebook a son export Markdown sans code (rapports/notebooks_md/), à jour, avec ses titres et ses figures ;
- les nombres de la section « Résultats principaux » du README se retrouvent dans les textes et les sorties des notebooks 06 et 07 ;
- les figures de rapports/figures/ sont des PNG lisibles, mentionnées par le README ; celles qui viennent des notebooks leur sont identiques
  octet pour octet, celles qui sont tracées par rapports/generer_figures.py lisent les tableaux du notebook 06 ;
- les liens et les ancres du README mènent quelque part ;
- les probabilités de l'exemple du README viennent bien du modèle enregistré.

Si un notebook est rejoué, ces tests indiquent la commande à relancer (python rapports/exporter_notebooks.py, puis python rapports/generer_figures.py).
"""

import json
import re
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "rapports"))

from exporter_notebooks import DOSSIER_NOTEBOOKS, DOSSIER_SORTIE, empreinte, nettoyer_markdown  # noqa: E402
import generer_figures  # noqa: E402

FICHIER_README = RACINE / "README.md"
DOSSIER_FIGURES = RACINE / "rapports" / "figures"
DEBUT_RESULTATS = "## Résultats principaux"
FIN_RESULTATS = "### Figures"
NOTEBOOKS_DES_RESULTATS = ["06_modelisation", "07_explicabilite"]
NOTEBOOKS = sorted(DOSSIER_NOTEBOOKS.glob("*.ipynb"))
SIGNATURE_PNG = b"\x89PNG\r\n\x1a\n"


def cellules(notebook):
    """Cellules du notebook (liste de dictionnaires)."""
    return json.loads(notebook.read_text(encoding="utf-8"))["cells"]


def titres_du_notebook(notebook):
    """Titres Markdown (lignes commençant par #) des cellules de texte et des sorties Markdown du notebook, dans l'ordre."""
    morceaux = []
    for cellule in cellules(notebook):
        if cellule["cell_type"] == "markdown":
            morceaux.append("".join(cellule["source"]))
        for sortie in cellule.get("outputs", []):
            morceaux.append("".join(sortie.get("data", {}).get("text/markdown", [])))
    return [ligne.strip() for morceau in morceaux for ligne in morceau.splitlines() if ligne.startswith("#")]


def texte_du_notebook(notebook):
    """Textes et sorties du notebook : cellules de texte, flux, sorties texte et tableaux HTML sans balises."""
    morceaux = []
    for cellule in cellules(notebook):
        if cellule["cell_type"] == "markdown":
            morceaux.append("".join(cellule["source"]))
        for sortie in cellule.get("outputs", []):
            morceaux.append("".join(sortie.get("text", [])))
            donnees = sortie.get("data", {})
            for type_mime in ("text/plain", "text/html", "text/markdown"):
                morceaux.append(re.sub(r"<[^>]+>", " ", "".join(donnees.get(type_mime, []))))
    return "\n".join(morceaux)


def lire_readme():
    return FICHIER_README.read_text(encoding="utf-8")


def section_resultats():
    """Section « Résultats principaux » du README, jusqu'aux figures."""
    readme = lire_readme()
    debut = readme.index(DEBUT_RESULTATS)
    return readme[debut : readme.index(FIN_RESULTATS, debut)]


def nombres_du_readme():
    """Nombres décimaux (virgule) de la section « Résultats principaux » du README."""
    return sorted(set(re.findall(r"\d+,\d+", section_resultats())))


def ancre_github(titre):
    """Ancre que GitHub donne à un titre : minuscules, ponctuation retirée (tirets conservés), espaces remplacés par des tirets."""
    titre = re.sub(r"[`*_]", "", titre.strip().lower())
    titre = re.sub(r"[^\w\s-]", "", titre)
    return re.sub(r"\s", "-", titre)


# ----------------------------------------------------------------------------------------
# Exports Markdown des notebooks
# ----------------------------------------------------------------------------------------


def test_sept_notebooks():
    assert len(NOTEBOOKS) == 7, f"7 notebooks attendus : {len(NOTEBOOKS)}."


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda notebook: notebook.stem)
def test_export_markdown(notebook):
    """Le notebook a un export Markdown à jour, sans code, avec les mêmes titres et autant de figures."""
    export = DOSSIER_SORTIE / f"{notebook.stem}.md"
    assert export.exists(), f"Export Markdown absent : {export.name} (python rapports/exporter_notebooks.py)."
    texte = export.read_text(encoding="utf-8")
    lignes = texte.splitlines()

    trouve = re.match(r"<!-- Export de .* Empreinte du notebook : ([0-9a-f]+)\. -->", lignes[0])
    assert trouve, f"{export.name} : l'en-tête d'empreinte est absent."
    assert trouve.group(1) == empreinte(notebook), (
        f"{export.name} n'est plus à jour : le notebook a changé (python rapports/exporter_notebooks.py)."
    )

    titres_export = [ligne.strip() for ligne in lignes if ligne.startswith("#")]
    assert titres_export == titres_du_notebook(notebook), f"{export.name} : les titres diffèrent de ceux du notebook."

    assert "<style" not in texte, f"{export.name} : un bloc de style a été laissé."
    assert not any(re.match(r"(from \w|import \w)", ligne) for ligne in lignes), f"{export.name} : du code a été laissé."

    figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", texte)
    for figure in figures:
        assert (DOSSIER_SORTIE / figure).exists(), f"{export.name} : figure absente ({figure})."
    nb_figures = sum("image/png" in sortie.get("data", {}) for cellule in cellules(notebook) for sortie in cellule.get("outputs", []))
    assert len(figures) == nb_figures, f"{export.name} : {len(figures)} figures pour {nb_figures} dans le notebook."


def test_exporteur_retire_styles_et_identifiants():
    brut = '<style type="text/css">\n#T_ab12 {color: red;}\n</style>\n<table id="T_ab12">\n<td id="T_ab12_row0_col0">1</td>  \n</table>'
    propre = nettoyer_markdown(brut)
    assert "<style" not in propre and "T_ab12" not in propre, f"Style ou identifiant conservé : {propre!r}."
    assert propre == "<table>\n<td>1</td>\n</table>\n", f"Texte inattendu : {propre!r}."


def test_empreinte_suit_le_contenu(tmp_path):
    """L'empreinte ne dépend pas des métadonnées du notebook, mais change quand un texte change."""
    fichier = tmp_path / "essai.ipynb"
    cellule = {"cell_type": "markdown", "source": ["# Titre"], "metadata": {}}
    fichier.write_text(json.dumps({"cells": [cellule], "metadata": {"a": 1}}), encoding="utf-8")
    avant = empreinte(fichier)
    fichier.write_text(json.dumps({"cells": [cellule], "metadata": {"a": 2}}), encoding="utf-8")
    assert empreinte(fichier) == avant, "Les métadonnées ne changent pas l'empreinte."
    cellule["source"] = ["# Autre titre"]
    fichier.write_text(json.dumps({"cells": [cellule], "metadata": {"a": 1}}), encoding="utf-8")
    assert empreinte(fichier) != avant, "Un texte modifié change l'empreinte."


# ----------------------------------------------------------------------------------------
# Nombres du README
# ----------------------------------------------------------------------------------------


def test_nombres_du_readme_retrouves_dans_les_notebooks():
    """Chaque nombre de la section « Résultats principaux » du README figure tel quel dans les notebooks 06 ou 07."""
    textes = "\n".join(texte_du_notebook(DOSSIER_NOTEBOOKS / f"{nom}.ipynb") for nom in NOTEBOOKS_DES_RESULTATS)
    nombres = nombres_du_readme()
    assert len(nombres) >= 20, f"La section « Résultats principaux » doit contenir ses valeurs ({len(nombres)} nombres trouvés)."
    absents = [nombre for nombre in nombres if not re.search(rf"(?<![\d,]){re.escape(nombre)}(?![\d])", textes)]
    assert not absents, f"Nombres du README absents des notebooks 06 et 07 : {absents}."


def test_tableau_des_performances_du_readme():
    """Les quatre lignes du tableau des performances du README reprennent les valeurs lues dans les tableaux du notebook 06."""
    valeurs = generer_figures.valeurs_du_notebook()
    virgule = generer_figures.virgule
    lignes = {
        "MAE sur le jeu de test": (valeurs["test_note"]["LogisticAT"], valeurs["test_note"]["Référence (médiane)"]),
        "MAE en validation croisée": (valeurs["cv_note_modele_retenu"]["LogisticAT"], valeurs["cv_note_modele_retenu"]["Référence (médiane)"]),
        "Exactitude équilibrée du niveau déduit": (valeurs["niveau_deduit"]["LogisticAT"][1], valeurs["niveau_deduit"]["Référence (médiane)"][1]),
    }
    section = section_resultats()
    for debut, (modele, reference) in lignes.items():
        ligne = next((l for l in section.splitlines() if l.startswith(f"| {debut}")), None)
        assert ligne is not None, f"Ligne « {debut} » absente du tableau des performances du README."
        cellules_ligne = [c.strip() for c in ligne.strip("|").split("|")]
        assert cellules_ligne[1] == virgule(modele), f"{debut} : README {cellules_ligne[1]} contre notebook {virgule(modele)}."
        assert cellules_ligne[2] == virgule(reference), f"{debut} : README {cellules_ligne[2]} contre notebook {virgule(reference)}."


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------


def test_figures_lisibles():
    figures = sorted(DOSSIER_FIGURES.glob("*.png"))
    assert len(figures) >= 6, f"6 figures au moins attendues dans rapports/figures/ : {len(figures)}."
    for figure in figures:
        assert figure.read_bytes()[:8] == SIGNATURE_PNG, f"{figure.name} n'est pas un PNG."


def test_figures_presentes_dans_le_readme():
    """Les images du README existent, et chaque figure de rapports/figures/ est mentionnée dans le README."""
    readme = lire_readme()
    liens = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme)
    assert any(lien.startswith("rapports/figures/") for lien in liens), "Le README présente des figures de rapports/figures/."
    for lien in liens:
        assert (RACINE / lien).exists(), f"Figure du README absente : {lien}."
    non_mentionnees = [figure.name for figure in sorted(DOSSIER_FIGURES.glob("*.png")) if figure.name not in readme]
    assert not non_mentionnees, f"Figures de rapports/figures/ absentes du README : {non_mentionnees}."


@pytest.mark.parametrize("fichier", sorted(generer_figures.FIGURES_DES_NOTEBOOKS))
def test_figure_identique_a_la_sortie_du_notebook(fichier):
    """Une figure copiée d'un notebook est identique, octet pour octet, à l'image enregistrée dans ses sorties."""
    nom_notebook, rang = generer_figures.FIGURES_DES_NOTEBOOKS[fichier]
    images = generer_figures.images_du_notebook(nom_notebook)
    assert rang < len(images), f"{nom_notebook} ne contient plus que {len(images)} images : {fichier} (rang {rang}) est introuvable."
    assert (DOSSIER_FIGURES / fichier).read_bytes() == images[rang], (
        f"{fichier} diffère de l'image n°{rang} du notebook {nom_notebook} (python rapports/generer_figures.py)."
    )


def test_valeurs_des_figures_de_comparaison():
    """Les tableaux du notebook 06 qui alimentent comparaison_modeles.png et comparaison_scenarios.png sont lisibles et cohérents."""
    valeurs = generer_figures.valeurs_du_notebook()
    assert set(valeurs["note"]) == {"Ridge", "LogisticAT", "Forêt peu profonde", "Référence (médiane)"}
    assert set(valeurs["niveau"]) == {"Régression logistique pondérée", "Forêt peu profonde pondérée", "Référence (classe majoritaire)"}
    assert set(valeurs["scenarios_note"]) == set(valeurs["scenarios_niveau"]) == {"A", "B", "C"}
    assert min(valeurs["note"], key=lambda modele: valeurs["note"][modele] if "Référence" not in modele else 9) == "LogisticAT", (
        "LogisticAT n'a plus la meilleure MAE de validation croisée parmi les modèles : le README et l'application sont à revoir."
    )
    assert valeurs["scenarios_note"]["B"][0] == 22 and valeurs["scenarios_note"]["A"][0] == 11, "Nombres de variables des scénarios A et B."
    selection = valeurs["scenario_c"]
    assert selection["nb_variables"] == 22 + selection["gardes"] and selection["gardes"] <= selection["candidats"], (
        "Le scénario C a les 22 variables de B plus les indicateurs de thèmes gardés (notebook 05)."
    )
    assert len(valeurs["surapprentissage"]) >= 4, "Le tableau du surapprentissage doit avoir au moins une ligne par configuration examinée."


def test_scenario_c_du_readme():
    """Le README décrit le scénario C avec les indicateurs de thèmes réellement gardés (notebook 05), pas avec tous les candidats."""
    selection = generer_figures.lire_selection_des_indicateurs()
    readme = lire_readme()
    assert f"{selection['gardes']} sur {selection['candidats']}" in readme and f"{selection['nb_variables']} variables" in readme, (
        "Le README doit dire combien d'indicateurs de thèmes sont gardés et combien de variables compte le scénario C."
    )
    assert "avant sélection" not in readme, "Le README ne compte pas les indicateurs de thèmes avant sélection : le scénario C a ceux qui sont gardés."


def test_note_de_la_reference():
    """La note que la référence prédit toujours (médiane des notes de l'apprentissage), écrite dans les figures, est celle du notebook 06."""
    texte = texte_du_notebook(DOSSIER_NOTEBOOKS / "06_modelisation.ipynb")
    assert f"note médiane ({generer_figures.NOTE_DE_LA_REFERENCE})" in texte, "Le notebook 06 ne donne plus 4 comme note médiane de la référence."
    readme = lire_readme()
    assert f"toujours {generer_figures.NOTE_DE_LA_REFERENCE}" in readme and "médiane des notes de satisfaction globale" in readme, (
        "Le README doit dire quelle note la référence prédit et de quoi elle est la médiane."
    )


def test_schema_de_la_chaine_de_traitement(tmp_path):
    """chaine_de_traitement.png est tracé avec les nombres des sources : questionnaire, CSV anonymisé et notebook 07 ; le tracé produit un PNG."""
    valeurs = generer_figures.valeurs_de_la_chaine()
    assert valeurs["nb_apprentissage"] + valeurs["nb_test"] == valeurs["nb_conservees"] <= valeurs["nb_lues"], valeurs
    assert valeurs["nb_questions"] >= 10 and valeurs["nb_variables"] >= 1, valeurs
    assert valeurs["modele"] == "LogisticAT" and valeurs["scenario"] == "B", "Le schéma doit citer le modèle retenu (notebook 07)."
    fichier = tmp_path / "chaine.png"
    generer_figures.tracer_chaine_de_traitement(valeurs, fichier)
    assert fichier.read_bytes()[:8] == SIGNATURE_PNG


def test_probabilites_de_l_exemple():
    """Les probabilités de probabilites_cinq_notes.png : somme à 1 ; la note prédite est la première dont la probabilité cumulée atteint 50 %."""
    from sources.config import FICHIER_MODELE_NOTE, FICHIER_REFERENCE_EXPLICATION

    if not (Path(FICHIER_MODELE_NOTE).exists() and Path(FICHIER_REFERENCE_EXPLICATION).exists()):
        pytest.skip("Modèle enregistré ou fichier de référence de l'explication absent (modeles/).")
    probabilites, classes, note_predite = generer_figures.probabilites_de_l_exemple()
    assert [int(c) for c in classes] == [1, 2, 3, 4, 5]
    assert abs(sum(probabilites) - 1) < 1e-9, f"Les probabilités doivent sommer à 1 : {sum(probabilites)}."
    cumulee = 0
    attendue = None
    for classe, probabilite in zip(classes, probabilites):
        cumulee += probabilite
        if cumulee >= 0.5:
            attendue = int(classe)
            break
    assert note_predite == attendue, f"Note prédite {note_predite}, médiane des probabilités {attendue}."
    plus_probable = int(classes[int(probabilites.argmax())])
    assert note_predite != plus_probable, "L'exemple doit illustrer une note prédite différente de la note la plus probable."


# ----------------------------------------------------------------------------------------
# Liens du README
# ----------------------------------------------------------------------------------------


def test_ancre_github():
    assert ancre_github("Résultats principaux") == "résultats-principaux"
    assert ancre_github("Lancer l'application") == "lancer-lapplication"
    assert ancre_github("Limites et perspectives") == "limites-et-perspectives"


def test_liens_du_readme():
    """Les ancres du README (#...) correspondent à un titre, les liens vers des fichiers du dépôt existent."""
    readme = lire_readme()
    texte_hors_code = re.sub(r"```.*?```", "", readme, flags=re.S)
    ancres_existantes = {ancre_github(titre) for titre in re.findall(r"^#{1,6}\s+(.+)$", texte_hors_code, flags=re.M)}
    manquantes, absents = [], []
    for cible in re.findall(r"\]\(([^)\s]+)\)", texte_hors_code):
        if cible.startswith(("http://", "https://", "mailto:")):
            continue
        if cible.startswith("#"):
            if cible[1:] not in ancres_existantes:
                manquantes.append(cible)
        elif not (RACINE / cible.split("#")[0]).exists():
            absents.append(cible)
    assert not manquantes, f"Ancres du README sans titre correspondant : {manquantes}."
    assert not absents, f"Liens du README vers des fichiers absents : {absents}."

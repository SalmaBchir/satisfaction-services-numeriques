"""
generer_rapports.py : génère les tableaux de performances et la synthèse des résultats, à partir de ce que les notebooks ont déjà calculé.

Rien n'est réentraîné et aucun nombre n'est recopié à la main :
- les tableaux de performances sont lus dans les sorties enregistrées des notebooks 06 et 07 (comme le fait rapports/generer_figures.py) ;
- le modèle retenu (nom, scénario, variables, MAE et RMSE de test) est lu dans modeles/modele_note_satisfaction.joblib, sans être réentraîné,
  et comparé aux tableaux du notebook 06 : un écart arrête le script ;
- le bilan de la collecte est calculé par scripts/bilan_collecte.py sur la copie anonymisée du CSV (les mêmes observations que le fichier brut) ;
- les figures de rapports/figures/ sont remises à jour par rapports/generer_figures.py.
Si un notebook est rejoué, relancer ce script remet tout à jour. Les fichiers générés ne sont jamais à modifier à la main.

Fichiers écrits dans rapports/synthese/ :
- synthese_resultats.md : la synthèse lisible (collecte, modèle retenu, comparaisons, jeu de test, surapprentissage, variables importantes, figures) ;
- metriques.json : les mêmes résultats sous forme exploitable par un autre programme (rapport, présentation) ;
- tableaux/*.csv : un fichier par tableau de performances (séparateur « ; » et virgule décimale, lisibles directement dans Excel en France).

Utilisation, depuis le dossier du projet, avec l'environnement du projet :
    python scripts/generer_rapports.py                  met à jour les figures, les tableaux et la synthèse
    python scripts/generer_rapports.py --sans-figures   ne touche pas aux figures
    python scripts/generer_rapports.py --verifier       n'écrit rien : indique si les fichiers sont à jour (code de sortie 1 sinon)
"""

import argparse
import csv
import io
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parent.parent
for _dossier in (RACINE, RACINE / "rapports", RACINE / "scripts"):
    if str(_dossier) not in sys.path:
        sys.path.insert(0, str(_dossier))

import joblib  # noqa: E402
from bilan_collecte import FICHIER_ANONYMISE, calculer_bilan_collecte  # noqa: E402
from exporter_notebooks import empreinte  # noqa: E402
from generer_figures import nombre, tableaux_du_notebook  # noqa: E402

import generer_figures  # noqa: E402
from sources.collecte import formater_decimal  # noqa: E402

logger = logging.getLogger(__name__)

DOSSIER_NOTEBOOKS = RACINE / "notebooks"
DOSSIER_SYNTHESE = RACINE / "rapports" / "synthese"
FICHIER_MODELE = RACINE / "modeles" / "modele_note_satisfaction.joblib"
NOTEBOOKS = ["01_collecte", "02_exploration_initiale", "03_nettoyage", "04_analyse_descriptive", "05_preparation_ml", "06_modelisation", "07_explicabilite"]
NOTEBOOKS_DES_RESULTATS = ["06_modelisation", "07_explicabilite"]
ENTETE_FICHIERS = "Fichier généré par scripts/generer_rapports.py à partir des notebooks : ne pas le modifier à la main."

# Figures de rapports/figures/ reprises dans la synthèse : (fichier, légende).
FIGURES_DE_LA_SYNTHESE = [
    ("repartition_satisfaction_globale.png", "Répartition de la note de satisfaction globale (500 observations)"),
    ("comparaison_modeles.png", "Comparaison des modèles, en validation croisée et sur le jeu de test"),
    ("comparaison_scenarios.png", "Comparaison des scénarios A, B et C"),
    ("matrice_confusion_test.png", "Note de satisfaction globale prédite et réelle sur le jeu de test"),
    ("contributions_shap_globales.png", "Variables les plus importantes pour la note prédite"),
]

Tableau = tuple[list[str], list[list[str]]]


class ResultatIntrouvable(Exception):
    """Un résultat attendu n'est pas dans les notebooks, le modèle ou le CSV (notebook pas rejoué, ou texte modifié)."""


# ----------------------------------------------------------------------------------------
# 1. TABLEAUX À EXTRAIRE DES NOTEBOOKS
# ----------------------------------------------------------------------------------------
# Chaque tableau est reconnu par le texte qui le précède et par ses en-têtes ; il doit y en avoir exactement un.

Critere = Callable[[str, list[str]], bool]

TABLEAUX: list[dict[str, Any]] = [
    {
        "cle": "comparaison_modeles_note",
        "notebook": "06_modelisation",
        "titre": "Note de satisfaction globale : comparaison des modèles (scénario B, validation croisée sur 350 observations)",
        "renommer": {"Critère moyen": "MAE moyenne en validation croisée"},
        "critere": lambda precedent, entetes: precedent.startswith("Note de satisfaction globale : 4 configurations") and entetes[:2] == ["Modèle", "Encodage"],
    },
    {
        "cle": "comparaison_modeles_niveau",
        "notebook": "06_modelisation",
        "titre": "Niveau de satisfaction (élevée ou non) : comparaison des modèles (scénario B, validation croisée sur 350 observations)",
        "renommer": {"Critère moyen": "Exactitude équilibrée moyenne en validation croisée"},
        "critere": lambda precedent, entetes: precedent.startswith("Satisfaction élevée ou non : 3 configurations") and entetes[:2] == ["Modèle", "Encodage"],
    },
    {
        "cle": "comparaison_scenarios_note",
        "notebook": "06_modelisation",
        "titre": "Note de satisfaction globale : comparaison des scénarios A, B et C (LogisticAT, validation croisée)",
        "renommer": {"Critère moyen": "MAE moyenne en validation croisée"},
        "critere": lambda precedent, entetes: precedent.startswith("LogisticAT : 3 configurations") and entetes[0] == "Scénario",
    },
    {
        "cle": "comparaison_scenarios_niveau",
        "notebook": "06_modelisation",
        "titre": "Niveau de satisfaction (élevée ou non) : comparaison des scénarios A, B et C (régression logistique pondérée, validation croisée)",
        "renommer": {"Critère moyen": "Exactitude équilibrée moyenne en validation croisée"},
        "critere": lambda precedent, entetes: precedent.startswith("Modèle de la comparaison : Régression logistique pondérée") and entetes[0] == "Scénario",
    },
    {
        "cle": "surapprentissage",
        "notebook": "06_modelisation",
        "titre": "Vérification du surapprentissage : entraînement contre validation",
        "critere": lambda precedent, entetes: entetes[0] == "Objectif de prédiction" and "Lecture" in entetes,
    },
    {
        "cle": "jeu_de_test_note",
        "notebook": "06_modelisation",
        "titre": "Note de satisfaction globale : erreur moyenne (MAE) du modèle retenu et de la référence, sur le jeu de test",
        "critere": lambda precedent, entetes: entetes[0] == "Modèle" and any(e.startswith("MAE sur le jeu de test") for e in entetes),
    },
    {
        "cle": "jeu_de_test_rmse",
        "notebook": "06_modelisation",
        "titre": "Note de satisfaction globale : RMSE sur le jeu de test",
        "critere": lambda precedent, entetes: entetes[0] == "Indicateur" and entetes[1:] == ["LogisticAT", "Référence (médiane)"],
    },
    {
        "cle": "jeu_de_test_niveau",
        "notebook": "06_modelisation",
        "titre": "Niveau de satisfaction déduit de la note prédite : exactitude équilibrée sur le jeu de test",
        "critere": lambda precedent, entetes: entetes[0] == "Note prédite par" and any(e.startswith("Exactitude équilibrée sur le jeu de test") for e in entetes),
    },
    {
        "cle": "jeu_de_test_par_note",
        "notebook": "06_modelisation",
        "titre": "Précision, rappel et F1 pour chaque note de satisfaction globale réelle, sur le jeu de test",
        "critere": lambda precedent, entetes: entetes == ["Note de satisfaction globale réelle", "Effectif", "Précision", "Rappel", "F1"],
    },
    {
        "cle": "jeu_de_test_par_niveau",
        "notebook": "06_modelisation",
        "titre": "Précision, rappel et F1 pour chaque niveau de satisfaction réel, sur le jeu de test",
        "critere": lambda precedent, entetes: entetes == ["Niveau de satisfaction réel", "Effectif", "Précision", "Rappel", "F1"],
    },
    {
        "cle": "validation_croisee_par_note",
        "notebook": "06_modelisation",
        "titre": "Précision, rappel et F1 moyens pour chaque note de satisfaction globale réelle, en validation croisée",
        "critere": lambda precedent, entetes: entetes == ["Note de satisfaction globale réelle", "Effectif", "Précision moyenne", "Rappel moyen", "F1 moyen"],
    },
    {
        "cle": "validation_croisee_par_niveau",
        "notebook": "06_modelisation",
        "titre": "Précision, rappel et F1 moyens pour chaque niveau de satisfaction réel, en validation croisée",
        "critere": lambda precedent, entetes: entetes == ["Niveau de satisfaction réel", "Effectif", "Précision moyenne", "Rappel moyen", "F1 moyen"],
    },
    {
        "cle": "modele_explique",
        "notebook": "07_explicabilite",
        "titre": "Modèle expliqué et observations utilisées",
        "critere": lambda precedent, entetes: entetes[0] == "Modèle" and "Observations d'apprentissage" in entetes,
    },
    {
        "cle": "importance_variables",
        "notebook": "07_explicabilite",
        "titre": "Variables les plus importantes pour la note de satisfaction globale prédite (valeurs SHAP, jeu de test)",
        "critere": lambda precedent, entetes: entetes[0] == "Variable" and len(entetes) == 3 and entetes[1].startswith("Importance (") and entetes[2].startswith("Association"),
    },
]
COLONNES_ECARTEES = ("Durée",)  # les durées de calcul ne sont pas des résultats


def lire_tableaux(nom: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Tableaux enregistrés dans les sorties du notebook (texte précédent, en-têtes, lignes)."""
    chemin = DOSSIER_NOTEBOOKS / f"{nom}.ipynb"
    if not chemin.exists():
        raise ResultatIntrouvable(f"{chemin.relative_to(RACINE)} est introuvable.")
    tableaux = tableaux_du_notebook(chemin)
    if not tableaux:
        raise ResultatIntrouvable(f"Le notebook {nom} n'a aucun tableau enregistré : l'exécuter entièrement (Run All), puis relancer ce script.")
    return tableaux


def extraire(tableaux: list[tuple[str, list[str], list[list[str]]]], specification: dict[str, Any]) -> Tableau:
    """Le seul tableau qui répond au critère de la spécification, sans les colonnes écartées."""
    critere: Critere = specification["critere"]
    trouves = [(entetes, lignes) for precedent, entetes, lignes in tableaux if critere(precedent, entetes)]
    if len(trouves) != 1:
        raise ResultatIntrouvable(
            f"Tableau « {specification['titre']} » : {len(trouves)} trouvé(s) dans le notebook {specification['notebook']} (1 attendu). "
            "Le notebook a-t-il été rejoué entièrement, et ses titres ou en-têtes de tableau ont-ils changé ?"
        )
    entetes, lignes = trouves[0]
    gardees = [i for i, entete in enumerate(entetes) if not entete.startswith(COLONNES_ECARTEES)]
    renommer = specification.get("renommer", {})
    # Les en-têtes des notebooks comptent des « lignes » : la synthèse parle d'observations, et dit quelle mesure porte « Critère moyen ».
    nouveaux = [renommer.get(entetes[i], entetes[i]).replace(" lignes)", " observations)") for i in gardees]
    return nouveaux, [[ligne[i] for i in gardees] for ligne in lignes]


def valeur(cellule: str) -> Any:
    """Valeur d'une cellule de tableau pour le JSON : nombre (virgule décimale lue), None pour « — », sinon le texte."""
    try:
        return nombre(cellule)
    except ValueError:
        return cellule


# ----------------------------------------------------------------------------------------
# 2. MODÈLE ENREGISTRÉ ET COHÉRENCE
# ----------------------------------------------------------------------------------------

def lire_modele() -> dict[str, Any]:
    """Description du modèle retenu enregistré dans modeles/ (le modèle n'est pas réentraîné)."""
    if not FICHIER_MODELE.exists():
        raise ResultatIntrouvable(f"{FICHIER_MODELE.relative_to(RACINE)} est introuvable : exécuter le notebook 06.")
    contenu = joblib.load(FICHIER_MODELE)
    return {
        "nom_modele": contenu["nom_modele"],
        "scenario": contenu["scenario"],
        "encodage": contenu["encodage"],
        "nb_variables": len(contenu["variables"]),
        "hyperparametres": contenu["hyperparametres"],
        "mae_test": float(contenu["metriques_test"]["mae"]),
        "rmse_test": float(contenu["metriques_test"]["rmse"]),
        "versions": contenu["versions"],
    }


def controler_coherence(modele: dict[str, Any], tables: dict[str, Tableau]) -> None:
    """Le modèle enregistré et les tableaux du notebook 06 donnent la même MAE et la même RMSE sur le jeu de test."""
    entetes, lignes = tables["jeu_de_test_note"]
    colonne_mae = next(i for i, e in enumerate(entetes) if e.startswith("MAE sur le jeu de test"))
    ligne_retenue = next((ligne for ligne in lignes if ligne[0] == modele["nom_modele"]), None)
    if ligne_retenue is None:
        raise ResultatIntrouvable(f"Le modèle retenu ({modele['nom_modele']}) n'est pas dans le tableau des MAE de test du notebook 06.")
    mae_notebook = nombre(ligne_retenue[colonne_mae])
    if mae_notebook is None or round(modele["mae_test"], 3) != mae_notebook:
        raise ResultatIntrouvable(
            f"MAE de test : {formater_decimal(modele['mae_test'], 3)} dans modeles/ contre {ligne_retenue[colonne_mae]} dans le notebook 06. "
            "Le modèle enregistré et le notebook ne viennent pas de la même exécution : rejouer le notebook 06 en entier."
        )
    ligne_rmse = tables["jeu_de_test_rmse"][1][0]
    rmse_notebook = nombre(ligne_rmse[1])
    if rmse_notebook is None or round(modele["rmse_test"], 3) != rmse_notebook:
        raise ResultatIntrouvable(
            f"RMSE de test : {formater_decimal(modele['rmse_test'], 3)} dans modeles/ contre {ligne_rmse[1]} dans le notebook 06. "
            "Rejouer le notebook 06 en entier."
        )


def notebooks_non_executes() -> list[str]:
    """Notebooks dont une cellule de code non vide n'a jamais été exécutée (résultats peut-être périmés)."""
    suspects = []
    for nom in NOTEBOOKS:
        chemin = DOSSIER_NOTEBOOKS / f"{nom}.ipynb"
        cellules = json.loads(chemin.read_text(encoding="utf-8"))["cells"]
        if any(c["cell_type"] == "code" and "".join(c["source"]).strip() and c.get("execution_count") is None for c in cellules):
            suspects.append(nom)
    return suspects


# ----------------------------------------------------------------------------------------
# 3. RÉSULTATS
# ----------------------------------------------------------------------------------------

def lire_resultats() -> dict[str, Any]:
    """Tous les résultats dont les fichiers générés ont besoin, lus dans les notebooks, dans modeles/ et dans le CSV."""
    sources = {nom: lire_tableaux(nom) for nom in NOTEBOOKS_DES_RESULTATS}
    tables = {specification["cle"]: extraire(sources[specification["notebook"]], specification) for specification in TABLEAUX}
    modele = lire_modele()
    controler_coherence(modele, tables)
    if not FICHIER_ANONYMISE.exists():
        raise ResultatIntrouvable(f"{FICHIER_ANONYMISE.relative_to(RACINE)} est introuvable.")
    collecte = calculer_bilan_collecte(FICHIER_ANONYMISE)
    logger.info("Résultats lus : %d tableaux, modèle %s", len(tables), modele["nom_modele"])
    return {
        "empreintes": {nom: empreinte(DOSSIER_NOTEBOOKS / f"{nom}.ipynb") for nom in NOTEBOOKS},
        "tables": tables,
        "modele": modele,
        "collecte": collecte,
    }


# ----------------------------------------------------------------------------------------
# 4. FICHIERS GÉNÉRÉS
# ----------------------------------------------------------------------------------------

def tableau_markdown(entetes: list[str], lignes: list[list[str]]) -> str:
    """Tableau Markdown (les barres verticales des cellules sont protégées)."""
    def cellule(texte: str) -> str:
        return texte.replace("|", "\\|")

    corps = ["| " + " | ".join(cellule(c) for c in entetes) + " |", "| " + " | ".join("---" for _ in entetes) + " |"]
    corps += ["| " + " | ".join(cellule(c) for c in ligne) + " |" for ligne in lignes]
    return "\n".join(corps)


def tableau_csv(entetes: list[str], lignes: list[list[str]]) -> str:
    """CSV avec « ; » comme séparateur et la virgule décimale des notebooks (ouvert directement par Excel en France)."""
    sortie = io.StringIO(newline="")
    ecrivain = csv.writer(sortie, delimiter=";", lineterminator="\n")
    ecrivain.writerow(entetes)
    ecrivain.writerows(lignes)
    return sortie.getvalue()


def jour(horodatage: Any) -> str:
    return f"{horodatage:%d/%m/%Y}"


def construire_synthese(resultats: dict[str, Any]) -> str:
    """Texte de rapports/synthese/synthese_resultats.md."""
    tables: dict[str, Tableau] = resultats["tables"]
    modele = resultats["modele"]
    collecte = resultats["collecte"]
    taille, periode, diversite = collecte["taille"], collecte["periode"], collecte["diversite"]
    contexte = dict(zip(*(tables["modele_explique"][0], tables["modele_explique"][1][0])))
    entetes_test, lignes_test = tables["jeu_de_test_note"]
    colonne_mae = next(i for i, e in enumerate(entetes_test) if e.startswith("MAE sur le jeu de test"))
    mae_reference = next(ligne[colonne_mae] for ligne in lignes_test if ligne[0].startswith("Référence"))
    nb_apprentissage = contexte.get("Observations d'apprentissage", "?")
    nb_test = contexte.get("Observations de test", "?")

    lignes = [
        "# Synthèse des résultats",
        "",
        f"_{ENTETE_FICHIERS}_ Les mêmes résultats, lisibles par un programme, sont dans `metriques.json` ; chaque tableau est aussi dans `tableaux/` (CSV).",
        "",
        "## Collecte",
        "",
        f"- Observations lues dans le CSV : {collecte['nb_observations']} (avant nettoyage), {collecte['nb_colonnes']} colonnes ; "
        f"taille minimale définie {taille['taille_minimale']}, taille cible souhaitée {taille['taille_cible']}.",
        f"- Période de collecte : du {jour(periode['debut'])} au {jour(periode['fin'])} ({periode['nb_jours']} jours).",
    ]
    for code, valeurs in diversite["abonnement"].items():
        lignes.append(f"- Abonnement « {code} » : {valeurs['nombre']} observations ({valeurs['part']:.0%}) ; proportion minimale attendue {valeurs['part_minimale']:.0%}.")
    non_etudiants = diversite["non_etudiants"]
    lignes += [
        f"- Non-étudiants : {non_etudiants['nombre']} observations ({non_etudiants['part']:.0%}) ; proportion minimale attendue {non_etudiants['part_minimale']:.0%}.",
        "- Conditions de la collecte : " + ("toutes respectées." if not collecte["conditions_non_respectees"] else "non respectées : " + " ; ".join(collecte["conditions_non_respectees"]) + "."),
        "",
        "## Modèle retenu",
        "",
        f"- Modèle : {modele['nom_modele']}, scénario {modele['scenario']}, encodage {modele['encodage']}, {modele['nb_variables']} variables d'entrée.",
        f"- Observations : {nb_apprentissage} pour l'apprentissage, {nb_test} pour le test.",
        f"- Sur le jeu de test : MAE de {formater_decimal(modele['mae_test'], 3)} point de note de satisfaction globale (référence « médiane » : {mae_reference}), "
        f"RMSE de {formater_decimal(modele['rmse_test'], 3)}.",
        "- Versions utilisées pour l'entraînement : " + ", ".join(f"{nom} {version}" for nom, version in modele["versions"].items()) + ".",
    ]
    for specification in TABLEAUX:
        entetes, contenu = tables[specification["cle"]]
        lignes += ["", f"## {specification['titre']}", "", tableau_markdown(entetes, contenu)]
    lignes += ["", "## Figures", ""]
    for fichier, legende in FIGURES_DE_LA_SYNTHESE:
        lignes += [f"![{legende}](../figures/{fichier})", ""]
    lignes += ["## Sources", "", "Empreinte du texte et des sorties de chaque notebook au moment de la génération (elle change dès qu'un résultat change).", ""]
    lignes += [tableau_markdown(["Notebook", "Empreinte"], [[f"{nom}.ipynb", resultats["empreintes"][nom]] for nom in NOTEBOOKS])]
    lignes += ["", "Pour tout régénérer après avoir rejoué des notebooks :", "", "```", "python rapports/exporter_notebooks.py", "python scripts/generer_rapports.py", "```", ""]
    return "\n".join(lignes)


def construire_json(resultats: dict[str, Any]) -> str:
    """Texte de rapports/synthese/metriques.json."""
    collecte = resultats["collecte"]
    periode = collecte["periode"]
    contenu = {
        "genere_par": "scripts/generer_rapports.py",
        "empreintes_des_notebooks": resultats["empreintes"],
        "collecte": {
            "fichier": Path(collecte["fichier"]).name,
            "nb_observations_lues": collecte["nb_observations"],
            "nb_colonnes": collecte["nb_colonnes"],
            "taille": collecte["taille"],
            "periode": {"debut": f"{periode['debut']:%Y-%m-%d}", "fin": f"{periode['fin']:%Y-%m-%d}", "nb_jours": periode["nb_jours"]},
            "diversite": collecte["diversite"],
            "conditions_non_respectees": collecte["conditions_non_respectees"],
        },
        "modele_retenu": resultats["modele"],
        "tableaux": {
            specification["cle"]: {
                "titre": specification["titre"],
                "lignes": [dict(zip(resultats["tables"][specification["cle"]][0], map(valeur, ligne))) for ligne in resultats["tables"][specification["cle"]][1]],
            }
            for specification in TABLEAUX
        },
    }
    return json.dumps(contenu, ensure_ascii=False, indent=2, default=str) + "\n"


def construire_fichiers(resultats: dict[str, Any]) -> dict[Path, str]:
    """Contenu de chaque fichier généré, par chemin."""
    fichiers = {
        DOSSIER_SYNTHESE / "synthese_resultats.md": construire_synthese(resultats),
        DOSSIER_SYNTHESE / "metriques.json": construire_json(resultats),
    }
    for specification in TABLEAUX:
        entetes, lignes = resultats["tables"][specification["cle"]]
        fichiers[DOSSIER_SYNTHESE / "tableaux" / f"{specification['cle']}.csv"] = tableau_csv(entetes, lignes)
    return fichiers


def chemin_affiche(chemin: Path) -> str:
    """Chemin relatif au projet quand c'est possible, sinon le chemin complet."""
    try:
        return str(chemin.relative_to(RACINE))
    except ValueError:
        return str(chemin)


def lire_texte(chemin: Path) -> str | None:
    """Texte du fichier avec des fins de ligne LF, ou None s'il n'existe pas."""
    if not chemin.exists():
        return None
    with open(chemin, encoding="utf-8-sig", newline="") as fichier:
        return fichier.read().replace("\r\n", "\n")


def ecrire_texte(chemin: Path, texte: str) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    # Les fichiers CSV commencent par une marque d'ordre des octets : Excel reconnaît ainsi l'UTF-8.
    with open(chemin, "w", encoding="utf-8-sig" if chemin.suffix == ".csv" else "utf-8", newline="") as fichier:
        fichier.write(texte)


def fichiers_obsoletes(fichiers: dict[Path, str]) -> list[Path]:
    """Fichiers générés absents ou différents de ce que les notebooks donneraient aujourd'hui."""
    return [chemin for chemin, texte in fichiers.items() if lire_texte(chemin) != texte]


# ----------------------------------------------------------------------------------------
# 5. POINT D'ENTRÉE
# ----------------------------------------------------------------------------------------

def main(arguments: list[str] | None = None) -> int:
    analyseur = argparse.ArgumentParser(description="Génère les tableaux de performances et la synthèse des résultats à partir des notebooks.")
    analyseur.add_argument("--sans-figures", action="store_true", help="ne pas remettre à jour rapports/figures/")
    analyseur.add_argument("--verifier", action="store_true", help="n'écrire aucun fichier : indiquer seulement si tout est à jour")
    options = analyseur.parse_args(arguments)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s : %(message)s")

    try:
        resultats = lire_resultats()
        fichiers = construire_fichiers(resultats)
    except ResultatIntrouvable as erreur:
        print(f"ERREUR : {erreur}")
        return 1

    if options.verifier:
        obsoletes = fichiers_obsoletes(fichiers)
        if obsoletes:
            print(f"{len(obsoletes)} fichier(s) de rapports/synthese/ absent(s) ou périmé(s) : relancer python scripts/generer_rapports.py")
            for chemin in obsoletes:
                print(f"  - {chemin_affiche(chemin)}")
            return 1
        print(f"rapports/synthese/ est à jour ({len(fichiers)} fichiers).")
        return 0

    for nom in notebooks_non_executes():
        print(f"ATTENTION : le notebook {nom} a des cellules de code jamais exécutées ; ses résultats sont peut-être périmés.")
    if not options.sans_figures:
        generer_figures.main()
    ecrits = [chemin for chemin in fichiers if lire_texte(chemin) != fichiers[chemin]]
    for chemin, texte in fichiers.items():
        if chemin in ecrits:
            ecrire_texte(chemin, texte)
    print(f"rapports/synthese/ : {len(ecrits)} fichier(s) écrit(s) ou mis à jour, {len(fichiers) - len(ecrits)} déjà à jour.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

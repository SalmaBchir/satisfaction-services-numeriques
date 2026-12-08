"""
generer_figures.py : met à jour les figures de rapports/figures/ : celles qui viennent des notebooks et celles qui sont tracées ici.

- figures des notebooks (FIGURES_DES_NOTEBOOKS) : copiées telles quelles depuis les sorties enregistrées des notebooks, sans rien recalculer ;
- comparaison_modeles.png et comparaison_scenarios.png : les valeurs sont lues dans les tableaux enregistrés du notebook 06
  (sauf le nombre de variables du scénario C, lu dans le notebook 05 : il dépend des indicateurs de thèmes gardés)
  (rien n'est recalculé : si le notebook est rejoué, relancer ce script remet les figures à jour) ;
- probabilites_cinq_notes.png : tracé avec le modèle enregistré (modeles/modele_note_satisfaction.joblib) sur une observation d'apprentissage
  du fichier de référence de l'explication (modeles/reference_explication.joblib), choisie parce que sa note prédite diffère de sa note la plus probable.
- chaine_de_traitement.png : schéma des neuf étapes, du questionnaire à l'application ; les nombres viennent de questionnaire/questionnaire.md,
  du fichier anonymisé de la collecte (donnees/raw/) et du tableau « Modèle expliqué » du notebook 07.

Utilisation, depuis le dossier du projet, avec l'environnement du projet (matplotlib, scikit-learn, mord) :
    python rapports/generer_figures.py
"""

import base64
import json
import re
import sys
import textwrap
from html.parser import HTMLParser
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from sources.collecte import charger_soumissions_brutes, formater_decimal, formater_pourcentage  # noqa: E402

DOSSIER_NOTEBOOKS = RACINE / "notebooks"
NOTEBOOK_MODELISATION = DOSSIER_NOTEBOOKS / "06_modelisation.ipynb"
# Figures copiées des notebooks : nom du fichier -> (notebook, rang de l'image dans les sorties du notebook, en comptant à partir de 0).
FIGURES_DES_NOTEBOOKS = {
    "profil_des_repondants.png": ("04_analyse_descriptive", 1),
    "repartition_reponses_par_question.png": ("04_analyse_descriptive", 0),
    "repartition_satisfaction_globale.png": ("04_analyse_descriptive", 7),
    "correlation_variables_candidates.png": ("04_analyse_descriptive", 19),
    "matrice_confusion_test.png": ("06_modelisation", 2),
    "contributions_shap_globales.png": ("07_explicabilite", 0),
    "explication_prediction_individuelle.png": ("07_explicabilite", 1),
}
DOSSIER_FIGURES = RACINE / "rapports" / "figures"
INDICE_EXEMPLE = 1  # ligne du fichier de référence de l'explication : sa note prédite (4) diffère de sa note la plus probable (5)
RESOLUTION = 150
# Note prédite par la référence de la note : la médiane des notes de satisfaction globale des 350 observations d'apprentissage (notebook 05).
NOTE_DE_LA_REFERENCE = 4
REFERENCE_NOTE = f"Référence : toujours {NOTE_DE_LA_REFERENCE},\nmédiane des notes de\nl'apprentissage"
REFERENCE_NIVEAU = "Référence : toujours\n« élevée », classe la plus\nfréquente (apprentissage)"

# Mêmes couleurs que l'application et les notebooks : bleu pour la validation croisée, orange pour le jeu de test, gris pour les repères.
BLEU = "#2a78d6"
BLEU_FONCE = "#104281"
ORANGE = "#eb6834"
GRIS = "#8c8b86"
TEXTE = "#0b0b0b"
TEXTE_SECONDAIRE = "#52514e"
QUADRILLAGE = "#e6e5e1"
STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": QUADRILLAGE,
    "axes.labelcolor": TEXTE_SECONDAIRE,
    "xtick.color": TEXTE_SECONDAIRE,
    "ytick.color": TEXTE_SECONDAIRE,
    "text.color": TEXTE,
    "axes.titlecolor": TEXTE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": False,
    "font.size": 9,
}


# ----------------------------------------------------------------------------------------
# 1. LECTURE DES TABLEAUX DU NOTEBOOK 06
# ----------------------------------------------------------------------------------------

class _LecteurTableau(HTMLParser):
    """Lit un tableau HTML (une ligne d'en-tête, des lignes de valeurs) sans bibliothèque externe."""

    def __init__(self):
        super().__init__()
        self.entetes = []
        self.lignes = []
        self._ligne = None
        self._cellule = None
        self._dans_entete = False

    def handle_starttag(self, tag, attrs):
        if tag == "thead":
            self._dans_entete = True
        elif tag == "tr":
            self._ligne = []
        elif tag in ("th", "td"):
            self._cellule = []

    def handle_endtag(self, tag):
        if tag == "thead":
            self._dans_entete = False
        elif tag in ("th", "td") and self._cellule is not None:
            self._ligne.append(" ".join("".join(self._cellule).split()))
            self._cellule = None
        elif tag == "tr" and self._ligne is not None:
            if self._dans_entete:
                self.entetes = self._ligne
            else:
                self.lignes.append(self._ligne)
            self._ligne = None

    def handle_data(self, data):
        if self._cellule is not None:
            self._cellule.append(data)


def tableaux_du_notebook(notebook):
    """Tableaux HTML des sorties du notebook, dans l'ordre : liste de (texte précédent, en-têtes, lignes).

    Le texte précédent est celui du dernier flux ou de la dernière sortie Markdown affichés avant le tableau : il dit de quoi parle le tableau.
    """
    tableaux = []
    precedent = ""
    for cellule in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        for sortie in cellule.get("outputs", []):
            if sortie.get("output_type") == "stream":
                precedent = "".join(sortie["text"])
            donnees = sortie.get("data", {})
            if "text/markdown" in donnees:
                precedent = "".join(donnees["text/markdown"])
            if "text/html" in donnees:
                lecteur = _LecteurTableau()
                lecteur.feed("".join(donnees["text/html"]))
                if lecteur.entetes:
                    tableaux.append((precedent, lecteur.entetes, lecteur.lignes))
    return tableaux


def nombre(texte):
    """Nombre d'une cellule de tableau (« 0,646 », « −0,18257 »), ou None pour « — »."""
    texte = texte.strip().replace("−", "-").replace(",", ".")
    return None if texte in ("", "—") else float(texte)


def un_seul(tableaux, description):
    """Renvoie le seul tableau de la liste ; échoue en disant lequel est introuvable ou ambigu."""
    assert len(tableaux) == 1, f"{len(tableaux)} tableaux trouvés pour « {description} » dans le notebook 06 (1 attendu)."
    _, entetes, lignes = tableaux[0]
    return entetes, lignes


def colonne(entetes, debut):
    """Position de la colonne dont l'en-tête commence par `debut`."""
    positions = [i for i, entete in enumerate(entetes) if entete.startswith(debut)]
    assert len(positions) == 1, f"Colonne « {debut} » : {len(positions)} trouvées dans {entetes}."
    return positions[0]


def lire_selection_des_indicateurs():
    """Indicateurs de thèmes gardés, candidats et nombre de variables du scénario C, lus dans les sorties du notebook 05."""
    texte = ""
    for cellule in json.loads((DOSSIER_NOTEBOOKS / "05_preparation_ml.ipynb").read_text(encoding="utf-8"))["cells"]:
        for sortie in cellule.get("outputs", []):
            if sortie.get("output_type") == "stream":
                texte += "".join(sortie["text"])
    gardes = re.search(r"(\d+) indicateurs gardés sur (\d+)", texte)
    scenario_c = re.search(r"le scénario C compte (\d+) variables", texte)
    assert gardes and scenario_c, "Le notebook 05 ne donne plus le nombre d'indicateurs de thèmes gardés ni le nombre de variables du scénario C."
    return {"gardes": int(gardes.group(1)), "candidats": int(gardes.group(2)), "nb_variables": int(scenario_c.group(1))}


def valeurs_du_notebook():
    """Valeurs des figures de comparaison, lues dans les tableaux du notebook 06."""
    tableaux = tableaux_du_notebook(NOTEBOOK_MODELISATION)

    def par_precedent(debut):
        return [t for t in tableaux if t[0].startswith(debut) and "Critère moyen" in t[1]]

    resultats = {}
    # Comparaison des modèles, scénario B : modèle -> critère moyen en validation croisée.
    for cle, debut in (("note", "Note de satisfaction globale : 4 configurations"), ("niveau", "Satisfaction élevée ou non : 3 configurations")):
        entetes, lignes = un_seul(par_precedent(debut), debut)
        resultats[cle] = {ligne[0]: nombre(ligne[colonne(entetes, "Critère moyen")]) for ligne in lignes}

    # Comparaison des scénarios : scénario (A, B, C) -> (variables avant sélection, critère moyen, gain, marge).
    for cle, debut in (("scenarios_note", "LogisticAT : 3 configurations"), ("scenarios_niveau", "Modèle de la comparaison : Régression logistique pondérée")):
        entetes, lignes = un_seul(par_precedent(debut), debut)
        resultats[cle] = {
            ligne[0][0]: (
                int(ligne[colonne(entetes, "Variables avant sélection")]),
                nombre(ligne[colonne(entetes, "Critère moyen")]),
                nombre(ligne[colonne(entetes, "Gain")]),
                nombre(ligne[colonne(entetes, "Marge d'incertitude")]),
            )
            for ligne in lignes
        }

    # Jeu de test pour la note : modèle -> MAE de test.
    entetes, lignes = un_seul([t for t in tableaux if any(e.startswith("MAE sur le jeu de test") for e in t[1])], "MAE sur le jeu de test")
    resultats["test_note"] = {ligne[0]: nombre(ligne[colonne(entetes, "MAE sur le jeu de test")]) for ligne in lignes}
    resultats["cv_note_modele_retenu"] = {ligne[0]: nombre(ligne[colonne(entetes, "MAE moyenne en validation croisée")]) for ligne in lignes}

    # Niveau déduit de la note : (validation croisée, test) pour le modèle retenu et la référence.
    entetes, lignes = un_seul(
        [t for t in tableaux if any(e.startswith("Exactitude équilibrée sur le jeu de test") for e in t[1])], "Exactitude équilibrée sur le jeu de test"
    )
    resultats["niveau_deduit"] = {
        ligne[0]: (
            nombre(ligne[colonne(entetes, "Exactitude équilibrée moyenne en validation croisée")]),
            nombre(ligne[colonne(entetes, "Exactitude équilibrée sur le jeu de test")]),
        )
        for ligne in lignes
    }

    # Surapprentissage : (objectif, modèle, scénario) -> (entraînement, validation, écart, marge, décision).
    entetes, lignes = un_seul([t for t in tableaux if any(e.startswith("Critère moyen sur l'entraînement") for e in t[1])], "surapprentissage")
    resultats["surapprentissage"] = {
        (ligne[0], ligne[1], ligne[2]): (
            nombre(ligne[colonne(entetes, "Critère moyen sur l'entraînement")]),
            nombre(ligne[colonne(entetes, "Critère moyen sur la validation")]),
            nombre(ligne[colonne(entetes, "Écart")]),
            nombre(ligne[colonne(entetes, "Marge d'incertitude de l'écart")]),
            ligne[colonne(entetes, "Décision")],
        )
        for ligne in lignes
    }
    # Le tableau du notebook 06 compte les indicateurs candidats ; le scénario C réel n'a que les indicateurs gardés (notebook 05).
    resultats["scenario_c"] = lire_selection_des_indicateurs()
    return resultats


# ----------------------------------------------------------------------------------------
# 2. FIGURES
# ----------------------------------------------------------------------------------------

def virgule(valeur, decimales=3):
    """Écrit un nombre avec la virgule décimale."""
    return formater_decimal(valeur, decimales)


def tracer_barres_horizontales(ax, lignes, titre, couleur_test=ORANGE):
    """Une ligne par modèle : barre pleine pour le modèle retenu, barre vide à contour bleu pour les autres, barre orange pour le jeu de test.

    lignes : liste de dictionnaires {nom, validation, test (ou None), retenu (booléen)}.
    """
    hauteur = 0.32
    for position, ligne in enumerate(lignes):
        pleine = ligne["retenu"]
        ax.barh(
            position - 0.18,
            ligne["validation"],
            height=hauteur,
            facecolor=BLEU if pleine else "white",
            edgecolor=BLEU,
            linewidth=1.6,
            zorder=3,
        )
        ax.text(ligne["validation"] + 0.012, position - 0.18, virgule(ligne["validation"]), va="center", fontsize=8, color=TEXTE, zorder=4)
        if ligne["test"] is not None:
            ax.barh(position + 0.18, ligne["test"], height=hauteur, facecolor=couleur_test, edgecolor=couleur_test, linewidth=1.6, zorder=3)
            ax.text(ligne["test"] + 0.012, position + 0.18, virgule(ligne["test"]), va="center", fontsize=8, color=TEXTE, zorder=4)
    ax.set_yticks(range(len(lignes)), [ligne["nom"] for ligne in lignes])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda valeur, _: virgule(valeur, 2)))
    ax.grid(axis="x", color=QUADRILLAGE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title(titre)


def tracer_comparaison_modeles(valeurs, fichier):
    """Figure : tous les modèles comparés, en validation croisée (350 observations) puis sur le jeu de test (150 observations)."""
    cv_note = valeurs["note"]
    test_note = valeurs["test_note"]
    ordre_note = sorted(cv_note, key=lambda nom: cv_note[nom])  # du meilleur (MAE la plus petite) au moins bon
    lignes_note = [
        {
            "nom": nom + (" (retenu)" if nom == "LogisticAT" else ""),
            "validation": cv_note[nom],
            "test": test_note.get(nom),
            "retenu": nom == "LogisticAT",
        }
        for nom in ordre_note
    ]

    cv_niveau = valeurs["niveau"]
    deduit = valeurs["niveau_deduit"]
    lignes_niveau = [
        {"nom": "LogisticAT : niveau déduit\nde la note (retenu)", "validation": deduit["LogisticAT"][0], "test": deduit["LogisticAT"][1], "retenu": True},
        {
            "nom": "Régression logistique\npondérée (écartée)",
            "validation": cv_niveau["Régression logistique pondérée"],
            "test": None,
            "retenu": False,
        },
        {
            "nom": "Forêt peu profonde\npondérée (écartée)",
            "validation": cv_niveau["Forêt peu profonde pondérée"],
            "test": None,
            "retenu": False,
        },
        {
            "nom": REFERENCE_NIVEAU,
            "validation": cv_niveau["Référence (classe majoritaire)"],
            "test": deduit["Référence (médiane)"][1],
            "retenu": False,
        },
    ]
    lignes_note = [{**ligne, "nom": ligne["nom"].replace("Référence (médiane)", REFERENCE_NOTE)} for ligne in lignes_note]

    with plt.rc_context(STYLE):
        fig, (ax_note, ax_niveau) = plt.subplots(1, 2, figsize=(11.6, 4.5), layout="constrained")
        tracer_barres_horizontales(ax_note, lignes_note, "Note de satisfaction globale (1 à 5), scénario B\nMAE en points de note (plus petite = meilleure)")
        tracer_barres_horizontales(
            ax_niveau,
            lignes_niveau,
            "Niveau de satisfaction (élevée ou non), scénario B\nExactitude équilibrée (plus grande = meilleure)",
        )
        fig.legend(
            handles=[
                Patch(facecolor=BLEU, edgecolor=BLEU, label="Validation croisée (350 observations), modèle retenu"),
                Patch(facecolor="white", edgecolor=BLEU, linewidth=1.6, label="Validation croisée (350 observations), autre modèle ou référence"),
                Patch(facecolor=ORANGE, edgecolor=ORANGE, label="Jeu de test (150 observations), évalué pour le modèle retenu et sa référence seulement"),
            ],
            loc="outside lower center",
            ncol=1,
            frameon=False,
        )
        fig.savefig(fichier, dpi=RESOLUTION)
        plt.close(fig)


def tracer_comparaison_scenarios(valeurs, fichier):
    """Figure : scénarios A, B et C, en validation croisée, pour la note (LogisticAT) et pour le niveau (régression logistique pondérée)."""
    description = {
        "A": "profil du répondant\net usage d'Amazon",
        "B": "A + 9 notes de la\ngrille + note du\nservice client +\nrecours ou non",
        "C": "B + indicateurs de\nthèmes gardés",
    }
    panneaux = [
        {
            "cle": "scenarios_note",
            "titre": "Note de satisfaction globale : MAE de LogisticAT\n(plus petite = meilleure)",
            "reference": valeurs["note"]["Référence (médiane)"],
            "texte_reference": REFERENCE_NOTE,
            "retenu": "B",
            "annotation": None,
        },
        {
            "cle": "scenarios_niveau",
            "titre": "Niveau de satisfaction : exactitude équilibrée de la\nrégression logistique pondérée (plus grande = meilleure)",
            "reference": valeurs["niveau"]["Référence (classe majoritaire)"],
            "texte_reference": REFERENCE_NIVEAU,
            "retenu": None,
            "annotation": "Aucune configuration retenue : toutes présentent un signe de surapprentissage.",
        },
    ]
    note_c = valeurs["scenarios_note"]["C"]
    panneaux[0]["annotation"] = (
        f"B est retenu : l'avantage de C ({virgule(note_c[2], 3)}) reste sous la marge d'incertitude ({virgule(note_c[3], 3)})."
    )

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")
        for ax, panneau in zip(axes, panneaux):
            donnees = valeurs[panneau["cle"]]
            lettres = ["A", "B", "C"]
            nombres_de_variables = {lettre: donnees[lettre][0] for lettre in ("A", "B")}
            nombres_de_variables["C"] = valeurs["scenario_c"]["nb_variables"]
            for position, lettre in enumerate(lettres):
                nb_variables, critere, _, _ = donnees[lettre]
                pleine = lettre == panneau["retenu"]
                ax.bar(position, critere, width=0.5, facecolor=BLEU if pleine else "white", edgecolor=BLEU, linewidth=1.6, zorder=3)
                ax.text(position, critere + 0.015, virgule(critere), ha="center", va="bottom", fontsize=8.5, color=TEXTE, zorder=4)
            ax.axhline(panneau["reference"], color=GRIS, linestyle="--", linewidth=1.3, zorder=2)
            ax.text(
                2.32,
                panneau["reference"] + 0.015,
                f"{panneau['texte_reference']}\n{virgule(panneau['reference'])}",
                ha="left",
                va="bottom",
                fontsize=8,
                color=TEXTE_SECONDAIRE,
            )
            ax.set_xticks(
                range(3),
                [f"{lettre}\n{description[lettre]}\n{nombres_de_variables[lettre]} variables" for lettre in lettres],
            )
            ax.set_xlim(-0.6, 3.0)
            ax.set_ylim(0, 1.18)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda valeur, _: virgule(valeur, 2)))
            ax.grid(axis="y", color=QUADRILLAGE, linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", length=0, labelsize=8)
            ax.set_title(panneau["titre"])
            ax.text(-0.55, 1.15, textwrap.fill(panneau["annotation"], 56), ha="left", va="top", fontsize=8.5, color=TEXTE_SECONDAIRE)
        fig.legend(
            handles=[
                Patch(facecolor=BLEU, edgecolor=BLEU, label="Configuration retenue"),
                Patch(facecolor="white", edgecolor=BLEU, linewidth=1.6, label="Configuration comparée, non retenue"),
                Line2D([], [], color=GRIS, linestyle="--", linewidth=1.3, label="Référence sans variable explicative (prédiction indiquée sur chaque graphique)"),
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
        fig.savefig(fichier, dpi=RESOLUTION)
        plt.close(fig)


def probabilites_de_l_exemple():
    """Probabilités des cinq notes et note prédite pour l'observation d'exemple, avec le modèle enregistré."""
    from sources.config import FICHIER_MODELE_NOTE, FICHIER_REFERENCE_EXPLICATION
    from sources.explicabilite import charger_reference
    from sources.modelisation import charger_modele

    enregistre = charger_modele(FICHIER_MODELE_NOTE)
    reference = charger_reference(FICHIER_REFERENCE_EXPLICATION)["reference"]
    observation = reference.iloc[[INDICE_EXEMPLE]][enregistre["variables"]]
    modele = enregistre["modele"]
    return modele.predict_proba(observation)[0], list(modele.classes_), int(modele.predict(observation)[0])


def tracer_probabilites(probabilites, classes, note_predite, fichier):
    """Figure : probabilité de chaque note, probabilités cumulées et seuil de 50 %, pour une observation dont la note prédite n'est pas la plus probable."""
    cumulees = probabilites.cumsum()
    position_predite = classes.index(note_predite)
    position_probable = int(probabilites.argmax())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
        couleurs = [ORANGE if position == position_predite else BLEU for position in range(len(classes))]
        ax.bar(range(len(classes)), probabilites, color=couleurs, width=0.55, zorder=3)
        ax.axhline(0.5, color=GRIS, linestyle="--", linewidth=1.2, zorder=2)
        ax.plot(range(len(classes)), cumulees, color=BLEU_FONCE, linewidth=1.6, marker="o", markersize=4, zorder=4)
        ax.plot(
            [position_predite],
            [cumulees[position_predite]],
            linestyle="none",
            marker="o",
            markersize=11,
            markerfacecolor="none",
            markeredgecolor=BLEU_FONCE,
            markeredgewidth=1.8,
            zorder=5,
        )
        ax.text(
            position_predite - 0.12,
            cumulees[position_predite] + 0.07,
            f"somme des notes 1 à {note_predite} : {formater_pourcentage(cumulees[position_predite])}",
            ha="right",
            va="center",
            fontsize=8.5,
            color=BLEU_FONCE,
            zorder=6,
        )
        ax.text(
            position_probable,
            probabilites[position_probable] / 2,
            "note la plus probable",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
            color="white",
            zorder=6,
        )
        ax.set_xticks(
            range(len(classes)),
            [f"{classe}\n{formater_pourcentage(probabilite)}" for classe, probabilite in zip(classes, probabilites)],
        )
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(0, 1.14)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda valeur, _: f"{round(100 * valeur)} %"))
        ax.grid(axis="y", color=QUADRILLAGE, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Note de satisfaction globale (et probabilité de cette note)")
        ax.set_ylabel("Probabilité")
        ax.set_title("Probabilités des cinq notes pour une observation d'apprentissage")
        fig.legend(
            handles=[
                Patch(color=BLEU, label="Probabilité de chaque note"),
                Patch(color=ORANGE, label=f"Note prédite : {note_predite}"),
                Line2D([], [], color=BLEU_FONCE, linewidth=1.6, marker="o", markersize=4, label="Probabilité cumulée"),
                Line2D([], [], color=GRIS, linestyle="--", linewidth=1.2, label="Seuil de 50 %"),
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
        fig.savefig(fichier, dpi=RESOLUTION)
        plt.close(fig)


FICHIER_QUESTIONNAIRE = RACINE / "questionnaire" / "questionnaire.md"
FICHIER_ANONYMISE = RACINE / "donnees" / "raw" / "soumissions_anonymisees.csv"
NOTEBOOK_EXPLICABILITE = DOSSIER_NOTEBOOKS / "07_explicabilite.ipynb"


def valeurs_de_la_chaine():
    """Nombres du schéma de la chaîne de traitement : questions (questionnaire.md), observations lues (CSV), puis apprentissage, test, variables, modèle (notebook 07)."""
    correspondance = re.search(r"(\d+) questions affichées", FICHIER_QUESTIONNAIRE.read_text(encoding="utf-8"))
    assert correspondance, "questionnaire/questionnaire.md ne dit plus « N questions affichées »."
    candidats = [(entetes, lignes) for _, entetes, lignes in tableaux_du_notebook(NOTEBOOK_EXPLICABILITE) if entetes[:1] == ["Modèle"] and "Observations d'apprentissage" in entetes]
    assert len(candidats) == 1, f"{len(candidats)} tableaux « Modèle expliqué » trouvés dans le notebook 07 (1 attendu) : le notebook a-t-il été rejoué ?"
    entetes, lignes = candidats[0]
    ligne = dict(zip(entetes, lignes[0]))
    apprentissage, test = int(ligne["Observations d'apprentissage"]), int(ligne["Observations de test"])
    return {
        "nb_questions": int(correspondance.group(1)),
        "nb_lues": len(charger_soumissions_brutes(FICHIER_ANONYMISE)),
        "nb_conservees": apprentissage + test,
        "nb_apprentissage": apprentissage,
        "nb_test": test,
        "nb_variables": int(ligne["Variables d'entrée"]),
        "modele": ligne["Modèle"],
        "scenario": ligne["Scénario"],
    }


def tracer_chaine_de_traitement(valeurs, fichier):
    """Schéma des neuf étapes, du questionnaire à l'application ; en bleu les étapes réalisées dans un notebook, en orange les autres."""
    etapes = [
        ("1. Questionnaire", f"Google Forms\n{valeurs['nb_questions']} questions", ORANGE),
        ("2. Collecte", f"notebook 01\n{valeurs['nb_lues']} observations", BLEU),
        ("3. Exploration", "notebook 02\nanomalies repérées", BLEU),
        ("4. Nettoyage", f"notebook 03\n{valeurs['nb_conservees']} observations", BLEU),
        ("5. Analyse", "notebook 04\nfacteurs associés", BLEU),
        ("6. Préparation", f"notebook 05\n{valeurs['nb_apprentissage']} apprentissage, {valeurs['nb_test']} test", BLEU),
        ("7. Modélisation", f"notebook 06\n{valeurs['modele']}, scénario {valeurs['scenario']}", BLEU),
        ("8. SHAP", f"notebook 07\ncontribution de {valeurs['nb_variables']} variables", BLEU),
        ("9. Application", "application/ : Streamlit\nnote prédite + explication", ORANGE),
    ]
    largeur_figure, hauteur_figure = 13.75, 4.97
    largeur, hauteur, hauteur_entete, pas, marge = 2.41, 1.2, 0.45, 2.62, 0.32
    haut_des_lignes = (1.25, 3.12)  # distance entre le haut de la figure et le haut de chaque rangée de boîtes
    fleche = {"arrowstyle": "-|>", "color": TEXTE_SECONDAIRE, "lw": 2.4, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 13}

    def boite(indice):
        """(x gauche, y bas) de la boîte de l'étape ; cinq étapes sur la première rangée, quatre sur la seconde."""
        return marge + pas * (indice % 5), hauteur_figure - haut_des_lignes[indice // 5] - hauteur

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(largeur_figure, hauteur_figure))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, largeur_figure)
        ax.set_ylim(0, hauteur_figure)
        ax.axis("off")
        ax.text(0.33, hauteur_figure - 0.38, "Chaîne de traitement du projet", fontsize=15, fontweight="bold", va="center", ha="left")
        for x_carre, couleur, texte in ((6.71, BLEU, "étape réalisée dans un notebook"), (10.1, ORANGE, "étape hors notebook")):
            ax.add_patch(FancyBboxPatch((x_carre, hauteur_figure - 0.59), 0.25, 0.25, boxstyle="round,pad=0,rounding_size=0.05", facecolor=couleur, edgecolor="none"))
            ax.text(x_carre + 0.33, hauteur_figure - 0.465, texte, fontsize=10.5, va="center", ha="left")
        for indice, (titre, texte, couleur) in enumerate(etapes):
            x, y = boite(indice)
            cadre = FancyBboxPatch((x, y), largeur, hauteur, boxstyle="round,pad=0,rounding_size=0.1", facecolor="white", edgecolor=couleur, linewidth=2.2, zorder=2)
            ax.add_patch(cadre)
            entete = Rectangle((x, y + hauteur - hauteur_entete), largeur, hauteur_entete, facecolor=couleur, edgecolor="none", zorder=3)
            ax.add_patch(entete)
            entete.set_clip_path(cadre)
            ax.text(x + largeur / 2, y + hauteur - hauteur_entete / 2, titre, color="white", fontsize=12.5, fontweight="bold", ha="center", va="center", zorder=4)
            ax.text(x + largeur / 2, y + (hauteur - hauteur_entete) / 2, texte, fontsize=10, ha="center", va="center", linespacing=1.5, zorder=4)
        for indice in (0, 1, 2, 3, 5, 6, 7):  # flèches horizontales à l'intérieur d'une rangée
            x, y = boite(indice)
            milieu = y + (hauteur - hauteur_entete) / 2
            ax.annotate("", xy=(x + pas - 0.03, milieu), xytext=(x + largeur + 0.03, milieu), arrowprops=fleche, zorder=1)
        # De l'étape 5 (fin de la première rangée) à l'étape 6 (début de la seconde).
        x_cinq, y_cinq = boite(4)
        x_six, y_six = boite(5)
        niveau = (y_cinq + y_six + hauteur) / 2
        ax.plot([x_cinq + largeur / 2, x_cinq + largeur / 2, x_six + largeur / 2], [y_cinq - 0.02, niveau, niveau], color=TEXTE_SECONDAIRE, lw=2.4, solid_capstyle="butt", zorder=1)
        ax.annotate("", xy=(x_six + largeur / 2, y_six + hauteur + 0.03), xytext=(x_six + largeur / 2, niveau), arrowprops=fleche, zorder=1)
        fig.savefig(fichier, dpi=RESOLUTION)
        plt.close(fig)


def images_du_notebook(nom_notebook):
    """Images PNG des sorties du notebook (octets), dans l'ordre d'apparition."""
    notebook = json.loads((DOSSIER_NOTEBOOKS / f"{nom_notebook}.ipynb").read_text(encoding="utf-8"))
    images = []
    for cellule in notebook["cells"]:
        for sortie in cellule.get("outputs", []):
            png = sortie.get("data", {}).get("image/png")
            if png is not None:
                images.append(base64.b64decode("".join(png) if isinstance(png, list) else png))
    return images


def copier_figures_des_notebooks():
    """Copie dans rapports/figures/ les images de FIGURES_DES_NOTEBOOKS (octets identiques à ceux des sorties des notebooks)."""
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    for fichier, (nom_notebook, rang) in FIGURES_DES_NOTEBOOKS.items():
        images = images_du_notebook(nom_notebook)
        if rang >= len(images):
            raise SystemExit(f"{nom_notebook} ne contient que {len(images)} images : {fichier} (rang {rang}) est introuvable.")
        (DOSSIER_FIGURES / fichier).write_bytes(images[rang])


def main():
    copier_figures_des_notebooks()
    valeurs = valeurs_du_notebook()
    tracer_comparaison_modeles(valeurs, DOSSIER_FIGURES / "comparaison_modeles.png")
    tracer_comparaison_scenarios(valeurs, DOSSIER_FIGURES / "comparaison_scenarios.png")
    probabilites, classes, note_predite = probabilites_de_l_exemple()
    tracer_probabilites(probabilites, classes, note_predite, DOSSIER_FIGURES / "probabilites_cinq_notes.png")
    tracer_chaine_de_traitement(valeurs_de_la_chaine(), DOSSIER_FIGURES / "chaine_de_traitement.png")
    print(
        f"Figures à jour dans rapports/figures/ : {len(FIGURES_DES_NOTEBOOKS)} copiées des notebooks, 4 tracées "
        "(comparaison_modeles, comparaison_scenarios, probabilites_cinq_notes, chaine_de_traitement)."
    )


if __name__ == "__main__":
    main()

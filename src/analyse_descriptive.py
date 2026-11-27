"""
analyse_descriptive.py : description des soumissions nettoyées (notes, profil et usage des répondants, corrélations,
service client, intention de réutilisation, commentaires libres).

Toutes les fonctions reçoivent le DataFrame rendu par nettoyage.nettoyer_soumissions et ne le modifient jamais.
Elles décrivent les données : aucune règle de nettoyage n'est changée et rien n'est appris pour un modèle.

Les mêmes outils servent à toutes les analyses, pour que chacune ait les mêmes tableaux, les mêmes termes et les mêmes phrases :
- la répartition et les indicateurs d'une question notée de 1 à 5 (repartition_question_notee, indicateurs_question_notee) ;
- un seul tableau pour comparer la satisfaction globale entre groupes de répondants (COLONNES_COMPARAISON) : profil, usage,
  recours au service client, intention de réutilisation et thèmes des commentaires ;
- la corrélation de Spearman entre la satisfaction globale et une autre mesure ;
- les phrases des constats (niveaux, médiane et mode, plus grand écart entre groupes, corrélation).

Les variables candidates sont rangées en deux familles définies dans config.py : le profil (qui est le répondant) et l'usage
(comment il utilise Amazon). Une section décrit la récence de la dernière commande, variable d'usage dérivée de
date_derniere_commande et de l'horodateur, et une autre mesure la relation de chaque variable candidate avec la satisfaction globale : ce sont des associations observées, qui ne servent
jamais à retenir ou à écarter une variable d'après un coefficient seul (la sélection argumentée vient après l'analyse).

Valeurs manquantes ou invalides : une seule politique pour tous les tableaux, graphiques et calculs.
- Aucune valeur n'est imputée ni remplacée par 0, et aucune soumission n'est retirée : l'imputation relève de la préparation des données.
- Une valeur invalide (non convertible, hors plage, décimale quand un entier est attendu) est traitée comme une valeur manquante :
  elle est exclue des calculs (le nettoyage s'arrête s'il en reste, donc un DataFrame nettoyé n'en contient aucune).
- Chaque indicateur se calcule sur les soumissions qui ont une valeur valide pour la ou les variables concernées : le nombre de valeurs valides (n)
  est la base des parts, et les valeurs manquantes sont comptées à part, jamais comme une modalité ni comme 0 (leur part est « non applicable »).
- Pour deux variables étudiées ensemble, seules les soumissions où les deux valeurs sont valides sont utilisées.
- Exception voulue : une variable dérivée qui est renseignée pour toutes les soumissions (a_contacte_assistance, situations de commentaires) a toutes
  les soumissions pour base, car l'absence de note du service client ou de commentaire est une information, pas une valeur manquante.

Les commentaires libres ne sont jamais renvoyés tels quels : seuls des effectifs et des parts le sont.
Les thèmes, leur couverture par la grille, les seuils de qualification et l'écart minimal entre points forts et points faibles
sont définis une seule fois, dans config.py.
"""

import re
import unicodedata
from functools import lru_cache
from itertools import combinations
from math import sqrt
from numbers import Integral

import pandas as pd

from src.collecte import convertir_reponses_en_codes
from src.config import (
    BORNES_TRANCHES_AGE,
    BORNES_TRANCHES_RECENCE_JOURS,
    CODES_REPONSES,
    COLONNE_A_CONTACTE_ASSISTANCE,
    COLONNE_CIBLE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    COMMENTAIRES_SANS_THEME,
    COUVERTURE_THEMES_PAR_LA_GRILLE,
    ECART_MINIMAL_THEMES_FORTS_FAIBLES,
    ECHELLE_MAX,
    ECHELLE_MIN,
    EFFECTIF_MINIMAL_COMPARAISON_GROUPES,
    ETIQUETTES_QUALIFICATION_CORRELATION,
    ETIQUETTES_TRANCHES_AGE,
    ETIQUETTES_TRANCHES_RECENCE,
    NATURE_QUALITATIVE_NOMINALE,
    NATURES_VARIABLES,
    NATURES_VARIABLES_DERIVEES,
    NIVEAUX_COUVERTURE,
    ORDRE_ORDINAL,
    SEUIL_SATISFACTION,
    SEUILS_QUALIFICATION_CORRELATION,
    THEMES_COMMENTAIRES,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_ORDINALES_LIKERT,
    VARIABLES_PROFIL,
    VARIABLES_QUALITATIVES,
    VARIABLES_QUALITATIVES_ORDINALES,
    VARIABLES_QUANTITATIVES,
    VARIABLES_TEXTUELLES,
    VARIABLES_USAGE,
)
from src.exploration_initiale import (
    _classer_valeurs,
    _extraire_valeurs_valides,
    convertir_colonnes_numeriques,
)


# ----------------------------------------------------------------------------------------
# CONSTANTES DE PRÉSENTATION
# ----------------------------------------------------------------------------------------

NIVEAU_FAIBLE = "faible à modérée"
NIVEAU_ELEVE = "élevée"

COLONNE_MOYENNE_CRITERES = "moyenne_criteres"
COLONNE_TRANCHE_AGE = "tranche_age"
COLONNE_TRANCHE_RECENCE = "tranche_recence"
TEXTE_NON_CALCULABLE = "non calculable"
TEXTE_NON_APPLICABLE = "—"

POINTS_FORTS = "points_forts"
POINTS_FAIBLES = "points_faibles"

# Note du service client : question facultative, posée aux seuls répondants qui l'ont contacté.
# Elle n'entre jamais dans la moyenne des neuf critères de la grille (VARIABLES_GRILLE_EVALUATION).
COLONNE_SERVICE_CLIENT = "note_assistance"

SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE = "note du service client renseignée"
SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE = "note du service client non renseignée"
SITUATIONS_SERVICE_CLIENT = [
    SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE,
    SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE,
]

# Intention de réutilisation : question notée de 1 (certainement pas) à 5 (certainement) ; le questionnaire ne nomme que
# les deux extrémités. Exclue des variables explicatives (config.py : COLONNES_EXCLUES), elle est étudiée ici comme le service client.
COLONNE_INTENTION = "intention_reutilisation"

# Tableau commun à toutes les comparaisons de la satisfaction globale entre groupes de répondants.
# variable : ce qui définit les groupes ; modalite : un groupe ; effectif : soumissions du groupe dont la satisfaction globale
# est valide ; mediane, part_elevee, part_faible_a_moderee : calculées sur elles ; comparable : « oui » si le groupe atteint
# l'effectif minimal de config.py.
COLONNES_COMPARAISON = [
    "variable",
    "modalite",
    "effectif",
    "mediane",
    "part_elevee",
    "part_faible_a_moderee",
    "comparable",
]

# Deux groupes de répondants selon le recours au service client : avec recours = a une note valide du service client.
# La variable porte le nom de la variable dérivée a_contacte_assistance (config.py) : 0 = sans recours, 1 = avec recours.
VARIABLE_RECOURS = COLONNE_A_CONTACTE_ASSISTANCE
GROUPE_SANS_RECOURS = "sans recours au service client"
GROUPE_AVEC_RECOURS = "avec recours au service client"

# Deux groupes de répondants selon qu'un thème est repéré ou non dans leur commentaire.
GROUPE_THEME_REPERE = "thème repéré"
GROUPE_THEME_NON_REPERE = "thème non repéré"

SITUATION_AUCUN = "aucun commentaire"
SITUATION_FORTS_SEULEMENT = "points forts seulement"
SITUATION_FAIBLES_SEULEMENT = "points faibles seulement"
SITUATION_LES_DEUX = "points forts et points faibles"
SITUATIONS_COMMENTAIRES = [
    SITUATION_AUCUN,
    SITUATION_FORTS_SEULEMENT,
    SITUATION_FAIBLES_SEULEMENT,
    SITUATION_LES_DEUX,
]

NOMS_COMMENTAIRES = {POINTS_FORTS: "points forts", POINTS_FAIBLES: "points faibles"}

# Comparaison des parts d'un thème dans les points forts et dans les points faibles.
LECTURE_THEME_FORT = "davantage cité comme point fort"
LECTURE_THEME_FAIBLE = "davantage cité comme point faible"
LECTURE_THEME_DEUX = "cité dans les deux, à parts comparables"
LECTURE_THEME_AUCUN = "non repéré dans les commentaires"
LECTURES_THEMES = [LECTURE_THEME_FORT, LECTURE_THEME_FAIBLE, LECTURE_THEME_DEUX, LECTURE_THEME_AUCUN]

# Variables de profil et d'usage (config.py) selon leur nature. Les variables qualitatives sont décrites par leurs modalités, les
# variables quantitatives (comptages et mesures : VARIABLES_QUANTITATIVES) par leurs statistiques ; l'aisance numérique est une note de
# type Likert (ordinale), décrite avec les autres notes (section 1). La récence de la dernière commande est dérivée de
# date_derniere_commande : elle est décrite à part.
VARIABLES_QUALITATIVES_PROFIL = [variable for variable in VARIABLES_PROFIL if variable in VARIABLES_QUALITATIVES]
VARIABLES_QUALITATIVES_USAGE = [variable for variable in VARIABLES_USAGE if variable in VARIABLES_QUALITATIVES]
VARIABLES_NUMERIQUES_PROFIL = [variable for variable in VARIABLES_PROFIL if variable in VARIABLES_QUANTITATIVES]
VARIABLES_NUMERIQUES_USAGE = [variable for variable in VARIABLES_USAGE if variable in VARIABLES_QUANTITATIVES]
VARIABLES_NUMERIQUES_HORS_NOTES = VARIABLES_NUMERIQUES_PROFIL + VARIABLES_NUMERIQUES_USAGE

# Relation de chaque variable candidate avec la satisfaction globale : les variables sont présentées par groupe, profil puis usage
# (comme dans les sections 2 et 3 du notebook), puis les évaluations de la grille et l'assistance. Les commentaires libres sont étudiés
# à part (thèmes) ; la date de la dernière commande est remplacée par sa récence ; la note du service client est suivie de la variable
# dérivée a_contacte_assistance.
GROUPES_VARIABLES_CANDIDATES = [
    ("profil", VARIABLES_PROFIL),
    ("usage", VARIABLES_USAGE),
    ("évaluations de la grille", VARIABLES_GRILLE_EVALUATION),
    ("assistance", ["note_assistance", COLONNE_A_CONTACTE_ASSISTANCE]),
]

# Variables notées de 1 à 5 dont la satisfaction globale est comparée entre les cinq notes (satisfaction_selon_notes_evaluations) :
# les neuf critères de la grille et la note du service client. L'aisance numérique, autre note de 1 à 5, est une variable de profil :
# elle est comparée entre ses cinq notes avec les autres variables de profil (satisfaction_selon_profil).
VARIABLES_NOTEES_EVALUATIONS = list(VARIABLES_GRILLE_EVALUATION) + ["note_assistance"]

# Noms lisibles, dans une phrase, des variables de comparaison dont le nom de colonne ne se lit pas tel quel ; les autres variables gardent
# leur nom sans tirets bas.
NOMS_VARIABLES_COMPARAISON = {
    COLONNE_TRANCHE_AGE: "la tranche d'âge",
    COLONNE_TRANCHE_RECENCE: "la tranche de récence de la dernière commande",
    "aisance_numerique": "l'aisance numérique",
}

MESURE_SPEARMAN = "corrélation de Spearman"
MESURE_ECART = "écart de satisfaction élevée entre groupes"

COLONNES_RELATION_CANDIDATES = [
    "groupe",
    "variable",
    "nature",
    "effectif_exploitable",
    "valeurs_manquantes",
    "mesure",
    "rho",
    "qualification",
    "sens",
    "ecart_part_elevee",
    "groupe_haut",
    "part_haut",
    "groupe_bas",
    "part_bas",
    "association_observee",
]


# ----------------------------------------------------------------------------------------
# OUTILS INTERNES
# ----------------------------------------------------------------------------------------

def _part(nombre, total):
    """Calcule une part, égale à 0 quand il n'y a aucune soumission."""
    return nombre / total if total else 0.0


def _serie_tranches_age(soumissions):
    """Classe l'âge de chaque soumission dans les tranches de config.py ; les âges invalides n'ont pas de tranche."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    ages = numeriques["age"]
    hors_bornes, non_entiers = _classer_valeurs(ages, "age")

    ages_valides = ages.where(~(hors_bornes | non_entiers))
    return pd.cut(
        ages_valides,
        bins=BORNES_TRANCHES_AGE,
        labels=ETIQUETTES_TRANCHES_AGE,
        right=False,
    )


def valeurs_numeriques_valides(soumissions, variables=VARIABLES_QUANTITATIVES):
    """Garde les valeurs valides des variables quantitatives : renseignées, dans les limites et entières si un entier est attendu.

    Une valeur manquante, non convertible, hors plage ou décimale (quand un entier est attendu) devient manquante : c'est la même
    règle que pour les notes de 1 à 5. Le DataFrame renvoyé est indexé comme les soumissions et ne les modifie pas.
    """
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    return pd.DataFrame({variable: _extraire_valeurs_valides(numeriques, variable) for variable in variables}, index=soumissions.index)


def _repartition_en_tranches(tranches, etiquettes):
    """Compte les soumissions de chaque tranche, avec la part parmi celles qui ont une tranche et une ligne « sans_tranche » à part.

    tranches : la tranche de chaque soumission (manquante si la valeur est manquante ou invalide). La part se calcule sur les soumissions
    qui ont une tranche ; « sans_tranche » compte les autres et n'a pas de part (manquante) : ce n'est pas une modalité de la distribution.
    """
    effectifs = [int((tranches == etiquette).sum()) for etiquette in etiquettes]
    valides = sum(effectifs)

    return pd.DataFrame(
        {
            "tranche": etiquettes + ["sans_tranche"],
            "effectif": effectifs + [len(tranches) - valides],
            "part": [_part(effectif, valides) for effectif in effectifs] + [float("nan")],
        }
    )


def _notes_grille(soumissions):
    """Rassemble les notes valides des neuf critères de la grille ; une note invalide ou absente est manquante."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)

    return pd.DataFrame(
        {colonne: _extraire_valeurs_valides(numeriques, colonne) for colonne in VARIABLES_GRILLE_EVALUATION},
        index=soumissions.index,
    )


def _notes_valides(soumissions, colonne):
    """Garde les notes valides d'une colonne, indexées comme les soumissions reçues (une note invalide ou absente est manquante)."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    return _extraire_valeurs_valides(numeriques, colonne).reindex(soumissions.index)


def _notes_satisfaction(soumissions):
    """Garde les notes valides de satisfaction globale, indexées comme les soumissions reçues."""
    return _notes_valides(soumissions, COLONNE_CIBLE)


def _notes_service_client(soumissions):
    """Garde les notes valides du service client, indexées comme les soumissions reçues."""
    return _notes_valides(soumissions, COLONNE_SERVICE_CLIENT)


def _notes_intention(soumissions):
    """Garde les notes valides de l'intention de réutilisation, indexées comme les soumissions reçues."""
    return _notes_valides(soumissions, COLONNE_INTENTION)


def _repartition_notes(notes):
    """Compte les notes valides de 1 à 5, avec leur niveau et leur part parmi ces seules notes valides (une note manquante n'est comptée nulle part)."""
    echelle = list(range(ECHELLE_MIN, ECHELLE_MAX + 1))
    effectifs = [int((notes == note).sum()) for note in echelle]
    total = sum(effectifs)

    return pd.DataFrame(
        {
            "note": echelle,
            "niveau": [niveau_satisfaction(note) for note in echelle],
            "effectif": effectifs,
            "part": [_part(effectif, total) for effectif in effectifs],
        }
    )


def _nombre_francais(valeur, decimales):
    """Écrit un nombre avec la virgule décimale, pour les phrases des constats."""
    return f"{valeur:.{decimales}f}".replace(".", ",")


def _nombre_court(valeur):
    """Écrit un nombre avec la virgule décimale et sans zéro inutile (« 4 » ou « 3,5 »), pour les médianes et les modes des constats."""
    return f"{valeur:g}".replace(".", ",")


def _pourcentage(part):
    """Écrit une part (entre 0 et 1) en pourcentage avec une décimale, pour les phrases des constats."""
    return f"{_nombre_francais(100 * part, 1)} %"


def _accord(nombre, mot):
    """Écrit un nombre suivi d'un nom, au pluriel à partir de deux (« 1 soumission », « 2 soumissions »)."""
    return f"{nombre} {mot}{'s' if nombre > 1 else ''}"


def _points(valeur):
    """Écrit un écart en points de pourcentage (« 1,8 point », « 2,0 points ») : singulier tant que la valeur arrondie est inférieure à deux."""
    arrondie = round(valeur, 1)
    return f"{_nombre_francais(arrondie, 1)} point{'s' if abs(arrondie) >= 2 else ''}"


def _libelle(nom):
    """Rend lisible un nom de variable ou de modalité (les tirets bas deviennent des espaces)."""
    return str(nom).replace("_", " ")


# Modalités dont le nom lisible serait ambigu dans une phrase (« entre les deux (74,3 %) et ordinateur ») : le texte écrit leur nom complet.
LIBELLES_MODALITES_AMBIGUES = {"les_deux": "les deux équipements"}


def _nommer_modalite(modalite):
    """Rend lisible une modalité dans une phrase : son nom sans tirets bas, ou le nom complet prévu pour une modalité ambiguë."""
    return LIBELLES_MODALITES_AMBIGUES.get(modalite, _libelle(modalite))


def _nommer_variable_comparaison(variable):
    """Rend lisible, dans une phrase, une variable de comparaison (« la tranche d'âge », « l'aisance numérique », « statut professionnel »)."""
    return NOMS_VARIABLES_COMPARAISON.get(variable, _libelle(variable))


def _nommer_groupe_comparaison(groupe):
    """Rend lisible, dans une phrase, un groupe de comparaison : une note de 1 à 5 devient « la note 4 », les autres modalités sont nommées par _nommer_modalite."""
    if isinstance(groupe, Integral):
        return f"la note {groupe}"
    return _nommer_modalite(groupe)


def _modalites_attendues(variable):
    """Donne les modalités attendues d'une variable qualitative, dans l'ordre : l'ordre naturel d'une variable ordinale, sinon l'ordre des codes de config.py."""
    return ORDRE_ORDINAL.get(variable, list(CODES_REPONSES[variable].values()))


def _lignes_satisfaction_par_groupe(notes, variable, groupes):
    """Résume la satisfaction globale de chaque groupe d'une variable, sous la forme de COLONNES_COMPARAISON.

    notes : notes valides de satisfaction globale, indexées comme les soumissions ; groupes : liste de couples
    (modalité, masque booléen indexé comme les soumissions). L'effectif d'un groupe compte les soumissions du groupe dont la
    satisfaction globale est valide ; un groupe sans soumission a une médiane et des parts manquantes.
    Renvoie une ligne par groupe : un écart entre groupes est une association observée dans l'échantillon, jamais une cause.
    """
    lignes = []

    for modalite, masque in groupes:
        notes_du_groupe = notes[masque].dropna()
        effectif = len(notes_du_groupe)
        nombre_eleve = int((notes_du_groupe >= SEUIL_SATISFACTION).sum())

        lignes.append(
            {
                "variable": variable,
                "modalite": modalite,
                "effectif": effectif,
                "mediane": notes_du_groupe.median(),
                "part_elevee": nombre_eleve / effectif if effectif else float("nan"),
                "part_faible_a_moderee": (effectif - nombre_eleve) / effectif if effectif else float("nan"),
                "comparable": "oui" if effectif >= EFFECTIF_MINIMAL_COMPARAISON_GROUPES else "non",
            }
        )

    return lignes


def _themes_par_commentaire(soumissions, colonne):
    """Repère les thèmes de chaque commentaire renseigné d'une colonne : une liste de thèmes par commentaire, indexée comme les soumissions."""
    textes = _commentaires_renseignes(soumissions, colonne)
    return pd.Series([trouver_themes(texte) for texte in textes], index=textes.index, dtype=object)


def _phrase_niveaux(sujet, part_elevee, part_faible):
    """Écrit les parts de notes élevées et de notes faibles à modérées d'une question notée (pour les constats)."""
    return (
        f"{_pourcentage(part_elevee)} donnent une {sujet} {NIVEAU_ELEVE} (note de {SEUIL_SATISFACTION} à {ECHELLE_MAX}) et "
        f"{_pourcentage(part_faible)} une {sujet} {NIVEAU_FAIBLE} (note de {ECHELLE_MIN} à {SEUIL_SATISFACTION - 1})"
    )


def _phrase_mediane_mode(indicateurs):
    """Écrit la médiane et le mode d'une question notée (pour les constats)."""
    return f"la médiane est de {_nombre_court(indicateurs['mediane'])} et le mode de {_nombre_court(indicateurs['mode'])}"


# ----------------------------------------------------------------------------------------
# 1. DISTRIBUTIONS (NOTES, VARIABLES QUALITATIVES ET NUMÉRIQUES, TRANCHES D'ÂGE)
# ----------------------------------------------------------------------------------------

def tableau_notes(soumissions):
    """Compte la répartition des réponses de 1 à 5 de chaque question de type Likert, avec médiane et mode.

    Seules les valeurs valides sont comptées. Les valeurs manquantes sont comptées à part, avec l'indication
    « absence_autorisee » : « oui » pour une question facultative, « non » sinon. Les valeurs non convertibles ou hors plage
    ne sont comptées nulle part : le nettoyage vérifie qu'il n'en reste aucune.
    """
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    lignes = {}

    for colonne in VARIABLES_ORDINALES_LIKERT:
        valeurs = numeriques[colonne]
        hors_bornes, non_entiere = _classer_valeurs(valeurs, colonne)
        hors_plage = hors_bornes | non_entiere
        valides = valeurs[valeurs.notna() & ~hors_plage]

        ligne = {
            note: int((valides == note).sum())
            for note in range(ECHELLE_MIN, ECHELLE_MAX + 1)
        }
        ligne["manquantes"] = int(soumissions[colonne].isna().sum())
        ligne["absence_autorisee"] = "oui" if colonne in VARIABLES_FACULTATIVES else "non"
        ligne["mediane"] = valides.median()
        ligne["mode"] = valides.mode().min() if not valides.empty else float("nan")
        lignes[colonne] = ligne

    tableau = pd.DataFrame.from_dict(lignes, orient="index")
    tableau.index.name = "variable"
    return tableau


def tableau_qualitatives(soumissions, variables=VARIABLES_QUALITATIVES):
    """Compte les effectifs et proportions des modalités de variables qualitatives (par défaut toutes, sinon la liste donnée).

    La part d'une modalité se calcule sur les réponses valides de la variable (celles qui ont une modalité attendue). La ligne
    « manquante » compte les réponses absentes : elle n'a pas de part (manquante), car ce n'est pas une modalité de la distribution.
    Le notebook décrit ainsi les variables qualitatives du profil, puis celles de l'usage.
    """
    lignes = []

    for variable in variables:
        modalites = _modalites_attendues(variable)
        codes = convertir_reponses_en_codes(soumissions, variable)
        manquantes = soumissions[variable].isna()

        effectifs = [(modalite, int((codes == modalite).sum())) for modalite in modalites]
        valides = sum(effectif for _, effectif in effectifs)
        effectifs.append(("manquante", int(manquantes.sum())))

        for modalite, effectif in effectifs:
            lignes.append(
                {
                    "variable": variable,
                    "modalite": modalite,
                    "effectif": effectif,
                    "part": float("nan") if modalite == "manquante" else _part(effectif, valides),
                }
            )

    return pd.DataFrame(lignes)


def statistiques_numeriques(soumissions):
    """Calcule les statistiques descriptives des variables quantitatives (comptages et mesures : VARIABLES_QUANTITATIVES).

    Seules les valeurs valides sont utilisées (voir valeurs_numeriques_valides) : une valeur manquante, non convertible ou hors plage est
    exclue, et « n_valides » donne le nombre de valeurs utilisées. Les notes de type Likert sont ordinales : elles n'ont ni moyenne ni
    écart-type et se décrivent avec tableau_notes (effectifs, médiane, mode).
    """
    numeriques = valeurs_numeriques_valides(soumissions)
    lignes = {}

    for colonne in VARIABLES_QUANTITATIVES:
        valeurs = numeriques[colonne].dropna()
        lignes[colonne] = {
            "n_valides": len(valeurs),
            "moyenne": valeurs.mean(),
            "mediane": valeurs.median(),
            "ecart_type": valeurs.std(),
            "minimum": valeurs.min(),
            "q1": valeurs.quantile(0.25),
            "q3": valeurs.quantile(0.75),
            "maximum": valeurs.max(),
            "asymetrie": valeurs.skew(),
        }

    tableau = pd.DataFrame.from_dict(lignes, orient="index")
    tableau.index.name = "variable"
    return tableau


def repartition_tranches_age(soumissions):
    """Répartit les soumissions selon les tranches d'âge définies dans config.py.

    Regroupe dans « sans_tranche » les âges manquants, non convertibles, non entiers ou hors limites. Les parts se calculent sur les
    soumissions qui ont un âge valide ; « sans_tranche » n'a pas de part (voir _repartition_en_tranches).
    """
    return _repartition_en_tranches(_serie_tranches_age(soumissions), ETIQUETTES_TRANCHES_AGE)


def repartition_question_notee(soumissions, colonne):
    """Compte les soumissions de chaque note de 1 à 5 d'une question notée, avec son niveau et sa part.

    La part se calcule sur les seules soumissions dont la note est valide ; une note manquante n'est comptée nulle part.
    Les notes rares restent affichées avec leur effectif.
    """
    return _repartition_notes(_notes_valides(soumissions, colonne))


def indicateurs_question_notee(soumissions, colonne):
    """Résume une question notée de 1 à 5 : notes valides, réponses manquantes, médiane, mode, niveaux élevé et faible à modéré.

    Les effectifs et les parts de niveaux se calculent sur les notes valides ; une note est élevée à partir du seuil de config.py
    (le même pour toutes les questions notées). En cas d'égalité, le mode est la plus petite note. Les réponses manquantes sont les
    cellules vides du DataFrame ; « absence_autorisee » vaut « oui » pour une question facultative. Sans aucune note valide, la
    médiane, le mode et les parts sont manquants : l'absence de note n'est pas une mauvaise note.
    """
    notes = _notes_valides(soumissions, colonne).dropna()
    nombre = len(notes)
    nombre_eleve = int((notes >= SEUIL_SATISFACTION).sum())
    nombre_faible = nombre - nombre_eleve

    return {
        "n": nombre,
        "manquantes": int(soumissions[colonne].isna().sum()),
        "absence_autorisee": "oui" if colonne in VARIABLES_FACULTATIVES else "non",
        "mediane": notes.median(),
        "mode": notes.mode().min(),
        "effectif_eleve": nombre_eleve,
        "part_elevee": nombre_eleve / nombre if nombre else float("nan"),
        "effectif_faible": nombre_faible,
        "part_faible_a_moderee": nombre_faible / nombre if nombre else float("nan"),
    }


# ----------------------------------------------------------------------------------------
# 2. SATISFACTION GLOBALE
# ----------------------------------------------------------------------------------------

def niveau_satisfaction(note):
    """Donne le niveau d'une note de satisfaction globale : élevée si elle atteint le seuil de config.py, faible à modérée sinon."""
    return NIVEAU_ELEVE if note >= SEUIL_SATISFACTION else NIVEAU_FAIBLE


def repartition_satisfaction_globale(soumissions):
    """Compte les soumissions de chaque note de satisfaction globale, de 1 à 5, avec son niveau et sa part."""
    return repartition_question_notee(soumissions, COLONNE_CIBLE)


def indicateurs_satisfaction_globale(soumissions):
    """Résume la satisfaction globale (voir indicateurs_question_notee) : médiane, mode et parts de niveaux élevé et faible à modéré."""
    return indicateurs_question_notee(soumissions, COLONNE_CIBLE)


# ----------------------------------------------------------------------------------------
# 3. CORRÉLATIONS DE SPEARMAN
# ----------------------------------------------------------------------------------------

def qualifier_correlation(rho):
    """Qualifie la force d'une corrélation d'après sa valeur absolue et les seuils indicatifs de config.py."""
    if pd.isna(rho):
        return TEXTE_NON_CALCULABLE

    classe = sum(abs(rho) >= seuil for seuil in SEUILS_QUALIFICATION_CORRELATION)
    return ETIQUETTES_QUALIFICATION_CORRELATION[classe]


def correlation_spearman(premiere, seconde):
    """Calcule la corrélation de Spearman de deux séries sur les soumissions où les deux valeurs sont présentes.

    On garde les couples complets, on classe chaque série (rang moyen en cas d'ex æquo), puis on calcule la corrélation
    de Pearson des rangs. Renvoie la corrélation (manquante si elle n'est pas calculable) et le nombre de couples utilisés.
    """
    couples = pd.concat([premiere, seconde], axis=1).dropna()
    nombre = len(couples)

    if nombre < 2:
        return float("nan"), nombre

    rangs = couples.rank(method="average")
    ecarts_premiere = rangs.iloc[:, 0] - rangs.iloc[:, 0].mean()
    ecarts_seconde = rangs.iloc[:, 1] - rangs.iloc[:, 1].mean()
    denominateur = sqrt((ecarts_premiere**2).sum() * (ecarts_seconde**2).sum())

    # Une série dont toutes les valeurs sont identiques n'a pas de rang distinct : pas de corrélation.
    if denominateur == 0:
        return float("nan"), nombre

    rho = (ecarts_premiere * ecarts_seconde).sum() / denominateur
    return float(rho), nombre


def moyenne_criteres(soumissions):
    """Calcule la moyenne des neuf critères de la grille pour chaque soumission.

    La moyenne est manquante dès qu'une des neuf notes est manquante ou invalide : elle n'est jamais calculée sur moins de neuf notes.
    """
    moyenne = _notes_grille(soumissions).mean(axis=1, skipna=False)
    moyenne.name = COLONNE_MOYENNE_CRITERES
    return moyenne


def _correlation_avec_satisfaction(soumissions, autre):
    """Mesure le lien entre la satisfaction globale et une autre mesure (Spearman), avec sa qualification et son sens."""
    rho, nombre = correlation_spearman(_notes_satisfaction(soumissions), autre)

    if pd.isna(rho):
        sens = TEXTE_NON_CALCULABLE
    else:
        sens = "positive" if rho > 0 else "négative" if rho < 0 else "nulle"

    return {"n": nombre, "rho": rho, "qualification": qualifier_correlation(rho), "sens": sens}


def correlation_satisfaction_moyenne_criteres(soumissions):
    """Mesure le lien entre la satisfaction globale et la moyenne des neuf critères (Spearman), avec sa qualification."""
    return _correlation_avec_satisfaction(soumissions, moyenne_criteres(soumissions))


def moyenne_criteres_par_note(soumissions):
    """Résume la moyenne des neuf critères pour chaque note de satisfaction globale (effectif, médiane, quartiles)."""
    couples = pd.concat([_notes_satisfaction(soumissions), moyenne_criteres(soumissions)], axis=1).dropna()
    couples.columns = ["note", COLONNE_MOYENNE_CRITERES]
    lignes = []

    for note in range(ECHELLE_MIN, ECHELLE_MAX + 1):
        valeurs = couples.loc[couples["note"] == note, COLONNE_MOYENNE_CRITERES]
        lignes.append(
            {
                "note": note,
                "effectif": len(valeurs),
                "q1": valeurs.quantile(0.25),
                "mediane": valeurs.median(),
                "q3": valeurs.quantile(0.75),
            }
        )

    return pd.DataFrame(lignes)


def matrice_spearman_criteres(soumissions):
    """Calcule la matrice des corrélations de Spearman entre les neuf critères de la grille, deux à deux.

    Chaque corrélation utilise les soumissions où les deux notes sont présentes (voir correlation_spearman).
    """
    notes = _notes_grille(soumissions)
    criteres = list(notes.columns)
    matrice = pd.DataFrame(float("nan"), index=criteres, columns=criteres)

    for position, premier in enumerate(criteres):
        for second in criteres[position:]:
            rho, _ = correlation_spearman(notes[premier], notes[second])
            matrice.loc[premier, second] = rho
            matrice.loc[second, premier] = rho

    return matrice


def resumer_matrice_spearman(matrice):
    """Résume les corrélations entre critères distincts : plus faible, plus forte et présence de corrélations négatives."""
    paires = [
        (float(matrice.loc[premier, second]), premier, second)
        for premier, second in combinations(matrice.index, 2)
        if pd.notna(matrice.loc[premier, second])
    ]

    if not paires:
        return {"nombre_paires": 0}

    plus_faible = min(paires, key=lambda paire: paire[0])
    plus_forte = max(paires, key=lambda paire: paire[0])

    return {
        "nombre_paires": len(paires),
        "minimum": plus_faible[0],
        "paire_minimum": (plus_faible[1], plus_faible[2]),
        "maximum": plus_forte[0],
        "paire_maximum": (plus_forte[1], plus_forte[2]),
        "nombre_negatives_ou_nulles": sum(1 for rho, _, _ in paires if rho <= 0),
    }


# ----------------------------------------------------------------------------------------
# 4. SATISFACTION SELON LE PROFIL ET SELON L'USAGE
# ----------------------------------------------------------------------------------------

def _groupes_profil(soumissions):
    """Associe à chaque variable de profil la modalité de chaque soumission et la liste ordonnée des modalités.

    Dans l'ordre de VARIABLES_PROFIL (config.py) : l'âge entre par ses tranches (COLONNE_TRANCHE_AGE), l'aisance numérique par ses
    notes de 1 à 5, les variables qualitatives par leurs modalités.
    """
    groupes = {}

    for variable in VARIABLES_PROFIL:
        if variable == "age":
            groupes[COLONNE_TRANCHE_AGE] = (_serie_tranches_age(soumissions), ETIQUETTES_TRANCHES_AGE)
        elif variable in VARIABLES_ORDINALES_LIKERT:
            groupes[variable] = (_notes_valides(soumissions, variable), list(range(ECHELLE_MIN, ECHELLE_MAX + 1)))
        else:
            groupes[variable] = (convertir_reponses_en_codes(soumissions, variable), _modalites_attendues(variable))

    return groupes


def _groupes_usage(soumissions):
    """Associe à chaque variable d'usage qui forme des groupes la modalité de chaque soumission et la liste ordonnée des modalités.

    Dans l'ordre de VARIABLES_USAGE (config.py) : les variables qualitatives par leurs modalités, la récence de la dernière commande par
    ses tranches (COLONNE_TRANCHE_RECENCE). Le nombre de commandes, le nombre de problèmes et la durée d'une session n'ont pas de tranches
    dans config.py : ils ne forment pas de groupes, leur lien avec la satisfaction globale est mesuré par la corrélation de Spearman
    (relation_variables_candidates).
    """
    groupes = {}

    for variable in VARIABLES_USAGE:
        if variable == COLONNE_RECENCE_DERNIERE_COMMANDE:
            groupes[COLONNE_TRANCHE_RECENCE] = (_serie_tranches_recence(soumissions), ETIQUETTES_TRANCHES_RECENCE)
        elif variable in VARIABLES_QUALITATIVES:
            groupes[variable] = (convertir_reponses_en_codes(soumissions, variable), _modalites_attendues(variable))

    return groupes


def _satisfaction_selon_groupes(soumissions, groupes):
    """Compare la satisfaction globale entre les groupes de chaque variable (groupes : résultat de _groupes_profil ou _groupes_usage)."""
    notes = _notes_satisfaction(soumissions)
    lignes = []

    for variable, (valeurs, modalites) in groupes.items():
        lignes += _lignes_satisfaction_par_groupe(notes, variable, [(modalite, valeurs == modalite) for modalite in modalites])

    return pd.DataFrame(lignes, columns=COLONNES_COMPARAISON)


def satisfaction_selon_profil(soumissions):
    """Compare, pour chaque groupe de chaque variable de profil, la satisfaction globale (médiane, parts élevée et faible à modérée).

    Les variables sont celles de VARIABLES_PROFIL (config.py) : la tranche d'âge, le statut professionnel, la zone de résidence,
    l'aisance numérique (une ligne par note de 1 à 5) et l'abonnement. Le tableau suit COLONNES_COMPARAISON.
    Un écart entre groupes est une association observée dans l'échantillon, jamais une cause.
    """
    return _satisfaction_selon_groupes(soumissions, _groupes_profil(soumissions))


def satisfaction_selon_usage(soumissions):
    """Compare, pour chaque groupe de chaque variable d'usage, la satisfaction globale (médiane, parts élevée et faible à modérée).

    Les variables sont celles de VARIABLES_USAGE (config.py) qui forment des groupes : l'équipement numérique, la fréquence
    d'utilisation et la tranche de récence de la dernière commande (voir _groupes_usage). Le tableau suit COLONNES_COMPARAISON.
    Un écart entre groupes est une association observée dans l'échantillon, jamais une cause.
    """
    return _satisfaction_selon_groupes(soumissions, _groupes_usage(soumissions))


def plus_grand_ecart_groupes(tableau):
    """Trouve la variable dont les groupes comparables diffèrent le plus par leur part de satisfaction élevée.

    Le tableau suit COLONNES_COMPARAISON (profil, usage, recours, intention, thème). Seuls les groupes « comparables » sont retenus.
    Renvoie None si aucune variable n'a deux groupes comparables.
    """
    meilleur = None

    for variable, groupes in tableau[tableau["comparable"] == "oui"].groupby("variable", sort=False):
        if len(groupes) < 2:
            continue

        haut = groupes.loc[groupes["part_elevee"].idxmax()]
        bas = groupes.loc[groupes["part_elevee"].idxmin()]
        ecart = haut["part_elevee"] - bas["part_elevee"]

        if meilleur is None or ecart > meilleur["ecart"]:
            meilleur = {
                "variable": variable,
                "groupe_haut": haut["modalite"],
                "part_haut": haut["part_elevee"],
                "effectif_haut": int(haut["effectif"]),
                "groupe_bas": bas["modalite"],
                "part_bas": bas["part_elevee"],
                "effectif_bas": int(bas["effectif"]),
                "ecart": ecart,
            }

    return meilleur


# ----------------------------------------------------------------------------------------
# 5. SERVICE CLIENT (NOTE_ASSISTANCE)
# ----------------------------------------------------------------------------------------

def recours_service_client(soumissions):
    """Compte les soumissions qui ont une note du service client et celles qui n'en ont pas, avec leur part de toutes les soumissions.

    La question est facultative : une note non renseignée signifie, principalement, que le répondant n'a pas contacté le service
    client. Ce n'est pas une mauvaise note. Après le nettoyage, une note non renseignée est une note manquante ;
    avant, elle peut aussi être invalide. Les deux effectifs s'additionnent au nombre de soumissions.
    """
    nombre = len(soumissions)
    renseignees = int(_notes_service_client(soumissions).notna().sum())
    effectifs = [renseignees, nombre - renseignees]

    return pd.DataFrame(
        {
            "situation": SITUATIONS_SERVICE_CLIENT,
            "effectif": effectifs,
            "part": [_part(effectif, nombre) for effectif in effectifs],
        }
    )


def repartition_service_client(soumissions):
    """Compte les soumissions de chaque note du service client, de 1 à 5, avec son niveau et sa part.

    La part se calcule sur les seules soumissions qui ont une note valide du service client, et non sur toutes les soumissions.
    """
    return repartition_question_notee(soumissions, COLONNE_SERVICE_CLIENT)


def indicateurs_service_client(soumissions):
    """Résume la note du service client (voir indicateurs_question_notee), parmi les seules notes valides.

    Une note non renseignée signifie, principalement, l'absence de contact avec le service client : ce n'est pas une mauvaise note.
    """
    return indicateurs_question_notee(soumissions, COLONNE_SERVICE_CLIENT)


def satisfaction_selon_recours(soumissions):
    """Compare la satisfaction globale des répondants sans recours et avec recours au service client.

    Un répondant est « avec recours » s'il a une note valide du service client, « sans recours » sinon. Le tableau suit
    COLONNES_COMPARAISON, avec VARIABLE_RECOURS comme variable. Un écart entre les deux groupes est une association observée
    dans l'échantillon, jamais une cause : un répondant qui contacte le service client a pu rencontrer un problème particulier.
    """
    avec_recours = _notes_service_client(soumissions).notna()
    groupes = [(GROUPE_SANS_RECOURS, ~avec_recours), (GROUPE_AVEC_RECOURS, avec_recours)]

    return pd.DataFrame(
        _lignes_satisfaction_par_groupe(_notes_satisfaction(soumissions), VARIABLE_RECOURS, groupes),
        columns=COLONNES_COMPARAISON,
    )


# ----------------------------------------------------------------------------------------
# 6. INTENTION DE RÉUTILISATION (INTENTION_REUTILISATION)
# ----------------------------------------------------------------------------------------

def repartition_intention_reutilisation(soumissions):
    """Compte les soumissions de chaque note d'intention de réutilisation, de 1 à 5, avec son niveau et sa part.

    La part se calcule sur les seules soumissions dont la note d'intention de réutilisation est valide.
    """
    return repartition_question_notee(soumissions, COLONNE_INTENTION)


def indicateurs_intention_reutilisation(soumissions):
    """Résume l'intention de réutilisation (voir indicateurs_question_notee) : réponses manquantes, médiane, mode et niveaux."""
    return indicateurs_question_notee(soumissions, COLONNE_INTENTION)


def satisfaction_selon_intention(soumissions):
    """Compare la satisfaction globale selon la note d'intention de réutilisation, de 1 à 5.

    Le tableau suit COLONNES_COMPARAISON, avec COLONNE_INTENTION comme variable et la note comme modalité. Un écart entre
    notes est une association observée dans l'échantillon, jamais une cause : l'intention est mesurée en même temps que la satisfaction.
    """
    intention = _notes_intention(soumissions)
    groupes = [(note, intention == note) for note in range(ECHELLE_MIN, ECHELLE_MAX + 1)]

    return pd.DataFrame(
        _lignes_satisfaction_par_groupe(_notes_satisfaction(soumissions), COLONNE_INTENTION, groupes),
        columns=COLONNES_COMPARAISON,
    )


def correlation_satisfaction_intention_reutilisation(soumissions):
    """Mesure le lien entre la satisfaction globale et la note d'intention de réutilisation (Spearman), avec sa qualification."""
    return _correlation_avec_satisfaction(soumissions, _notes_intention(soumissions))


# ----------------------------------------------------------------------------------------
# 7. COMMENTAIRES LIBRES
# ----------------------------------------------------------------------------------------

def normaliser_commentaire(texte):
    """Met un commentaire sous la forme utilisée pour chercher les mots-clés : minuscules, sans accent, sans ponctuation."""
    sans_accent = "".join(
        caractere
        for caractere in unicodedata.normalize("NFD", str(texte).lower())
        if not unicodedata.combining(caractere)
    )
    return re.sub(r"[^a-z0-9]+", " ", sans_accent).strip()


@lru_cache(maxsize=None)
def _motif_des_mots_cles(mots_cles):
    """Fabrique l'expression qui cherche des mots-clés entiers, avec un « s » ou un « x » final facultatif."""
    mots = "|".join(re.escape(mot) for mot in sorted(mots_cles, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9])(?:{mots})[sx]?(?![a-z0-9])")


def trouver_themes(texte):
    """Repère les thèmes de config.py abordés par un commentaire, dans l'ordre de config.py.

    Un thème repéré par un mot-clé n'est pas forcément le sujet principal du commentaire.
    """
    normalise = normaliser_commentaire(texte)

    return [
        theme
        for theme, mots_cles in THEMES_COMMENTAIRES.items()
        if _motif_des_mots_cles(tuple(mots_cles)).search(normalise)
    ]


def _commentaires_renseignes(soumissions, colonne):
    """Garde les commentaires renseignés d'une colonne : une cellule vide ou faite d'espaces n'est pas un commentaire."""
    textes = soumissions[colonne].dropna().astype(str)
    return textes[textes.str.strip() != ""]


def situations_commentaires(soumissions):
    """Classe chaque soumission selon qu'elle a un commentaire sur les points forts, sur les points faibles, sur les deux ou aucun.

    Les quatre situations s'excluent : leurs effectifs s'additionnent au nombre de soumissions.
    """
    avec_forts = soumissions.index.isin(_commentaires_renseignes(soumissions, POINTS_FORTS).index)
    avec_faibles = soumissions.index.isin(_commentaires_renseignes(soumissions, POINTS_FAIBLES).index)

    effectifs = [
        int((~avec_forts & ~avec_faibles).sum()),
        int((avec_forts & ~avec_faibles).sum()),
        int((~avec_forts & avec_faibles).sum()),
        int((avec_forts & avec_faibles).sum()),
    ]
    nombre = len(soumissions)

    return pd.DataFrame(
        {
            "situation": SITUATIONS_COMMENTAIRES,
            "effectif": effectifs,
            "part": [_part(effectif, nombre) for effectif in effectifs],
        }
    )


def commentaires_par_question(soumissions):
    """Compte les commentaires renseignés de chaque question ouverte, avec leur part de toutes les soumissions.

    Les effectifs des deux questions diffèrent : on ne les additionne pas, une soumission pouvant répondre aux deux.
    """
    nombre = len(soumissions)
    effectifs = [len(_commentaires_renseignes(soumissions, colonne)) for colonne in VARIABLES_TEXTUELLES]

    return pd.DataFrame(
        {
            "variable": VARIABLES_TEXTUELLES,
            "effectif": effectifs,
            "part": [_part(effectif, nombre) for effectif in effectifs],
        }
    )


def themes_commentaires(soumissions):
    """Compte, pour chaque thème, les commentaires qui l'abordent, avec sa couverture par la grille d'évaluation.

    Un commentaire peut aborder plusieurs thèmes : les parts ne totalisent pas 100 %. La part se calcule séparément pour
    chaque question, sur les commentaires renseignés de sa colonne. Seuls des effectifs et des parts sont renvoyés, jamais le
    texte des commentaires.
    """
    themes_trouves = {colonne: _themes_par_commentaire(soumissions, colonne) for colonne in VARIABLES_TEXTUELLES}
    lignes = []

    for theme in THEMES_COMMENTAIRES:
        couverture = COUVERTURE_THEMES_PAR_LA_GRILLE[theme]
        ligne = {
            "theme": theme,
            "couvert_par_la_grille": couverture["niveau"],
            "critere_concerne": couverture["critere"],
        }

        for colonne in VARIABLES_TEXTUELLES:
            effectif = sum(theme in themes for themes in themes_trouves[colonne])
            ligne[f"{colonne}_effectif"] = effectif
            ligne[f"{colonne}_part"] = _part(effectif, len(themes_trouves[colonne]))

        lignes.append(ligne)

    return pd.DataFrame(lignes)


def comparer_themes_forts_faibles(soumissions):
    """Compare la part de chaque thème dans les points forts et dans les points faibles, avec une lecture.

    L'écart est la part parmi les points forts moins la part parmi les points faibles. Lecture :
    - non repéré dans les commentaires : aucun commentaire n'aborde le thème ;
    - davantage cité comme point fort : l'écart atteint l'écart minimal de config.py, ou le thème n'est cité que dans les points forts ;
    - davantage cité comme point faible : l'inverse ;
    - cité dans les deux, à parts comparables : cité dans les deux colonnes, avec un écart inférieur à l'écart minimal.
    L'écart minimal est un seuil indicatif. Être davantage cité dans les points forts ne démontre pas que le thème améliore la
    satisfaction : cette lecture se confronte à la satisfaction globale (satisfaction_selon_theme).
    """
    lignes = []

    for _, ligne in themes_commentaires(soumissions).iterrows():
        effectif_forts = int(ligne[f"{POINTS_FORTS}_effectif"])
        effectif_faibles = int(ligne[f"{POINTS_FAIBLES}_effectif"])
        ecart = ligne[f"{POINTS_FORTS}_part"] - ligne[f"{POINTS_FAIBLES}_part"]
        # L'arrondi évite qu'un écart exactement égal au seuil soit manqué à cause des décimales du calcul.
        ecart_arrondi = round(ecart, 10)

        if effectif_forts == 0 and effectif_faibles == 0:
            lecture = LECTURE_THEME_AUCUN
        elif effectif_faibles == 0 or ecart_arrondi >= ECART_MINIMAL_THEMES_FORTS_FAIBLES:
            lecture = LECTURE_THEME_FORT
        elif effectif_forts == 0 or ecart_arrondi <= -ECART_MINIMAL_THEMES_FORTS_FAIBLES:
            lecture = LECTURE_THEME_FAIBLE
        else:
            lecture = LECTURE_THEME_DEUX

        lignes.append(
            {
                "theme": ligne["theme"],
                f"{POINTS_FORTS}_part": ligne[f"{POINTS_FORTS}_part"],
                f"{POINTS_FAIBLES}_part": ligne[f"{POINTS_FAIBLES}_part"],
                "ecart": ecart,
                "lecture": lecture,
            }
        )

    return pd.DataFrame(lignes)


def satisfaction_selon_theme(soumissions):
    """Compare la satisfaction globale selon qu'un thème est repéré ou non dans le commentaire, pour chaque thème et chaque question.

    Le tableau suit COLONNES_COMPARAISON ; la variable est « thème (points forts) » ou « thème (points faibles) » et la modalité
    est GROUPE_THEME_REPERE ou GROUPE_THEME_NON_REPERE. La comparaison ne porte que sur les soumissions qui ont écrit un commentaire
    dans la colonne concernée : une soumission sans commentaire n'est dans aucun des deux groupes, car ne pas écrire n'est pas ne pas
    parler du thème. Un thème « non repéré » ne veut pas dire que le répondant ne l'a pas vécu : le thème n'a pas été détecté.
    Un écart est une association observée, jamais une cause : le commentaire et la satisfaction sont recueillis en même temps.
    """
    notes = _notes_satisfaction(soumissions)
    lignes = []

    for colonne in VARIABLES_TEXTUELLES:
        themes_par_commentaire = _themes_par_commentaire(soumissions, colonne)
        a_commente = pd.Series(soumissions.index.isin(themes_par_commentaire.index), index=soumissions.index)

        for theme in THEMES_COMMENTAIRES:
            repere = themes_par_commentaire.map(lambda themes, theme=theme: theme in themes)
            repere = repere.reindex(soumissions.index, fill_value=False).astype(bool)
            groupes = [
                (GROUPE_THEME_REPERE, a_commente & repere),
                (GROUPE_THEME_NON_REPERE, a_commente & ~repere),
            ]
            lignes += _lignes_satisfaction_par_groupe(notes, f"{theme} ({NOMS_COMMENTAIRES[colonne]})", groupes)

    return pd.DataFrame(lignes, columns=COLONNES_COMPARAISON)


def couverture_des_themes(soumissions):
    """Répartit les thèmes selon leur couverture par la grille d'évaluation et compte les commentaires qui abordent chaque niveau.

    Pour chaque niveau de couverture (config.py : NIVEAUX_COUVERTURE), renvoie le nombre de thèmes et leurs noms, puis, pour
    chaque question, le nombre de commentaires qui abordent au moins un thème de ce niveau et sa part parmi les commentaires
    renseignés. Un commentaire peut aborder des thèmes de plusieurs niveaux : les effectifs des niveaux ne s'additionnent pas.
    """
    themes_trouves = {colonne: _themes_par_commentaire(soumissions, colonne) for colonne in VARIABLES_TEXTUELLES}
    lignes = []

    for niveau in NIVEAUX_COUVERTURE:
        themes_du_niveau = [theme for theme in THEMES_COMMENTAIRES if COUVERTURE_THEMES_PAR_LA_GRILLE[theme]["niveau"] == niveau]
        ligne = {
            "couvert_par_la_grille": niveau,
            "nombre_themes": len(themes_du_niveau),
            "themes": " ; ".join(themes_du_niveau),
        }

        for colonne in VARIABLES_TEXTUELLES:
            effectif = sum(any(theme in themes for theme in themes_du_niveau) for themes in themes_trouves[colonne])
            ligne[f"{colonne}_effectif"] = effectif
            ligne[f"{colonne}_part"] = _part(effectif, len(themes_trouves[colonne]))

        lignes.append(ligne)

    return pd.DataFrame(lignes)


def _est_sans_theme_connu(texte):
    """Dit si un commentaire entier est connu pour n'aborder aucun thème : un commentaire de COMMENTAIRES_SANS_THEME, ou un texte sans lettre ni chiffre."""
    normalise = normaliser_commentaire(texte)
    return normalise == "" or normalise in COMMENTAIRES_SANS_THEME


def commentaires_sans_theme(soumissions):
    """Compte, pour chaque colonne de commentaires, ceux dans lesquels aucun thème n'a été repéré, et sépare les commentaires sans thème identifiable.

    C'est un contrôle des limites de la détection par mots-clés, pas un constat d'absence d'information. Parmi les commentaires
    sans thème repéré, certains sont connus pour n'aborder aucun thème (« rien », « tout va bien »... : COMMENTAIRES_SANS_THEME) :
    ils ne sont pas un thème manqué. Les autres sont à examiner : vocabulaire absent de config.py, sujet hors des thèmes prévus
    ou remarque vague.
    """
    lignes = []

    for colonne in VARIABLES_TEXTUELLES:
        textes = _commentaires_renseignes(soumissions, colonne)
        themes_trouves = _themes_par_commentaire(soumissions, colonne)
        sans_theme = [texte for texte, themes in zip(textes, themes_trouves) if not themes]
        sans_theme_connu = sum(1 for texte in sans_theme if _est_sans_theme_connu(texte))
        a_examiner = len(sans_theme) - sans_theme_connu

        lignes.append(
            {
                "variable": colonne,
                "n_renseignes": len(themes_trouves),
                "effectif_sans_theme": len(sans_theme),
                "part_sans_theme": _part(len(sans_theme), len(themes_trouves)),
                "effectif_sans_theme_connu": sans_theme_connu,
                "effectif_a_examiner": a_examiner,
                "part_a_examiner": _part(a_examiner, len(themes_trouves)),
            }
        )

    return pd.DataFrame(lignes)


# ----------------------------------------------------------------------------------------
# 8. RÉCENCE DE LA DERNIÈRE COMMANDE
# ----------------------------------------------------------------------------------------

def recence_derniere_commande(soumissions):
    """Calcule, pour chaque soumission, le nombre de jours entre la dernière commande et la soumission du questionnaire.

    C'est la variable dérivée recence_derniere_commande_jours (config.py) : date de soumission du questionnaire (horodateur, sans l'heure) moins date
    de la dernière commande, en jours entiers. La série est indexée comme les soumissions ; elle est manquante quand l'une des deux
    dates est manquante. Une date de commande postérieure à la soumission donne un nombre négatif : il n'est pas corrigé ici, les
    fonctions de description le comptent à part et l'écartent des calculs (le nettoyage neutralise déjà ces dates).
    """
    reponse = soumissions["horodateur"].dt.normalize()
    commande = soumissions["date_derniere_commande"].dt.normalize()
    jours = (reponse - commande).dt.days.astype("float64")
    jours.name = COLONNE_RECENCE_DERNIERE_COMMANDE
    return jours


def _recences_valides(soumissions):
    """Garde les récences valides (zéro jour ou plus), indexées comme les soumissions ; une récence négative ou manquante est manquante."""
    jours = recence_derniere_commande(soumissions)
    return jours.where(jours >= 0)


def _serie_tranches_recence(soumissions):
    """Classe la récence de chaque soumission dans les tranches de config.py ; une récence manquante ou négative n'a pas de tranche."""
    return pd.cut(
        _recences_valides(soumissions),
        bins=BORNES_TRANCHES_RECENCE_JOURS,
        labels=ETIQUETTES_TRANCHES_RECENCE,
        right=False,
    )


def indicateurs_recence(soumissions):
    """Résume la récence de la dernière commande : effectifs, valeurs centrales, dates postérieures à la soumission et valeurs extrêmes.

    n : récences valides (zéro jour ou plus) ; manquantes : soumissions sans récence (une des deux dates manque) ; posterieures :
    soumissions dont la dernière commande est datée après la soumission (récence négative, écartée du reste). Une valeur extrême dépasse
    Q3 + 1,5 fois l'écart interquartile (règle de Tukey) : elle est signalée, jamais supprimée. Sans récence valide, les indicateurs
    de position sont manquants.
    """
    jours = recence_derniere_commande(soumissions)
    valides = jours[jours >= 0]
    premier_quartile = valides.quantile(0.25)
    troisieme_quartile = valides.quantile(0.75)
    seuil = troisieme_quartile + 1.5 * (troisieme_quartile - premier_quartile)

    return {
        "n": len(valides),
        "manquantes": int(jours.isna().sum()),
        "posterieures": int((jours < 0).sum()),
        "minimum": valides.min(),
        "q1": premier_quartile,
        "mediane": valides.median(),
        "q3": troisieme_quartile,
        "maximum": valides.max(),
        "seuil_valeurs_extremes": seuil,
        "effectif_valeurs_extremes": int((valides > seuil).sum()),
    }


def repartition_tranches_recence(soumissions):
    """Répartit les soumissions selon les tranches de récence de config.py, avec une ligne « sans_tranche » pour les récences invalides.

    Les parts se calculent sur les soumissions qui ont une récence valide ; « sans_tranche » n'a pas de part (voir _repartition_en_tranches).
    """
    return _repartition_en_tranches(_serie_tranches_recence(soumissions), ETIQUETTES_TRANCHES_RECENCE)


def correlation_satisfaction_recence(soumissions):
    """Mesure le lien entre la satisfaction globale et la récence de la dernière commande en jours (Spearman), avec sa qualification."""
    return _correlation_avec_satisfaction(soumissions, _recences_valides(soumissions))


def correlations_satisfaction_usage(soumissions):
    """Mesure le lien entre la satisfaction globale et chaque variable d'usage qui se compte (Spearman), avec sa qualification.

    Une ligne par variable de VARIABLES_USAGE (config.py) qui est un nombre (nombre de commandes, durée d'une session, nombre de problèmes)
    ou la récence de la dernière commande en jours, dans l'ordre de config.py : ces variables n'ont pas de tranches communes, ou
    la tranche (récence) est étudiée en plus par satisfaction_selon_usage. Colonnes : variable, n, rho, qualification, sens
    (voir _correlation_avec_satisfaction). Une corrélation est une association observée dans l'échantillon, jamais une cause.
    """
    variables = [
        variable for variable in VARIABLES_USAGE
        if variable in VARIABLES_NUMERIQUES_USAGE or variable == COLONNE_RECENCE_DERNIERE_COMMANDE
    ]
    lignes = [
        {"variable": variable, **_correlation_avec_satisfaction(soumissions, _valeurs_ordonnees_candidate(soumissions, variable))}
        for variable in variables
    ]

    return pd.DataFrame(lignes, columns=["variable", "n", "rho", "qualification", "sens"])


# ----------------------------------------------------------------------------------------
# 9. RELATION ENTRE CHAQUE VARIABLE CANDIDATE ET LA SATISFACTION GLOBALE
# ----------------------------------------------------------------------------------------

def _nature_candidate(variable):
    """Donne la nature d'une variable candidate (libellés de config.py), qui décide de la mesure de son association avec la satisfaction globale."""
    if variable in NATURES_VARIABLES_DERIVEES:
        return NATURES_VARIABLES_DERIVEES[variable]

    return NATURES_VARIABLES[variable]


def _valeurs_ordonnees_candidate(soumissions, variable):
    """Donne les valeurs d'une variable candidate qui se classent : une note, un nombre, la récence ou le rang d'une modalité ordonnée.

    La série est indexée comme les soumissions ; une valeur invalide, manquante ou une modalité inconnue est manquante.
    """
    if variable == COLONNE_RECENCE_DERNIERE_COMMANDE:
        return _recences_valides(soumissions)

    if variable in VARIABLES_QUALITATIVES_ORDINALES:
        rangs = {modalite: float(rang) for rang, modalite in enumerate(ORDRE_ORDINAL[variable])}
        return convertir_reponses_en_codes(soumissions, variable).map(rangs).astype("float64")

    return _notes_valides(soumissions, variable)


def _ligne_relation_spearman(groupe, variable, nature, soumissions, valeurs):
    """Résume la relation d'une variable qui se classe avec la satisfaction globale : corrélation de Spearman, force et sens."""
    resultat = _correlation_avec_satisfaction(soumissions, valeurs)

    if pd.isna(resultat["rho"]):
        association = TEXTE_NON_CALCULABLE
    elif round(resultat["rho"], 2) == 0:
        # Un coefficient qui s'arrondit à 0,00 ne dit ni positif ni négatif : « -0,00 » serait trompeur.
        association = "aucune tendance (rho = 0,00)"
    else:
        association = (
            f"corrélation {resultat['sens']} {resultat['qualification']} (rho = {_nombre_francais(resultat['rho'], 2)})"
        )

    return {
        "groupe": groupe,
        "variable": variable,
        "nature": nature,
        "effectif_exploitable": resultat["n"],
        "valeurs_manquantes": int(valeurs.isna().sum()),
        "mesure": MESURE_SPEARMAN,
        "rho": resultat["rho"],
        "qualification": resultat["qualification"],
        "sens": resultat["sens"],
        "ecart_part_elevee": float("nan"),
        "groupe_haut": TEXTE_NON_APPLICABLE,
        "part_haut": float("nan"),
        "groupe_bas": TEXTE_NON_APPLICABLE,
        "part_bas": float("nan"),
        "association_observee": association,
    }


def _ligne_relation_groupes(groupe, variable, nature, manquantes, tableau):
    """Résume la relation d'une variable qualitative nominale ou binaire avec la satisfaction globale : plus grand écart entre groupes comparables.

    tableau : lignes de la variable dans COLONNES_COMPARAISON. Seuls les groupes d'au moins l'effectif minimal de config.py sont comparés.
    """
    ecart = plus_grand_ecart_groupes(tableau)

    ligne = {
        "groupe": groupe,
        "variable": variable,
        "nature": nature,
        "effectif_exploitable": int(tableau["effectif"].sum()),
        "valeurs_manquantes": manquantes,
        "mesure": MESURE_ECART,
        "rho": float("nan"),
        "qualification": TEXTE_NON_APPLICABLE,
        "sens": TEXTE_NON_APPLICABLE,
    }

    if ecart is None:
        ligne.update(
            {
                "ecart_part_elevee": float("nan"),
                "groupe_haut": TEXTE_NON_APPLICABLE,
                "part_haut": float("nan"),
                "groupe_bas": TEXTE_NON_APPLICABLE,
                "part_bas": float("nan"),
                "association_observee": f"aucun couple de groupes d'au moins {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} soumissions",
            }
        )
        return ligne

    ligne.update(
        {
            "ecart_part_elevee": ecart["ecart"],
            "groupe_haut": ecart["groupe_haut"],
            "part_haut": ecart["part_haut"],
            "groupe_bas": ecart["groupe_bas"],
            "part_bas": ecart["part_bas"],
            "association_observee": (
                f"écart de {_points(100 * ecart['ecart'])} entre {_nommer_modalite(ecart['groupe_haut'])} "
                f"({_pourcentage(ecart['part_haut'])}) et {_nommer_modalite(ecart['groupe_bas'])} ({_pourcentage(ecart['part_bas'])})"
            ),
        }
    )
    return ligne


def relation_variables_candidates(soumissions):
    """Mesure la relation de chaque variable candidate avec la satisfaction globale, une ligne par variable (GROUPES_VARIABLES_CANDIDATES).

    Les variables quantitatives (y compris la récence de la dernière commande), les notes de type Likert et les variables qualitatives
    ordinales se classent : la mesure est la corrélation de Spearman avec la satisfaction globale (soumissions où les deux valeurs sont
    valides). Les variables qualitatives nominales et a_contacte_assistance n'ont pas de sens de variation : la mesure est le plus grand écart de part de satisfaction
    élevée entre deux groupes d'au moins l'effectif minimal de config.py. « effectif_exploitable » compte les soumissions où la
    variable et la satisfaction globale sont valides ; « valeurs_manquantes » celles où la variable n'a pas de valeur valide.

    Ce sont des associations observées dans l'échantillon, pas des causes : aucun seuil de p-value n'est calculé, et aucune variable
    n'est retenue ou écartée d'après ce tableau seul (la sélection argumentée vient après l'analyse descriptive).
    Les commentaires libres sont étudiés à part, par thèmes (satisfaction_selon_theme).
    """
    groupes = {**_groupes_profil(soumissions), **_groupes_usage(soumissions)}
    comparaison_groupes = pd.concat([satisfaction_selon_profil(soumissions), satisfaction_selon_usage(soumissions)], ignore_index=True)
    comparaison_recours = satisfaction_selon_recours(soumissions)
    lignes = []

    for groupe, variables in GROUPES_VARIABLES_CANDIDATES:
        for variable in variables:
            nature = _nature_candidate(variable)

            if variable == COLONNE_A_CONTACTE_ASSISTANCE:
                lignes.append(_ligne_relation_groupes(groupe, variable, nature, 0, comparaison_recours))
            elif nature == NATURE_QUALITATIVE_NOMINALE:
                tableau = comparaison_groupes[comparaison_groupes["variable"] == variable]
                manquantes = int(groupes[variable][0].isna().sum())
                lignes.append(_ligne_relation_groupes(groupe, variable, nature, manquantes, tableau))
            else:
                valeurs = _valeurs_ordonnees_candidate(soumissions, variable)
                lignes.append(_ligne_relation_spearman(groupe, variable, nature, soumissions, valeurs))

    return pd.DataFrame(lignes, columns=COLONNES_RELATION_CANDIDATES)


def satisfaction_selon_notes_evaluations(soumissions):
    """Compare la satisfaction globale selon chaque note de 1 à 5 de chaque variable d'évaluation (VARIABLES_NOTEES_EVALUATIONS).

    Le tableau suit COLONNES_COMPARAISON : une variable, puis une ligne par note comme modalité. Un groupe est formé des soumissions qui
    ont donné cette note à la variable ; son effectif compte celles dont la satisfaction globale est valide. Un écart entre notes est une
    association observée dans l'échantillon, jamais une cause : la satisfaction et les notes sont recueillies au même moment.
    """
    notes_satisfaction = _notes_satisfaction(soumissions)
    lignes = []

    for variable in VARIABLES_NOTEES_EVALUATIONS:
        valeurs = _notes_valides(soumissions, variable)
        groupes = [(note, valeurs == note) for note in range(ECHELLE_MIN, ECHELLE_MAX + 1)]
        lignes += _lignes_satisfaction_par_groupe(notes_satisfaction, variable, groupes)

    return pd.DataFrame(lignes, columns=COLONNES_COMPARAISON)


# ----------------------------------------------------------------------------------------
# 10. CONSTATS ÉCRITS À PARTIR DES RÉSULTATS
# ----------------------------------------------------------------------------------------

def _constat_plus_grand_ecart(tableau, sans_ecart, nommer_variable=_libelle, nommer_groupe=_nommer_modalite, precision=""):
    """Écrit le constat de l'écart de satisfaction élevée le plus marqué d'un tableau de comparaison (COLONNES_COMPARAISON).

    sans_ecart est la phrase écrite quand aucune variable n'a deux groupes comparables ; nommer_variable et nommer_groupe
    mettent en mots la variable et les groupes ; precision s'ajoute à la fin, après une espace.
    """
    ecart = plus_grand_ecart_groupes(tableau)

    if ecart is None:
        return sans_ecart

    return (
        f"Parmi les groupes d'au moins {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} soumissions, l'écart de satisfaction "
        f"{NIVEAU_ELEVE} le plus marqué s'observe selon {nommer_variable(ecart['variable'])} : "
        f"{_pourcentage(ecart['part_haut'])} pour {nommer_groupe(ecart['groupe_haut'])} ({_accord(ecart['effectif_haut'], 'soumission')}) "
        f"contre {_pourcentage(ecart['part_bas'])} pour {nommer_groupe(ecart['groupe_bas'])} ({_accord(ecart['effectif_bas'], 'soumission')}), "
        f"soit {_points(100 * ecart['ecart'])} d'écart. "
        f"C'est une association observée dans cet échantillon, pas une cause.{precision}"
    )


def _constat_correlation(resultat, quantite, lecture_positive, lecture_negative, couples):
    """Écrit le constat d'une corrélation de Spearman avec la satisfaction globale (voir _correlation_avec_satisfaction).

    quantite : la mesure comparée, avec son article ; lecture_positive et lecture_negative : le sens de la relation, en une
    proposition ; couples : ce que doit avoir une soumission pour entrer dans le calcul (« les dix notes »).
    """
    if pd.isna(resultat["rho"]):
        return (
            f"La corrélation entre la satisfaction globale et {quantite} n'est pas calculable "
            f"({_accord(resultat['n'], 'soumission')} avec {couples})."
        )

    if resultat["rho"] > 0:
        sens = lecture_positive
    elif resultat["rho"] < 0:
        sens = lecture_negative
    else:
        sens = "aucune tendance ne se dégage"

    return (
        f"La corrélation de Spearman entre la satisfaction globale et {quantite} est de "
        f"{_nombre_francais(resultat['rho'], 2)} ({resultat['qualification']}, {resultat['sens']}), "
        f"sur {_accord(resultat['n'], 'soumission')} : {sens}. "
        "C'est une association observée, pas une cause, et la qualification repose sur des seuils indicatifs."
    )


def constat_variables_numeriques(soumissions):
    """Écrit un constat sur la variable numérique (hors notes) dont la distribution est la plus asymétrique."""
    tableau = statistiques_numeriques(soumissions).loc[VARIABLES_NUMERIQUES_HORS_NOTES].dropna(subset=["asymetrie"])

    if tableau.empty:
        return "Aucune variable numérique (hors notes) n'a assez de valeurs pour décrire sa distribution."

    variable = tableau["asymetrie"].abs().idxmax()
    ligne = tableau.loc[variable]
    phrase = (
        f"La variable la plus asymétrique est {_libelle(variable)} (asymétrie {_nombre_francais(ligne['asymetrie'], 1)}) : "
        f"médiane {_nombre_francais(ligne['mediane'], 1)}, moyenne {_nombre_francais(ligne['moyenne'], 1)}, "
        f"maximum {_nombre_francais(ligne['maximum'], 0)}."
    )

    if ligne["asymetrie"] > 0 and ligne["moyenne"] > ligne["mediane"]:
        phrase += " Quelques valeurs élevées tirent la moyenne au-dessus de la médiane."

    return phrase


def constat_satisfaction(soumissions):
    """Écrit un constat sur la répartition de la satisfaction globale : niveaux et notes les moins fréquentes."""
    repartition = repartition_satisfaction_globale(soumissions)
    indicateurs = indicateurs_satisfaction_globale(soumissions)
    total = indicateurs["n"]

    if total == 0:
        return "Aucune note de satisfaction globale valide : il n'y a rien à décrire."

    plus_rares = repartition.sort_values(["effectif", "note"]).head(2).sort_values("note")
    note_a, note_b = plus_rares["note"].tolist()
    effectif_a, effectif_b = plus_rares["effectif"].tolist()
    niveaux = _phrase_niveaux("satisfaction", indicateurs["part_elevee"], indicateurs["part_faible_a_moderee"])

    return (
        f"Sur {_accord(total, 'soumission')}, {niveaux}. "
        f"Les deux notes les moins fréquentes sont la note {note_a} ({_accord(effectif_a, 'soumission')}) et la note "
        f"{note_b} ({_accord(effectif_b, 'soumission')}) : ensemble, {_pourcentage((effectif_a + effectif_b) / total)} "
        "des soumissions."
    )


def constat_correlation_criteres(soumissions):
    """Écrit un constat sur le lien entre la satisfaction globale et la moyenne des neuf critères."""
    return _constat_correlation(
        correlation_satisfaction_moyenne_criteres(soumissions),
        "la moyenne des neuf critères",
        "plus la moyenne des critères est élevée, plus la satisfaction globale tend à l'être",
        "plus la moyenne des critères est élevée, plus la satisfaction globale tend à être basse",
        "les dix notes",
    )


def constat_matrice_criteres(soumissions):
    """Écrit un constat sur les corrélations de Spearman entre les neuf critères de la grille."""
    resume = resumer_matrice_spearman(matrice_spearman_criteres(soumissions))

    if resume["nombre_paires"] == 0:
        return "Les corrélations entre critères ne sont pas calculables."

    if resume["nombre_negatives_ou_nulles"] == 0:
        signes = "elles sont toutes positives"
    else:
        signes = f"{resume['nombre_negatives_ou_nulles']} sont négatives ou nulles"

    premier_min, second_min = resume["paire_minimum"]
    premier_max, second_max = resume["paire_maximum"]
    seuil_fort = SEUILS_QUALIFICATION_CORRELATION[-1]

    if resume["maximum"] < seuil_fort:
        redondance = f"Aucune n'atteint {_nombre_francais(seuil_fort, 1)} : aucun couple de critères n'est quasi redondant."
    else:
        redondance = (
            f"Au moins un couple de critères atteint {_nombre_francais(seuil_fort, 1)} : "
            "ces critères sont très liés entre eux."
        )

    return (
        f"Entre les critères, les corrélations de Spearman calculables ({_accord(resume['nombre_paires'], 'paire')}) vont de "
        f"{_nombre_francais(resume['minimum'], 2)} ({_libelle(premier_min)} et {_libelle(second_min)}) à "
        f"{_nombre_francais(resume['maximum'], 2)} ({_libelle(premier_max)} et {_libelle(second_max)}) ; {signes}. "
        f"La plus forte est qualifiée de « {qualifier_correlation(resume['maximum'])} ». {redondance}"
    )


def constat_profils(soumissions):
    """Écrit un constat sur l'écart de satisfaction le plus marqué entre groupes de profil comparables."""
    return _constat_plus_grand_ecart(
        satisfaction_selon_profil(soumissions),
        f"Aucune variable de profil n'a deux groupes d'au moins {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} "
        "soumissions : aucun écart n'est commenté.",
        nommer_variable=_nommer_variable_comparaison,
        nommer_groupe=_nommer_groupe_comparaison,
    )


def constat_usage(soumissions):
    """Écrit un constat sur l'écart de satisfaction le plus marqué entre groupes d'usage comparables."""
    return _constat_plus_grand_ecart(
        satisfaction_selon_usage(soumissions),
        f"Aucune variable d'usage n'a deux groupes d'au moins {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} "
        "soumissions : aucun écart n'est commenté.",
        nommer_variable=_nommer_variable_comparaison,
        nommer_groupe=_nommer_groupe_comparaison,
        precision=(
            " Le nombre de commandes, le nombre de problèmes et la durée d'une session n'ont pas de tranches : "
            "leur lien avec la satisfaction globale est mesuré à part, par la corrélation de Spearman."
        ),
    )


def constat_service_client(soumissions):
    """Écrit un constat sur le recours au service client et sur la note qu'il reçoit (parmi les seules notes renseignées)."""
    recours = recours_service_client(soumissions).set_index("situation")
    nombre = int(recours["effectif"].sum())
    renseignees = int(recours.loc[SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE, "effectif"])

    if renseignees == 0:
        return "Aucune note du service client n'est renseignée : il n'y a rien à décrire."

    indicateurs = indicateurs_service_client(soumissions)
    niveaux = _phrase_niveaux("satisfaction", indicateurs["part_elevee"], indicateurs["part_faible_a_moderee"])

    return (
        f"{_pourcentage(renseignees / nombre)} des soumissions contiennent une note du service client ({renseignees} sur {nombre}). "
        f"Parmi les soumissions qui contiennent cette note, {niveaux} ; {_phrase_mediane_mode(indicateurs)}. "
        "Une note non renseignée signifie, principalement, l'absence de contact avec le service client : "
        "elle n'est pas comptée comme une mauvaise note."
    )


def constat_recours_service_client(soumissions):
    """Écrit un constat sur l'écart de satisfaction globale entre les répondants sans recours et avec recours au service client."""
    groupes = satisfaction_selon_recours(soumissions).set_index("modalite")
    sans = groupes.loc[GROUPE_SANS_RECOURS]
    avec = groupes.loc[GROUPE_AVEC_RECOURS]

    if sans["comparable"] == "non" or avec["comparable"] == "non":
        return (
            f"Au moins un des deux groupes compte moins de {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} soumissions "
            f"(sans recours : {_accord(int(sans['effectif']), 'soumission')} ; avec recours : {_accord(int(avec['effectif']), 'soumission')}) : "
            "aucun écart de satisfaction globale n'est commenté."
        )

    return (
        f"La satisfaction globale {NIVEAU_ELEVE} concerne {_pourcentage(avec['part_elevee'])} des répondants avec recours au service client "
        f"({_accord(int(avec['effectif']), 'soumission')}) contre {_pourcentage(sans['part_elevee'])} de ceux sans recours "
        f"({_accord(int(sans['effectif']), 'soumission')}), soit {_points(100 * abs(avec['part_elevee'] - sans['part_elevee']))} "
        f"d'écart ; la médiane de la satisfaction globale est de {_nombre_court(avec['mediane'])} avec recours et de "
        f"{_nombre_court(sans['mediane'])} sans recours. "
        "C'est une association observée dans cet échantillon, pas une cause : les répondants qui contactent le service client "
        "ont pu rencontrer un problème particulier."
    )


def constat_intention_reutilisation(soumissions):
    """Écrit un constat sur la distribution de l'intention de réutilisation : niveaux, médiane et mode."""
    indicateurs = indicateurs_intention_reutilisation(soumissions)

    if indicateurs["n"] == 0:
        return "Aucune note d'intention de réutilisation valide : il n'y a rien à décrire."

    niveaux = _phrase_niveaux("intention de réutilisation", indicateurs["part_elevee"], indicateurs["part_faible_a_moderee"])

    return (
        f"Sur {_accord(indicateurs['n'], 'soumission')} avec une note d'intention de réutilisation valide, {niveaux} ; "
        f"{_phrase_mediane_mode(indicateurs)}."
    )


def constat_satisfaction_intention(soumissions):
    """Écrit un constat sur l'écart de satisfaction globale le plus marqué entre notes d'intention de réutilisation comparables."""
    return _constat_plus_grand_ecart(
        satisfaction_selon_intention(soumissions),
        f"Moins de deux notes d'intention de réutilisation comptent au moins {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} "
        "soumissions : aucun écart de satisfaction globale n'est commenté.",
        nommer_variable=lambda variable: "la note de l'intention de réutilisation",
        nommer_groupe=lambda note: f"une intention de {note}",
        precision=" L'intention est mesurée en même temps que la satisfaction globale : elle n'en est pas une cause prouvée.",
    )


def constat_correlation_intention(soumissions):
    """Écrit un constat sur le lien entre la satisfaction globale et l'intention de réutilisation."""
    return _constat_correlation(
        correlation_satisfaction_intention_reutilisation(soumissions),
        "l'intention de réutilisation",
        "plus l'intention de réutilisation est élevée, plus la satisfaction globale tend à l'être",
        "plus l'intention de réutilisation est élevée, plus la satisfaction globale tend à être basse",
        "les deux notes",
    )


def constat_commentaires(soumissions):
    """Écrit un constat sur la participation aux commentaires libres, leurs thèmes les plus repérés et les limites de la détection."""
    situations = situations_commentaires(soumissions).set_index("situation")
    nombre = int(situations["effectif"].sum())
    avec_commentaire = nombre - int(situations.loc[SITUATION_AUCUN, "effectif"])

    if avec_commentaire == 0:
        return "Aucune soumission ne contient de commentaire libre."

    par_question = commentaires_par_question(soumissions).set_index("variable")
    themes = themes_commentaires(soumissions).set_index("theme")
    sans_theme = commentaires_sans_theme(soumissions).set_index("variable")
    phrases = [
        f"{_pourcentage(avec_commentaire / nombre)} des soumissions contiennent au moins un commentaire "
        f"({avec_commentaire} sur {nombre})."
    ]

    for colonne in VARIABLES_TEXTUELLES:
        nom = NOMS_COMMENTAIRES[colonne]
        renseignes = int(par_question.loc[colonne, "effectif"])

        if renseignes == 0:
            phrases.append(f"Aucun commentaire sur les {nom}.")
            continue

        theme = themes[f"{colonne}_effectif"].idxmax()
        effectif = int(themes.loc[theme, f"{colonne}_effectif"])

        if effectif == 0:
            phrases.append(f"Pour les {nom} ({_accord(renseignes, 'commentaire')}), aucun thème n'a été repéré.")
            continue

        phrases.append(
            f"Pour les {nom} ({_accord(renseignes, 'commentaire')}), le thème le plus repéré est "
            f"« {theme} » ({_accord(effectif, 'commentaire')}, {_pourcentage(effectif / renseignes)}), "
            f"couvert par la grille : {themes.loc[theme, 'couvert_par_la_grille'].lower()} ; "
            f"{_pourcentage(sans_theme.loc[colonne, 'part_sans_theme'])} de ces commentaires n'ont aucun thème repéré."
        )

    lectures = comparer_themes_forts_faibles(soumissions)["lecture"].value_counts()
    phrases.append(
        f"Selon l'écart entre leurs parts dans les points forts et dans les points faibles (au moins "
        f"{_nombre_francais(100 * ECART_MINIMAL_THEMES_FORTS_FAIBLES, 0)} points), les {len(THEMES_COMMENTAIRES)} thèmes se répartissent ainsi : "
        f"{lectures.get(LECTURE_THEME_FORT, 0)} davantage cités comme points forts, "
        f"{lectures.get(LECTURE_THEME_FAIBLE, 0)} davantage cités comme points faibles, "
        f"{lectures.get(LECTURE_THEME_DEUX, 0)} cités dans les deux à parts comparables et "
        f"{lectures.get(LECTURE_THEME_AUCUN, 0)} non repérés."
    )
    phrases.append("Un thème repéré par un mot-clé n'est pas forcément le sujet principal du commentaire.")
    return " ".join(phrases)


def constat_themes_satisfaction(soumissions):
    """Écrit un constat sur l'écart de satisfaction globale le plus marqué entre commentaires où un thème est repéré ou non."""
    return _constat_plus_grand_ecart(
        satisfaction_selon_theme(soumissions),
        f"Aucun thème n'a deux groupes (repéré, non repéré) d'au moins {EFFECTIF_MINIMAL_COMPARAISON_GROUPES} "
        "soumissions : aucun écart de satisfaction globale n'est commenté.",
        nommer_variable=lambda variable: f"le thème {variable}",
        nommer_groupe=lambda groupe: (
            "les commentaires où le thème est repéré" if groupe == GROUPE_THEME_REPERE else "les commentaires où il ne l'est pas"
        ),
        precision=(
            " La comparaison ne porte que sur les répondants qui ont écrit un commentaire dans la colonne concernée, "
            "et un thème non repéré ne veut pas dire que le répondant ne l'a pas vécu."
        ),
    )


def _jours(valeur):
    """Écrit un nombre de jours, au singulier sous 2 (« 1 jour », « 1,5 jour », « 21 jours »), pour les constats."""
    return f"{_nombre_court(valeur)} jour{'s' if abs(valeur) >= 2 else ''}"


def constat_recence(soumissions):
    """Écrit un constat sur la récence de la dernière commande : valeurs centrales, valeurs extrêmes, dates écartées et lien avec la satisfaction globale."""
    indicateurs = indicateurs_recence(soumissions)

    if indicateurs["n"] == 0:
        return "Aucune récence de la dernière commande n'est calculable : il n'y a rien à décrire."

    if indicateurs["effectif_valeurs_extremes"] > 0:
        extremes = (
            f"{_accord(indicateurs['effectif_valeurs_extremes'], 'récence')} "
            f"dépasse{'nt' if indicateurs['effectif_valeurs_extremes'] > 1 else ''} {_jours(indicateurs['seuil_valeurs_extremes'])} "
            f"(valeurs extrêmes au sens de Q3 + 1,5 fois l'écart interquartile), signalée{'s' if indicateurs['effectif_valeurs_extremes'] > 1 else ''} "
            f"et conservée{'s' if indicateurs['effectif_valeurs_extremes'] > 1 else ''}"
        )
    else:
        extremes = f"aucune récence ne dépasse {_jours(indicateurs['seuil_valeurs_extremes'])} (valeurs extrêmes au sens de Q3 + 1,5 fois l'écart interquartile)"

    ecartees = f"{_accord(indicateurs['manquantes'], 'soumission')} sans récence calculable (une des deux dates manque)"
    if indicateurs["posterieures"] > 0:
        ecartees += (
            f" et {_accord(indicateurs['posterieures'], 'soumission')} dont la dernière commande est postérieure à la soumission, "
            f"écartée{'s' if indicateurs['posterieures'] > 1 else ''}"
        )

    correlation = _constat_correlation(
        correlation_satisfaction_recence(soumissions),
        "la récence de la dernière commande",
        "plus la dernière commande est ancienne, plus la satisfaction globale tend à être élevée",
        "plus la dernière commande est ancienne, plus la satisfaction globale tend à être basse",
        "une récence calculable",
    )

    return (
        f"Sur {_accord(indicateurs['n'], 'soumission')} avec une récence calculable, la dernière commande date de "
        f"{_jours(indicateurs['mediane'])} en médiane avant la soumission du questionnaire (moitié centrale de {_jours(indicateurs['q1'])} à "
        f"{_jours(indicateurs['q3'])}, maximum {_jours(indicateurs['maximum'])}) ; {extremes} ; {ecartees}. {correlation}"
    )


def constat_relation_variables_candidates(soumissions):
    """Écrit un constat sur la relation des variables candidates avec la satisfaction globale : plus forte corrélation et plus grand écart."""
    tableau = relation_variables_candidates(soumissions)
    spearman = tableau[tableau["mesure"] == MESURE_SPEARMAN]
    calculables = spearman.dropna(subset=["rho"])
    ecarts = tableau[tableau["mesure"] == MESURE_ECART]
    phrases = []

    if calculables.empty:
        phrases.append(
            f"Aucune des {len(spearman)} variables mesurées par une corrélation de Spearman n'a de corrélation calculable "
            "avec la satisfaction globale."
        )
    else:
        plus_forte = calculables.loc[calculables["rho"].abs().idxmax()]
        forces = ", ".join(
            f"{etiquette} {int((calculables['qualification'] == etiquette).sum())}" for etiquette in ETIQUETTES_QUALIFICATION_CORRELATION
        )
        phrases.append(
            f"Sur les {len(spearman)} variables mesurées par une corrélation de Spearman "
            f"({len(calculables)} calculable{'s' if len(calculables) > 1 else ''}), "
            f"la plus forte en valeur absolue est {plus_forte['variable']} "
            f"({_nombre_francais(plus_forte['rho'], 2)}, {plus_forte['qualification']}, {plus_forte['sens']}) ; "
            f"répartition par force : {forces}."
        )

    avec_ecart = ecarts.dropna(subset=["ecart_part_elevee"])
    if avec_ecart.empty:
        phrases.append(
            f"Aucune des {len(ecarts)} variables mesurées par un écart entre groupes n'a deux groupes d'au moins "
            f"{EFFECTIF_MINIMAL_COMPARAISON_GROUPES} soumissions : aucun écart n'est commenté."
        )
    else:
        plus_grand = avec_ecart.loc[avec_ecart["ecart_part_elevee"].idxmax()]
        phrases.append(
            f"Parmi les {len(ecarts)} variables mesurées par un écart entre groupes, le plus marqué s'observe selon "
            f"{plus_grand['variable']} : {_pourcentage(plus_grand['part_haut'])} de satisfaction {NIVEAU_ELEVE} pour "
            f"{_nommer_modalite(plus_grand['groupe_haut'])} contre {_pourcentage(plus_grand['part_bas'])} pour "
            f"{_nommer_modalite(plus_grand['groupe_bas'])}, soit {_points(100 * plus_grand['ecart_part_elevee'])} d'écart."
        )

    phrases.append(
        "Ces associations décrivent l'échantillon : ce ne sont pas des causes, les seuils de force sont indicatifs, "
        "et aucune variable n'est retenue ni écartée d'après un coefficient seul."
    )
    return " ".join(phrases)


def rediger_constats(soumissions):
    """Écrit les constats de l'analyse descriptive, une phrase par rubrique, uniquement à partir des résultats calculés."""
    return {
        "Variables numériques": constat_variables_numeriques(soumissions),
        "Satisfaction globale": constat_satisfaction(soumissions),
        "Satisfaction globale et critères": constat_correlation_criteres(soumissions),
        "Critères entre eux": constat_matrice_criteres(soumissions),
        "Satisfaction selon le profil": constat_profils(soumissions),
        "Satisfaction selon l'usage": constat_usage(soumissions),
        "Récence de la dernière commande": constat_recence(soumissions),
        "Service client": constat_service_client(soumissions),
        "Satisfaction selon le recours au service client": constat_recours_service_client(soumissions),
        "Intention de réutilisation": constat_intention_reutilisation(soumissions),
        "Satisfaction selon l'intention de réutilisation": constat_satisfaction_intention(soumissions),
        "Satisfaction globale et intention de réutilisation": constat_correlation_intention(soumissions),
        "Commentaires libres": constat_commentaires(soumissions),
        "Satisfaction selon les thèmes des commentaires": constat_themes_satisfaction(soumissions),
        "Relation des variables candidates avec la satisfaction globale": constat_relation_variables_candidates(soumissions),
    }

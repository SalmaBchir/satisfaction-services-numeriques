"""
nettoyage.py : nettoyage des observations du questionnaire, à partir des points repérés par exploration_initiale.py.

Les règles sont fixes : elles ne dépendent que du questionnaire, jamais d'une statistique calculée sur les données.
Elles sont décidées d'après l'exploration, avant toute modification, et appliquées sur une copie du DataFrame.
Le DataFrame reçu et le CSV brut ne sont jamais modifiés.

Le nettoyage retire le moins possible d'observations : une valeur contradictoire est neutralisée (rendue manquante)
plutôt que corrigée, et seul un doublon probable est retiré. Chaque modification est notée dans un journal.
"""

import logging
from typing import Any

import pandas as pd

from sources.config import (
    COLONNE_CIBLE,
    ECHELLE_MAX,
    ECHELLE_MIN,
    FORMAT_DATE,
    NOMS_COLONNES_DATAFRAME,
    SEUIL_SATISFACTION,
    VARIABLES_FACULTATIVES,
    VARIABLES_TEMPORELLES,
    VARIABLES_TEXTUELLES,
)
from sources.collecte import formater_pourcentage
from sources.exploration_initiale import (
    LIBELLE_ECART_SATISFACTION_INTENTION,
    LIBELLES_INCOHERENCES,
    POINT_DONNEE_PERSONNELLE,
    POINT_DOUBLON_PROBABLE,
    POINT_GRILLE_UNIFORME,
    POINT_VALEUR_A_EXAMINER,
    POINT_VALEUR_HORS_PLAGE,
    POINT_VALEUR_MANQUANTE_OBLIGATOIRE,
    POINT_VALEUR_NON_CONVERTIBLE,
    _part,
    convertir_colonnes_numeriques,
    detecter_donnees_personnelles,
    detecter_doublons,
    detecter_ecarts_satisfaction_intention,
    detecter_hors_plage,
    detecter_incoherences,
    detecter_soumissions_uniformes,
    detecter_valeurs_a_examiner,
    lister_doublons_a_retirer,
    trouver_elements_personnels,
)

logger = logging.getLogger(__name__)


# Actions notées dans le journal
ACTION_RETRAIT = "retrait"
ACTION_NEUTRALISATION = "neutralisation d'une valeur"
ACTION_MASQUAGE = "masquage"

# Règles notées dans le journal, en plus des quatre incohérences de LIBELLES_INCOHERENCES
REGLE_DOUBLON_PROBABLE = "doublon_probable"
REGLE_DONNEES_PERSONNELLES = "donnees_personnelles"

COLONNES_JOURNAL = ["regle", "index", "colonne", "avant", "apres", "action"]

# Textes du journal : jamais le contenu d'une donnée personnelle
COLONNE_SOUMISSION_ENTIERE = "(observation entière)"
TEXTE_VALEUR_MANQUANTE = "manquante"
TEXTE_ELEMENT_MASQUE = "élément masqué"
TEXTE_MASQUE = "[supprimé]"

# Colonnes du DataFrame neutralisées par chaque incohérence.
# Quand deux réponses se contredisent sans qu'on sache laquelle est fausse, les deux sont neutralisées.
COLONNES_NEUTRALISEES = {
    "derniere_commande_apres_la_soumission": ["date_derniere_commande"],
    "problemes_plus_nombreux_que_commandes": ["nombre_problemes_12_mois"],
    "aucune_commande_mais_derniere_commande_recente": ["nombre_commandes_12_mois", "date_derniere_commande"],
    "commandes_mais_derniere_commande_ancienne": ["nombre_commandes_12_mois", "date_derniere_commande"],
}

# Points pour lesquels le nettoyage n'a aucune règle : le questionnaire interdit ces valeurs, il ne devrait donc
# pas y en avoir. Le nettoyage s'arrête si l'un d'eux apparaît.
POINTS_SANS_REGLE = {
    "valeurs_manquantes_obligatoires": POINT_VALEUR_MANQUANTE_OBLIGATOIRE,
    "valeurs_non_convertibles": POINT_VALEUR_NON_CONVERTIBLE,
    "valeurs_hors_plage": POINT_VALEUR_HORS_PLAGE,
}


# Décision et justification de chaque point traité par le nettoyage.
DECISIONS_NETTOYAGE = {
    "valeurs_a_examiner": {
        "point": POINT_VALEUR_A_EXAMINER,
        "decision": "Conservation en l'état",
        "justification": (
            "Une valeur inhabituelle n'est pas forcément fausse.\n"
            "Retirer ces observations appauvrirait un échantillon déjà petit."
        ),
    },
    "derniere_commande_apres_la_soumission": {
        "point": LIBELLES_INCOHERENCES["derniere_commande_apres_la_soumission"],
        "decision": "Neutralisation de la date de dernière commande\n(valeur rendue manquante)",
        "justification": "La date de la dernière commande est chronologiquement impossible. Cette information est neutralisée.",
    },
    "problemes_plus_nombreux_que_commandes": {
        "point": LIBELLES_INCOHERENCES["problemes_plus_nombreux_que_commandes"],
        "decision": "Neutralisation du nombre de problèmes \n(valeur rendue manquante)",
        "justification": (
            "Contrairement aux cas où le nombre et la date des commandes se contredisent,"
            " l'incohérence, ici, concerne une information détaillée (le nombre de problèmes) "
            "et une information générale (le nombre total de commandes)."
            " Pour préserver l'information générale, "
            "seul le nombre de problèmes est rendu manquant. "
        ),
    },
    "aucune_commande_mais_derniere_commande_recente": {
        "point": LIBELLES_INCOHERENCES["aucune_commande_mais_derniere_commande_recente"],
        "decision": "Neutralisation du nombre de commandes et de la date de dernière commande\n(valeurs rendues manquantes)",
        "justification": (
            "Les deux réponses sont directement contradictoires.\n"
            "On ne dispose d'aucun élément permettant de privilégier l'une des deux valeurs."
        ),
    },
    "commandes_mais_derniere_commande_ancienne": {
        "point": LIBELLES_INCOHERENCES["commandes_mais_derniere_commande_ancienne"],
        "decision": "Neutralisation du nombre de commandes et de la date de dernière commande\n(valeurs rendues manquantes)",
        "justification": (
            "Les deux réponses sont directement contradictoires.\n"
            "On ne dispose d'aucun élément permettant de privilégier l'une des deux valeurs."
        ),
    },
    "grand_ecart_satisfaction_reutilisation": {
        "point": LIBELLE_ECART_SATISFACTION_INTENTION,
        "decision": "Conservation en l'état",
        "justification": (
            "Les deux réponses peuvent être sincères :\n on peut être peu satisfait et vouloir "
            "quand même réutiliser le service. Retirer ces observations appauvrirait un échantillon déjà petit."
        ),
    },
    "grille_uniforme": {
        "point": POINT_GRILLE_UNIFORME,
        "decision": "Conservation en l'état",
        "justification": (
            "Donner la même note à tous les critères est possible :\n "
            "rien ne prouve que ces réponses soient fausses. "
        ),
    },
    REGLE_DOUBLON_PROBABLE: {
        "point": POINT_DOUBLON_PROBABLE,
        "decision": "Conservation de la première observation et retrait de la seconde",
        "justification": (
            "Deux observations identiques, commentaires compris, apportent deux fois la même information.\n "
            "Les garder toutes les deux risquerait de placer une copie dans les données d'entraînement "
            "et l'autre dans les données de test."
        ),
    },
    REGLE_DONNEES_PERSONNELLES: {
        "point": POINT_DONNEE_PERSONNELLE,
        "decision": f"Remplacement des données personnelles par {TEXTE_MASQUE} dans le commentaire",
        "justification": (
            "Le questionnaire est anonyme. \n Le reste du commentaire est conservé. "
            "On retire seulement l'élément."
        ),
    },
}


# ----------------------------------------------------------------------------------------
# OUTILS INTERNES
# ----------------------------------------------------------------------------------------

def _texte_valeur(valeur: Any) -> str:
    """Écrit une valeur du DataFrame sous forme de texte, pour le journal."""
    if isinstance(valeur, pd.Timestamp):
        return valeur.strftime(FORMAT_DATE)
    return str(valeur)


def _ligne_journal(regle: str, index: Any, colonne: str, avant: str, apres: str, action: str) -> dict[str, Any]:
    """Fabrique une ligne du journal des modifications."""
    return dict(zip(COLONNES_JOURNAL, (regle, index, colonne, avant, apres, action), strict=True))


def _masquer_elements_personnels(texte: str) -> tuple[str, int]:
    """Remplace par « [supprimé] » les données personnelles d'un commentaire et en donne le nombre."""
    elements = trouver_elements_personnels(texte)

    # On reconstruit le texte morceau par morceau : le texte entre deux éléments est gardé tel quel.
    nouveau_texte, position = "", 0
    for debut, fin, _ in elements:
        nouveau_texte += texte[position:debut] + TEXTE_MASQUE
        position = fin

    return nouveau_texte + texte[position:], len(elements)


def _lister_valeurs_non_traitables(soumissions: pd.DataFrame) -> dict[str, list[Any]]:
    """Repère les observations concernées par des valeurs pour lesquelles le nettoyage n'a aucune règle.

    Une date non convertible est une valeur manquante (NaT) dans le DataFrame : elle est comptée avec les manquantes.
    """
    _, non_convertibles = convertir_colonnes_numeriques(soumissions)
    obligatoires = [colonne for colonne in NOMS_COLONNES_DATAFRAME if colonne not in VARIABLES_FACULTATIVES]
    manquantes = soumissions[obligatoires].isna().any(axis=1)

    return {
        "valeurs_manquantes_obligatoires": soumissions.index[manquantes].tolist(),
        "valeurs_non_convertibles": sorted({index for indices in non_convertibles.values() for index in indices}),
        "valeurs_hors_plage": sorted(set(detecter_hors_plage(soumissions)["index"])),
    }


def _exiger_donnees_traitables(points: dict[str, list[Any]]) -> None:
    """Arrête le nettoyage si le DataFrame contient des valeurs pour lesquelles aucune règle n'est prévue."""
    problemes = [
        f"- {len(points[cle])} observation(s) : {POINTS_SANS_REGLE[cle]}"
        for cle in POINTS_SANS_REGLE
        if points[cle]
    ]

    if problemes:
        raise ValueError(
            "Le nettoyage n'a aucune règle pour :\n" + "\n".join(problemes)
            + "\nChoisir une règle pour ces valeurs avant de nettoyer."
        )


def _compter_notes(soumissions: pd.DataFrame) -> pd.Series:
    """Compte les observations de chaque note de satisfaction globale, de 1 à 5."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    notes = numeriques[COLONNE_CIBLE].dropna().astype(int)
    echelle = pd.RangeIndex(ECHELLE_MIN, ECHELLE_MAX + 1, name="note")

    return notes.value_counts().reindex(echelle, fill_value=0)


def _compter_niveaux_satisfaction(notes: pd.Series) -> pd.Series:
    """Regroupe les notes de satisfaction globale en deux niveaux : élevée (note au moins égale au seuil) ou faible à modérée."""
    elevee = int(notes[notes.index >= SEUIL_SATISFACTION].sum())

    return pd.Series({"faible à modérée": int(notes.sum()) - elevee, "élevée": elevee})


# ----------------------------------------------------------------------------------------
# 1. REPÉRAGE DES POINTS À TRAITER
# ----------------------------------------------------------------------------------------

def reperer_points(soumissions: pd.DataFrame) -> dict[str, list[Any]]:
    """Repère, dans le DataFrame reçu, les observations concernées par chaque point du nettoyage.

    Les dates doivent avoir été converties au préalable. Les index sont ceux du DataFrame reçu.
    """
    doublons = detecter_doublons(soumissions)

    # Toutes les détections portent sur le DataFrame reçu : une règle ne dépend jamais du résultat d'une autre.
    return {
        **_lister_valeurs_non_traitables(soumissions),
        "valeurs_a_examiner": sorted(set(detecter_valeurs_a_examiner(soumissions)["index"])),
        **detecter_incoherences(soumissions),
        "grand_ecart_satisfaction_reutilisation": detecter_ecarts_satisfaction_intention(soumissions),
        "grille_uniforme": detecter_soumissions_uniformes(soumissions),
        REGLE_DOUBLON_PROBABLE: sorted(index for ensemble in doublons for index in ensemble),
        REGLE_DONNEES_PERSONNELLES: sorted({trouvaille["index"] for trouvaille in detecter_donnees_personnelles(soumissions)}),
    }


def resumer_decisions(soumissions: pd.DataFrame) -> pd.DataFrame:
    """Présente chaque point traité par le nettoyage avec la décision prise, sa justification et le nombre d'observations concernées."""
    points = reperer_points(soumissions)

    return pd.DataFrame(
        {
            "Point concerné": [DECISIONS_NETTOYAGE[cle]["point"] for cle in DECISIONS_NETTOYAGE],
            "Décision de nettoyage": [DECISIONS_NETTOYAGE[cle]["decision"] for cle in DECISIONS_NETTOYAGE],
            "Justification": [DECISIONS_NETTOYAGE[cle]["justification"] for cle in DECISIONS_NETTOYAGE],
            "Nombre d'observations concernées": [len(points[cle]) for cle in DECISIONS_NETTOYAGE],
        }
    )


def resumer_points_sans_regle(soumissions: pd.DataFrame) -> pd.DataFrame:
    """Présente les points pour lesquels le nettoyage n'a aucune règle, avec le nombre d'observations concernées."""
    points = reperer_points(soumissions)

    return pd.DataFrame(
        {
            "Point concerné": list(POINTS_SANS_REGLE.values()),
            "Nombre d'observations concernées": [len(points[cle]) for cle in POINTS_SANS_REGLE],
        }
    )


# ----------------------------------------------------------------------------------------
# 2. APPLICATION DES RÈGLES
# ----------------------------------------------------------------------------------------

def nettoyer_soumissions(soumissions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applique les règles de nettoyage et renvoie le DataFrame nettoyé et le journal des modifications.

    Les dates doivent avoir été converties au préalable. Les index du DataFrame reçu sont conservés.
    Le journal contient une ligne par observation retirée, par valeur neutralisée et par élément masqué.
    Il ne contient jamais le texte d'une donnée personnelle.
    """
    points = reperer_points(soumissions)
    _exiger_donnees_traitables(points)
    retirees = lister_doublons_a_retirer(soumissions)

    nettoyees = soumissions.copy(deep=True)
    lignes = [
        _ligne_journal(
            REGLE_DOUBLON_PROBABLE, index, COLONNE_SOUMISSION_ENTIERE, "présente", "retirée", ACTION_RETRAIT
        )
        for index in retirees
    ]

    # Une observation retirée n'est pas modifiée : seules les observations conservées le sont.
    for regle, colonnes in COLONNES_NEUTRALISEES.items():
        for index in points[regle]:
            if index in retirees:
                continue
            for colonne in colonnes:
                lignes.append(
                    _ligne_journal(
                        regle, index, colonne, _texte_valeur(soumissions.at[index, colonne]),
                        TEXTE_VALEUR_MANQUANTE, ACTION_NEUTRALISATION,
                    )
                )
                nettoyees.at[index, colonne] = pd.NaT if colonne in VARIABLES_TEMPORELLES else float("nan")

    for colonne in VARIABLES_TEXTUELLES:
        for index, texte in soumissions[colonne].dropna().items():
            if index in retirees:
                continue
            nouveau_texte, nombre = _masquer_elements_personnels(str(texte))
            if nombre == 0:
                continue
            nettoyees.at[index, colonne] = nouveau_texte
            lignes.extend(
                _ligne_journal(REGLE_DONNEES_PERSONNELLES, index, colonne, TEXTE_ELEMENT_MASQUE, TEXTE_MASQUE, ACTION_MASQUAGE)
                for _ in range(nombre)
            )

    logger.info("Nettoyage : %d observation(s) retirée(s), %d ligne(s) au journal", len(retirees), len(lignes))
    return nettoyees.drop(index=retirees), pd.DataFrame(lignes, columns=COLONNES_JOURNAL)


# ----------------------------------------------------------------------------------------
# 3. BILAN DU NETTOYAGE
# ----------------------------------------------------------------------------------------

def ajouter_part_du_total(nombres: pd.Series, total: float) -> pd.Series:
    """Écrit chaque nombre suivi de sa part du total entre parenthèses, par exemple « 9 (1,8 %) »."""
    return nombres.map(lambda nombre: f"{nombre} ({formater_pourcentage(_part(nombre, total))})")


def variation_apres_nettoyage(avant: pd.Series, apres: pd.Series) -> pd.Series:
    """Calcule, pour chaque ligne, la variation en pourcentage de son nombre d'observations entre avant et après nettoyage.

    avant et apres : nombre d'observations de chaque ligne (même index). La variation est écrite avec son signe,
    par exemple « -0,5 % » ; une ligne qui ne change pas vaut « 0,0 % », y compris quand elle n'avait aucune observation.
    """
    variations = {}

    for ligne in avant.index:
        variation = round(100 * _part(apres.loc[ligne] - avant.loc[ligne], avant.loc[ligne]), 1)
        # Une variation arrondie à zéro (même négative) s'écrit « 0,0 % » : « -0,0 % » ne s'affiche jamais.
        variations[ligne] = f"{variation:+.1f} %".replace(".", ",") if variation else "0,0 %"

    return pd.Series(variations)


def bilan_nettoyage(soumissions: pd.DataFrame, nettoyees: pd.DataFrame, journal: pd.DataFrame) -> dict[str, Any]:
    """Calcule le bilan du nettoyage : observations retirées ou modifiées, valeurs neutralisées et distribution de la satisfaction globale.

    soumissions : le DataFrame avant nettoyage ; nettoyees et journal : les résultats de nettoyer_soumissions().
    soumissions_modifiees : observations conservées dont au moins une valeur est neutralisée ou un élément masqué.
    """
    neutralisations = journal[journal["action"] == ACTION_NEUTRALISATION]
    modifications = journal[journal["action"] != ACTION_RETRAIT]

    colonnes_modifiees = {colonne for colonnes in COLONNES_NEUTRALISEES.values() for colonne in colonnes}

    notes_avant = _compter_notes(soumissions)
    notes_apres = _compter_notes(nettoyees)
    avec_valeur_neutralisee = neutralisations["index"].nunique()

    return {
        "soumissions_avant": len(soumissions),
        "soumissions_apres": len(nettoyees),
        "soumissions_retirees": int((journal["action"] == ACTION_RETRAIT).sum()),
        "soumissions_avec_valeur_neutralisee": avec_valeur_neutralisee,
        "part_soumissions_avec_valeur_neutralisee": _part(avec_valeur_neutralisee, len(soumissions)),
        "valeurs_neutralisees": pd.Series(
            {
                colonne: int((neutralisations["colonne"] == colonne).sum())
                for colonne in NOMS_COLONNES_DATAFRAME
                if colonne in colonnes_modifiees
            }
        ),
        "elements_masques": int((journal["action"] == ACTION_MASQUAGE).sum()),
        "soumissions_modifiees": modifications["index"].nunique(),
        "notes_avant": notes_avant,
        "notes_apres": notes_apres,
        "niveaux_avant": _compter_niveaux_satisfaction(notes_avant),
        "niveaux_apres": _compter_niveaux_satisfaction(notes_apres),
    }

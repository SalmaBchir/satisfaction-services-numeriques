"""
saisie.py : prépare la saisie de l'application de prédiction (application/app.py).

Le module ne contient aucun code d'interface : il lit l'intitulé des questions dans le dictionnaire des variables, choisit les valeurs
initiales du formulaire, reproduit les contrôles du dictionnaire et construit l'observation transmise au modèle. Il n'entraîne aucun
modèle et ne lit aucun texte de commentaire.

Une saisie est un dictionnaire : les réponses du formulaire, avec les intitulés du questionnaire pour les choix (voir CODES_REPONSES) et
une date pour la dernière commande. Une observation est le DataFrame d'une ligne que le modèle sait lire (les variables du modèle).
"""

from datetime import date, timedelta
from functools import lru_cache
from importlib import metadata
from typing import Any, TypeGuard

import numpy as np
import pandas as pd

from sources.collecte import formater_nombre
from sources.config import (
    CODES_REPONSES,
    COLONNE_A_NOTE_ASSISTANCE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    FICHIER_DICTIONNAIRE,
    MOIS_COHERENCE_COMMANDE,
    ORDRE_ORDINAL,
    PLAGES_VALIDES,
    VARIABLES_QUALITATIVES,
)
from sources.explicabilite import coder, nom_variable

COLONNE_NOTE_ASSISTANCE = "note_assistance"
CLE_CONTACT_SERVICE_CLIENT = "contact_service_client"  # clé de la saisie : la case « J'ai déjà contacté le service client »
CLE_DATE_DERNIERE_COMMANDE = "date_derniere_commande"
NOTES_POSSIBLES = (1, 2, 3, 4, 5)
CLASSES_ATTENDUES = list(NOTES_POSSIBLES)
DATE_MINIMALE = date(2000, 1, 1)  # plus ancienne date proposée par le sélecteur de la dernière commande

# Variables numériques saisies directement, hors grille d'évaluation : les quatre plages du questionnaire et l'aisance numérique.
VARIABLES_NOMBRES = ["age", "aisance_numerique", "nombre_commandes_12_mois", "duree_session_minutes", "nombre_problemes_12_mois"]

# Bibliothèques dont la version doit rester celle du modèle enregistré (le modèle et son enregistrement en dépendent).
PAQUETS_A_VERSION_COMPATIBLE = ["scikit-learn", "mord", "pandas", "numpy"]

# Unités ajoutées à la valeur affichée de certaines variables.
UNITES_AFFICHAGE = {COLONNE_RECENCE_DERNIERE_COMMANDE: "jour", "duree_session_minutes": "min"}


# ----------------------------------------------------------------------------------------
# 1. QUESTIONS DU DICTIONNAIRE
# ----------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def lire_dictionnaire() -> pd.DataFrame:
    """Lit le dictionnaire des variables (CSV du questionnaire) : une ligne par variable, indexée par son nom."""
    return pd.read_csv(FICHIER_DICTIONNAIRE, encoding="utf-8-sig", dtype=str).set_index("variable")


def variables_de_la_grille() -> list[str]:
    """Donne les variables de la grille d'évaluation (les aspects notés de 1 à 5), dans l'ordre du questionnaire."""
    dictionnaire = lire_dictionnaire()
    return list(dictionnaire.index[dictionnaire["type_formulaire"].str.startswith("Grille")])


def intitule_question(variable: str) -> str:
    """Donne l'intitulé de la question du questionnaire ; pour la grille, l'intitulé de l'aspect noté (texte après la flèche)."""
    dictionnaire = lire_dictionnaire()
    question = dictionnaire.loc[variable, "question"]
    if dictionnaire.loc[variable, "type_formulaire"].startswith("Grille"):
        return question.split(" → ", 1)[1]
    return question


# ----------------------------------------------------------------------------------------
# 2. CONTRÔLES DE LA SAISIE
# ----------------------------------------------------------------------------------------

def date_limite_12_mois(aujourdhui: date) -> date:
    """Donne la date d'il y a MOIS_COHERENCE_COMMANDE mois (12) : la limite entre une dernière commande récente et une plus ancienne."""
    return (pd.Timestamp(aujourdhui) - pd.DateOffset(months=MOIS_COHERENCE_COMMANDE)).date()


def _est_entier(valeur: Any) -> TypeGuard[float]:
    return not isinstance(valeur, bool) and isinstance(valeur, (int, float, np.number)) and not pd.isna(valeur) and float(valeur).is_integer()


def verifier_saisie(saisie: dict[str, Any], aujourdhui: date) -> list[str]:
    """Reproduit les contrôles du dictionnaire des variables ; donne la liste des messages d'erreur (vide si la saisie est correcte).

    La date de référence est celle du jour : l'application n'a pas de date de soumission de questionnaire.
    """
    erreurs = []

    for variable, (minimum, maximum) in PLAGES_VALIDES.items():
        if not (_est_entier(saisie.get(variable)) and minimum <= saisie[variable] <= maximum):
            erreurs.append(f"{nom_variable(variable)} : un nombre entier entre {minimum} et {maximum} est attendu.")
    for variable in ["aisance_numerique", *variables_de_la_grille()]:
        if saisie.get(variable) not in NOTES_POSSIBLES:
            erreurs.append(f"{nom_variable(variable)} : une note entière de 1 à 5 est attendue.")
    for variable, reponses in CODES_REPONSES.items():
        if saisie.get(variable) not in reponses:
            erreurs.append(f"{nom_variable(variable)} : choisissez l'une des réponses proposées.")

    commandes = saisie.get("nombre_commandes_12_mois")
    problemes = saisie.get("nombre_problemes_12_mois")
    if _est_entier(commandes) and _est_entier(problemes) and problemes > commandes:
        erreurs.append(
            f"Le nombre de problèmes ({int(problemes)}) ne peut pas dépasser le nombre de commandes ({int(commandes)}) : "
            "les problèmes portent sur ces commandes."
        )

    derniere_commande = saisie.get(CLE_DATE_DERNIERE_COMMANDE)
    if not isinstance(derniere_commande, date):
        erreurs.append("Date de la dernière commande : une date est attendue.")
    elif derniere_commande > aujourdhui:
        erreurs.append("La date de la dernière commande ne peut pas être dans le futur.")
    elif _est_entier(commandes):
        limite = date_limite_12_mois(aujourdhui)
        if commandes >= 1 and derniere_commande < limite:
            erreurs.append(
                f"Avec au moins une commande au cours des {MOIS_COHERENCE_COMMANDE} derniers mois, la dernière commande ne peut pas "
                f"dater d'avant le {limite:%d/%m/%Y}."
            )
        if commandes == 0 and derniere_commande >= limite:
            erreurs.append(
                f"Sans commande au cours des {MOIS_COHERENCE_COMMANDE} derniers mois, la dernière commande date d'avant le "
                f"{limite:%d/%m/%Y}."
            )

    # La note du service client est obligatoire quand la case est cochée ; sans la case cochée, elle est ignorée.
    if saisie.get(CLE_CONTACT_SERVICE_CLIENT) and saisie.get(COLONNE_NOTE_ASSISTANCE) not in NOTES_POSSIBLES:
        erreurs.append("Service client : choisissez sa note de 1 à 5 (obligatoire quand la case est cochée).")

    return erreurs


# ----------------------------------------------------------------------------------------
# 3. OBSERVATION TRANSMISE AU MODÈLE
# ----------------------------------------------------------------------------------------

def calculer_recence(derniere_commande: date, aujourdhui: date) -> int:
    """Calcule la récence de la dernière commande, en jours : date du jour (à la place de la date de soumission) moins date de la commande."""
    return (aujourdhui - derniere_commande).days


def construire_observation(saisie: dict[str, Any], aujourdhui: date, variables: list[str]) -> pd.DataFrame:
    """Construit l'observation d'une ligne (DataFrame) que le modèle lit, dans l'ordre de ses variables.

    Deux variables sont déduites des réponses : la récence de la dernière commande (calculer_recence) et la présence d'une note du service
    client (1 si la case est cochée, 0 sinon). Sans contact avec le service client, la note du service client est absente (valeur
    manquante, comme dans les données d'apprentissage : le modèle la remplace lui-même par 0). La saisie doit avoir été vérifiée
    (verifier_saisie).
    """
    donnees: dict[str, Any] = {}
    for variable in [*VARIABLES_NOMBRES, *variables_de_la_grille()]:
        donnees[variable] = float(saisie[variable])
    for variable, reponses in CODES_REPONSES.items():
        donnees[variable] = reponses[saisie[variable]]
    donnees[COLONNE_RECENCE_DERNIERE_COMMANDE] = float(calculer_recence(saisie[CLE_DATE_DERNIERE_COMMANDE], aujourdhui))

    contact = bool(saisie[CLE_CONTACT_SERVICE_CLIENT])
    donnees[COLONNE_A_NOTE_ASSISTANCE] = int(contact)
    donnees[COLONNE_NOTE_ASSISTANCE] = float(saisie[COLONNE_NOTE_ASSISTANCE]) if contact else np.nan

    inconnues = [variable for variable in variables if variable not in donnees]
    if inconnues:
        raise ValueError(f"Variables du modèle absentes de la saisie : {inconnues}.")
    return pd.DataFrame([donnees])[list(variables)]


def saisie_depuis_observation(observation: pd.Series, aujourdhui: date) -> dict[str, Any]:
    """Opération inverse de construire_observation : retrouve la saisie d'une observation (une ligne de la référence), à la date du jour.

    La date de la dernière commande est celle d'il y a « récence » jours.
    """
    saisie: dict[str, Any] = {variable: int(observation[variable]) for variable in [*VARIABLES_NOMBRES, *variables_de_la_grille()]}
    for variable, reponses in CODES_REPONSES.items():
        saisie[variable] = {code: reponse for reponse, code in reponses.items()}[observation[variable]]
    saisie[CLE_DATE_DERNIERE_COMMANDE] = aujourdhui - timedelta(days=int(observation[COLONNE_RECENCE_DERNIERE_COMMANDE]))
    saisie[CLE_CONTACT_SERVICE_CLIENT] = bool(observation[COLONNE_A_NOTE_ASSISTANCE] == 1)
    saisie[COLONNE_NOTE_ASSISTANCE] = int(observation[COLONNE_NOTE_ASSISTANCE]) if saisie[CLE_CONTACT_SERVICE_CLIENT] else None
    return saisie


def choisir_observation_initiale(variables: list[str], reference: pd.DataFrame, aujourdhui: date) -> pd.Series:
    """Choisit l'observation de référence dont partent les valeurs initiales du formulaire : la plus proche du profil médian.

    Le profil médian est la médiane de chaque variable numérique ou ordinale et la modalité la plus fréquente de chaque variable nominale.
    Ce profil n'est pas utilisé tel quel, car il peut associer des valeurs qui ne vont pas ensemble : l'application part de l'observation
    réelle qui en est la plus proche (écart moyen sur les variables, chacun ramené entre 0 et 1), complète et correcte au regard de
    verifier_saisie. La note du service client ne compte pas dans l'écart : elle est absente quand il n'y a pas eu de contact.
    """
    codes = coder(variables, reference)
    nominales = [variable for variable in variables if variable in VARIABLES_QUALITATIVES and variable not in ORDRE_ORDINAL]
    nominales.append(COLONNE_A_NOTE_ASSISTANCE)

    ecarts = pd.DataFrame(index=reference.index)
    for variable in variables:
        if variable == COLONNE_NOTE_ASSISTANCE:
            continue
        if variable in nominales:
            ecarts[variable] = (codes[variable] != codes[variable].mode().iloc[0]).astype(float).where(codes[variable].notna())
        else:
            etendue = codes[variable].max() - codes[variable].min()
            ecarts[variable] = (codes[variable] - codes[variable].median()).abs() / (etendue if etendue > 0 else 1)
    distances = ecarts.mean(axis=1, skipna=False).dropna().sort_values(kind="stable")

    for indice in distances.index:
        observation = reference.loc[indice]
        if not verifier_saisie(saisie_depuis_observation(observation, aujourdhui), aujourdhui):
            return observation
    raise ValueError("Aucune observation de référence ne donne une saisie initiale correcte.")


# ----------------------------------------------------------------------------------------
# 4. AFFICHAGE D'UNE VALEUR
# ----------------------------------------------------------------------------------------

def texte_valeur(variable: str, valeur: Any) -> str:
    """Écrit la valeur d'une variable d'entrée pour un graphique ou un tableau (« 4 », « 21 jours », « non renseignée »)."""
    if pd.isna(valeur):
        return "non renseignée"
    if variable == COLONNE_A_NOTE_ASSISTANCE:
        return "oui" if valeur == 1 else "non"
    if isinstance(valeur, (int, float, np.number)):
        texte = formater_nombre(valeur)
        if variable in UNITES_AFFICHAGE:
            unite = UNITES_AFFICHAGE[variable]
            if unite == "jour" and valeur >= 2:
                unite = "jours"
            texte = f"{texte} {unite}"
        return texte
    return str(valeur).replace("_", " ")


# ----------------------------------------------------------------------------------------
# 5. CONTRÔLES AU DÉMARRAGE
# ----------------------------------------------------------------------------------------

def verifier_ressources(modele_enregistre: dict[str, Any], reference_enregistree: dict[str, Any]) -> None:
    """Vérifie que le modèle enregistré et la référence de l'explication vont ensemble ; lève ValueError sinon.

    Les variables doivent être les mêmes, dans le même ordre ; le modèle doit prédire les notes de 1 à 5 et porter sa MAE de test.
    """
    variables = list(modele_enregistre["variables"])
    if variables != list(reference_enregistree["variables"]):
        raise ValueError(
            "Les variables du modèle et celles de la référence de l'explication ne sont pas les mêmes (ou pas dans le même ordre). "
            "Relancez les notebooks de modélisation puis d'explicabilité."
        )
    if list(reference_enregistree["reference"].columns) != variables:
        raise ValueError("Les colonnes de la référence de l'explication ne suivent pas l'ordre des variables du modèle.")
    if list(modele_enregistre["modele"].classes_) != CLASSES_ATTENDUES:
        raise ValueError(f"Le modèle doit prédire les notes {CLASSES_ATTENDUES}.")
    if "mae" not in modele_enregistre["metriques_test"]:
        raise ValueError("Le fichier du modèle ne contient pas l'erreur absolue moyenne (MAE) de test.")


def verifier_versions(versions_enregistrees: dict[str, str], versions_installees: dict[str, str] | None = None) -> list[str]:
    """Compare les versions (numéro principal et secondaire) des bibliothèques du modèle enregistré à celles installées.

    Donne la liste des écarts, sous forme de messages (vide si tout concorde).
    """
    if versions_installees is None:
        versions_installees = {paquet: metadata.version(paquet) for paquet in PAQUETS_A_VERSION_COMPATIBLE}
    messages = []
    for paquet in PAQUETS_A_VERSION_COMPATIBLE:
        enregistree = versions_enregistrees.get(paquet)
        installee = versions_installees.get(paquet)
        if enregistree is None or installee is None:
            continue
        if enregistree.split(".")[:2] != installee.split(".")[:2]:
            messages.append(f"{paquet} {installee} est installé, alors que le modèle a été enregistré avec {paquet} {enregistree}.")
    return messages

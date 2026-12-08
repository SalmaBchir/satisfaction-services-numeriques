"""
collecte.py : chargement et vérification des données brutes.

Ce module lit le fichier soumissions_brutes.csv et le charge dans un DataFrame pandas.

Il vérifie la structure du CSV et ses en-têtes,
renomme les colonnes du DataFrame avec les noms courts définis dans config.py
et convertit les variables temporelles du DataFrame au format datetime.

Il réalise également le bilan de la collecte au regard des conditions définies avant la diffusion du questionnaire
(CONDITIONS_COLLECTE dans config.py) :
- taille de la collecte ;
- période de collecte ;
- concordance des réponses avec les choix du questionnaire diffusé ;
- diversité des profils des répondants.

Il fournit enfin l'écriture des nombres à la française (virgule décimale),
utilisée par les autres modules et par les notebooks.
"""

import csv
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, SupportsFloat

import pandas as pd

from sources.config import (
    CODES_REPONSES,
    CONDITIONS_COLLECTE,
    ENCODAGE_CSV,
    FICHIER_DICTIONNAIRE,
    FICHIER_SOUMISSIONS_BRUTES,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    NB_COLONNES_ATTENDU,
    NOMS_COLONNES_DATAFRAME,
    SEPARATEUR_CSV,
    VARIABLES_GRILLE_EVALUATION,
)

logger = logging.getLogger(__name__)


def charger_soumissions_brutes(chemin: Path | str = FICHIER_SOUMISSIONS_BRUTES) -> pd.DataFrame:
    """Charge soumissions_brutes.csv dans un DataFrame pandas.

    Toutes les colonnes du CSV sont lues comme du texte dans le DataFrame.

    Seules les cellules vides du CSV deviennent des valeurs manquantes dans le DataFrame.
    Les textes « NA » et « null » du CSV sont conservés comme des valeurs ordinaires.

    Lève une erreur si le fichier CSV est absent, vide, ne contient aucune ligne d'observation
    ou ne comporte pas les 26 colonnes attendues.
    """
    chemin = Path(chemin)

    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin}\n"
            "Exporter les observations Google Sheets au format CSV et enregistrer "
            "le fichier sous le nom soumissions_brutes.csv, ou générer un fichier "
            "de test avec : python tests/generer_exemple_factice.py "
            "(puis copier donnees/raw/exemple_factice.csv sous le nom soumissions_brutes.csv)"
        )

    try:
        soumissions = pd.read_csv(
            chemin,
            sep=SEPARATEUR_CSV,
            encoding=ENCODAGE_CSV,
            dtype=str,              # Lire toutes les colonnes du CSV comme des chaînes de caractères.
            keep_default_na=False,  # Conserver « NA », « null », « None » et « N/A » du CSV comme valeurs ordinaires.
            na_values=[""],         # Interpréter les cellules vides du CSV comme manquantes.
        )
    except pd.errors.EmptyDataError as erreur:
        raise ValueError(
            f"Le fichier soumissions_brutes.csv est vide (aucun en-tête) : {chemin}"
        ) from erreur

    # Supprimer du DataFrame les lignes entièrement vides du CSV.
    soumissions = soumissions.dropna(how="all").reset_index(drop=True)

    if soumissions.empty:
        raise ValueError(
            f"Le fichier soumissions_brutes.csv ne contient aucune observation : {chemin}"
        )

    if soumissions.shape[1] != NB_COLONNES_ATTENDU:
        raise ValueError(
            f"{NB_COLONNES_ATTENDU} colonnes attendues, "
            f"{soumissions.shape[1]} trouvées dans soumissions_brutes.csv.\n"
            "Une colonne a peut-être été ajoutée ou supprimée dans Google Sheets : "
            "vérifier la structure du questionnaire et l'exportation."
        )

    logger.info("Lecture de %s : %d lignes, %d colonnes", chemin.name, *soumissions.shape)
    return soumissions


def noms_colonnes_csv_attendus() -> list[str]:
    """Construit les en-têtes attendus dans soumissions_brutes.csv
    à partir des variables définies dans questionnaire/dictionnaire_variables.csv.
    """
    with open(
        FICHIER_DICTIONNAIRE,
        encoding=ENCODAGE_CSV,
        newline=""
    ) as fichier:
        lignes = list(csv.DictReader(fichier))

    if [ligne["variable"] for ligne in lignes] != NOMS_COLONNES_DATAFRAME:
        raise ValueError(
            "Le dictionnaire des variables ne correspond pas à NOMS_COLONNES_DATAFRAME. "
            "Vérifier questionnaire/dictionnaire_variables.csv et sources/config.py."
        )

    noms = []

    for ligne in lignes:
        variable = ligne["variable"]
        question = ligne["question"]

        if variable in VARIABLES_GRILLE_EVALUATION:
            enonce, critere = question.split(" → ")
            noms.append(f"{enonce.strip()} [{critere.strip()}]")
        else:
            noms.append(question)

    return noms


def _normaliser_texte(texte: str) -> str:
    """Harmonise les apostrophes, les espaces et la forme Unicode afin
    d'ignorer les différences typographiques sans ignorer les différences de contenu.
    """
    texte = unicodedata.normalize("NFC", str(texte))
    texte = texte.replace("’", "'")
    texte = texte.replace("\u00a0", " ")
    texte = texte.replace("\u202f", " ")

    return re.sub(r"\s+", " ", texte).strip()


def verifier_noms_colonnes_csv(soumissions: pd.DataFrame) -> None:
    """Vérifie que les en-têtes du CSV correspondent au questionnaire, dans le même ordre.

    S'applique au DataFrame tel qu'il vient d'être lu : ses colonnes portent encore les en-têtes du CSV.
    """
    noms_attendus = noms_colonnes_csv_attendus()
    noms_trouves = list(soumissions.columns)

    if len(noms_trouves) != len(noms_attendus):
        raise ValueError(
            f"{len(noms_attendus)} en-têtes attendus, "
            f"{len(noms_trouves)} trouvés dans soumissions_brutes.csv."
        )

    ecarts = [
        f"  colonne {numero} du CSV : trouvé « {nom_trouve} »\n"
        f"                     attendu « {nom_attendu} »"
        for numero, (nom_trouve, nom_attendu) in enumerate(zip(noms_trouves, noms_attendus, strict=True), start=1)
        if _normaliser_texte(nom_trouve) != _normaliser_texte(nom_attendu)
    ]

    if ecarts:
        raise ValueError(
            f"{len(ecarts)} en-tête(s) différent(s) de ceux attendus "
            "dans soumissions_brutes.csv :\n"
            + "\n".join(ecarts)
            + "\nVérifier les questions et l'ordre des colonnes dans Google Forms/Sheets."
        )


def renommer_colonnes_dataframe(soumissions: pd.DataFrame) -> pd.DataFrame:
    """Renvoie une copie du DataFrame dont les colonnes sont renommées avec les noms courts définis dans config.py."""
    verifier_noms_colonnes_csv(soumissions)

    soumissions_renommees = soumissions.copy()
    soumissions_renommees.columns = NOMS_COLONNES_DATAFRAME

    return soumissions_renommees


def convertir_dates(soumissions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[Any]]]:
    """Convertit les colonnes horodateur et date_derniere_commande au format datetime.

    Renvoie un tuple contenant le DataFrame converti
    et un dictionnaire des valeurs du CSV non convertibles en date, identifiées par leur index.

    Les valeurs non convertibles en date deviennent NaT, les cellules vides restent manquantes.

    Lève une erreur si aucun horodateur n'est convertible en date.
    """
    converti = soumissions.copy()
    anomalies = {}

    for colonne, format_date in (
        ("horodateur", FORMAT_HORODATEUR),
        ("date_derniere_commande", FORMAT_DATE),
    ):
        texte = soumissions[colonne]
        dates = pd.to_datetime(
            texte,
            format=format_date,
            errors="coerce"
        )

        non_convertibles = texte.notna() & dates.isna()

        if colonne == "horodateur" and not dates.notna().any():
            raise ValueError(
                f"Aucun horodateur convertible en date dans le CSV au format {format_date}. "
                "Vérifier les paramètres régionaux de la feuille Google Sheets "
                "(France : jour/mois/année)."
            )

        converti[colonne] = dates

        if non_convertibles.any():
            anomalies[colonne] = soumissions.index[non_convertibles].tolist()

    return converti, anomalies


# ----------------------------------------------------------------------------------------
# BILAN DE LA COLLECTE
# ----------------------------------------------------------------------------------------

def bilan_taille_collecte(soumissions: pd.DataFrame) -> dict[str, Any]:
    """Compare la taille de la collecte à la taille minimale et à la taille cible souhaitée."""
    nombre = len(soumissions)
    taille_minimale = CONDITIONS_COLLECTE["taille_minimale_collecte"]
    taille_cible = CONDITIONS_COLLECTE["taille_cible_collecte"]

    return {
        "taille_collecte": nombre,
        "taille_minimale": taille_minimale,
        "taille_cible": taille_cible,
        "taille_minimale_atteinte": nombre >= taille_minimale,
        "taille_cible_atteinte": nombre >= taille_cible,
        "manque_pour_taille_minimale": max(0, taille_minimale - nombre),
        "manque_pour_taille_cible": max(0, taille_cible - nombre),
    }


def convertir_reponses_en_codes(soumissions: pd.DataFrame, variable: str) -> pd.Series:
    """Convertit les réponses de la colonne indiquée du DataFrame en codes définis dans config.py."""
    table = {
        _normaliser_texte(texte): code
        for texte, code in CODES_REPONSES[variable].items()
    }

    return soumissions[variable].map(
        lambda valeur: (
            table.get(_normaliser_texte(valeur))
            if pd.notna(valeur)
            else None
        )
    )


def detecter_ecarts_choix_questionnaire(soumissions: pd.DataFrame) -> dict[str, dict[Any, int]]:
    """Repère, dans le DataFrame, les réponses qui ne correspondent pas aux choix du questionnaire diffusé."""
    ecarts = {}

    for variable in CODES_REPONSES:
        choix_connus = {
            _normaliser_texte(texte)
            for texte in CODES_REPONSES[variable]
        }

        valeurs = soumissions[variable].dropna()
        valeurs_a_verifier = valeurs[
            ~valeurs.map(_normaliser_texte).isin(choix_connus)
        ]

        if not valeurs_a_verifier.empty:
            ecarts[variable] = valeurs_a_verifier.value_counts().to_dict()

    return ecarts


def bilan_diversite(soumissions: pd.DataFrame) -> dict[str, Any]:
    """Compare la répartition des observations du DataFrame aux proportions minimales attendues."""
    nombre = len(soumissions)

    part_minimale_groupe = CONDITIONS_COLLECTE[
        "part_minimale_par_groupe_abonnement"
    ]

    abonnements = convertir_reponses_en_codes(
        soumissions,
        "abonnement"
    ).value_counts()

    abonnement = {}

    for code in CODES_REPONSES["abonnement"].values():
        effectif = int(abonnements.get(code, 0))
        part = effectif / nombre if nombre else 0.0

        abonnement[code] = {
            "nombre": effectif,
            "part": part,
            "part_minimale": part_minimale_groupe,
            "condition_respectee": part >= part_minimale_groupe,
        }

    part_minimale_non_etudiants = CONDITIONS_COLLECTE[
        "part_minimale_non_etudiants"
    ]

    statuts = convertir_reponses_en_codes(soumissions, "statut_professionnel")

    effectif_non_etudiants = int(
        (statuts.notna() & (statuts != "etudiant")).sum()
    )

    part_non_etudiants = (
        effectif_non_etudiants / nombre if nombre else 0.0
    )

    return {
        "abonnement": abonnement,
        "non_etudiants": {
            "nombre": effectif_non_etudiants,
            "part": part_non_etudiants,
            "part_minimale": part_minimale_non_etudiants,
            "condition_respectee": (
                part_non_etudiants >= part_minimale_non_etudiants
            ),
        },
    }


def periode_collecte(soumissions_converties: pd.DataFrame) -> dict[str, Any]:
    """Renvoie la première et la dernière observation du DataFrame ainsi que la durée de collecte.

    Le calcul s'appuie sur la colonne horodateur.
    """
    debut = soumissions_converties["horodateur"].min()
    fin = soumissions_converties["horodateur"].max()

    nombre_jours = (
        fin.normalize() - debut.normalize()
    ).days + 1

    return {
        "debut": debut,
        "fin": fin,
        "nb_jours": nombre_jours,
    }


# ----------------------------------------------------------------------------------------
# ÉCRITURE DES NOMBRES
# ----------------------------------------------------------------------------------------

def formater_decimal(valeur: float, decimales: int) -> str:
    """Écrit un nombre avec la virgule décimale et le nombre de décimales demandé (« 3,50 »)."""
    valeur = round(valeur, decimales) + 0  # un zéro ne s'écrit jamais « -0,00 »
    return f"{valeur:.{decimales}f}".replace(".", ",")


def formater_pourcentage(part: float, decimales: int = 1) -> str:
    """Écrit une part (entre 0 et 1) en pourcentage (« 73,0 % »)."""
    return f"{formater_decimal(100 * part, decimales)} %"


def formater_nombre(valeur: SupportsFloat | None) -> str:
    """Écrit un nombre sans zéro inutile (« 4 » ou « 3,5 »), et « — » s'il est manquant."""
    return "—" if pd.isna(valeur) else f"{valeur:g}".replace(".", ",")

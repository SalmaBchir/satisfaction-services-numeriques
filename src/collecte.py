"""
collecte.py : chargement et vérification des données brutes.

Ce module lit le fichier reponses_brutes.csv exporté depuis Google Sheets
et le charge dans un DataFrame pandas.

Il vérifie la structure du CSV et ses en-têtes, renomme les colonnes du
DataFrame avec les noms courts définis dans config.py et convertit les
variables temporelles du DataFrame au format datetime.

Il réalise également, à partir du DataFrame, le bilan de la collecte au regard
des critères définis avant la diffusion du questionnaire
(CRITERES_COLLECTE dans config.py) :
- taille de la collecte : nombre de réponses comparé à la taille minimale et à la taille cible ;
- période de collecte ;
- concordance des réponses avec les choix du questionnaire diffusé ;
- diversité de l'échantillon (abonnement et statut professionnel).
"""

import csv
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from src.config import (
    CODES_REPONSES,
    CRITERES_COLLECTE,
    ENCODAGE_CSV,
    FICHIER_DICTIONNAIRE,
    FICHIER_REPONSES_BRUTES,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    NB_COLONNES_ATTENDU,
    NOMS_COLONNES_DATAFRAME,
    SEPARATEUR_CSV,
    VARIABLES_GRILLE_EVALUATION,
)


def charger_reponses_brutes(chemin=FICHIER_REPONSES_BRUTES):
    """Charge reponses_brutes.csv dans un DataFrame pandas.

    Toutes les colonnes du CSV sont lues comme du texte dans le DataFrame.

    Seules les cellules vides du CSV deviennent des valeurs manquantes dans le DataFrame.
    Les textes « NA » et « null » du CSV sont conservés comme des valeurs ordinaires.

    Lève une erreur si le fichier CSV est absent, vide, ne contient aucune ligne de réponse
    ou ne comporte pas les 26 colonnes attendues.
    """
    chemin = Path(chemin)

    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin}\n"
            "Exporter les réponses Google Sheets au format CSV et enregistrer "
            "le fichier sous le nom reponses_brutes.csv, ou générer un fichier "
            "de test avec : python tests/generer_exemple_factice.py"
        )

    try:
        reponses = pd.read_csv(
            chemin,
            sep=SEPARATEUR_CSV,
            encoding=ENCODAGE_CSV,
            dtype=str,              # Lire toutes les colonnes du CSV comme des chaînes de caractères.
            keep_default_na=False,  # Conserver « NA », « null », « None » et « N/A » du CSV comme valeurs ordinaires.
            na_values=[""],         # Interpréter les cellules vides du CSV comme manquantes.
        )
    except pd.errors.EmptyDataError as erreur:
        raise ValueError(
            f"Le fichier reponses_brutes.csv est vide (aucun en-tête) : {chemin}"
        ) from erreur

    # Supprimer du DataFrame les lignes entièrement vides du CSV.
    reponses = reponses.dropna(how="all").reset_index(drop=True)

    if reponses.empty:
        raise ValueError(
            f"Le fichier reponses_brutes.csv ne contient aucune réponse : {chemin}"
        )

    if reponses.shape[1] != NB_COLONNES_ATTENDU:
        raise ValueError(
            f"{NB_COLONNES_ATTENDU} colonnes attendues, "
            f"{reponses.shape[1]} trouvées dans reponses_brutes.csv.\n"
            "Une colonne a peut-être été ajoutée ou supprimée dans Google Sheets : "
            "vérifier la structure du questionnaire et l'exportation."
        )

    return reponses


def noms_colonnes_csv_attendus():
    """Construit les en-têtes attendus dans reponses_brutes.csv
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
            "Vérifier questionnaire/dictionnaire_variables.csv et src/config.py."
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


def _normaliser_texte(texte):
    """Normalise un texte pour comparer deux en-têtes du CSV ou deux réponses du DataFrame.

    Harmonise les apostrophes, les espaces et la forme Unicode afin
    d'ignorer les différences typographiques sans ignorer les différences de contenu.
    """
    texte = unicodedata.normalize("NFC", str(texte))
    texte = texte.replace("’", "'")
    texte = texte.replace("\u00a0", " ")
    texte = texte.replace("\u202f", " ")

    return re.sub(r"\s+", " ", texte).strip()


def verifier_noms_colonnes_csv(reponses):
    """Vérifie que les en-têtes du CSV correspondent au questionnaire, dans le même ordre.

    S'applique au DataFrame tel qu'il vient d'être lu : ses colonnes portent encore
    les en-têtes du CSV.
    """
    noms_attendus = noms_colonnes_csv_attendus()
    noms_trouves = list(reponses.columns)

    if len(noms_trouves) != len(noms_attendus):
        raise ValueError(
            f"{len(noms_attendus)} en-têtes attendus, "
            f"{len(noms_trouves)} trouvés dans reponses_brutes.csv."
        )

    ecarts = [
        f"  colonne {numero} du CSV : trouvé « {nom_trouve} »\n"
        f"                     attendu « {nom_attendu} »"
        for numero, (nom_trouve, nom_attendu)
        in enumerate(zip(noms_trouves, noms_attendus), start=1)
        if _normaliser_texte(nom_trouve)
        != _normaliser_texte(nom_attendu)
    ]

    if ecarts:
        raise ValueError(
            f"{len(ecarts)} en-tête(s) différent(s) de ceux attendus "
            "dans reponses_brutes.csv :\n"
            + "\n".join(ecarts)
            + "\nVérifier les questions et l'ordre des colonnes dans Google Forms/Sheets."
        )


def renommer_colonnes_dataframe(reponses):
    """Renvoie une copie du DataFrame dont les colonnes portent les noms courts définis dans config.py.

    Les en-têtes du CSV sont vérifiés avant le renommage.
    """
    verifier_noms_colonnes_csv(reponses)

    reponses_renommees = reponses.copy()
    reponses_renommees.columns = NOMS_COLONNES_DATAFRAME

    return reponses_renommees


def convertir_dates(reponses):
    """Convertit les colonnes horodateur et date_derniere_commande du DataFrame au format datetime.

    Renvoie un tuple contenant :
    - une copie du DataFrame avec les dates converties ;
    - un dictionnaire des anomalies : pour chaque colonne, les index du DataFrame
      dont la date du CSV est non vide et illisible (numéro de ligne dans le CSV
      = index + 2, en comptant la ligne d'en-tête, si aucune ligne vide n'a été
      supprimée au chargement).

    Les dates illisibles du CSV deviennent NaT dans le DataFrame converti.
    Les cellules vides du CSV restent manquantes.
    Lève une erreur si aucun horodateur du CSV n'est lisible.
    """
    converti = reponses.copy()
    anomalies = {}

    for colonne, format_date in (
        ("horodateur", FORMAT_HORODATEUR),
        ("date_derniere_commande", FORMAT_DATE),
    ):
        texte = reponses[colonne]
        dates = pd.to_datetime(
            texte,
            format=format_date,
            errors="coerce"
        )

        illisibles = texte.notna() & dates.isna()

        if colonne == "horodateur" and not dates.notna().any():
            raise ValueError(
                f"Aucun horodateur lisible dans le CSV au format {format_date}. "
                "Vérifier les paramètres régionaux de la feuille Google Sheets "
                "(France : jour/mois/année)."
            )

        converti[colonne] = dates

        if illisibles.any():
            anomalies[colonne] = list(reponses.index[illisibles])

    return converti, anomalies


# ---------------------------------------------------------------------------
# BILAN DE LA COLLECTE
# ---------------------------------------------------------------------------
# Ces fonctions s'appliquent au DataFrame dont les colonnes ont été renommées.
# Elles ne modifient ni ne suppriment aucune réponse du DataFrame.


def bilan_taille_collecte(reponses):
    """Compare la taille de la collecte (nombre de réponses du DataFrame, une par ligne)
    à la taille minimale et à la taille cible de la collecte.
    """
    nombre = len(reponses)
    taille_minimale = CRITERES_COLLECTE["taille_minimale_collecte"]
    taille_cible = CRITERES_COLLECTE["taille_cible_collecte"]

    return {
        "taille_collecte": nombre,
        "taille_minimale": taille_minimale,
        "taille_cible": taille_cible,
        "taille_minimale_atteinte": nombre >= taille_minimale,
        "taille_cible_atteinte": nombre >= taille_cible,
        "manque_pour_taille_minimale": max(0, taille_minimale - nombre),
        "manque_pour_taille_cible": max(0, taille_cible - nombre),
    }


def _en_codes(reponses, variable):
    """Convertit les réponses de la colonne indiquée du DataFrame en codes définis dans config.py.

    Les réponses sans code deviennent des valeurs manquantes.
    Le DataFrame transmis en argument n'est pas modifié.
    """
    table = {
        _normaliser_texte(texte): code
        for texte, code in CODES_REPONSES[variable].items()
    }

    return reponses[variable].map(
        lambda valeur: (
            table.get(_normaliser_texte(valeur))
            if pd.notna(valeur)
            else None
        )
    )


def detecter_ecarts_choix_questionnaire(reponses):
    """Repère, dans le DataFrame, les réponses qui ne correspondent pas aux choix du questionnaire diffusé.

    Le contrôle porte sur les colonnes catégorielles du DataFrame définies dans CODES_REPONSES.
    Renvoie {colonne: {réponse: nombre}}.
    """
    ecarts = {}

    for variable in CODES_REPONSES:
        choix_connus = {
            _normaliser_texte(texte)
            for texte in CODES_REPONSES[variable]
        }

        valeurs = reponses[variable].dropna()
        valeurs_a_verifier = valeurs[
            ~valeurs.map(_normaliser_texte).isin(choix_connus)
        ]

        if not valeurs_a_verifier.empty:
            ecarts[variable] = valeurs_a_verifier.value_counts().to_dict()

    return ecarts


def bilan_diversite(reponses):
    """Compare la répartition des réponses du DataFrame aux proportions minimales attendues.

    - abonnement : chaque groupe devrait représenter au moins la proportion
      minimale définie dans CRITERES_COLLECTE ;
    - non_etudiants : la proportion de non-étudiants devrait atteindre la
      proportion minimale définie dans CRITERES_COLLECTE.
    """
    nombre = len(reponses)

    part_minimale_groupe = CRITERES_COLLECTE[
        "part_minimale_par_groupe_abonnement"
    ]

    abonnements = _en_codes(
        reponses,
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
            "seuil_atteint": part >= part_minimale_groupe,
        }

    part_minimale_non_etudiants = CRITERES_COLLECTE[
        "part_minimale_non_etudiants"
    ]

    statuts = _en_codes(reponses, "statut_professionnel")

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
            "seuil_atteint": (
                part_non_etudiants >= part_minimale_non_etudiants
            ),
        },
    }


def periode_collecte(reponses_converties):
    """Renvoie la première et la dernière réponse du DataFrame ainsi que la durée de collecte.

    Le calcul s'appuie sur la colonne horodateur.
    À appliquer au DataFrame renvoyé par convertir_dates().
    """
    debut = reponses_converties["horodateur"].min()
    fin = reponses_converties["horodateur"].max()

    nombre_jours = (
        fin.normalize() - debut.normalize()
    ).days + 1

    return {
        "debut": debut,
        "fin": fin,
        "nb_jours": nombre_jours,
    }


if __name__ == "__main__":
    # Test rapide : python -m src.collecte [chemin du fichier CSV]
    fichier = (
        sys.argv[1]
        if len(sys.argv) > 1
        else FICHIER_REPONSES_BRUTES
    )

    brutes = charger_reponses_brutes(fichier)
    brutes_initiales = brutes.copy(deep=True)

    print(f"Fichier CSV : {fichier}")
    print(
        f"Réponses lues dans le CSV : {brutes.shape[0]} | "
        f"Colonnes lues dans le CSV : {brutes.shape[1]}"
    )
    print(
        "Valeurs manquantes dans le DataFrame (cellules vides du CSV) : "
        f"{int(brutes.isna().sum().sum())}"
    )
    print(
        "Types des colonnes du DataFrame à la lecture :",
        sorted({str(type_) for type_ in brutes.dtypes})
    )

    reponses_renommees = renommer_colonnes_dataframe(brutes)

    print("\nStructure du DataFrame :")
    print("  En-têtes du CSV vérifiés ; colonnes du DataFrame renommées.")
    print(
        "  Colonnes du DataFrame :",
        ", ".join(reponses_renommees.columns[:4]),
        "...",
        reponses_renommees.columns[-1]
    )

    converties, anomalies = convertir_dates(reponses_renommees)

    print(
        "  Dates illisibles du CSV (index du DataFrame ; ligne du CSV = index + 2) :",
        anomalies if anomalies else "aucune"
    )

    print("\nBilan de la collecte (calculé sur le DataFrame) :")

    bilan_taille = bilan_taille_collecte(reponses_renommees)

    print(
        f"  Taille de la collecte : {bilan_taille['taille_collecte']} réponses (lignes du DataFrame) | "
        f"Taille minimale de la collecte : {bilan_taille['taille_minimale']} "
        f"({'atteinte' if bilan_taille['taille_minimale_atteinte'] else 'non atteinte'}) | "
        f"Taille cible de la collecte : {bilan_taille['taille_cible']} "
        f"({'atteinte' if bilan_taille['taille_cible_atteinte'] else 'non atteinte'})"
    )
    print(
        f"  Réponses manquantes pour atteindre la taille cible : "
        f"{bilan_taille['manque_pour_taille_cible']}"
    )

    periode = periode_collecte(converties)

    print(
        f"  Période de collecte : du {periode['debut']:%d/%m/%Y} "
        f"au {periode['fin']:%d/%m/%Y} "
        f"({periode['nb_jours']} jours)"
    )

    ecarts_choix = detecter_ecarts_choix_questionnaire(reponses_renommees)

    print(
        "  Réponses du DataFrame ne correspondant pas aux choix du questionnaire diffusé :",
        ecarts_choix if ecarts_choix else "aucune"
    )

    diversite = bilan_diversite(reponses_renommees)

    print("  Répartition par abonnement :")

    for code, valeurs in diversite["abonnement"].items():
        print(
            f"    {code} : {valeurs['nombre']} réponses "
            f"({valeurs['part']:.0%}) | "
            f"Proportion minimale attendue : {valeurs['part_minimale']:.0%} "
            f"({'seuil atteint' if valeurs['seuil_atteint'] else 'seuil non atteint'})"
        )

    non_etudiants = diversite["non_etudiants"]

    print(
        f"  Non-étudiants : {non_etudiants['nombre']} réponses "
        f"({non_etudiants['part']:.0%}) | "
        f"Proportion minimale attendue : {non_etudiants['part_minimale']:.0%} "
        f"({'seuil atteint' if non_etudiants['seuil_atteint'] else 'seuil non atteint'})"
    )

    print(
        "\nDataFrame brut inchangé en mémoire :",
        brutes.equals(brutes_initiales)
    )

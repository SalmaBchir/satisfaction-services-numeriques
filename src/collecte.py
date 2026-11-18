"""
collecte.py : chargement et vérification des données brutes.

Ce module lit le fichier reponses_brutes.csv exporté depuis Google Sheets.

Il vérifie la structure du fichier et ses en-têtes, renomme les colonnes du
DataFrame avec les noms courts définis dans config.py et convertit les
variables temporelles au format datetime.

Il réalise également des contrôles liés à la collecte :
- effectif des réponses par rapport aux objectifs fixés ;
- cohérence des réponses avec les choix du questionnaire pour les variables
  catégorielles ;
- diversité de l'échantillon selon l'abonnement et le statut professionnel ;
- période couverte par la collecte ;
- présence éventuelle de données personnelles dans les commentaires.
"""

import csv
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from src.config import (
    CODES_REPONSES,
    ENCODAGE_CSV,
    FICHIER_DICTIONNAIRE,
    FICHIER_REPONSES_BRUTES,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    MOTIFS_DONNEES_PERSONNELLES,
    NB_COLONNES_ATTENDU,
    NOMS_COLONNES_DATAFRAME,
    OBJECTIFS_COLLECTE,
    SEPARATEUR_CSV,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_TEXTUELLES,
)


def charger_reponses_brutes(chemin=FICHIER_REPONSES_BRUTES):
    """Charge reponses_brutes.csv dans un DataFrame pandas.

    Toutes les colonnes sont initialement lues comme du texte.

    Seules les cellules vides sont considérées comme des valeurs manquantes.
    Les textes « NA » et « null » sont conservés comme des valeurs ordinaires.

    Lève une erreur si le fichier est absent, vide, ne contient aucune ligne de réponse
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
            dtype=str,              # Lire toutes les colonnes comme des chaînes de caractères.
            keep_default_na=False,  # Conserver « NA », « null », « None » et « N/A » comme valeurs ordinaires.
            na_values=[""],         # Interpréter les cellules vides comme manquantes.
        )
    except pd.errors.EmptyDataError as erreur:
        raise ValueError(
            f"Le fichier reponses_brutes.csv est vide (aucun en-tête) : {chemin}"
        ) from erreur

    # Supprimer les lignes entièrement vides.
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
    """Normalise un texte pour comparer deux en-têtes de colonnes.

    Harmonise les apostrophes, les espaces et la forme Unicode afin
    d'ignorer les différences typographiques sans ignorer les différences de contenu.
    """
    texte = unicodedata.normalize("NFC", str(texte))
    texte = texte.replace("’", "'")
    texte = texte.replace("\u00a0", " ")
    texte = texte.replace("\u202f", " ")

    return re.sub(r"\s+", " ", texte).strip()


def verifier_noms_colonnes_csv(reponses):
    """Vérifie que les en-têtes du CSV correspondent au questionnaire, dans le même ordre."""
    noms_attendus = noms_colonnes_csv_attendus()
    noms_trouves = list(reponses.columns)

    if len(noms_trouves) != len(noms_attendus):
        raise ValueError(
            f"{len(noms_attendus)} en-têtes attendus, "
            f"{len(noms_trouves)} trouvés dans reponses_brutes.csv."
        )

    ecarts = [
        f"  colonne {numero} : trouvé « {nom_trouve} »\n"
        f"              attendu « {nom_attendu} »"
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
    """Renvoie une copie du DataFrame avec les noms courts définis dans config.py."""
    verifier_noms_colonnes_csv(reponses)

    reponses_renommees = reponses.copy()
    reponses_renommees.columns = NOMS_COLONNES_DATAFRAME

    return reponses_renommees


def convertir_dates(reponses):
    """Convertit les colonnes horodateur et date_derniere_commande au format datetime.

    Renvoie un tuple contenant :
    - une copie du DataFrame avec les dates converties ;
    - un dictionnaire des anomalies, indiquant les lignes contenant des dates non vides et illisibles.

    Les dates illisibles deviennent NaT. Les cellules vides restent manquantes.
    Lève une erreur si aucun horodateur n'est lisible.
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
                f"Aucun horodateur lisible au format {format_date}. "
                "Vérifier les paramètres régionaux de la feuille Google Sheets "
                "(France : jour/mois/année)."
            )

        converti[colonne] = dates

        if illisibles.any():
            anomalies[colonne] = list(reponses.index[illisibles])

    return converti, anomalies


# ---------------------------------------------------------------------------
# CONTRÔLES DE LA COLLECTE
# ---------------------------------------------------------------------------
# Ces fonctions s'appliquent au DataFrame dont les colonnes ont été renommées.
# Elles ne modifient ni ne suppriment aucune réponse collectée.


def bilan_effectif(reponses):
    """Compare le nombre de réponses collectées aux objectifs de collecte."""
    nombre = len(reponses)
    minimum = OBJECTIFS_COLLECTE["nb_reponses_minimum"]
    cible = OBJECTIFS_COLLECTE["nb_reponses_cible"]

    return {
        "nb_reponses": nombre,
        "minimum": minimum,
        "cible": cible,
        "minimum_atteint": nombre >= minimum,
        "cible_atteinte": nombre >= cible,
        "manque_pour_minimum": max(0, minimum - nombre),
        "manque_pour_cible": max(0, cible - nombre),
    }


def _en_codes(reponses, variable):
    """Convertit les réponses de la variable indiquée en codes définis dans config.py.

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
    """Repère les écarts entre les réponses enregistrées et les choix du questionnaire.

    Le contrôle porte sur les variables catégorielles définies dans CODES_REPONSES.
    Renvoie {variable: {réponse: nombre}}.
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
    """Compare la répartition de l'échantillon aux objectifs de diversité.

    - abonnement : chaque groupe devrait représenter au moins la part minimale
      définie dans OBJECTIFS_COLLECTE ;
    - non_etudiants : la part de non-étudiants devrait atteindre l'objectif fixé.
    """
    nombre = len(reponses)

    objectif_groupe = OBJECTIFS_COLLECTE[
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
            "objectif": objectif_groupe,
            "objectif_atteint": part >= objectif_groupe,
        }

    objectif_non_etudiants = OBJECTIFS_COLLECTE[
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
            "objectif": objectif_non_etudiants,
            "objectif_atteint": (
                part_non_etudiants >= objectif_non_etudiants
            ),
        },
    }


def periode_collecte(reponses_converties):
    """Renvoie la première et la dernière réponse ainsi que la durée de collecte.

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


def detecter_donnees_personnelles(reponses):
    """Repère les données personnelles dans les commentaires libres.

    Détecte notamment les adresses e-mail, les numéros de téléphone et les
    liens à l'aide des expressions régulières de config.py.

    Renvoie une liste de dictionnaires contenant l'index pandas de la réponse,
    le nom de la colonne et le type de donnée détecté.

    Le texte repéré n'est volontairement pas renvoyé afin de ne pas recopier
    la donnée personnelle.

    Cette détection est partielle : les noms et les adresses postales ne sont
    pas nécessairement repérés. Les données détectées ne sont pas supprimées
    ici ; leur masquage est réalisé dans nettoyage.py.
    """
    trouvailles = []

    for colonne in VARIABLES_TEXTUELLES:
        for ligne, texte in reponses[colonne].dropna().items():
            for type_donnee, motif in MOTIFS_DONNEES_PERSONNELLES.items():
                if re.search(motif, texte):
                    trouvailles.append({
                        "ligne": ligne,
                        "colonne": colonne,
                        "type": type_donnee,
                    })

    return trouvailles


if __name__ == "__main__":
    # Test rapide : python -m src.collecte [chemin du fichier CSV]
    fichier = (
        sys.argv[1]
        if len(sys.argv) > 1
        else FICHIER_REPONSES_BRUTES
    )

    brutes = charger_reponses_brutes(fichier)
    brutes_initiales = brutes.copy(deep=True)

    print(f"Fichier : {fichier}")
    print(
        f"Réponses : {brutes.shape[0]} | "
        f"Colonnes : {brutes.shape[1]}"
    )
    print(
        "Cellules vides : "
        f"{int(brutes.isna().sum().sum())}"
    )
    print(
        "Types de colonnes :",
        sorted({str(type_) for type_ in brutes.dtypes})
    )

    reponses_renommees = renommer_colonnes_dataframe(brutes)

    print("\nStructure du DataFrame :")
    print("  En-têtes du CSV vérifiés ; colonnes du DataFrame renommées.")
    print(
        "  Colonnes :",
        ", ".join(reponses_renommees.columns[:4]),
        "...",
        reponses_renommees.columns[-1]
    )

    converties, anomalies = convertir_dates(reponses_renommees)

    print(
        "  Dates non reconnues :",
        anomalies if anomalies else "aucune"
    )

    print("\nContrôles de la collecte :")

    effectif = bilan_effectif(reponses_renommees)

    print(
        f"  Effectif : {effectif['nb_reponses']} réponses | "
        f"Minimum : {effectif['minimum']} "
        f"({'atteint' if effectif['minimum_atteint'] else 'non atteint'}) | "
        f"Cible : {effectif['cible']} "
        f"({'atteinte' if effectif['cible_atteinte'] else 'non atteinte'})"
    )
    print(
        f"  Réponses manquantes pour atteindre la cible : "
        f"{effectif['manque_pour_cible']}"
    )

    periode = periode_collecte(converties)

    print(
        f"  Période de collecte : du {periode['debut']:%d/%m/%Y} "
        f"au {periode['fin']:%d/%m/%Y} "
        f"({periode['nb_jours']} jours)"
    )

    ecarts_choix = detecter_ecarts_choix_questionnaire(reponses_renommees)

    print(
        "  Écarts avec les choix du questionnaire :",
        ecarts_choix if ecarts_choix else "aucun"
    )

    diversite = bilan_diversite(reponses_renommees)

    print("  Répartition par abonnement :")

    for code, valeurs in diversite["abonnement"].items():
        print(
            f"    {code} : {valeurs['nombre']} réponses "
            f"({valeurs['part']:.0%}) | "
            f"Objectif : {valeurs['objectif']:.0%} "
            f"({'atteint' if valeurs['objectif_atteint'] else 'non atteint'})"
        )

    non_etudiants = diversite["non_etudiants"]

    print(
        f"  Non-étudiants : {non_etudiants['nombre']} réponses "
        f"({non_etudiants['part']:.0%}) | "
        f"Objectif : {non_etudiants['objectif']:.0%} "
        f"({'atteint' if non_etudiants['objectif_atteint'] else 'non atteint'})"
    )

    personnelles = detecter_donnees_personnelles(reponses_renommees)

    print(
        f"  Données personnelles repérées : {len(personnelles)}"
    )

    for trouvaille in personnelles:
        print(
            f"    - Ligne {trouvaille['ligne']}, "
            f"colonne {trouvaille['colonne']} : "
            f"{trouvaille['type']}"
        )

    print(
        "    Pour retrouver la ligne dans le tableur : "
        "index pandas + 2."
    )

    print(
        "\nDonnées brutes inchangées en mémoire :",
        brutes.equals(brutes_initiales)
    )

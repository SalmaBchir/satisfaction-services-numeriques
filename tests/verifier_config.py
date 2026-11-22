"""
verifier_config.py : vérifie la cohérence de src/config.py.
"""

import csv
import re
import sys
from datetime import datetime
from pathlib import Path


RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from src.config import (  # noqa: E402
    BORNES_TRANCHES_AGE,
    CODES_REPONSES,
    COLONNE_CIBLE,
    COLONNES_EXCLUES,
    COLONNES_EXPLICATIVES,
    CONDITIONS_COLLECTE,
    ECART_SATISFACTION_INTENTION,
    ECHELLE_MAX,
    ECHELLE_MIN,
    ENCODAGE_CSV,
    ETIQUETTES_TRANCHES_AGE,
    FICHIER_DICTIONNAIRE,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    MOIS_COHERENCE_COMMANDE,
    MOTIFS_DONNEES_PERSONNELLES,
    NB_COLONNES_ATTENDU,
    NOMS_COLONNES_DATAFRAME,
    ORDRE_ORDINAL,
    PLAGES_VALIDES,
    RACINE as RACINE_CONFIG,
    SEUIL_SATISFACTION,
    SEUILS_VIGILANCE,
    VARIABLES_A_ENCODER_NUMERIQUEMENT,
    VARIABLES_DECIMALES_ACCEPTEES,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_ORDINALES_LIKERT,
    VARIABLES_QUALITATIVES,
    VARIABLES_QUALITATIVES_NOMINALES,
    VARIABLES_QUALITATIVES_ORDINALES,
    VARIABLES_QUANTITATIVES_CONTINUES,
    VARIABLES_QUANTITATIVES_DISCRETES,
    VARIABLES_TEMPORELLES,
    VARIABLES_TEXTUELLES,
)


# ----------------------------------------------------------------------------------------
# 1. CONCORDANCE AVEC LE DICTIONNAIRE DES VARIABLES (CSV)
# ----------------------------------------------------------------------------------------

def verifier_dictionnaire():
    """Compare config.py et questionnaire/dictionnaire_variables.csv (noms, ordre, nature, rôle, codes, etc.)."""
    with open(FICHIER_DICTIONNAIRE, encoding=ENCODAGE_CSV, newline="") as fichier:
        lignes = list(csv.DictReader(fichier))

    variables = [ligne["variable"] for ligne in lignes]
    assert variables == NOMS_COLONNES_DATAFRAME, (
        "NOMS_COLONNES_DATAFRAME ne correspond pas au dictionnaire des variables :\n"
        f"  dictionnaire : {variables}\n"
        f"  config.py    : {NOMS_COLONNES_DATAFRAME}"
    )

    # Nature : début du texte attendu dans le dictionnaire, selon la famille définie dans config.py.
    nature_attendue = {}
    nature_attendue.update({c: "Date" for c in VARIABLES_TEMPORELLES})
    nature_attendue.update({c: "Quantitative discrète" for c in VARIABLES_QUANTITATIVES_DISCRETES})
    nature_attendue.update({c: "Quantitative continue" for c in VARIABLES_QUANTITATIVES_CONTINUES})
    nature_attendue.update({c: "Qualitative ordinale" for c in VARIABLES_ORDINALES_LIKERT})
    nature_attendue.update({c: "Qualitative nominale" for c in VARIABLES_QUALITATIVES_NOMINALES})
    nature_attendue.update({c: "Qualitative ordinale" for c in VARIABLES_QUALITATIVES_ORDINALES})
    nature_attendue.update({c: "Texte" for c in VARIABLES_TEXTUELLES})

    for ligne in lignes:
        variable = ligne["variable"]

        # Rôle : Cible, Exclue, Texte (analysé à part) ou Explicative.
        if variable == COLONNE_CIBLE:
            role_attendu = "Cible"
        elif variable in COLONNES_EXCLUES:
            role_attendu = "Exclue"
        elif variable in VARIABLES_TEXTUELLES:
            role_attendu = "Texte"
        else:
            role_attendu = "Explicative"

        assert ligne["nature"].startswith(nature_attendue[variable]), (
            f"Nature incohérente pour {variable} : dictionnaire « {ligne['nature']} », "
            f"config.py attend « {nature_attendue[variable]} »."
        )
        assert ligne["role"].startswith(role_attendu), (
            f"Rôle incohérent pour {variable} : dictionnaire « {ligne['role']} », "
            f"config.py attend « {role_attendu} »."
        )

        # Réponses et codes : « réponse → code / réponse → code » dans la colonne modalites du dictionnaire (CSV).
        if variable in CODES_REPONSES:
            codes_dictionnaire = dict(
                element.split(" → ")
                for element in ligne["modalites"].split(" / ")
            )
            assert codes_dictionnaire == CODES_REPONSES[variable], (
                f"Réponses ou codes différents pour {variable} entre le dictionnaire et config.py."
            )

    # Plages de valeurs : « Nombre entre X et Y » dans la colonne modalites du dictionnaire (CSV).
    for ligne in lignes:
        variable = ligne["variable"]
        if variable in PLAGES_VALIDES:
            trouve = re.search(r"entre (\d+) et (\d+)", ligne["modalites"])
            assert trouve, f"Plage introuvable dans le dictionnaire pour {variable}."
            assert (int(trouve.group(1)), int(trouve.group(2))) == PLAGES_VALIDES[variable], (
                f"Plage différente pour {variable} entre le dictionnaire et config.py."
            )

    # Colonne obligatoire du dictionnaire (CSV) : valeurs exactes « oui », « non » ou « auto ».
    # Aucune normalisation silencieuse (casse, espaces) : une valeur mal écrite est signalée
    # avec sa variable, au lieu de provoquer une fausse divergence sur les variables facultatives.
    ecarts_obligatoire = [
        f"  {ligne['variable']} : « {ligne['obligatoire']} »"
        for ligne in lignes
        if ligne["obligatoire"] not in {"oui", "non", "auto"}
    ]
    assert not ecarts_obligatoire, (
        "Valeur inattendue dans la colonne obligatoire du dictionnaire (attendu : oui, non ou auto) :\n"
        + "\n".join(ecarts_obligatoire)
    )

    # Variables facultatives : colonne obligatoire = « non » dans le dictionnaire (CSV).
    facultatives_dictionnaire = {
        ligne["variable"] for ligne in lignes if ligne["obligatoire"] == "non"
    }
    assert facultatives_dictionnaire == set(VARIABLES_FACULTATIVES), (
        "Variables facultatives différentes entre le dictionnaire et config.py :\n"
        f"  dictionnaire (obligatoire = non) : {sorted(facultatives_dictionnaire)}\n"
        f"  config.py                        : {sorted(VARIABLES_FACULTATIVES)}"
    )

    # Seuils de vigilance : « examiner les valeurs au-dessus de N » dans la colonne controle du dictionnaire (CSV).
    # Chaque seuil est comparé séparément, et toutes les occurrences du motif sont lues
    # (pas seulement la première). La valeur de config.py n'est jamais remplacée
    # par celle du dictionnaire : le contrôle signale seulement l'écart.
    motif_seuil = r"examiner les valeurs au-dessus de (\d+)"
    ecarts_seuils = []

    for ligne in lignes:
        variable = ligne["variable"]
        seuils_dictionnaire = sorted(
            {int(seuil) for seuil in re.findall(motif_seuil, ligne["controle"])}
        )
        texte_seuils = ", ".join(str(seuil) for seuil in seuils_dictionnaire)

        if variable in SEUILS_VIGILANCE:
            seuil_config = SEUILS_VIGILANCE[variable]

            if not seuils_dictionnaire:
                ecarts_seuils.append(
                    f"  {variable} : seuil {seuil_config} dans config.py, "
                    "mais aucun seuil « examiner les valeurs au-dessus de N » dans le dictionnaire."
                )
            elif len(seuils_dictionnaire) > 1:
                ecarts_seuils.append(
                    f"  {variable} : plusieurs seuils différents dans le dictionnaire "
                    f"({texte_seuils}), seuil {seuil_config} dans config.py."
                )
            elif seuils_dictionnaire[0] != seuil_config:
                ecarts_seuils.append(
                    f"  {variable} : seuil {seuil_config} dans config.py, "
                    f"{seuils_dictionnaire[0]} dans le dictionnaire."
                )
        elif seuils_dictionnaire:
            ecarts_seuils.append(
                f"  {variable} : seuil {texte_seuils} dans le dictionnaire, "
                "absent de SEUILS_VIGILANCE dans config.py."
            )

    assert not ecarts_seuils, (
        "Seuils de vigilance différents entre le dictionnaire et config.py :\n"
        + "\n".join(ecarts_seuils)
    )

    # Mois de cohérence : « N mois » dans la colonne controle de date_derniere_commande (CSV).
    # L'espace est obligatoire dans le motif : « 12 mois » est lu, pas « nombre_commandes_12_mois ».
    ligne_date = next(
        ligne for ligne in lignes if ligne["variable"] == "date_derniere_commande"
    )
    mois_dictionnaire = {
        int(mois) for mois in re.findall(r"(\d+) mois", ligne_date["controle"])
    }
    assert mois_dictionnaire == {MOIS_COHERENCE_COMMANDE}, (
        "Nombre de mois de cohérence différent entre le dictionnaire et config.py : "
        f"dictionnaire {sorted(mois_dictionnaire) if mois_dictionnaire else 'aucun'}, "
        f"config.py {MOIS_COHERENCE_COMMANDE}."
    )

    # Écart de notes : « écart d’au moins N points » dans la colonne controle de satisfaction_globale et de intention_reutilisation (CSV).
    for variable in (COLONNE_CIBLE, "intention_reutilisation"):
        ligne_notes = next(ligne for ligne in lignes if ligne["variable"] == variable)
        ecarts_dictionnaire = {
            int(ecart) for ecart in re.findall(r"écart d[’']au moins (\d+) points", ligne_notes["controle"])
        }
        assert ecarts_dictionnaire == {ECART_SATISFACTION_INTENTION}, (
            f"Écart de notes différent entre le dictionnaire ({variable}) et config.py : "
            f"dictionnaire {sorted(ecarts_dictionnaire) if ecarts_dictionnaire else 'aucun'}, "
            f"config.py {ECART_SATISFACTION_INTENTION}."
        )

    print(
        "Dictionnaire des variables : noms, ordre, natures, rôles, codes, plages, "
        "variables facultatives, seuils de vigilance, mois de cohérence et écart des notes cohérents."
    )


# ----------------------------------------------------------------------------------------
# 2. COHÉRENCE INTERNE DE CONFIG.PY
# ----------------------------------------------------------------------------------------

def verifier_configuration():
    """Vérifie la cohérence des paramètres définis dans src/config.py."""

    # Vérification du nombre et de l'unicité des colonnes du DataFrame
    assert NB_COLONNES_ATTENDU == 26, (
        f"26 colonnes du DataFrame attendues, {NB_COLONNES_ATTENDU} définies dans NOMS_COLONNES_DATAFRAME."
    )
    assert len(set(NOMS_COLONNES_DATAFRAME)) == NB_COLONNES_ATTENDU, (
        "Un nom de colonne du DataFrame apparaît plusieurs fois."
    )

    # Vérification des familles de variables :
    # chaque colonne doit appartenir à une seule famille.
    familles = [
        VARIABLES_TEMPORELLES,
        VARIABLES_A_ENCODER_NUMERIQUEMENT,
        VARIABLES_QUALITATIVES,
        VARIABLES_TEXTUELLES,
    ]

    toutes_les_colonnes = [
        colonne
        for famille in familles
        for colonne in famille
    ]

    assert len(toutes_les_colonnes) == len(set(toutes_les_colonnes)), (
        "Une colonne appartient à plusieurs familles de variables."
    )

    assert set(toutes_les_colonnes) == set(NOMS_COLONNES_DATAFRAME), (
        f"Colonnes non classées : "
        f"{sorted(set(NOMS_COLONNES_DATAFRAME) - set(toutes_les_colonnes))} ; "
        f"colonnes inconnues : "
        f"{sorted(set(toutes_les_colonnes) - set(NOMS_COLONNES_DATAFRAME))}"
    )

    # Vérification des rôles des variables
    assert COLONNE_CIBLE in NOMS_COLONNES_DATAFRAME, (
        "La variable cible n'existe pas dans la liste des colonnes."
    )

    assert all(colonne in NOMS_COLONNES_DATAFRAME for colonne in COLONNES_EXCLUES), (
        "Une variable exclue n'existe pas dans la liste des colonnes."
    )

    assert COLONNE_CIBLE not in COLONNES_EXCLUES, (
        "La variable cible ne doit pas figurer parmi les variables exclues."
    )

    assert COLONNE_CIBLE not in COLONNES_EXPLICATIVES, (
        "La variable cible ne doit pas figurer parmi les variables explicatives."
    )

    assert not set(COLONNES_EXCLUES) & set(COLONNES_EXPLICATIVES), (
        "Une variable exclue figure parmi les variables explicatives."
    )

    assert not set(VARIABLES_TEXTUELLES) & set(COLONNES_EXPLICATIVES), (
        "Une variable textuelle figure parmi les variables explicatives."
    )

    # Vérification des variables facultatives
    assert set(VARIABLES_FACULTATIVES) <= set(NOMS_COLONNES_DATAFRAME), (
        "Une variable facultative n'existe pas dans la liste des colonnes : "
        f"{sorted(set(VARIABLES_FACULTATIVES) - set(NOMS_COLONNES_DATAFRAME))}"
    )

    assert len(VARIABLES_FACULTATIVES) == len(set(VARIABLES_FACULTATIVES)), (
        "Une variable facultative apparaît plusieurs fois : "
        f"{sorted({c for c in VARIABLES_FACULTATIVES if VARIABLES_FACULTATIVES.count(c) > 1})}"
    )

    assert COLONNE_CIBLE not in VARIABLES_FACULTATIVES, (
        "La variable cible ne doit pas figurer parmi les variables facultatives."
    )

    assert COLONNE_CIBLE in VARIABLES_ORDINALES_LIKERT, (
        "La variable cible doit être une variable ordinale de type Likert (note de 1 à 5)."
    )

    assert len(VARIABLES_GRILLE_EVALUATION) == 9, (
        "La grille d'évaluation doit contenir exactement 9 critères."
    )

    assert set(VARIABLES_GRILLE_EVALUATION) <= set(NOMS_COLONNES_DATAFRAME), (
        "Un critère de la grille d'évaluation est inconnu."
    )

    # Vérification des codes des variables qualitatives
    assert set(CODES_REPONSES) == set(VARIABLES_QUALITATIVES), (
        "Codes de réponses manquants ou en trop pour les variables qualitatives."
    )

    for colonne, codes in CODES_REPONSES.items():
        assert len(set(codes.values())) == len(codes), (
            f"Deux réponses de {colonne} ont le même code."
        )

    # Vérification des ordres des variables ordinales
    assert set(ORDRE_ORDINAL) == set(VARIABLES_QUALITATIVES_ORDINALES), (
        "Les ordres ordinaux ne correspondent pas aux variables ordinales."
    )

    for colonne, ordre in ORDRE_ORDINAL.items():
        assert set(ordre) == set(CODES_REPONSES[colonne].values()), (
            f"Ordre incohérent pour la variable {colonne}."
        )
        assert len(ordre) == len(set(ordre)), (
            f"Une modalité apparaît plusieurs fois dans l'ordre de {colonne}."
        )

    # Vérification des plages de valeurs
    assert set(PLAGES_VALIDES) <= set(NOMS_COLONNES_DATAFRAME), (
        "Une plage de valeurs est définie pour une colonne inconnue du DataFrame."
    )

    familles_quantitatives = set(VARIABLES_QUANTITATIVES_DISCRETES) | set(VARIABLES_QUANTITATIVES_CONTINUES)
    assert set(PLAGES_VALIDES) <= familles_quantitatives, (
        "Une plage de valeurs est définie pour une variable qui n'est pas quantitative : "
        f"{sorted(set(PLAGES_VALIDES) - familles_quantitatives)}"
    )

    for colonne, (minimum, maximum) in PLAGES_VALIDES.items():
        assert minimum <= maximum, (
            f"Plage de valeurs invalide pour {colonne}."
        )

    # Vérification des variables acceptant des décimales : seules des quantitatives continues
    # peuvent en faire partie (les comptages et les notes sont entiers).
    assert set(VARIABLES_DECIMALES_ACCEPTEES) <= set(VARIABLES_QUANTITATIVES_CONTINUES), (
        "Une variable acceptant des valeurs décimales n'est pas quantitative continue : "
        f"{sorted(set(VARIABLES_DECIMALES_ACCEPTEES) - set(VARIABLES_QUANTITATIVES_CONTINUES))}"
    )

    # Vérification des seuils de vigilance : chaque seuil doit tomber à l'intérieur de la plage valide,
    # sinon il ne signalerait jamais rien (seuil au-delà du maximum) ou tout (seuil sous le minimum).
    assert set(SEUILS_VIGILANCE) <= set(PLAGES_VALIDES), (
        "Un seuil de vigilance est défini pour une variable sans plage de valeurs : "
        f"{sorted(set(SEUILS_VIGILANCE) - set(PLAGES_VALIDES))}"
    )

    for colonne, seuil in SEUILS_VIGILANCE.items():
        minimum, maximum = PLAGES_VALIDES[colonne]
        assert minimum < seuil < maximum, (
            f"Le seuil de vigilance de {colonne} ({seuil}) doit être strictement compris "
            f"entre les bornes de sa plage valide ({minimum} et {maximum})."
        )

    assert isinstance(MOIS_COHERENCE_COMMANDE, int) and MOIS_COHERENCE_COMMANDE > 0, (
        "MOIS_COHERENCE_COMMANDE doit être un nombre entier de mois strictement positif."
    )

    # L'écart minimal entre satisfaction et intention doit pouvoir être atteint sur l'échelle de notation.
    assert isinstance(ECART_SATISFACTION_INTENTION, int) and 1 <= ECART_SATISFACTION_INTENTION <= ECHELLE_MAX - ECHELLE_MIN, (
        "ECART_SATISFACTION_INTENTION doit être un nombre entier de points, entre 1 et l'étendue de l'échelle "
        f"({ECHELLE_MAX - ECHELLE_MIN})."
    )

    assert ECHELLE_MIN < ECHELLE_MAX, (
        "Les bornes de l'échelle de notation sont incohérentes."
    )

    # Seuil strictement supérieur au minimum : sinon tous les répondants auraient une satisfaction « élevée ».
    assert ECHELLE_MIN < SEUIL_SATISFACTION <= ECHELLE_MAX, (
        "Le seuil de satisfaction doit être supérieur au minimum de l'échelle "
        "et ne pas dépasser son maximum."
    )

    # Formats de dates : vérification de la compatibilité de chaque format avec un exemple.
    datetime.strptime("17/11/2026 14:32:10", FORMAT_HORODATEUR)
    datetime.strptime("17/11/2026", FORMAT_DATE)

    # Vérification des tranches d'âge
    assert len(BORNES_TRANCHES_AGE) == len(ETIQUETTES_TRANCHES_AGE) + 1, (
        "Le nombre de bornes ne correspond pas au nombre de tranches d'âge."
    )

    assert all(
        precedente < suivante
        for precedente, suivante in zip(BORNES_TRANCHES_AGE, BORNES_TRANCHES_AGE[1:])
    ), "Les bornes des tranches d'âge doivent être strictement croissantes."

    assert BORNES_TRANCHES_AGE[0] == PLAGES_VALIDES["age"][0], (
        "La première tranche d'âge doit commencer à l'âge minimum autorisé."
    )
    assert BORNES_TRANCHES_AGE[-1] > PLAGES_VALIDES["age"][1], (
        "La dernière borne doit dépasser l'âge maximum (borne haute exclue)."
    )

    # Vérification des conditions de la collecte
    assert CONDITIONS_COLLECTE["taille_minimale_collecte"] > 0, (
        "La taille minimale de la collecte doit être strictement positive."
    )
    assert CONDITIONS_COLLECTE["taille_minimale_collecte"] <= CONDITIONS_COLLECTE["taille_cible_collecte"], (
        "La taille minimale de la collecte ne peut pas dépasser la taille cible."
    )

    for cle in (
        "part_minimale_par_groupe_abonnement",
        "part_minimale_non_etudiants",
    ):
        assert 0 <= CONDITIONS_COLLECTE[cle] <= 1, (
            f"La condition {cle} doit être comprise entre 0 et 1."
        )

    # Comparaison avec le dictionnaire des variables, s'il existe
    if FICHIER_DICTIONNAIRE.exists():
        verifier_dictionnaire()
    else:
        print(f"Dictionnaire introuvable : {FICHIER_DICTIONNAIRE}")

    # Vérification des expressions régulières de détection des données personnelles
    for nom, motif in MOTIFS_DONNEES_PERSONNELLES.items():
        try:
            re.compile(motif)
        except re.error as erreur:
            raise AssertionError(f"Expression régulière invalide ({nom}) : {erreur}")

    # Exemples à détecter (positifs) et à ne pas détecter (négatifs) pour chaque motif.
    exemples = {
        "e-mail": (
            ["jean.dupont@mail.fr", "a+b@sub.domaine.com"],
            ["arobase @ seul", "a@b", "livraison rapide"],
        ),
        "téléphone": (
            ["06 12 34 56 78", "+33 6 12 34 56 78", "0612345678", "06.12.34.56.78", "06123456789"],
            ["12345678", "3 commandes en 2025", "100 000 habitants", "06123456789012"],
        ),
        "lien web": (
            ["www.amazon.fr", r"https://amazon.fr/x", r"http://exemple.com"],
            ["amazon", "le site amazon.fr", "www"],
        ),
    }

    assert set(exemples) == set(MOTIFS_DONNEES_PERSONNELLES), (
        "Chaque motif de données personnelles doit avoir ses exemples de test."
    )

    for nom, (positifs, negatifs) in exemples.items():
        motif = MOTIFS_DONNEES_PERSONNELLES[nom]
        for texte in positifs:
            assert re.search(motif, texte), f"Motif {nom} : « {texte} » devrait être détecté."
        for texte in negatifs:
            assert not re.search(motif, texte), f"Motif {nom} : « {texte} » ne devrait pas être détecté."

    # Affichage du bilan de configuration
    print(
        f"OK : {NB_COLONNES_ATTENDU} colonnes du DataFrame | "
        f"{len(VARIABLES_A_ENCODER_NUMERIQUEMENT)} numériques | "
        f"{len(VARIABLES_QUALITATIVES)} qualitatives | "
        f"{len(VARIABLES_TEMPORELLES)} temporelles | "
        f"{len(VARIABLES_TEXTUELLES)} textuelles"
    )

    print(
        f"Cible : {COLONNE_CIBLE} | "
        f"explicatives : {len(COLONNES_EXPLICATIVES)} | "
        f"exclues : {COLONNES_EXCLUES}"
    )

    print(f"Racine du projet : {RACINE_CONFIG}")


if __name__ == "__main__":
    verifier_configuration()

"""
verifier_exploration_initiale.py : vérifie le fonctionnement de src/exploration_initiale.py.
"""

import random
import statistics
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from generer_exemple_factice import (  # noqa: E402
    GRAINE,
    NB_SOUMISSIONS,
    injecter_anomalies,
    soumission_aleatoire,
)
from src.collecte import (  # noqa: E402
    charger_soumissions_brutes,
    convertir_dates,
    renommer_colonnes_dataframe,
)
from src.config import (  # noqa: E402
    COLONNE_CIBLE,
    COLONNES_EXCLUES,
    COLONNES_EXPLICATIVES,
    CONDITIONS_COLLECTE,
    ECART_SATISFACTION_INTENTION,
    FORMAT_HORODATEUR,
    NOMS_COLONNES_DATAFRAME,
    SEUILS_VIGILANCE,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_TEXTUELLES,
)
from src.exploration_initiale import (  # noqa: E402
    LIBELLES_INCOHERENCES,
    NATURE_ANOMALIE,
    NATURE_DONNEE_PERSONNELLE,
    NATURE_ENSEMBLE,
    NATURE_VIGILANCE,
    comparer_cible,
    compter_donnees_personnelles,
    compter_points_par_soumission,
    compter_valeurs_manquantes,
    convertir_colonnes_numeriques,
    decrire_variables,
    detecter_doublons,
    detecter_donnees_personnelles,
    detecter_hors_plage,
    detecter_incoherences,
    detecter_soumissions_uniformes,
    detecter_valeurs_a_examiner,
    evaluer_taille_collecte,
    mesurer_deplacement_composition,
    mesurer_distribution_satisfaction,
    mesurer_groupes_de_diversite,
    mesurer_impact_exclusions,
    resumer_exploration,
    synthese_anomalies,
    trouver_elements_personnels,
)
from verifier_collecte import (  # noqa: E402
    dataframe_renomme,
    ecrire_csv,
    exiger_dataframe_inchange,
    exiger_erreur,
    libelle,
    valeurs_de,
)


# ----------------------------------------------------------------------------------------
# OUTILS DE FABRICATION DES JEUX DE TEST
# ----------------------------------------------------------------------------------------

def dataframe_converti(nombre=3, **remplacements):
    """Construit un DataFrame de test sans anomalie, dont on peut remplacer des colonnes."""
    colonnes = {
        "age": [str(25 + numero) for numero in range(nombre)],
        "facilite_utilisation": ["4"] * nombre,
    }
    colonnes.update(remplacements)
    return convertir_dates(dataframe_renomme(nombre, **colonnes))


def table_par_variable(tableau):
    """Indexe le tableau par nom de variable pour lire facilement une ligne."""
    return tableau.set_index("variable")


# ----------------------------------------------------------------------------------------
# 1. DESCRIPTION DES VARIABLES ET CONVERSION NUMÉRIQUE
# ----------------------------------------------------------------------------------------

def verifier_description_variables():
    """Vérifie la description des 26 variables du DataFrame."""
    description = decrire_variables()

    assert description.columns.tolist() == ["variable", "nature", "role", "facultative"], (
        f"Colonnes de la description inattendues : {description.columns.tolist()}."
    )
    assert description["variable"].tolist() == NOMS_COLONNES_DATAFRAME, (
        "La description doit suivre l'ordre des 26 colonnes du DataFrame."
    )
    assert description["role"].value_counts().to_dict() == {
        "cible": 1,
        "exclue": len(COLONNES_EXCLUES),
        "explicative": len(COLONNES_EXPLICATIVES),
        "commentaire": len(VARIABLES_TEXTUELLES),
    }, f"Répartition des rôles inattendue : {description['role'].value_counts().to_dict()}."

    lignes = table_par_variable(description)
    assert lignes.loc[COLONNE_CIBLE, "role"] == "cible", "La cible est satisfaction_globale."
    assert lignes.loc["intention_reutilisation", "role"] == "exclue", "intention_reutilisation est exclue du modèle."
    assert lignes.loc["points_forts", "role"] == "commentaire", "Un commentaire libre a le rôle « commentaire »."

    natures = {
        "horodateur": "temporelle",
        "nombre_commandes_12_mois": "quantitative discrète",
        "age": "quantitative continue",
        "satisfaction_globale": "ordinale (Likert)",
        "abonnement": "qualitative nominale",
        "frequence_utilisation": "qualitative ordinale",
        "points_faibles": "textuelle",
    }
    for variable, nature in natures.items():
        assert lignes.loc[variable, "nature"] == nature, f"Nature de {variable} : « {nature} » attendue."

    facultatives = lignes.index[lignes["facultative"] == "oui"].tolist()
    assert facultatives == VARIABLES_FACULTATIVES, f"Variables facultatives inattendues : {facultatives}."

    print("OK : description des variables (26 colonnes, rôles, natures, variables facultatives).")


def verifier_valeurs_manquantes():
    """Vérifie le comptage des valeurs manquantes et le statut de leur absence."""
    soumissions, anomalies_dates = dataframe_converti(
        nombre=5,
        age=["30", pd.NA, "abc", "31", pd.NA],
        note_assistance=[pd.NA, "4", pd.NA, pd.NA, pd.NA],
        horodateur=[
            "10/11/2026 09:00:00", "10/11/2026 10:00:00", "31/02/2026 10:00:00",
            "10/11/2026 12:00:00", "10/11/2026 13:00:00",
        ],
        date_derniere_commande=["05/11/2026", "abc", pd.NA, "06/11/2026", "07/11/2026"],
    )
    tableau = exiger_dataframe_inchange(
        lambda donnees: compter_valeurs_manquantes(donnees, anomalies_dates), soumissions, "compter_valeurs_manquantes",
    )

    assert tableau.columns.tolist() == [
        "variable", "manquantes", "part_manquantes", "statut_manquants",
    ], f"Colonnes inattendues : {tableau.columns.tolist()}."
    assert tableau["variable"].tolist() == NOMS_COLONNES_DATAFRAME, "Une ligne par colonne du DataFrame, dans l'ordre."

    lignes = table_par_variable(tableau)
    attendu = {
        # variable : (manquantes, statut)
        "age": (2, "absence non autorisée"),                 # obligatoire : 2 cellules vides du CSV, et un « abc » non compté
        "note_assistance": (4, "absence autorisée"),         # facultative
        "points_faibles": (5, "absence autorisée"),          # facultative, toujours vide ici
        "horodateur": (0, "aucune"),                         # NaT dans le DataFrame, mais cellule du CSV non vide
        "date_derniere_commande": (1, "absence non autorisée"),   # une cellule vide, et une valeur non convertible non comptée
        "satisfaction_globale": (0, "aucune"),
    }
    for variable, (manquantes, statut) in attendu.items():
        ligne = lignes.loc[variable]
        assert (ligne["manquantes"], ligne["statut_manquants"]) == (manquantes, statut), (
            f"{variable} : manquantes et statut inattendus :\n{ligne.to_dict()}\n"
            f"(attendu : {manquantes}, « {statut} »)"
        )
    assert (
        lignes.loc["age", "part_manquantes"] == 0.4
        and lignes.loc["note_assistance", "part_manquantes"] == 0.8
        and lignes.loc["date_derniere_commande", "part_manquantes"] == 0.2
        and lignes.loc["horodateur", "part_manquantes"] == 0.0
    ), "part_manquantes = manquantes / nombre de soumissions, sans les valeurs non convertibles en date."

    non_convertibles = resumer_exploration(soumissions, anomalies_dates)["valeurs_non_convertibles"]
    assert non_convertibles == {"horodateur": [2], "age": [2], "date_derniere_commande": [1]}, (
        f"Valeurs non convertibles en nombre ou en date, par colonne du DataFrame : {non_convertibles}."
    )
    assert list(non_convertibles) == ["horodateur", "age", "date_derniere_commande"], (
        f"Les colonnes suivent l'ordre du DataFrame : {list(non_convertibles)}."
    )

    print("OK : valeurs manquantes (cellules vides du CSV, dates NaT non comptées, statut de l'absence, valeurs non convertibles du résumé).")


def verifier_conversion_numerique():
    """Vérifie la conversion des colonnes numériques et le repérage des valeurs non convertibles."""
    soumissions, _ = dataframe_converti(
        nombre=11,
        age=["30", " 31 ", "+32", "-1", "25,5", "25.5", "abc", "12 ans", "1 000", "1e3", pd.NA],
        duree_session_minutes=["12,5"] * 11,
    )
    numeriques, anomalies = exiger_dataframe_inchange(
        convertir_colonnes_numeriques, soumissions, "convertir_colonnes_numeriques",
    )
    ages = numeriques["age"]

    assert ages.dtype == "float64", f"La colonne age du DataFrame converti doit être en nombres : {ages.dtype}."
    assert ages.iloc[:6].tolist() == [30.0, 31.0, 32.0, -1.0, 25.5, 25.5], (
        "Un nombre du CSV s'écrit avec une virgule ou un point décimal, un signe, des espaces autour : "
        f"{ages.iloc[:6].tolist()}."
    )
    assert ages.iloc[6:].isna().all(), "Une valeur non convertible ou une cellule vide du CSV devient NaN."
    assert anomalies == {"age": [6, 7, 8, 9]}, (
        f"Seules les valeurs non vides non convertibles sont signalées (pas la cellule vide) : {anomalies}."
    )
    assert numeriques["duree_session_minutes"].tolist() == [12.5] * 11, "La durée de session accepte la virgule décimale."
    assert numeriques["statut_professionnel"].equals(soumissions["statut_professionnel"]), (
        "Les colonnes qui ne sont pas numériques ne doivent pas être converties."
    )
    assert numeriques["horodateur"].equals(soumissions["horodateur"]), "Les dates déjà converties ne changent pas."

    _, aucune = convertir_colonnes_numeriques(dataframe_converti()[0])
    assert aucune == {}, f"Aucune valeur non convertible attendue dans un DataFrame valide : {aucune}."

    formes = ["1e3", ".5", "5.", "25,", "--3", "3-", "1,2,3", "1.2.3", "٣٤", "30 ans", "trente", "NaN"]
    soumissions, _ = dataframe_converti(nombre=len(formes), age=formes)
    numeriques, anomalies = convertir_colonnes_numeriques(soumissions)
    assert anomalies == {"age": list(range(len(formes)))} and numeriques["age"].isna().all(), (
        "Un nombre du CSV s'écrit avec des chiffres de 0 à 9, un séparateur décimal suivi de chiffres, "
        f"et éventuellement un signe : toutes ces formes sont non convertibles : {anomalies}."
    )

    print("OK : conversion numérique du DataFrame (virgule décimale, signe, espaces, valeurs non convertibles, cellules vides du CSV, DataFrame inchangé).")


def verifier_hors_plage():
    """Vérifie le repérage des valeurs hors plage."""
    soumissions, _ = dataframe_converti(
        nombre=9,
        age=["17", "18", "25,5", "100", "99", "abc", pd.NA, "30", "17,5"],
        duree_session_minutes=["0", "12,5", "600", "601", "1", "12", "12", "12", "12"],
        nombre_commandes_12_mois=["-1", "10", "300", "301", "10", "10", "10", "10", "10"],
        satisfaction_globale=["4", "6", "5", "1", "0", "4", "4", "4", "4"],
    )
    resultat = exiger_dataframe_inchange(detecter_hors_plage, soumissions, "detecter_hors_plage")

    assert resultat.columns.tolist() == ["index", "colonne", "valeur", "motif"], f"Colonnes inattendues : {resultat.columns.tolist()}."
    assert [tuple(ligne) for ligne in resultat.itertuples(index=False)] == [
        (0, "nombre_commandes_12_mois", -1.0, "hors des bornes"),
        (3, "nombre_commandes_12_mois", 301.0, "hors des bornes"),
        (0, "age", 17.0, "hors des bornes"),
        (2, "age", 25.5, "non entière"),
        (3, "age", 100.0, "hors des bornes"),
        (8, "age", 17.5, "hors des bornes"),
        (0, "duree_session_minutes", 0.0, "hors des bornes"),
        (3, "duree_session_minutes", 601.0, "hors des bornes"),
        (1, "satisfaction_globale", 6.0, "hors des bornes"),
        (4, "satisfaction_globale", 0.0, "hors des bornes"),
    ], f"Valeurs hors plage inattendues :\n{resultat}"

    vide = detecter_hors_plage(dataframe_converti()[0])
    assert vide.empty and vide.columns.tolist() == ["index", "colonne", "valeur", "motif"], (
        "Aucune valeur hors plage : un tableau vide qui garde ses colonnes."
    )

    print("OK : valeurs hors plage (bornes comprises, non entières, durée décimale acceptée, valeurs non convertibles ignorées).")


def verifier_valeurs_a_examiner():
    """Vérifie le repérage des valeurs qui dépassent les seuils de vigilance."""
    assert SEUILS_VIGILANCE == {
        "age": 80, "nombre_commandes_12_mois": 200, "nombre_problemes_12_mois": 200, "duree_session_minutes": 360,
    }, f"Seuils de vigilance modifiés dans config.py : {SEUILS_VIGILANCE}."

    soumissions, _ = dataframe_converti(
        nombre=6,
        age=["79", "80", "81", "80,5", "150", "abc"],
        nombre_commandes_12_mois=["200", "201", "250", "10", "301", "10"],
        nombre_problemes_12_mois=["0", "0", "0", "0", "0", "201"],
        duree_session_minutes=["360", "360,5", "361", "12", "12", "12"],
    )
    resultat = exiger_dataframe_inchange(detecter_valeurs_a_examiner, soumissions, "detecter_valeurs_a_examiner")

    assert resultat.columns.tolist() == ["index", "colonne", "valeur", "seuil"], f"Colonnes inattendues : {resultat.columns.tolist()}."
    assert [tuple(ligne) for ligne in resultat.itertuples(index=False)] == [
        (2, "age", 81.0, 80),
        (1, "nombre_commandes_12_mois", 201.0, 200),
        (2, "nombre_commandes_12_mois", 250.0, 200),
        (5, "nombre_problemes_12_mois", 201.0, 200),
        (1, "duree_session_minutes", 360.5, 360),
        (2, "duree_session_minutes", 361.0, 360),
    ], f"Valeurs à examiner inattendues :\n{resultat}"

    print("OK : valeurs à examiner (seuil strict, valeurs hors plage et non entières exclues, durée décimale).")


def verifier_incoherences():
    """Vérifie la recherche des incohérences entre les variables d'une même soumission."""
    horodateur = "10/11/2026 09:00:00"   # jour de soumission : 10/11/2026 ; date limite : 10/11/2025
    cas = [
        # commandes, problèmes, dernière commande, règles attendues
        ("10", "0", "11/11/2026", ["derniere_commande_apres_la_soumission"]),   # lendemain de la soumission
        ("10", "0", "10/11/2026", []),                                           # jour même : cohérent
        ("1", "2", "20/10/2026", ["problemes_plus_nombreux_que_commandes"]),
        ("2", "2", "20/10/2026", []),                                            # autant de problèmes que de commandes
        ("0", "0", "10/11/2025", ["aucune_commande_mais_derniere_commande_recente"]),   # date limite incluse
        ("0", "0", "09/11/2025", []),                                            # veille de la date limite
        ("5", "0", "09/11/2025", ["commandes_mais_derniere_commande_ancienne"]),
        ("1", "0", "09/11/2025", ["commandes_mais_derniere_commande_ancienne"]),   # une seule commande suffit
        ("5", "0", "10/11/2025", []),                                            # date limite : pas ancienne
        ("0", "0", "10/11/2026", ["aucune_commande_mais_derniere_commande_recente"]),   # jour de soumission inclus
        ("0", "0", "11/11/2026", ["derniere_commande_apres_la_soumission"]),    # postérieure : règle 1 seulement
        (pd.NA, pd.NA, "01/01/2020", []),                                        # nombres absents : règles 3 et 4 non évaluées
        ("0", "0", pd.NA, []),                                                   # date absente
        ("abc", "0", "01/01/2020", []),                                          # valeur non convertible en nombre
        ("0", "1", "20/10/2026", ["problemes_plus_nombreux_que_commandes", "aucune_commande_mais_derniere_commande_recente"]),
    ]
    soumissions, _ = dataframe_converti(
        nombre=len(cas),
        horodateur=[horodateur] * len(cas),
        nombre_commandes_12_mois=[commandes for commandes, _, _, _ in cas],
        nombre_problemes_12_mois=[problemes for _, problemes, _, _ in cas],
        date_derniere_commande=[date for _, _, date, _ in cas],
    )
    resultat = exiger_dataframe_inchange(detecter_incoherences, soumissions, "detecter_incoherences")

    assert list(resultat) == list(LIBELLES_INCOHERENCES) and len(resultat) == 5, f"Les 5 règles attendues : {list(resultat)}."
    for regle in LIBELLES_INCOHERENCES:
        attendu = [numero for numero, (_, _, _, regles) in enumerate(cas) if regle in regles]
        assert resultat[regle] == attendu, f"Règle « {regle} » : obtenu {resultat[regle]}, attendu {attendu}."

    # Un an plus tôt est un mois calendaire : le 29/02/2028 devient le 28/02/2027.
    bissextile = [
        ("0", "0", "28/02/2027", ["aucune_commande_mais_derniere_commande_recente"]),
        ("0", "0", "27/02/2027", []),
        ("2", "0", "27/02/2027", ["commandes_mais_derniere_commande_ancienne"]),
        ("2", "0", "28/02/2027", []),
    ]
    soumissions, _ = dataframe_converti(
        nombre=len(bissextile),
        horodateur=["29/02/2028 10:00:00"] * len(bissextile),
        nombre_commandes_12_mois=[commandes for commandes, _, _, _ in bissextile],
        nombre_problemes_12_mois=["0"] * len(bissextile),
        date_derniere_commande=[date for _, _, date, _ in bissextile],
    )
    resultat = detecter_incoherences(soumissions)
    for regle in ("aucune_commande_mais_derniere_commande_recente", "commandes_mais_derniere_commande_ancienne"):
        attendu = [numero for numero, (_, _, _, regles) in enumerate(bissextile) if regle in regles]
        assert resultat[regle] == attendu, f"Soumission du 29/02/2028, règle « {regle} » : obtenu {resultat[regle]}, attendu {attendu}."

    # Satisfaction globale et intention de réutilisation : écart d'au moins ECART_SATISFACTION_INTENTION points.
    notes = [
        # satisfaction, intention, règle attendue ?
        ("1", "4", True),      # écart de 3 : seuil atteint
        ("4", "1", True),      # écart de 3 dans l'autre sens
        ("1", "5", True),      # écart de 4
        ("5", "1", True),      # écart maximal
        ("2", "4", False),     # écart de 2 : sous le seuil
        ("3", "3", False),     # notes identiques
        ("4", "5", False),
        (pd.NA, "5", False),   # note de satisfaction absente
        ("1", pd.NA, False),   # intention absente
        ("abc", "5", False),   # valeur non convertible en nombre
        ("0", "5", False),     # hors de l'échelle de 1 à 5 : non comparée
        ("1", "9", False),     # hors de l'échelle de 1 à 5 : non comparée
        ("1.5", "5", False),   # note non entière : non comparée
    ]
    soumissions, _ = dataframe_converti(
        nombre=len(notes),
        satisfaction_globale=[satisfaction for satisfaction, _, _ in notes],
        intention_reutilisation=[intention for _, intention, _ in notes],
    )
    resultat = detecter_incoherences(soumissions)
    attendu = [numero for numero, (_, _, detectee) in enumerate(notes) if detectee]
    assert ECART_SATISFACTION_INTENTION == 3 and resultat["satisfaction_et_intention_opposees"] == attendu, (
        f"Règle « satisfaction_et_intention_opposees » : obtenu {resultat['satisfaction_et_intention_opposees']}, attendu {attendu}."
    )
    autres_regles = [regle for regle in LIBELLES_INCOHERENCES if regle != "satisfaction_et_intention_opposees"]
    assert all(resultat[regle] == [] for regle in autres_regles), (
        "Les notes seules ne doivent déclencher aucune autre règle d'incohérence."
    )

    exiger_erreur(
        lambda: detecter_incoherences(dataframe_renomme()), ValueError, "convertir_dates()",
        "DataFrame dont les dates ne sont pas converties",
    )
    for colonne in ("horodateur", "date_derniere_commande"):
        partiel, _ = dataframe_converti()
        partiel[colonne] = ["10/11/2026"] * len(partiel)
        exiger_erreur(
            lambda partiel=partiel: detecter_incoherences(partiel), ValueError, f"La colonne {colonne}",
            f"DataFrame dont seule la colonne {colonne} n'est pas convertie",
        )

    print("OK : incohérences (5 règles, jours limites, mois calendaires dont le 29/02, écart des notes, données absentes ou non convertibles, dates non converties refusées).")


def verifier_soumissions_uniformes():
    """Vérifie le repérage des soumissions dont les neuf notes de la grille sont identiques."""
    notes = {colonne: ["3", "3", "3", "3", "5", "7"] for colonne in VARIABLES_GRILLE_EVALUATION}
    notes["facilite_utilisation"][1] = "4"            # une note différente
    notes["facilite_navigation"][2] = pd.NA           # une note manquante
    notes["temps_reponse"][3] = "abc"                 # une note non convertible en nombre
    soumissions, _ = dataframe_converti(nombre=6, **notes)

    resultat = exiger_dataframe_inchange(detecter_soumissions_uniformes, soumissions, "detecter_soumissions_uniformes")
    assert resultat == [0, 4, 5], (
        f"Uniformes attendues : 0 (que des 3), 4 (que des 5) et 5 (que des 7, hors plage, signalées à part) : {resultat}."
    )
    assert detecter_soumissions_uniformes(dataframe_converti()[0]) == [], "Aucun profil uniforme dans un DataFrame valide."

    print("OK : profils à notes uniformes (note différente, manquante ou non convertible : non uniforme).")


def verifier_doublons():
    """Vérifie le repérage des soumissions identiques et des doublons probables."""
    soumissions, _ = dataframe_converti(
        nombre=10,
        age=["30", "30", "31", "31", "31", "32", "33", "33", "34", "34"],
        points_forts=["Livraison rapide.", "Livraison rapide.", pd.NA, pd.NA, pd.NA, "Livraison rapide.", "   ", "   ", pd.NA, pd.NA],
        points_faibles=[pd.NA] * 10,
        note_assistance=[pd.NA] * 8 + [pd.NA, "4"],
    )
    resultat = exiger_dataframe_inchange(detecter_doublons, soumissions, "detecter_doublons")

    assert resultat == {
        "lignes_identiques": [[0, 1], [2, 3, 4], [6, 7]],
        "doublons_probables": [[0, 1]],
    }, (
        "Soumissions 0 et 1 identiques avec un commentaire : doublon probable ; 2, 3 et 4 identiques sans commentaire ; "
        "6 et 7 avec un commentaire de simples espaces : pas de doublon probable ; 8 et 9 diffèrent par une cellule "
        f"vide contre une note : pas identiques. Obtenu : {resultat}"
    )

    aucun = detecter_doublons(dataframe_converti()[0])
    assert aucun == {"lignes_identiques": [], "doublons_probables": []}, f"Aucune soumission identique attendue : {aucun}."

    print("OK : doublons (identiques hors horodateur, doublon probable avec commentaire, commentaire d'espaces ignoré, aucune ligne supprimée).")


def verifier_elements_personnels():
    """Vérifie le repérage des e-mails, téléphones et liens web dans un texte."""
    cas = [
        ("Écrivez à jean.dupont@exemple.fr pour plus de détails.", [("e-mail", "jean.dupont@exemple.fr")]),
        ("Écrivez à a@b.fr.", [("e-mail", "a@b.fr")]),                      # point final exclu
        ("contact : a@b.fr, merci", [("e-mail", "a@b.fr")]),                # virgule exclue
        ("(voir www.amazon.fr)", [("lien web", "www.amazon.fr")]),          # parenthèse fermante exclue
        ("Site : https://amazon.fr/aide, merci", [("lien web", "https://amazon.fr/aide")]),
        ("https://amazon.fr/contact@x.fr", [("lien web", "https://amazon.fr/contact@x.fr")]),   # e-mail dans un lien : 1 élément
        ("jean@www.exemple.fr", [("e-mail", "jean@www.exemple.fr")]),       # lien dans un e-mail : 1 élément
        ("Appelez le 06 12 34 56 78.", [("téléphone", "06 12 34 56 78")]),
        ("+33 6 12 34 56 78 ou 0612345678", [("téléphone", "+33 6 12 34 56 78"), ("téléphone", "0612345678")]),
        ("06.12.34.56.78 / 06-12-34-56-78", [("téléphone", "06.12.34.56.78"), ("téléphone", "06-12-34-56-78")]),
        ("a@b.fr et c@d.fr", [("e-mail", "a@b.fr"), ("e-mail", "c@d.fr")]),
        ("a@b.fr,www.exemple.fr", [("e-mail", "a@b.fr"), ("lien web", "www.exemple.fr")]),
        ("www.x.fr@y.fr", [("e-mail", "www.x.fr@y.fr")]),                  # même début : un seul élément
        ("0612345678@b.fr", [("e-mail", "0612345678@b.fr")]),              # même début : l'élément le plus long
        ("Livraison rapide et large choix.", []),
        ("Commande de 12345678 articles à 12,50 € (version 3.5.2).", []),
        ("Mon numéro : 06123456789.", [("téléphone", "06123456789")]),      # 11 chiffres (un de trop) : détecté
        ("06 12 34 56 78 9", [("téléphone", "06 12 34 56 78 9")]),          # idem, avec séparateurs
        ("061234567890", []),                                               # 12 chiffres : trop pour un numéro
    ]
    for texte, attendu in cas:
        trouves = [(type_donnee, texte[debut:fin]) for debut, fin, type_donnee in trouver_elements_personnels(texte)]
        assert trouves == attendu, f"Texte « {texte} » : obtenu {trouves}, attendu {attendu}."

    positions = trouver_elements_personnels("x a@b.fr y c@d.fr")
    assert positions == [(2, 8, "e-mail"), (11, 17, "e-mail")], f"Positions (début, fin, type) inattendues : {positions}."

    print("OK : éléments personnels d'un texte (e-mail, téléphone, lien web, recoupements, ponctuation finale, faux positifs).")


def verifier_donnees_personnelles():
    """Vérifie le repérage et le comptage des données personnelles du DataFrame."""
    soumissions, _ = dataframe_converti(
        nombre=4,
        points_forts=["a@b.fr et 06 12 34 56 78", "x@y.fr", pd.NA, "Livraison rapide."],
        points_faibles=["www.exemple.fr ou c@d.fr", pd.NA, pd.NA, "Un e-mail : e@f.fr, un autre : g@h.fr"],
    )
    trouvailles = exiger_dataframe_inchange(detecter_donnees_personnelles, soumissions, "detecter_donnees_personnelles")

    assert trouvailles == [
        {"index": 0, "colonne": "points_forts", "type": "e-mail"},
        {"index": 0, "colonne": "points_forts", "type": "téléphone"},
        {"index": 1, "colonne": "points_forts", "type": "e-mail"},
        {"index": 0, "colonne": "points_faibles", "type": "lien web"},
        {"index": 0, "colonne": "points_faibles", "type": "e-mail"},
        {"index": 3, "colonne": "points_faibles", "type": "e-mail"},
        {"index": 3, "colonne": "points_faibles", "type": "e-mail"},
    ], f"Un dictionnaire (index, colonne, type) par élément, sans le texte détecté : {trouvailles}"

    comptage = exiger_dataframe_inchange(compter_donnees_personnelles, soumissions, "compter_donnees_personnelles")
    assert comptage.columns.tolist() == [
        "Commentaire (colonne du DataFrame)", "Type de donnée personnelle",
        "Nombre d'éléments détectés", "Nombre de soumissions concernées",
    ], f"Colonnes inattendues : {comptage.columns.tolist()}."
    assert [tuple(ligne) for ligne in comptage.itertuples(index=False)] == [
        ("points_forts", "e-mail", 2, 2),
        ("points_forts", "téléphone", 1, 1),
        ("points_forts", "lien web", 0, 0),
        ("points_faibles", "e-mail", 3, 2),         # 3 éléments (dont 2 dans la même soumission), 2 soumissions
        ("points_faibles", "téléphone", 0, 0),
        ("points_faibles", "lien web", 1, 1),
        ("Ensemble des commentaires", "Tous types", 7, 3),   # 7 éléments, soumissions 0, 1 et 3 (comptées une fois)
    ], f"Comptage inattendu :\n{comptage}"

    sans_element, _ = dataframe_converti()
    zeros = compter_donnees_personnelles(sans_element)
    assert len(zeros) == 7 and zeros.iloc[:, 2:].eq(0).all().all(), "Sans donnée personnelle : 7 lignes de zéros."

    print("OK : données personnelles du DataFrame (un dictionnaire par élément, éléments et soumissions comptés séparément).")


def verifier_sans_soumission():
    """Vérifie que l'exploration fonctionne sur un DataFrame sans soumission."""
    soumissions, anomalies_dates = dataframe_converti()
    vide = soumissions.iloc[0:0]

    assert compter_valeurs_manquantes(vide, anomalies_dates)["part_manquantes"].eq(0.0).all(), "Parts nulles sans soumission."
    assert detecter_hors_plage(vide).empty and detecter_valeurs_a_examiner(vide).empty, "Aucune valeur signalée sans soumission."
    synthese_vide = synthese_anomalies(vide, anomalies_dates)
    assert all(tableau["Part des soumissions"].eq(0.0).all() for tableau in synthese_vide.values()), (
        "Parts nulles sans soumission."
    )
    assert compter_points_par_soumission(vide, synthese_vide).empty, "Aucun nombre de points sans soumission."
    assert comparer_cible(vide, []).loc[:, "soumissions"].eq(0).all(), "Aucune soumission dans aucun groupe."
    impact_vide = mesurer_impact_exclusions(vide, synthese_vide)
    assert impact_vide.empty and impact_vide.columns.tolist()[0] == "nature", "Aucun scénario d'exclusion sans soumission."
    assert all(
        valeurs["part"] == 0.0 and not valeurs["condition_respectee"] for valeurs in mesurer_groupes_de_diversite(vide).values()
    ), "Sans soumission, aucun groupe n'atteint sa proportion minimale attendue."
    composition_vide = mesurer_deplacement_composition(vide, synthese_vide)
    assert composition_vide["qualitatives"].empty and composition_vide["numeriques"].empty, (
        "Aucun déplacement de composition sans soumission."
    )
    assert evaluer_taille_collecte(vide) == "Taille minimale non atteinte", "Sans soumission, la taille minimale n'est pas atteinte."
    distribution_vide = mesurer_distribution_satisfaction(vide, synthese_vide)
    assert distribution_vide.index.tolist() == [1, 2, 3, 4, 5] and distribution_vide.eq(0).all().all(), (
        "Sans soumission, aucune note n'est comptée, mais les cinq notes de l'échelle restent affichées."
    )
    assert detecter_incoherences(vide) == {regle: [] for regle in LIBELLES_INCOHERENCES}, "Aucune incohérence sans soumission."
    assert detecter_doublons(vide) == {"lignes_identiques": [], "doublons_probables": []}, "Aucun doublon sans soumission."
    assert detecter_soumissions_uniformes(vide) == [] and detecter_donnees_personnelles(vide) == [], "Aucun profil sans soumission."

    print("OK : DataFrame sans soumission (tableaux calculables, parts nulles).")


def verifier_synthese():
    """Vérifie la synthèse des anomalies et le résumé de l'exploration."""
    abonnement = libelle("abonnement", "avec_abonnement")
    facilite = ["4"] * 12
    facilite[6] = "3"          # soumission 6 : les 9 notes de la grille égales à 3
    soumissions, anomalies_dates = dataframe_converti(
        nombre=12,
        age=["abc", pd.NA, "30", "150", "85", "31", "32", "40", "40", "33", "41", "41"],
        abonnement=[abonnement] * 12,
        nombre_commandes_12_mois=["10", "10", "10", "10", "10", "2"] + ["10"] * 6,
        nombre_problemes_12_mois=["0", "0", "0", "0", "0", "5"] + ["0"] * 6,
        points_forts=["Livraison rapide."] * 9 + ["Mon e-mail : a@b.fr et c@d.fr", pd.NA, pd.NA],
        facilite_utilisation=facilite,
        frequence_utilisation=[libelle("frequence_utilisation", "quotidienne")] * 12,
        date_derniere_commande=["abc"] + ["01/11/2026"] * 3 + ["abc"] + ["01/11/2026"] * 7,
    )
    soumissions.loc[1, "frequence_utilisation"] = pd.NA
    synthese = exiger_dataframe_inchange(
        lambda donnees: synthese_anomalies(donnees, anomalies_dates), soumissions, "synthese_anomalies",
    )

    assert list(synthese) == [
        "Valeurs manquantes",
        "Valeurs non convertibles ou hors plage",
        "Valeurs à examiner",
        "Incohérences entre plusieurs colonnes",
        "Soumissions atypiques ou répétées",
        "Données personnelles dans les commentaires",
    ], f"Catégories de la synthèse inattendues : {list(synthese)}."

    colonnes = [
        "Nature", "Point repéré", "Nombre de soumissions concernées", "Part des soumissions",
        "Index des lignes dans le DataFrame",
    ]
    for categorie, tableau in synthese.items():
        assert tableau.columns.tolist() == colonnes, f"{categorie} : colonnes inattendues {tableau.columns.tolist()}."
        assert tableau[colonnes[2]].tolist() == [len(indices) for indices in tableau[colonnes[4]]], (
            f"{categorie} : le nombre de soumissions concernées est le nombre d'index."
        )
        assert tableau[colonnes[3]].tolist() == [len(indices) / len(soumissions) for indices in tableau[colonnes[4]]], (
            f"{categorie} : la part est le nombre de soumissions concernées divisé par le nombre de soumissions du DataFrame."
        )

    def index_de(categorie):
        return synthese[categorie][colonnes[4]].tolist()

    natures_attendues = {
        "Valeurs manquantes": [NATURE_ANOMALIE],
        "Valeurs non convertibles ou hors plage": [NATURE_ANOMALIE, NATURE_ANOMALIE],
        "Valeurs à examiner": [NATURE_VIGILANCE],
        "Incohérences entre plusieurs colonnes": [NATURE_ANOMALIE] * len(LIBELLES_INCOHERENCES),
        "Soumissions atypiques ou répétées": [NATURE_VIGILANCE, NATURE_VIGILANCE, NATURE_ANOMALIE],
        "Données personnelles dans les commentaires": [NATURE_DONNEE_PERSONNELLE],
    }
    for categorie, natures in natures_attendues.items():
        assert synthese[categorie]["Nature"].tolist() == natures, (
            f"{categorie} : nature des points inattendue {synthese[categorie]['Nature'].tolist()}, attendue {natures}."
        )

    attendu = {
        "Valeurs manquantes": [[1]],
        "Valeurs non convertibles ou hors plage": [[0, 4], [3]],   # soumission 0 : deux valeurs non convertibles
        "Valeurs à examiner": [[4]],
        "Incohérences entre plusieurs colonnes": [[], [5], [], [], []],
        "Soumissions atypiques ou répétées": [[6], [10, 11], [7, 8]],   # 10 et 11 : identiques sans commentaire ; 7 et 8 : doublon probable, non repris avec les identiques
        "Données personnelles dans les commentaires": [[9]],     # deux e-mails dans la soumission 9 : une soumission
    }
    for categorie, indices in attendu.items():
        assert index_de(categorie) == indices, f"{categorie} : obtenu {index_de(categorie)}, attendu {indices}."
    assert index_de("Incohérences entre plusieurs colonnes") == [
        [], [5], [], [], [],
    ] and synthese["Incohérences entre plusieurs colonnes"]["Point repéré"].tolist() == list(LIBELLES_INCOHERENCES.values()), (
        "Une ligne par règle d'incohérence, avec le libellé de LIBELLES_INCOHERENCES."
    )

    points = exiger_dataframe_inchange(
        lambda donnees: compter_points_par_soumission(donnees, synthese), soumissions, "compter_points_par_soumission",
    )
    assert points.index.equals(soumissions.index), "Un nombre de points par soumission du DataFrame."
    assert points.tolist() == [1, 1, 0, 1, 2, 1, 1, 1, 1, 0, 1, 1], (
        f"Nombre de points par soumission inattendu (soumission 2 : aucun point ; soumission 4 : valeur non convertible "
        f"et valeur à examiner ; soumission 9 : donnée personnelle, non comptée) : {points.tolist()}."
    )

    impact = exiger_dataframe_inchange(
        lambda donnees: mesurer_impact_exclusions(donnees, synthese), soumissions, "mesurer_impact_exclusions",
    )
    assert impact["nature"].tolist() == [
        NATURE_ANOMALIE, NATURE_ANOMALIE, NATURE_ANOMALIE, NATURE_VIGILANCE, NATURE_ANOMALIE,
        NATURE_VIGILANCE, NATURE_VIGILANCE, NATURE_ANOMALIE, NATURE_ENSEMBLE, NATURE_ENSEMBLE,
    ], f"Scénarios d'exclusion inattendus : {impact['nature'].tolist()}."
    assert impact["soumissions_retirees"].tolist() == [1, 2, 1, 1, 1, 1, 2, 2, 7, 10], (
        "Un scénario par point concernant au moins une soumission (données personnelles exclues), puis deux unions "
        f"sans double compte : {impact['soumissions_retirees'].tolist()}."
    )

    resume = exiger_dataframe_inchange(
        lambda donnees: resumer_exploration(donnees, anomalies_dates), soumissions, "resumer_exploration",
    )
    assert list(resume) == [
        "variables", "valeurs_manquantes", "valeurs_non_convertibles", "hors_plage", "valeurs_a_examiner",
        "incoherences", "soumissions_uniformes", "doublons", "donnees_personnelles", "comptage_donnees_personnelles",
        "synthese",
    ], f"Clés du résumé inattendues : {list(resume)}."
    assert resume["valeurs_non_convertibles"] == {"age": [0], "date_derniere_commande": [0, 4]}, (
        f"Valeurs non convertibles (« abc » dans age et dans date_derniere_commande) : {resume['valeurs_non_convertibles']}."
    )

    separes = {
        "variables": decrire_variables(),
        "valeurs_manquantes": compter_valeurs_manquantes(soumissions, anomalies_dates),
        "hors_plage": detecter_hors_plage(soumissions),
        "valeurs_a_examiner": detecter_valeurs_a_examiner(soumissions),
        "incoherences": detecter_incoherences(soumissions),
        "soumissions_uniformes": detecter_soumissions_uniformes(soumissions),
        "doublons": detecter_doublons(soumissions),
        "donnees_personnelles": detecter_donnees_personnelles(soumissions),
        "comptage_donnees_personnelles": compter_donnees_personnelles(soumissions),
    }
    for cle, attendu_separe in separes.items():
        if isinstance(attendu_separe, pd.DataFrame):
            assert resume[cle].equals(attendu_separe), f"resumer_exploration : « {cle} » diffère de la fonction correspondante."
        else:
            assert resume[cle] == attendu_separe, f"resumer_exploration : « {cle} » diffère de la fonction correspondante."
    assert resume["synthese"].keys() == synthese.keys() and all(
        resume["synthese"][categorie].equals(synthese[categorie]) for categorie in synthese
    ), "resumer_exploration : la synthèse doit être celle de synthese_anomalies."

    print("OK : synthèse des anomalies et résumé (6 catégories, soumissions comptées une fois, DataFrame inchangé).")


def verifier_comparaison_cible():
    """Vérifie la comparaison de la satisfaction globale entre les soumissions concernées et les autres."""
    soumissions, _ = dataframe_converti(
        nombre=7,
        satisfaction_globale=["5", "4", "3", "2", "abc", "6", "3,5"],   # non convertible, hors plage et non entière exclues
    )
    tableau = exiger_dataframe_inchange(
        lambda donnees: comparer_cible(donnees, [1, 4]), soumissions, "comparer_cible",
    )

    assert tableau.index.tolist() == ["toutes", "restantes", "concernees"] and tableau.index.name == "groupe", (
        f"Groupes inattendus : {tableau.index.tolist()}."
    )
    assert tableau.columns.tolist() == ["soumissions", "valeurs_valides", "moyenne", "ecart_type"], (
        f"Colonnes inattendues : {tableau.columns.tolist()}."
    )
    assert tableau["soumissions"].tolist() == [7, 5, 2], "Nombre de soumissions de chaque groupe (7 = 5 restantes + 2 concernées)."
    assert tableau["valeurs_valides"].tolist() == [4, 3, 1], (
        "Valeurs valides de la cible : les valeurs non convertibles, hors plage ou non entières sont exclues."
    )
    attendu_moyenne = [3.5, 10 / 3, 4.0]     # toutes : 5, 4, 3, 2 ; restantes : 5, 3, 2 ; concernées : 4
    assert all(abs(obtenue - attendue) < 1e-9 for obtenue, attendue in zip(tableau["moyenne"], attendu_moyenne)), (
        f"Moyennes inattendues : {tableau['moyenne'].tolist()}."
    )
    assert abs(tableau.loc["toutes", "ecart_type"] - 1.2909944487358056) < 1e-9, "Écart-type des valeurs valides (n - 1)."
    assert abs(tableau.loc["restantes", "ecart_type"] - 1.5275252316519468) < 1e-9, "Écart-type des soumissions restantes."
    assert pd.isna(tableau.loc["concernees", "ecart_type"]), "Écart-type indéfini avec une seule valeur."

    aucune = comparer_cible(soumissions, [])
    assert aucune["soumissions"].tolist() == [7, 7, 0] and aucune["valeurs_valides"].tolist() == [4, 4, 0], (
        f"Sans soumission concernée :\n{aucune}"
    )
    assert aucune.loc["toutes", "moyenne"] == aucune.loc["restantes", "moyenne"], "Aucune exclusion : mêmes soumissions."
    assert pd.isna(aucune.loc["concernees", "moyenne"]), "Moyenne indéfinie sans valeur."

    print("OK : comparaison de la variable cible (groupes, valeurs valides seules, écart-type, aucune soumission concernée).")


NOTES_DE_TEST = [5, 4, 3, 2, 1, 4, 4, 3, 5, 2]


def soumissions_de_diversite():
    """Construit un DataFrame de test dont les groupes et les notes de satisfaction sont connus."""
    # 10 soumissions. Abonnement : 3 sans abonnement (0 à 2), 7 avec. Statut : 6 étudiants (0 à 5), 4 non-étudiants (6 à 9).
    soumissions, _ = dataframe_converti(
        nombre=10,
        abonnement=[libelle("abonnement", "sans_abonnement")] * 3 + [libelle("abonnement", "avec_abonnement")] * 7,
        statut_professionnel=[libelle("statut_professionnel", "etudiant")] * 6
        + [libelle("statut_professionnel", "emploi")] * 4,
        satisfaction_globale=[str(note) for note in NOTES_DE_TEST],
    )
    return soumissions


def verifier_groupes_de_diversite():
    """Vérifie la mesure des groupes de répondants et de leur proportion minimale attendue."""
    soumissions = soumissions_de_diversite()
    groupes = exiger_dataframe_inchange(mesurer_groupes_de_diversite, soumissions, "mesurer_groupes_de_diversite")

    assert list(groupes) == ["abonnement : avec_abonnement", "abonnement : sans_abonnement", "non-étudiants"], (
        f"Groupes inattendus : {list(groupes)}."
    )
    attendu = {   # nombre, part, proportion minimale attendue
        "abonnement : avec_abonnement": (7, 0.7, 0.25),
        "abonnement : sans_abonnement": (3, 0.3, 0.25),
        "non-étudiants": (4, 0.4, 0.30),
    }
    for nom, (nombre, part, minimale) in attendu.items():
        valeurs = groupes[nom]
        assert valeurs["nombre"] == nombre and abs(valeurs["part"] - part) < 1e-9, f"{nom} : {valeurs}."
        assert valeurs["part_minimale"] == minimale and valeurs["condition_respectee"], f"{nom} : proportion minimale attendue {valeurs}."

    restantes = mesurer_groupes_de_diversite(soumissions.drop(index=[0, 1]))
    assert abs(restantes["abonnement : sans_abonnement"]["part"] - 1 / 8) < 1e-9, (
        "Les parts sont recalculées sur les soumissions restantes (1 sans abonnement sur 8)."
    )
    assert not restantes["abonnement : sans_abonnement"]["condition_respectee"], "12,5 % est sous la proportion minimale de 25 %."
    assert restantes["abonnement : avec_abonnement"]["condition_respectee"] and restantes["non-étudiants"]["condition_respectee"]

    print("OK : groupes de diversité (parts, proportions minimales attendues, recalcul sur les soumissions restantes).")


def tableau_de_synthese(lignes, nombre):
    """Construit un tableau de synthèse de test."""
    return pd.DataFrame(
        {
            "Nature": [nature for nature, _, _ in lignes],
            "Point repéré": [point for _, point, _ in lignes],
            "Nombre de soumissions concernées": [len(indices) for _, _, indices in lignes],
            "Part des soumissions": [len(indices) / nombre for _, _, indices in lignes],
            "Index des lignes dans le DataFrame": [indices for _, _, indices in lignes],
        }
    )


def verifier_impact_exclusions():
    """Vérifie l'effet de l'exclusion théorique de chaque point repéré et de leur ensemble."""
    soumissions = soumissions_de_diversite()
    synthese = {
        "Catégorie 1": tableau_de_synthese([
            (NATURE_ANOMALIE, "A1", [0, 1]),
            (NATURE_ANOMALIE, "A2", [1, 9]),      # la soumission 1 est aussi dans A1
        ], 10),
        "Catégorie 2": tableau_de_synthese([
            (NATURE_VIGILANCE, "V1", [6, 7]),
            (NATURE_VIGILANCE, "V2", []),         # aucune soumission : pas de scénario
        ], 10),
        "Catégorie 3": tableau_de_synthese([
            (NATURE_DONNEE_PERSONNELLE, "P", [3, 4, 5]),   # données personnelles : aucune exclusion simulée
        ], 10),
    }
    synthese_avant = {categorie: tableau.copy() for categorie, tableau in synthese.items()}

    impact = exiger_dataframe_inchange(
        lambda donnees: mesurer_impact_exclusions(donnees, synthese), soumissions, "mesurer_impact_exclusions",
    )
    assert all(synthese[categorie].equals(synthese_avant[categorie]) for categorie in synthese), (
        "La synthèse reçue ne doit pas être modifiée."
    )

    assert impact.columns.tolist() == [
        "nature", "soumissions_retirees", "part_retiree", "soumissions_restantes", "notes_valides_restantes",
        "statut_taille", "groupes_sous_minimum", "moyenne", "variation_moyenne",
    ] and impact.index.name == "point", f"Colonnes inattendues : {impact.columns.tolist()}."

    sans = "abonnement : sans_abonnement"
    attendu = {   # nature, soumissions retirées, groupes sous leur proportion minimale attendue après exclusion
        "A1": (NATURE_ANOMALIE, {0, 1}, [sans]),
        "A2": (NATURE_ANOMALIE, {1, 9}, []),          # 2 sans abonnement sur 8 = 25 % : proportion minimale atteinte
        "V1": (NATURE_VIGILANCE, {6, 7}, ["non-étudiants"]),
        "Toutes les anomalies ensemble": (NATURE_ENSEMBLE, {0, 1, 9}, [sans]),                      # union : 3 et non 4
        "Anomalies et points de vigilance ensemble": (NATURE_ENSEMBLE, {0, 1, 6, 7, 9}, [sans, "non-étudiants"]),
    }
    assert impact.index.tolist() == list(attendu), f"Scénarios inattendus : {impact.index.tolist()}."

    moyenne_avant = statistics.mean(NOTES_DE_TEST)
    for point, (nature, retirees, sous_minimum) in attendu.items():
        ligne = impact.loc[point]
        notes_restantes = [note for numero, note in enumerate(NOTES_DE_TEST) if numero not in retirees]
        assert ligne["nature"] == nature, f"{point} : nature {ligne['nature']}."
        assert ligne["soumissions_retirees"] == len(retirees), f"{point} : {ligne['soumissions_retirees']} retirées."
        assert abs(ligne["part_retiree"] - len(retirees) / 10) < 1e-9, f"{point} : part retirée {ligne['part_retiree']}."
        assert ligne["soumissions_restantes"] == 10 - len(retirees), f"{point} : {ligne['soumissions_restantes']} restantes."
        assert ligne["notes_valides_restantes"] == len(notes_restantes), (
            f"{point} : {ligne['notes_valides_restantes']} notes valides restantes, {len(notes_restantes)} attendues."
        )
        assert ligne["statut_taille"] == "Taille minimale non atteinte", f"{point} : taille {ligne['statut_taille']}."
        assert ligne["groupes_sous_minimum"] == sous_minimum, (
            f"{point} : groupes sous leur proportion minimale {ligne['groupes_sous_minimum']}, attendus {sous_minimum}."
        )
        assert abs(ligne["moyenne"] - statistics.mean(notes_restantes)) < 1e-9, f"{point} : moyenne {ligne['moyenne']}."
        assert abs(ligne["variation_moyenne"] - (statistics.mean(notes_restantes) - moyenne_avant)) < 1e-9, (
            f"{point} : variation de la moyenne {ligne['variation_moyenne']} (moyenne après - moyenne avant)."
        )

    toutes = tableau_de_synthese([(NATURE_ANOMALIE, "Tout", list(range(10)))], 10)
    aucune_restante = mesurer_impact_exclusions(soumissions, {"Catégorie": toutes}).loc["Tout"]
    assert aucune_restante["soumissions_restantes"] == 0 and pd.isna(aucune_restante["moyenne"]), (
        "Sans soumission restante, la moyenne est indéfinie."
    )
    assert aucune_restante["notes_valides_restantes"] == 0 and aucune_restante["statut_taille"] == "Taille minimale non atteinte", (
        "Sans soumission restante, aucune note valide et la taille minimale n'est pas atteinte."
    )
    assert len(aucune_restante["groupes_sous_minimum"]) == 3, "Sans soumission restante, aucun groupe n'atteint sa proportion minimale."

    # Les notes non convertibles, hors plage, non entières ou absentes ne sont pas des notes valides.
    avec_notes_invalides, _ = dataframe_converti(
        nombre=8, satisfaction_globale=["5", "4", "3", "abc", "6", "3,5", pd.NA, "2"],   # notes valides : soumissions 0, 1, 2 et 7
    )
    synthese_notes = {
        "Catégorie": tableau_de_synthese([
            (NATURE_ANOMALIE, "A1", [0, 3]),        # une note valide et une note non convertible
            (NATURE_ANOMALIE, "A2", [4, 5, 6]),     # que des notes invalides
        ], 8),
    }
    impact_notes = mesurer_impact_exclusions(avec_notes_invalides, synthese_notes)
    assert impact_notes.index.tolist() == ["A1", "A2", "Toutes les anomalies ensemble", "Anomalies et points de vigilance ensemble"], (
        f"Scénarios inattendus : {impact_notes.index.tolist()}."
    )
    assert impact_notes["soumissions_restantes"].tolist() == [6, 5, 3, 3], f"Soumissions restantes : {impact_notes['soumissions_restantes'].tolist()}."
    assert impact_notes["notes_valides_restantes"].tolist() == [3, 4, 3, 3], (
        f"Notes valides restantes : {impact_notes['notes_valides_restantes'].tolist()} (les notes invalides ne sont pas comptées)."
    )
    assert impact_notes["moyenne"].tolist() == [3.0, 3.5, 3.0, 3.0], f"Moyennes des notes valides restantes : {impact_notes['moyenne'].tolist()}."

    print("OK : impact des exclusions (un scénario par point, unions sans double compte, groupes recalculés, notes valides restantes, moyenne et sa variation).")


def verifier_taille_collecte():
    """Vérifie la situation de la taille de la collecte, pour la collecte entière puis après une exclusion théorique."""
    minimale = CONDITIONS_COLLECTE["taille_minimale_collecte"]
    cible = CONDITIONS_COLLECTE["taille_cible_collecte"]

    attendu = {   # nombre de soumissions : situation de la taille de la collecte
        minimale - 1: "Taille minimale non atteinte",
        minimale: "Taille minimale atteinte, cible non atteinte",
        cible - 1: "Taille minimale atteinte, cible non atteinte",
        cible: "Taille minimale et cible atteintes",
        cible + 1: "Taille minimale et cible atteintes",
    }
    for nombre, situation in attendu.items():
        soumissions, _ = dataframe_converti(nombre=nombre)
        obtenue = exiger_dataframe_inchange(evaluer_taille_collecte, soumissions, "evaluer_taille_collecte")
        assert obtenue == situation, f"{nombre} soumissions : « {obtenue} » obtenu, « {situation} » attendu."

    nombre = cible + 5
    synthese = {
        "Catégorie": tableau_de_synthese([
            (NATURE_ANOMALIE, "Reste la taille cible", list(range(5))),
            (NATURE_ANOMALIE, "Reste une soumission de moins que la taille cible", list(range(6))),
            (NATURE_VIGILANCE, "Reste la taille minimale", list(range(nombre - minimale))),
            (NATURE_VIGILANCE, "Reste une soumission de moins que la taille minimale", list(range(nombre - minimale + 1))),
        ], nombre),
    }
    situations_attendues = [
        "Taille minimale et cible atteintes",
        "Taille minimale atteinte, cible non atteinte",
        "Taille minimale atteinte, cible non atteinte",
        "Taille minimale non atteinte",
        "Taille minimale atteinte, cible non atteinte",   # toutes les anomalies ensemble : il reste une soumission de moins que la taille cible
        "Taille minimale non atteinte",                   # anomalies et points de vigilance ensemble
    ]
    soumissions, _ = dataframe_converti(nombre=nombre)
    impact = mesurer_impact_exclusions(soumissions, synthese)
    assert impact["statut_taille"].tolist() == situations_attendues, f"Situation de la taille après exclusion : {impact['statut_taille'].tolist()}."

    # La situation de la taille compte les soumissions restantes, pas les notes valides.
    sans_note, _ = dataframe_converti(nombre=nombre, satisfaction_globale=(["abc", pd.NA] * nombre)[:nombre])   # notes non convertibles ou absentes
    impact_sans_note = mesurer_impact_exclusions(sans_note, synthese)
    assert impact_sans_note["statut_taille"].tolist() == situations_attendues and impact_sans_note["notes_valides_restantes"].eq(0).all(), (
        "Sans note valide, la situation de la taille ne change pas : elle compte les soumissions restantes."
    )

    print("OK : taille de la collecte (limites minimale et cible, situation après exclusion, soumissions restantes et non notes valides).")


def verifier_deplacement_composition():
    """Vérifie les variables dont la répartition change le plus après l'exclusion théorique d'un ensemble."""
    avec, sans = libelle("abonnement", "avec_abonnement"), libelle("abonnement", "sans_abonnement")
    rural, ville, grande = (libelle("zone_residence", code) for code in ("rural", "ville_moyenne", "grande_ville"))
    abonnements = [sans, sans, avec, avec, avec, sans, avec, avec, avec, avec]      # 3 sans abonnement sur 10
    zones = [rural, rural, grande, grande, grande, ville, ville, grande, rural, rural]   # 4 rural, 4 grande ville, 2 ville moyenne
    ordinateur, smartphone, les_deux = (
        libelle("equipement_numerique", code) for code in ("ordinateur", "smartphone", "les_deux")
    )
    equipements = [ordinateur] * 2 + [smartphone] * 4 + [les_deux] * 4    # « ordinateur » disparaît une fois les soumissions 0 et 1 exclues
    ages = [str(25 + numero) for numero in range(8)] + ["33,5", "150"]    # 33,5 (non entier) et 150 (hors plage) : non pris en compte
    soumissions, _ = dataframe_converti(
        nombre=10,
        abonnement=abonnements,
        zone_residence=zones,
        equipement_numerique=equipements,
        age=ages,
        satisfaction_globale=[str(note) for note in NOTES_DE_TEST],
    )
    synthese = {
        "Catégorie 1": tableau_de_synthese([(NATURE_ANOMALIE, "A1", [0, 1])], 10),
        "Catégorie 2": tableau_de_synthese([(NATURE_VIGILANCE, "V1", [2])], 10),
        "Catégorie 3": tableau_de_synthese([(NATURE_DONNEE_PERSONNELLE, "P", [3, 4, 5])], 10),   # jamais exclues
    }
    ensembles = {"Toutes les anomalies ensemble": {0, 1}, "Anomalies et points de vigilance ensemble": {0, 1, 2}}

    resultat = exiger_dataframe_inchange(
        lambda donnees: mesurer_deplacement_composition(donnees, synthese), soumissions, "mesurer_deplacement_composition",
    )
    assert list(resultat) == ["qualitatives", "numeriques"], f"Clés inattendues : {list(resultat)}."
    qualitatives, numeriques = resultat["qualitatives"], resultat["numeriques"]
    assert qualitatives.columns.tolist() == [
        "ensemble", "variable", "modalite", "part_avant", "part_apres", "deplacement",
    ] and numeriques.columns.tolist() == [
        "ensemble", "variable", "moyenne_avant", "moyenne_apres", "deplacement",
    ], f"Colonnes inattendues : {qualitatives.columns.tolist()} et {numeriques.columns.tolist()}."

    # Variables qualitatives : équipement, abonnement (3 sans sur 10) puis zone ; les deux autres variables ne changent pas.
    attendu_qualitatives = {   # variable : (modalité, part avant, parts après pour chaque ensemble)
        "equipement_numerique": (ordinateur, 0.2, [0.0, 0.0]),     # la modalité disparaît : sa part après vaut 0
        "abonnement": (avec, 0.7, [7 / 8, 6 / 7]),     # égalité entre les deux modalités : la plus fréquente est citée
        "zone_residence": (rural, 0.4, [2 / 8, 2 / 7]),
    }
    for numero, ensemble in enumerate(ensembles):
        lignes = qualitatives[qualitatives["ensemble"] == ensemble].reset_index(drop=True)
        assert lignes["variable"].tolist() == [
            "equipement_numerique", "abonnement", "zone_residence", "statut_professionnel", "frequence_utilisation",
        ], f"{ensemble} : variables classées dans un ordre inattendu {lignes['variable'].tolist()}."
        for position, (variable, (modalite, part_avant, parts_apres)) in enumerate(attendu_qualitatives.items()):
            ligne = lignes.loc[position]
            assert ligne["variable"] == variable and ligne["modalite"] == modalite, f"{ensemble} : {ligne.to_dict()}."
            assert abs(ligne["part_avant"] - part_avant) < 1e-9, f"{ensemble}, {variable} : part avant {ligne['part_avant']}."
            assert abs(ligne["part_apres"] - parts_apres[numero]) < 1e-9, f"{ensemble}, {variable} : part après {ligne['part_apres']}."
            assert abs(ligne["deplacement"] - (parts_apres[numero] - part_avant)) < 1e-9, f"{ensemble}, {variable} : déplacement."
        assert lignes.loc[3:, "deplacement"].eq(0.0).all(), f"{ensemble} : les variables inchangées ont un déplacement nul."

    # Variables numériques : seules les valeurs valides comptent ; une variable constante n'a pas de déplacement défini.
    valeurs_valides = {
        "age": {numero: 25 + numero for numero in range(8)},
        "satisfaction_globale": dict(enumerate(NOTES_DE_TEST)),
    }
    for ensemble, retirees in ensembles.items():
        lignes = numeriques[numeriques["ensemble"] == ensemble].reset_index(drop=True)
        assert lignes["variable"].tolist() == ["age", "satisfaction_globale"], (
            f"{ensemble} : seules age et satisfaction_globale varient : {lignes['variable'].tolist()}."
        )
        for position, (variable, valeurs) in enumerate(valeurs_valides.items()):
            restantes = [valeur for numero, valeur in valeurs.items() if numero not in retirees]
            moyenne_avant, moyenne_apres = statistics.mean(valeurs.values()), statistics.mean(restantes)
            ligne = lignes.loc[position]
            assert abs(ligne["moyenne_avant"] - moyenne_avant) < 1e-9, f"{ensemble}, {variable} : moyenne avant {ligne['moyenne_avant']}."
            assert abs(ligne["moyenne_apres"] - moyenne_apres) < 1e-9, f"{ensemble}, {variable} : moyenne après {ligne['moyenne_apres']}."
            assert abs(ligne["deplacement"] - (moyenne_apres - moyenne_avant) / statistics.stdev(valeurs.values())) < 1e-9, (
                f"{ensemble}, {variable} : déplacement en écarts-types {ligne['deplacement']}."
            )

    # Égalité exacte entre deux modalités (4 « avec » et 1 « sans » : la part de chacune bouge de 0,2 une fois « sans » exclue) :
    # la plus fréquente est citée, quelles que soient les erreurs d'arrondi du calcul.
    egalite, _ = dataframe_converti(nombre=5, abonnement=[avec] * 4 + [sans])
    egalite_synthese = {"Catégorie": tableau_de_synthese([(NATURE_ANOMALIE, "A1", [4])], 5)}
    modalite_egalite = mesurer_deplacement_composition(egalite, egalite_synthese)["qualitatives"].query("variable == 'abonnement'")
    assert modalite_egalite["modalite"].tolist() == [avec, avec], f"Égalité entre deux modalités : {modalite_egalite['modalite'].tolist()}."

    limite = mesurer_deplacement_composition(soumissions, synthese, nombre=1)
    assert limite["qualitatives"]["variable"].tolist() == ["equipement_numerique", "equipement_numerique"] and (
        limite["numeriques"]["variable"].tolist() == ["age", "age"]
    ), "Seule la variable la plus déplacée est gardée pour chaque ensemble."

    sans_point = {"Catégorie": tableau_de_synthese([(NATURE_ANOMALIE, "Aucune", [])], 10)}
    vide = mesurer_deplacement_composition(soumissions, sans_point)
    assert vide["qualitatives"].empty and vide["numeriques"].empty, "Sans soumission concernée, aucun ensemble n'est simulé."
    assert vide["qualitatives"].columns.tolist() == qualitatives.columns.tolist() and (
        vide["numeriques"].columns.tolist() == numeriques.columns.tolist()
    ), "Les tableaux vides gardent leurs colonnes."
    assert qualitatives.index.tolist() == list(range(len(qualitatives))) and (
        numeriques.index.tolist() == list(range(len(numeriques)))
    ), "Les lignes des deux ensembles sont numérotées à la suite."

    print("OK : déplacement de composition (variables qualitatives et numériques, valeurs valides, ensembles sans double compte).")


def verifier_distribution_satisfaction():
    """Vérifie le nombre de soumissions de chaque note, avant puis après l'exclusion théorique des deux ensembles."""
    soumissions = soumissions_de_diversite()
    synthese = {   # mêmes points que pour l'impact des exclusions
        "Catégorie 1": tableau_de_synthese([(NATURE_ANOMALIE, "A1", [0, 1]), (NATURE_ANOMALIE, "A2", [1, 9])], 10),
        "Catégorie 2": tableau_de_synthese([(NATURE_VIGILANCE, "V1", [6, 7])], 10),
        "Catégorie 3": tableau_de_synthese([(NATURE_DONNEE_PERSONNELLE, "P", [3, 4, 5])], 10),   # jamais exclues
    }
    distribution = exiger_dataframe_inchange(
        lambda donnees: mesurer_distribution_satisfaction(donnees, synthese), soumissions, "mesurer_distribution_satisfaction",
    )

    assert distribution.columns.tolist() == ["avant_exclusion", "apres_anomalies", "apres_anomalies_et_vigilance"], (
        f"Colonnes inattendues : {distribution.columns.tolist()}."
    )
    assert distribution.index.tolist() == [1, 2, 3, 4, 5] and distribution.index.name == "note", (
        f"Une ligne par note de l'échelle, de 1 à 5 : {distribution.index.tolist()}."
    )
    assert distribution.dtypes.eq("int64").all(), f"Les effectifs sont des nombres entiers : {distribution.dtypes.tolist()}."
    assert distribution["avant_exclusion"].tolist() == [1, 2, 2, 3, 2], (
        f"Avant exclusion : une note 1, deux notes 2, deux notes 3, trois notes 4, deux notes 5 : {distribution['avant_exclusion'].tolist()}."
    )

    retirees = {"avant_exclusion": set(), "apres_anomalies": {0, 1, 9}, "apres_anomalies_et_vigilance": {0, 1, 6, 7, 9}}
    for colonne, retraits in retirees.items():
        notes_restantes = [note for numero, note in enumerate(NOTES_DE_TEST) if numero not in retraits]
        attendu = [notes_restantes.count(note) for note in range(1, 6)]
        assert distribution[colonne].tolist() == attendu, f"{colonne} : obtenu {distribution[colonne].tolist()}, attendu {attendu}."

    impact = mesurer_impact_exclusions(soumissions, synthese)
    assert distribution["apres_anomalies"].sum() == impact.loc["Toutes les anomalies ensemble", "notes_valides_restantes"], (
        "Le total après les anomalies est le nombre de notes valides restantes du tableau d'impact."
    )
    assert distribution["apres_anomalies_et_vigilance"].sum() == impact.loc["Anomalies et points de vigilance ensemble", "notes_valides_restantes"], (
        "Le total après les anomalies et les points de vigilance est le nombre de notes valides restantes du tableau d'impact."
    )

    # Seules les notes valides sont comptées : ni les notes non convertibles, hors plage ou non entières, ni les notes absentes.
    avec_notes_invalides, _ = dataframe_converti(
        nombre=8, satisfaction_globale=["5", "4", "3", "abc", "6", "3,5", pd.NA, "3"],   # notes valides : soumissions 0, 1, 2 et 7
    )
    synthese_notes = {"Catégorie": tableau_de_synthese([(NATURE_ANOMALIE, "A1", [0, 3])], 8)}   # une note 5 valide et une note non convertible
    distribution_notes = mesurer_distribution_satisfaction(avec_notes_invalides, synthese_notes)
    assert distribution_notes["avant_exclusion"].tolist() == [0, 0, 2, 1, 1], (
        f"Notes valides avant exclusion : {distribution_notes['avant_exclusion'].tolist()}."
    )
    assert distribution_notes["apres_anomalies"].tolist() == [0, 0, 2, 1, 0], f"Après les anomalies : {distribution_notes['apres_anomalies'].tolist()}."
    assert distribution_notes["apres_anomalies_et_vigilance"].tolist() == [0, 0, 2, 1, 0], (
        "Sans point de vigilance, les deux ensembles sont identiques."
    )

    sans_point = {"Catégorie": tableau_de_synthese([(NATURE_ANOMALIE, "Aucune", [])], 10)}
    inchangee = mesurer_distribution_satisfaction(soumissions, sans_point)
    assert inchangee["apres_anomalies"].equals(inchangee["avant_exclusion"]) and inchangee["apres_anomalies_et_vigilance"].equals(inchangee["avant_exclusion"]), (
        "Sans soumission concernée, la distribution ne change pas."
    )

    print("OK : distribution de la satisfaction (effectif de chaque note, avant puis après les deux ensembles, notes valides seules).")


def verifier_fichier_factice(dossier):
    """Vérifie que les anomalies du fichier factice sont repérées, et elles seules."""
    hasard = random.Random(GRAINE)
    inventees = [soumission_aleatoire(hasard) for _ in range(NB_SOUMISSIONS)]
    inventees.sort(key=lambda soumission: datetime.strptime(soumission["horodateur"], FORMAT_HORODATEUR))
    injectees = injecter_anomalies(inventees)

    chemin = dossier / "factice.csv"
    ecrire_csv(chemin, [valeurs_de(soumission) for soumission in inventees])
    renommees = renommer_colonnes_dataframe(charger_soumissions_brutes(chemin))
    soumissions, anomalies_dates = convertir_dates(renommees)
    resume = resumer_exploration(soumissions, anomalies_dates)

    positions = {position: description for position, description in injectees}
    assert sorted(positions) == [7, 23, 41, 58, 77, 90, 102], f"Positions injectées modifiées : {sorted(positions)}."

    assert anomalies_dates == {} and resume["valeurs_non_convertibles"] == {}, "Le fichier factice n'a aucune valeur non convertible."
    assert resume["hors_plage"]["index"].tolist() == [7], "Âge hors plage injecté à la position 7."
    assert resume["valeurs_a_examiner"].empty, "Aucune valeur à examiner dans le fichier factice."
    assert resume["incoherences"] == {
        "derniere_commande_apres_la_soumission": [23],
        "problemes_plus_nombreux_que_commandes": [41],
        "aucune_commande_mais_derniere_commande_recente": [90],
        "commandes_mais_derniere_commande_ancienne": [102],
        "satisfaction_et_intention_opposees": [],
    }, f"Incohérences injectées aux positions 23, 41, 90 et 102 : {resume['incoherences']}."
    assert resume["donnees_personnelles"] == [
        {"index": 77, "colonne": "points_forts", "type": "téléphone"},
        {"index": 58, "colonne": "points_faibles", "type": "e-mail"},
    ], f"Téléphone injecté à la position 77, e-mail à la position 58 : {resume['donnees_personnelles']}."
    assert resume["doublons"] == {"lignes_identiques": [], "doublons_probables": []}, "Aucune soumission identique."

    manquantes = table_par_variable(resume["valeurs_manquantes"])
    obligatoires_vides = manquantes.index[manquantes["statut_manquants"] == "absence non autorisée"].tolist()
    assert obligatoires_vides == [], f"Aucune cellule vide du CSV dans une variable obligatoire : {obligatoires_vides}."
    assert set(manquantes.index[manquantes["statut_manquants"] == "absence autorisée"]) <= set(VARIABLES_FACULTATIVES), (
        "Seules les variables facultatives ont une absence autorisée."
    )

    print("OK : fichier factice (7 anomalies injectées repérées aux bonnes positions, aucune autre).")


# ----------------------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------------------

def verifier_exploration_initiale():
    """Lance tous les contrôles de src/exploration_initiale.py."""
    verifier_description_variables()
    verifier_valeurs_manquantes()
    verifier_conversion_numerique()
    verifier_hors_plage()
    verifier_valeurs_a_examiner()
    verifier_incoherences()
    verifier_soumissions_uniformes()
    verifier_doublons()
    verifier_elements_personnels()
    verifier_donnees_personnelles()
    verifier_sans_soumission()
    verifier_synthese()
    verifier_comparaison_cible()
    verifier_groupes_de_diversite()
    verifier_impact_exclusions()
    verifier_taille_collecte()
    verifier_deplacement_composition()
    verifier_distribution_satisfaction()

    with tempfile.TemporaryDirectory() as dossier_temporaire:
        verifier_fichier_factice(Path(dossier_temporaire))


if __name__ == "__main__":
    verifier_exploration_initiale()

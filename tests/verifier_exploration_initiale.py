"""
verifier_exploration_initiale.py : vérifie le fonctionnement de src/exploration_initiale.py.
"""

import random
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
    ECART_SATISFACTION_INTENTION,
    FORMAT_HORODATEUR,
    NOMS_COLONNES_DATAFRAME,
    SEUILS_VIGILANCE,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_TEXTUELLES,
)
from src.exploration_initiale import (  # noqa: E402
    LIBELLE_ECART_SATISFACTION_INTENTION,
    LIBELLES_INCOHERENCES,
    NATURE_ANOMALIE,
    NATURE_DONNEE_PERSONNELLE,
    NATURE_VIGILANCE,
    POINT_DOUBLON_PROBABLE,
    compter_donnees_personnelles,
    compter_soumissions_distinctes,
    compter_valeurs_manquantes,
    convertir_colonnes_numeriques,
    decrire_variables,
    detecter_doublons,
    detecter_donnees_personnelles,
    detecter_ecarts_satisfaction_intention,
    detecter_hors_plage,
    detecter_incoherences,
    detecter_soumissions_uniformes,
    detecter_valeurs_a_examiner,
    mesurer_distribution_par_point,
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

    assert list(resultat) == list(LIBELLES_INCOHERENCES) and len(resultat) == 4, f"Les 4 règles attendues : {list(resultat)}."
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

    print("OK : incohérences (4 règles, jours limites, mois calendaires dont le 29/02, données absentes ou non convertibles, dates non converties refusées).")


def verifier_ecarts_satisfaction_intention():
    """Vérifie le repérage des soumissions dont la satisfaction globale et l'intention de réutilisation sont très différentes."""
    notes = [
        # satisfaction, intention, soumission repérée ?
        ("1", "4", True),      # écart de 3 : écart minimal atteint
        ("4", "1", True),      # écart de 3 dans l'autre sens
        ("1", "5", True),      # écart de 4
        ("5", "1", True),      # écart maximal
        ("2", "4", False),     # écart de 2 : sous l'écart minimal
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
    resultat = exiger_dataframe_inchange(
        detecter_ecarts_satisfaction_intention, soumissions, "detecter_ecarts_satisfaction_intention",
    )
    attendu = [numero for numero, (_, _, repere) in enumerate(notes) if repere]
    assert ECART_SATISFACTION_INTENTION == 3 and resultat == attendu, (
        f"Écart entre satisfaction globale et intention de réutilisation : obtenu {resultat}, attendu {attendu}."
    )
    assert all(indices == [] for indices in detecter_incoherences(soumissions).values()), (
        "Les notes seules ne doivent déclencher aucune règle d'incohérence."
    )
    assert detecter_ecarts_satisfaction_intention(dataframe_converti()[0]) == [], "Aucun écart dans un DataFrame valide."
    assert str(ECART_SATISFACTION_INTENTION) in LIBELLE_ECART_SATISFACTION_INTENTION, (
        "Le libellé indique l'écart minimal défini dans config.py."
    )

    print("OK : écart entre satisfaction globale et intention de réutilisation (écart minimal, deux sens, notes absentes, non convertibles ou invalides non comparées).")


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
    distinctes_vide = compter_soumissions_distinctes(vide, synthese_vide)
    assert (
        distinctes_vide["Nombre de soumissions concernées"].eq(0).all() and distinctes_vide["Part des soumissions"].eq(0.0).all()
    ), "Aucune soumission concernée, part nulle sans soumission."
    avant_vide, retirees_vide = mesurer_distribution_par_point(vide, synthese_vide)
    assert avant_vide.index.tolist() == [1, 2, 3, 4, 5] and avant_vide.eq(0).all(), (
        "Sans soumission, aucune note n'est comptée, mais les cinq notes de l'échelle restent affichées."
    )
    assert retirees_vide.empty, "Aucune exclusion à simuler sans soumission."
    assert detecter_incoherences(vide) == {regle: [] for regle in LIBELLES_INCOHERENCES}, "Aucune incohérence sans soumission."
    assert detecter_doublons(vide) == {"lignes_identiques": [], "doublons_probables": []}, "Aucun doublon sans soumission."
    assert (
        detecter_ecarts_satisfaction_intention(vide) == []
        and detecter_soumissions_uniformes(vide) == []
        and detecter_donnees_personnelles(vide) == []
    ), "Aucun profil sans soumission."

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
        satisfaction_globale=["4", "4", "1"] + ["4"] * 9,
        intention_reutilisation=["4", "4", "5"] + ["4"] * 9,   # soumission 2 : écart de 4 points
        frequence_utilisation=[libelle("frequence_utilisation", "quotidienne")] * 12,
        date_derniere_commande=["abc"] + ["01/11/2026"] * 3 + ["abc"] + ["01/11/2026"] * 7,
    )
    soumissions.loc[1, "frequence_utilisation"] = pd.NA
    synthese = exiger_dataframe_inchange(
        lambda donnees: synthese_anomalies(donnees, anomalies_dates), soumissions, "synthese_anomalies",
    )

    assert list(synthese) == [
        "Valeurs manquantes non autorisées",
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
        "Valeurs manquantes non autorisées": [NATURE_ANOMALIE],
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
        "Valeurs manquantes non autorisées": [[1]],
        "Valeurs non convertibles ou hors plage": [[0, 4], [3]],   # soumission 0 : deux valeurs non convertibles
        "Valeurs à examiner": [[4]],
        "Incohérences entre plusieurs colonnes": [[], [5], [], []],
        "Soumissions atypiques ou répétées": [[2], [6], [7, 8]],   # 2 : écart de notes ; 6 : notes uniformes ; 7 et 8 : doublon probable ; 10 et 11, identiques sans commentaire, ne sont pas signalées
        "Données personnelles dans les commentaires": [[9]],     # deux e-mails dans la soumission 9 : une soumission
    }
    for categorie, indices in attendu.items():
        assert index_de(categorie) == indices, f"{categorie} : obtenu {index_de(categorie)}, attendu {indices}."
    assert synthese["Incohérences entre plusieurs colonnes"]["Point repéré"].tolist() == list(LIBELLES_INCOHERENCES.values()), (
        "Une ligne par règle d'incohérence, avec le libellé de LIBELLES_INCOHERENCES."
    )
    assert synthese["Soumissions atypiques ou répétées"]["Point repéré"].tolist()[0] == LIBELLE_ECART_SATISFACTION_INTENTION, (
        "L'écart entre satisfaction globale et intention de réutilisation est un point de vigilance, hors des incohérences."
    )
    assert synthese["Soumissions atypiques ou répétées"]["Point repéré"].tolist()[2] == POINT_DOUBLON_PROBABLE, (
        "Le doublon probable garde le libellé de POINT_DOUBLON_PROBABLE."
    )
    signales = {index for tableau in synthese.values() for indices in tableau[colonnes[4]] for index in indices}
    assert 10 not in signales and 11 not in signales, (
        "Deux soumissions identiques sans commentaire libre (10 et 11) ne sont signalées par aucun point : "
        "des réponses semblables sont normales."
    )

    distinctes = exiger_dataframe_inchange(
        lambda donnees: compter_soumissions_distinctes(donnees, synthese), soumissions, "compter_soumissions_distinctes",
    )
    assert distinctes.index.tolist() == [
        "Au moins une anomalie",
        "Au moins un point de vigilance",
        "Au moins une anomalie ou un point de vigilance",
    ], f"Trois lignes : anomalies, points de vigilance, les deux : {distinctes.index.tolist()}."
    # Anomalies : soumissions 0, 1, 3, 4, 5, 7 et 8 (doublon : les deux soumissions) ; points de vigilance : 2, 4 et 6 ;
    # la soumission 4 présente les deux natures et n'est comptée qu'une fois au total ; la soumission 9 (donnée personnelle),
    # et les soumissions 10 et 11 (identiques sans commentaire, non signalées), ne sont pas comptées.
    assert distinctes["Nombre de soumissions concernées"].tolist() == [7, 3, 9], (
        f"Soumissions distinctes inattendues : {distinctes['Nombre de soumissions concernées'].tolist()}, attendu [7, 3, 9]."
    )
    assert distinctes["Part des soumissions"].tolist() == [7 / len(soumissions), 3 / len(soumissions), 9 / len(soumissions)], (
        "Part de chaque ligne dans le nombre total de soumissions du DataFrame."
    )

    _, retirees = exiger_dataframe_inchange(
        lambda donnees: mesurer_distribution_par_point(donnees, synthese), soumissions, "mesurer_distribution_par_point",
    )
    assert retirees["nature"].tolist() == [NATURE_ANOMALIE] * 5 + [NATURE_VIGILANCE] * 3, (
        f"Un point par ligne, les anomalies d'abord, puis les points de vigilance (données personnelles exclues) : "
        f"{retirees['nature'].tolist()}."
    )
    assert retirees["soumissions_retirees"].tolist() == [1, 2, 1, 1, 1, 1, 1, 1], (
        "Une ligne par point concernant au moins une soumission ; pour le doublon probable (soumissions 7 et 8), "
        f"une seule soumission est retirée : {retirees['soumissions_retirees'].tolist()}."
    )
    assert retirees.loc[LIBELLE_ECART_SATISFACTION_INTENTION, "note_1"] == 1, (
        "L'écart de notes (soumission 2, satisfaction globale de 1) retire une note de 1."
    )

    resume = exiger_dataframe_inchange(
        lambda donnees: resumer_exploration(donnees, anomalies_dates), soumissions, "resumer_exploration",
    )
    assert list(resume) == [
        "variables", "valeurs_manquantes", "valeurs_non_convertibles", "hors_plage", "valeurs_a_examiner",
        "incoherences", "ecarts_satisfaction_intention", "soumissions_uniformes", "doublons", "donnees_personnelles",
        "comptage_donnees_personnelles", "synthese",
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
        "ecarts_satisfaction_intention": detecter_ecarts_satisfaction_intention(soumissions),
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


NOTES_DE_TEST = [5, 4, 3, 2, 1, 4, 4, 3, 5, 2]

COLONNES_NOTES = [f"note_{note}" for note in range(1, 6)]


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


def verifier_distribution_par_point():
    """Vérifie l'effet de l'exclusion théorique de chaque point repéré, pris isolément, sur la satisfaction globale."""
    soumissions, _ = dataframe_converti(nombre=10, satisfaction_globale=[str(note) for note in NOTES_DE_TEST])
    synthese = {
        "Catégorie 2": tableau_de_synthese([
            (NATURE_VIGILANCE, "V1", [6, 7]),
            (NATURE_VIGILANCE, "V2", []),         # aucune soumission : pas de ligne
        ], 10),
        "Catégorie 1": tableau_de_synthese([
            (NATURE_ANOMALIE, "A1", [0, 1]),
            (NATURE_ANOMALIE, "A2", [1, 9]),      # la soumission 1 est aussi dans A1 : chaque point est exclu isolément
        ], 10),
        "Catégorie 3": tableau_de_synthese([
            (NATURE_DONNEE_PERSONNELLE, "P", [3, 4, 5]),   # données personnelles : aucune exclusion simulée
        ], 10),
    }
    synthese_avant = {categorie: tableau.copy() for categorie, tableau in synthese.items()}

    avant, retirees = exiger_dataframe_inchange(
        lambda donnees: mesurer_distribution_par_point(donnees, synthese), soumissions, "mesurer_distribution_par_point",
    )
    assert all(synthese[categorie].equals(synthese_avant[categorie]) for categorie in synthese), (
        "La synthèse reçue ne doit pas être modifiée."
    )

    assert avant.index.tolist() == [1, 2, 3, 4, 5] and avant.index.name == "note", (
        f"Une ligne par note de l'échelle, de 1 à 5 : {avant.index.tolist()}."
    )
    assert avant.dtype == "int64" and avant.tolist() == [1, 2, 2, 3, 2], (
        f"Avant exclusion : une note 1, deux notes 2, deux notes 3, trois notes 4, deux notes 5 : {avant.tolist()}."
    )

    assert retirees.columns.tolist() == ["nature", "soumissions_retirees", *COLONNES_NOTES] and retirees.index.name == "point", (
        f"Colonnes inattendues : {retirees.columns.tolist()}."
    )
    assert retirees.index.tolist() == ["A1", "A2", "V1"], (
        f"Les anomalies d'abord, puis les points de vigilance ; ni point sans soumission, ni données personnelles : "
        f"{retirees.index.tolist()}."
    )
    attendu = {   # nature, soumissions retirées
        "A1": (NATURE_ANOMALIE, [0, 1]),
        "A2": (NATURE_ANOMALIE, [1, 9]),
        "V1": (NATURE_VIGILANCE, [6, 7]),
    }
    for point, (nature, retraits) in attendu.items():
        ligne = retirees.loc[point]
        notes_retirees = [NOTES_DE_TEST[numero] for numero in retraits]
        assert ligne["nature"] == nature, f"{point} : nature {ligne['nature']}."
        assert ligne["soumissions_retirees"] == len(retraits), f"{point} : {ligne['soumissions_retirees']} retirées."
        assert [ligne[colonne] for colonne in COLONNES_NOTES] == [notes_retirees.count(note) for note in range(1, 6)], (
            f"{point} : notes retirées {[ligne[colonne] for colonne in COLONNES_NOTES]}, notes attendues {notes_retirees}."
        )
    assert retirees[COLONNES_NOTES].dtypes.eq("int64").all(), "Les effectifs retirés sont des nombres entiers."
    assert retirees[COLONNES_NOTES].le(avant.to_numpy()).all().all(), "Un point ne retire jamais plus de notes qu'il n'y en a."

    # Les notes non convertibles, hors plage, non entières ou absentes ne sont pas des notes valides.
    avec_notes_invalides, _ = dataframe_converti(
        nombre=8, satisfaction_globale=["5", "4", "3", "abc", "6", "3,5", pd.NA, "2"],   # notes valides : soumissions 0, 1, 2 et 7
    )
    synthese_notes = {
        "Catégorie": tableau_de_synthese([
            (NATURE_ANOMALIE, "A1", [0, 3]),        # une note valide (5) et une note non convertible
            (NATURE_ANOMALIE, "A2", [4, 5, 6]),     # que des notes invalides
        ], 8),
    }
    avant_notes, retirees_notes = mesurer_distribution_par_point(avec_notes_invalides, synthese_notes)
    assert avant_notes.tolist() == [0, 1, 1, 1, 1], f"Notes valides avant exclusion : {avant_notes.tolist()}."
    assert retirees_notes["soumissions_retirees"].tolist() == [2, 3], (
        "Les soumissions retirées sont comptées même sans note valide."
    )
    assert retirees_notes[COLONNES_NOTES].to_numpy().tolist() == [[0, 0, 0, 0, 1], [0, 0, 0, 0, 0]], (
        f"Seules les notes valides retirées sont comptées : {retirees_notes[COLONNES_NOTES].to_numpy().tolist()}."
    )

    # Doublons probables : une soumission de chaque ensemble est conservée, les autres sont retirées.
    avec_doublons, anomalies_dates = dataframe_converti(
        nombre=8,
        age=["30", "30", "30", "31", "31", "32", "33", "34"],        # ensembles identiques : 0, 1 et 2 ; 3 et 4
        points_forts=["Livraison rapide."] * 5 + [pd.NA] * 3,
    )
    synthese_doublons = synthese_anomalies(avec_doublons, anomalies_dates)
    _, retirees_doublons = exiger_dataframe_inchange(
        lambda donnees: mesurer_distribution_par_point(donnees, synthese_doublons), avec_doublons, "mesurer_distribution_par_point",
    )
    concernees = synthese_doublons["Soumissions atypiques ou répétées"].set_index("Point repéré").loc[
        POINT_DOUBLON_PROBABLE, "Nombre de soumissions concernées"
    ]
    ligne_doublons = retirees_doublons.loc[POINT_DOUBLON_PROBABLE]
    assert concernees == 5, f"Cinq soumissions concernées par les doublons probables : {concernees}."
    assert ligne_doublons["soumissions_retirees"] == 3 and ligne_doublons["note_4"] == 3, (
        f"Deux ensembles (3 et 2 soumissions) : 2 + 1 = 3 soumissions retirées, toutes de note 4 : {ligne_doublons.to_dict()}."
    )

    # Sans soumission concernée : aucune ligne, mais les colonnes sont conservées.
    sans_point = {"Catégorie": tableau_de_synthese([(NATURE_ANOMALIE, "Aucune", [])], 10)}
    avant_sans_point, retirees_sans_point = mesurer_distribution_par_point(soumissions, sans_point)
    assert retirees_sans_point.empty and retirees_sans_point.columns.tolist() == retirees.columns.tolist(), (
        "Sans soumission concernée, un tableau vide qui garde ses colonnes."
    )
    assert avant_sans_point.equals(avant), "La répartition avant exclusion ne dépend pas des points repérés."

    print("OK : effet de chaque point sur la satisfaction globale (anomalies puis points de vigilance, notes valides seules, doublons probables à une soumission conservée par ensemble).")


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
    }, f"Incohérences injectées aux positions 23, 41, 90 et 102 : {resume['incoherences']}."
    assert resume["ecarts_satisfaction_intention"] == [], "Aucun écart entre satisfaction globale et intention de réutilisation."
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
    verifier_ecarts_satisfaction_intention()
    verifier_soumissions_uniformes()
    verifier_doublons()
    verifier_elements_personnels()
    verifier_donnees_personnelles()
    verifier_sans_soumission()
    verifier_synthese()
    verifier_distribution_par_point()

    with tempfile.TemporaryDirectory() as dossier_temporaire:
        verifier_fichier_factice(Path(dossier_temporaire))


if __name__ == "__main__":
    verifier_exploration_initiale()

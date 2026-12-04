"""
verifier_collecte.py : vérifie le fonctionnement de src/collecte.py.
"""

import csv
import sys
import tempfile
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import src.collecte as collecte  # noqa: E402
from src.collecte import (  # noqa: E402
    bilan_diversite,
    bilan_taille_collecte,
    charger_soumissions_brutes,
    convertir_dates,
    convertir_reponses_en_codes,
    detecter_ecarts_choix_questionnaire,
    formater_decimal,
    formater_nombre,
    formater_pourcentage,
    noms_colonnes_csv_attendus,
    periode_collecte,
    renommer_colonnes_dataframe,
    verifier_noms_colonnes_csv,
)
from src.config import (  # noqa: E402
    CODES_REPONSES,
    CONDITIONS_COLLECTE,
    ENCODAGE_CSV,
    FICHIER_DICTIONNAIRE,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    NB_COLONNES_ATTENDU,
    NOMS_COLONNES_DATAFRAME,
    SEPARATEUR_CSV,
    VARIABLES_GRILLE_EVALUATION,
)


# ----------------------------------------------------------------------------------------
# OUTILS DE FABRICATION DES JEUX DE TEST
# ----------------------------------------------------------------------------------------

def libelle(variable, code):
    """Texte de la réponse affichée dans le questionnaire pour un code de CODES_REPONSES."""
    return next(texte for texte, code_reponse in CODES_REPONSES[variable].items() if code_reponse == code)


def ligne_valide(numero):
    """Une soumission valide, sous forme de dictionnaire {variable: texte tel qu'exporté dans le CSV}."""
    horodateur = datetime(2026, 11, 10, 9, 0, 0) + timedelta(hours=numero)
    valeurs = {
        "horodateur": horodateur.strftime(FORMAT_HORODATEUR),
        "age": "30",
        "statut_professionnel": libelle("statut_professionnel", "emploi"),
        "zone_residence": libelle("zone_residence", "grande_ville"),
        "aisance_numerique": "4",
        "abonnement": libelle("abonnement", "avec_abonnement"),
        "satisfaction_globale": "4",
        "intention_reutilisation": "4",
        "equipement_numerique": libelle("equipement_numerique", "smartphone"),
        "frequence_utilisation": libelle("frequence_utilisation", "mensuelle"),
        "nombre_commandes_12_mois": "10",
        "duree_session_minutes": "12",
        "nombre_problemes_12_mois": "0",
        "date_derniere_commande": (horodateur.date() - timedelta(days=20)).strftime(FORMAT_DATE),
        "note_assistance": "",
        "points_forts": "Livraison rapide.",
        "points_faibles": "",
    }
    valeurs.update(dict.fromkeys(VARIABLES_GRILLE_EVALUATION, "3"))
    return valeurs


def ecrire_csv(chemin, lignes, intitules=None, encodage=ENCODAGE_CSV):
    """Écrit un CSV de test : intitulés des questions (ceux du dictionnaire par défaut), puis les lignes."""
    intitules = noms_colonnes_csv_attendus() if intitules is None else intitules

    with open(chemin, "w", encoding=encodage, newline="") as fichier:
        ecrivain = csv.writer(fichier, delimiter=SEPARATEUR_CSV)
        ecrivain.writerow(intitules)
        for ligne in lignes:
            ecrivain.writerow(ligne)


def valeurs_de(soumission):
    """Les 26 valeurs d'une soumission, dans l'ordre des colonnes du CSV."""
    return [soumission[nom] for nom in NOMS_COLONNES_DATAFRAME]


def dataframe_renomme(nombre=3, **remplacements):
    """DataFrame de test (texte) dont les colonnes portent déjà les noms courts de config.py.

    remplacements : {variable: liste de valeurs} remplace la colonne indiquée du DataFrame.
    """
    lignes = [ligne_valide(numero) for numero in range(nombre)]
    soumissions = pd.DataFrame(lignes, columns=NOMS_COLONNES_DATAFRAME).replace("", pd.NA)

    for variable, valeurs in remplacements.items():
        soumissions[variable] = pd.Series(valeurs, dtype=object, index=soumissions.index)

    return soumissions


def exiger_erreur(fonction, type_erreur, morceau_message, explication):
    """Vérifie que fonction() lève type_erreur avec morceau_message dans son message."""
    try:
        fonction()
    except type_erreur as erreur:
        assert morceau_message in str(erreur), (
            f"{explication} : message inattendu :\n{erreur}\n(attendu : « {morceau_message} »)"
        )
        return
    raise AssertionError(f"{explication} : aucune erreur levée.")


def exiger_dataframe_inchange(fonction, soumissions, explication):
    """Vérifie que fonction(soumissions) ne modifie pas le DataFrame reçu."""
    avant = soumissions.copy(deep=True)
    resultat = fonction(soumissions)
    assert soumissions.equals(avant), f"{explication} : le DataFrame reçu a été modifié."
    return resultat


# ----------------------------------------------------------------------------------------
# 1. CHARGEMENT DU CSV
# ----------------------------------------------------------------------------------------

def verifier_chargement(dossier):
    """Chargement du CSV dans un DataFrame : cas valide puis anomalies introduites volontairement."""
    lignes = [valeurs_de(ligne_valide(numero)) for numero in range(3)]

    # Cas valide : 3 soumissions, 26 colonnes, tout en texte.
    chemin = dossier / "valide.csv"
    ecrire_csv(chemin, lignes)
    soumissions = charger_soumissions_brutes(chemin)
    assert soumissions.shape == (3, NB_COLONNES_ATTENDU), f"Dimensions du DataFrame : {soumissions.shape}."
    assert all(pd.api.types.is_string_dtype(type_) for type_ in soumissions.dtypes), (
        "Toutes les colonnes du DataFrame devraient être lues comme du texte."
    )

    # Fichier CSV absent.
    exiger_erreur(
        lambda: charger_soumissions_brutes(dossier / "absent.csv"),
        FileNotFoundError, "Fichier introuvable", "CSV absent",
    )

    # Fichier CSV vide (aucun en-tête).
    vide = dossier / "vide.csv"
    vide.write_bytes(b"")
    exiger_erreur(lambda: charger_soumissions_brutes(vide), ValueError, "vide", "CSV vide")

    # CSV avec les en-têtes mais sans aucune soumission.
    sans_soumission = dossier / "sans_soumission.csv"
    ecrire_csv(sans_soumission, [])
    exiger_erreur(lambda: charger_soumissions_brutes(sans_soumission), ValueError, "aucune soumission", "CSV sans soumission")

    # CSV dont les seules lignes de soumission sont entièrement vides.
    que_des_vides = dossier / "que_des_vides.csv"
    ecrire_csv(que_des_vides, [[""] * NB_COLONNES_ATTENDU] * 2)
    exiger_erreur(
        lambda: charger_soumissions_brutes(que_des_vides), ValueError, "aucune soumission",
        "CSV dont les lignes de soumission sont toutes vides",
    )

    # Une colonne en moins, une colonne en trop.
    for nombre, description in ((NB_COLONNES_ATTENDU - 1, "colonne en moins"), (NB_COLONNES_ATTENDU + 1, "colonne en trop")):
        chemin_anormal = dossier / f"{nombre}_colonnes.csv"
        intitules = noms_colonnes_csv_attendus()[:nombre] + ["Colonne ajoutée"] * (nombre - NB_COLONNES_ATTENDU)
        ecrire_csv(chemin_anormal, [valeurs_de(ligne_valide(0))[:nombre] + [""] * (nombre - NB_COLONNES_ATTENDU)], intitules)
        exiger_erreur(
            lambda: charger_soumissions_brutes(chemin_anormal), ValueError,
            f"{NB_COLONNES_ATTENDU} colonnes attendues, {nombre} trouvées", f"CSV avec une {description}",
        )

    # Cellules vides, « NA » et « null » : seules les cellules vides du CSV deviennent manquantes.
    particulieres = [valeurs_de(ligne_valide(0))]
    particulieres[0][NOMS_COLONNES_DATAFRAME.index("points_forts")] = "NA"
    particulieres[0][NOMS_COLONNES_DATAFRAME.index("points_faibles")] = "null"
    particulieres[0][NOMS_COLONNES_DATAFRAME.index("note_assistance")] = ""
    chemin_particulier = dossier / "na_null_vide.csv"
    ecrire_csv(chemin_particulier, particulieres)
    soumissions = charger_soumissions_brutes(chemin_particulier)
    assert soumissions.iloc[0, NOMS_COLONNES_DATAFRAME.index("points_forts")] == "NA", (
        "Le texte « NA » du CSV doit rester une valeur ordinaire dans le DataFrame."
    )
    assert soumissions.iloc[0, NOMS_COLONNES_DATAFRAME.index("points_faibles")] == "null", (
        "Le texte « null » du CSV doit rester une valeur ordinaire dans le DataFrame."
    )
    assert pd.isna(soumissions.iloc[0, NOMS_COLONNES_DATAFRAME.index("note_assistance")]), (
        "Une cellule vide du CSV doit devenir une valeur manquante dans le DataFrame."
    )

    # Ligne entièrement vide au milieu des soumissions : supprimée, index renumérotés.
    avec_ligne_vide = dossier / "ligne_vide.csv"
    ecrire_csv(avec_ligne_vide, [lignes[0], [""] * NB_COLONNES_ATTENDU, lignes[1]])
    soumissions = charger_soumissions_brutes(avec_ligne_vide)
    assert soumissions.shape[0] == 2 and list(soumissions.index) == [0, 1], (
        f"Une ligne entièrement vide du CSV devrait être supprimée du DataFrame : {soumissions.shape[0]} lignes, "
        f"index {list(soumissions.index)}."
    )

    # Encodage : UTF-8 avec BOM (export habituel) et sans BOM, accents conservés.
    for encodage in ("utf-8-sig", "utf-8"):
        chemin_encodage = dossier / f"{encodage}.csv"
        ecrire_csv(chemin_encodage, lignes, encodage=encodage)
        soumissions = charger_soumissions_brutes(chemin_encodage)
        assert list(soumissions.columns) == noms_colonnes_csv_attendus(), (
            f"CSV encodé en {encodage} : les en-têtes du DataFrame diffèrent de ceux du questionnaire "
            "(BOM ou accents mal lus)."
        )

    print("OK : chargement du CSV (absent, vide, sans soumission, 25 ou 27 colonnes, NA et null, ligne vide, BOM).")


# ----------------------------------------------------------------------------------------
# 2. EN-TÊTES DU CSV ET RENOMMAGE DES COLONNES DU DATAFRAME
# ----------------------------------------------------------------------------------------

def verifier_en_tetes(dossier):
    """En-têtes du CSV : concordance avec le dictionnaire, tolérance typographique, écarts signalés."""
    attendus = noms_colonnes_csv_attendus()

    assert len(attendus) == NB_COLONNES_ATTENDU, f"{len(attendus)} en-têtes du CSV attendus au lieu de {NB_COLONNES_ATTENDU}."

    # Grille d'évaluation : l'en-tête du CSV est « énoncé [critère] ».
    for variable in VARIABLES_GRILLE_EVALUATION:
        nom = attendus[NOMS_COLONNES_DATAFRAME.index(variable)]
        assert nom.endswith("]") and " [" in nom, (
            f"En-tête du CSV attendu pour {variable} : « {nom} » ne suit pas la forme « énoncé [critère] »."
        )

    lignes = [valeurs_de(ligne_valide(numero)) for numero in range(2)]

    # Cas valide : aucune erreur.
    chemin = dossier / "entetes_valides.csv"
    ecrire_csv(chemin, lignes)
    soumissions = charger_soumissions_brutes(chemin)
    verifier_noms_colonnes_csv(soumissions)

    # Différences typographiques tolérées : apostrophes, espaces insécables, forme Unicode.
    toleres = [
        unicodedata.normalize("NFD", nom).replace("’", "'").replace(" ", "\u00a0")
        for nom in attendus
    ]
    assert toleres != attendus, "Le jeu de test typographique est identique aux en-têtes attendus du CSV."
    chemin_tolere = dossier / "entetes_typographie.csv"
    ecrire_csv(chemin_tolere, lignes, toleres)
    verifier_noms_colonnes_csv(charger_soumissions_brutes(chemin_tolere))

    # Un en-tête modifié : signalé avec le numéro de la colonne du CSV.
    modifies = list(attendus)
    modifies[4] = modifies[4] + " (modifiée)"
    chemin_modifie = dossier / "entete_modifie.csv"
    ecrire_csv(chemin_modifie, lignes, modifies)
    soumissions_modifiees = charger_soumissions_brutes(chemin_modifie)
    exiger_erreur(
        lambda: verifier_noms_colonnes_csv(soumissions_modifiees), ValueError,
        "1 en-tête(s) différent(s)", "En-tête du CSV modifié",
    )
    exiger_erreur(
        lambda: verifier_noms_colonnes_csv(soumissions_modifiees), ValueError,
        "colonne 5 du CSV", "En-tête du CSV modifié (numéro de colonne)",
    )

    # Deux en-têtes échangés (même contenu, ordre différent) : signalés.
    echanges = list(attendus)
    echanges[1], echanges[2] = echanges[2], echanges[1]
    chemin_echange = dossier / "entetes_echanges.csv"
    ecrire_csv(chemin_echange, lignes, echanges)
    soumissions_echangees = charger_soumissions_brutes(chemin_echange)
    exiger_erreur(
        lambda: verifier_noms_colonnes_csv(soumissions_echangees), ValueError,
        "2 en-tête(s) différent(s)", "En-têtes du CSV échangés",
    )

    # Nombre d'en-têtes différent de celui du dictionnaire.
    exiger_erreur(
        lambda: verifier_noms_colonnes_csv(soumissions.iloc[:, : NB_COLONNES_ATTENDU - 1]), ValueError,
        f"{NB_COLONNES_ATTENDU} en-têtes attendus, {NB_COLONNES_ATTENDU - 1} trouvés", "En-tête du CSV manquant",
    )

    # Renommage : copie aux noms courts, DataFrame d'origine inchangé, en-têtes vérifiés avant.
    avant = soumissions.copy(deep=True)
    renommees = renommer_colonnes_dataframe(soumissions)
    assert list(renommees.columns) == NOMS_COLONNES_DATAFRAME, "Les colonnes renommées diffèrent de NOMS_COLONNES_DATAFRAME."
    assert list(soumissions.columns) == attendus and soumissions.equals(avant), (
        "Le renommage a modifié le DataFrame reçu."
    )
    assert renommees.to_numpy().tolist() == soumissions.to_numpy().tolist(), "Le renommage a modifié les soumissions du DataFrame."
    exiger_erreur(
        lambda: renommer_colonnes_dataframe(soumissions_modifiees), ValueError,
        "colonne 5 du CSV", "Renommage avec un en-tête modifié (doit vérifier avant de renommer)",
    )

    # Dictionnaire des variables qui ne correspond plus à NOMS_COLONNES_DATAFRAME : lecture des en-têtes refusée.
    with open(FICHIER_DICTIONNAIRE, encoding=ENCODAGE_CSV, newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        champs = lecteur.fieldnames
        lignes_dictionnaire = list(lecteur)
    lignes_dictionnaire[1]["variable"], lignes_dictionnaire[2]["variable"] = (
        lignes_dictionnaire[2]["variable"], lignes_dictionnaire[1]["variable"],
    )
    dictionnaire_abime = dossier / "dictionnaire_abime.csv"
    with open(dictionnaire_abime, "w", encoding=ENCODAGE_CSV, newline="") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=champs)
        ecrivain.writeheader()
        ecrivain.writerows(lignes_dictionnaire)
    with mock.patch.object(collecte, "FICHIER_DICTIONNAIRE", dictionnaire_abime):
        exiger_erreur(
            noms_colonnes_csv_attendus, ValueError,
            "ne correspond pas à NOMS_COLONNES_DATAFRAME", "Dictionnaire des variables dont deux variables sont échangées",
        )

    print("OK : en-têtes du CSV (dictionnaire, typographie tolérée, en-tête modifié, échangés, manquant) et renommage.")


# ----------------------------------------------------------------------------------------
# 3. CONVERSION DES DATES
# ----------------------------------------------------------------------------------------

def verifier_dates():
    """Dates du DataFrame : lecture jour/mois/année, valeurs non convertibles en date signalées, horodateur absent refusé."""
    soumissions = dataframe_renomme(
        nombre=6,
        horodateur=[
            "10/11/2026 09:00:00",
            "31/02/2026 10:00:00",   # jour inexistant
            "2026-11-10 09:00:00",   # format ISO : non lu
            "10/11/2026 11:00:00",
            "10/11/2026 12:00:00",
            "10/11/2026 13:00:00",
        ],
        date_derniere_commande=[
            "05/11/2026",            # 5 novembre (jour/mois/année)
            "11/13/2026",            # mois 13 : écrit à l'américaine, non convertible en date
            "abc",
            pd.NA,                   # cellule vide du CSV : manquante, pas une anomalie
            "06/11/2026",
            "07/11/2026",
        ],
    )
    converties, anomalies = exiger_dataframe_inchange(convertir_dates, soumissions, "convertir_dates")

    assert pd.api.types.is_datetime64_any_dtype(converties["horodateur"]), "La colonne horodateur du DataFrame n'est pas convertie en datetime."
    assert pd.api.types.is_datetime64_any_dtype(converties["date_derniere_commande"]), (
        "La colonne date_derniere_commande du DataFrame n'est pas convertie en datetime."
    )
    assert converties.loc[0, "date_derniere_commande"] == pd.Timestamp(2026, 11, 5), (
        "La date 05/11/2026 du CSV doit être lue comme le 5 novembre (jour/mois/année)."
    )
    assert anomalies == {"horodateur": [1, 2], "date_derniere_commande": [1, 2]}, (
        f"Anomalies de dates du CSV inattendues : {anomalies}."
    )
    assert converties["horodateur"].isna().tolist() == [False, True, True, False, False, False], (
        "Les horodateurs du CSV non convertibles en date doivent devenir NaT dans le DataFrame."
    )
    assert pd.isna(converties.loc[3, "date_derniere_commande"]) and 3 not in anomalies["date_derniere_commande"], (
        "Une cellule vide du CSV doit rester manquante sans être signalée comme valeur non convertible en date."
    )

    # Toutes les dates convertibles : aucune anomalie.
    _, aucune = convertir_dates(dataframe_renomme())
    assert aucune == {}, f"Aucune anomalie attendue sur des dates convertibles du CSV : {aucune}."

    # Aucun horodateur convertible en date : refusé (non convertibles, vides, ou un mélange des deux).
    for horodateurs, description in (
        (["abc", "def", "ghi"], "horodateurs du CSV tous non convertibles en date"),
        ([pd.NA, pd.NA, pd.NA], "horodateurs du CSV tous vides"),
        (["abc", pd.NA, "31/02/2026 10:00:00"], "horodateurs du CSV non convertibles en date ou vides"),
    ):
        exiger_erreur(
            lambda: convertir_dates(dataframe_renomme(horodateur=horodateurs)), ValueError,
            "Aucun horodateur convertible en date", description,
        )

    # Un seul horodateur convertible en date suffit.
    convertir_dates(dataframe_renomme(horodateur=["abc", pd.NA, "10/11/2026 09:00:00"]))

    print("OK : dates du DataFrame (jour/mois/année, valeurs du CSV non convertibles en date, cellules vides du CSV, aucun horodateur convertible en date, DataFrame inchangé).")


# ----------------------------------------------------------------------------------------
# 4. BILAN DE LA COLLECTE
# ----------------------------------------------------------------------------------------

def verifier_taille():
    """Taille de la collecte : comparaison à la taille minimale et à la taille cible (bornes comprises)."""
    minimale = CONDITIONS_COLLECTE["taille_minimale_collecte"]
    cible = CONDITIONS_COLLECTE["taille_cible_collecte"]

    cas = [
        # nombre de soumissions, minimale atteinte, cible atteinte, manque minimale, manque cible
        (minimale - 1, False, False, 1, cible - minimale + 1),
        (minimale, True, False, 0, cible - minimale),
        (cible - 1, True, False, 0, 1),
        (cible, True, True, 0, 0),
        (cible + 1, True, True, 0, 0),
    ]

    for nombre, minimale_atteinte, cible_atteinte, manque_minimale, manque_cible in cas:
        bilan = exiger_dataframe_inchange(
            bilan_taille_collecte, pd.DataFrame(index=range(nombre)), "bilan_taille_collecte",
        )
        attendu = {
            "taille_collecte": nombre,
            "taille_minimale": minimale,
            "taille_cible": cible,
            "taille_minimale_atteinte": minimale_atteinte,
            "taille_cible_atteinte": cible_atteinte,
            "manque_pour_taille_minimale": manque_minimale,
            "manque_pour_taille_cible": manque_cible,
        }
        assert bilan == attendu, f"Bilan de taille pour {nombre} soumissions du DataFrame :\n  obtenu  {bilan}\n  attendu {attendu}"

    print("OK : taille de la collecte (taille minimale et taille cible, bornes comprises).")


def verifier_codes_et_ecarts():
    """Conversion des réponses du DataFrame en codes et concordance avec les choix du questionnaire diffusé."""
    avec = libelle("abonnement", "avec_abonnement")
    sans = libelle("abonnement", "sans_abonnement")

    soumissions = dataframe_renomme(
        nombre=6,
        abonnement=[
            avec,
            avec.replace("’", "'"),                 # apostrophe droite au lieu de l'apostrophe typographique
            avec.replace(" ", "\u00a0 "),           # espace insécable et espace doublée
            sans,
            "Peut-être",                            # réponse hors des choix du questionnaire
            pd.NA,                                  # cellule vide du CSV
        ],
    )

    codes = exiger_dataframe_inchange(
        lambda donnees: convertir_reponses_en_codes(donnees, "abonnement"), soumissions, "convertir_reponses_en_codes",
    )
    assert codes.index.equals(soumissions.index), "Les codes n'ont pas le même index que le DataFrame."
    assert codes.tolist()[:4] == ["avec_abonnement"] * 3 + ["sans_abonnement"], (
        f"Codes inattendus pour les réponses valides du DataFrame : {codes.tolist()[:4]}."
    )
    assert codes.isna().tolist() == [False, False, False, False, True, True], (
        "Une réponse hors des choix et une valeur manquante du DataFrame doivent devenir des valeurs manquantes."
    )

    # Aucun écart quand toutes les réponses sont des choix du questionnaire (même avec variantes typographiques).
    assert detecter_ecarts_choix_questionnaire(dataframe_renomme()) == {}, "Aucun écart attendu sur des réponses valides."
    sans_ecart = soumissions.iloc[[0, 1, 2, 3, 5]]
    assert detecter_ecarts_choix_questionnaire(sans_ecart) == {}, (
        "Les variantes typographiques ou les valeurs manquantes ne sont pas des écarts."
    )

    # Écarts comptés par réponse et par colonne ; les valeurs manquantes ne sont pas des écarts.
    avec_ecarts = soumissions.copy()
    avec_ecarts.loc[0, "abonnement"] = "Peut-être"
    avec_ecarts["statut_professionnel"] = ["Freelance", libelle("statut_professionnel", "emploi"), "Freelance", pd.NA, "Autre", "Freelance"]
    ecarts = exiger_dataframe_inchange(
        detecter_ecarts_choix_questionnaire, avec_ecarts, "detecter_ecarts_choix_questionnaire",
    )
    assert ecarts == {
        "abonnement": {"Peut-être": 2},
        "statut_professionnel": {"Freelance": 3, "Autre": 1},
    }, f"Écarts inattendus : {ecarts}."

    print("OK : conversion en codes et concordance avec le questionnaire diffusé (variantes tolérées, écarts comptés).")


def verifier_diversite():
    """Diversité : proportion minimale par groupe d'abonnement et de non-étudiants (bornes comprises)."""
    nombre = 100
    avec = libelle("abonnement", "avec_abonnement")
    sans = libelle("abonnement", "sans_abonnement")
    etudiant = libelle("statut_professionnel", "etudiant")
    emploi = libelle("statut_professionnel", "emploi")
    autre = libelle("statut_professionnel", "sans_emploi_autre")

    part_groupe = CONDITIONS_COLLECTE["part_minimale_par_groupe_abonnement"]
    part_non_etudiants = CONDITIONS_COLLECTE["part_minimale_non_etudiants"]
    effectif_groupe = round(part_groupe * nombre)
    effectif_non_etudiants = round(part_non_etudiants * nombre)

    def statuts(nombre_non_etudiants):
        """Statuts du DataFrame de test : des non-étudiants (en emploi ou sans emploi, retraités, autre), puis des étudiants."""
        return (
            [emploi] * (nombre_non_etudiants - 1) + [autre]
            + [etudiant] * (nombre - nombre_non_etudiants)
        )

    # Groupe « sans abonnement » exactement à la proportion minimale, puis un de moins.
    for effectif_sans, respectee_attendue in ((effectif_groupe, True), (effectif_groupe - 1, False)):
        soumissions = dataframe_renomme(
            nombre=nombre,
            abonnement=[sans] * effectif_sans + [avec] * (nombre - effectif_sans),
            statut_professionnel=statuts(effectif_non_etudiants),
        )
        bilan = exiger_dataframe_inchange(bilan_diversite, soumissions, "bilan_diversite")

        assert set(bilan["abonnement"]) == set(CODES_REPONSES["abonnement"].values()), (
            f"Groupes d'abonnement du bilan : {set(bilan['abonnement'])}."
        )
        groupe_sans = bilan["abonnement"]["sans_abonnement"]
        assert groupe_sans["nombre"] == effectif_sans and groupe_sans["condition_respectee"] == respectee_attendue, (
            f"Groupe sans abonnement ({effectif_sans}/{nombre}) : {groupe_sans}, condition respectée attendue : {respectee_attendue}."
        )
        assert groupe_sans["part_minimale"] == part_groupe, "La proportion minimale du bilan diffère de config.py."
        assert bilan["abonnement"]["avec_abonnement"]["condition_respectee"], (
            "Le groupe avec abonnement (majoritaire) devrait respecter la condition."
        )
        assert bilan["non_etudiants"]["nombre"] == effectif_non_etudiants, (
            f"Nombre de non-étudiants : {bilan['non_etudiants']['nombre']} au lieu de {effectif_non_etudiants}."
        )
        assert bilan["non_etudiants"]["condition_respectee"], "Non-étudiants exactement à la proportion minimale : condition respectée."

    # Un non-étudiant de moins : condition non respectée.
    soumissions = dataframe_renomme(
        nombre=nombre,
        statut_professionnel=statuts(effectif_non_etudiants - 1),
    )
    non_etudiants = bilan_diversite(soumissions)["non_etudiants"]
    assert non_etudiants["nombre"] == effectif_non_etudiants - 1 and not non_etudiants["condition_respectee"], (
        f"Non-étudiants juste sous la proportion minimale : {non_etudiants}."
    )

    # Statut hors des choix du questionnaire ou manquant : jamais compté comme non-étudiant.
    soumissions = dataframe_renomme(
        nombre=4,
        statut_professionnel=[etudiant, "Freelance", pd.NA, unicodedata.normalize("NFD", etudiant)],
    )
    assert bilan_diversite(soumissions)["non_etudiants"]["nombre"] == 0, (
        "Un statut hors des choix du questionnaire, manquant ou écrit avec une autre forme Unicode (étudiant) ne doit pas compter comme non-étudiant."
    )

    print("OK : diversité (proportion minimale par groupe d'abonnement et de non-étudiants, bornes comprises).")


def verifier_periode():
    """Période de collecte : première et dernière soumission du DataFrame, nombre de jours (premier et dernier jours inclus)."""
    def periode(horodateurs):
        soumissions = dataframe_renomme(nombre=len(horodateurs), horodateur=horodateurs)
        converties, _ = convertir_dates(soumissions)
        return exiger_dataframe_inchange(periode_collecte, converties, "periode_collecte")

    resultat = periode(["12/11/2026 08:00:00", "10/11/2026 09:00:00", "10/11/2026 18:30:00"])
    assert resultat == {
        "debut": pd.Timestamp(2026, 11, 10, 9, 0, 0),
        "fin": pd.Timestamp(2026, 11, 12, 8, 0, 0),
        "nb_jours": 3,
    }, f"Période inattendue : {resultat}."

    assert periode(["10/11/2026 09:00:00", "10/11/2026 18:30:00"])["nb_jours"] == 1, "Un seul jour de collecte : 1 jour."
    assert periode(["10/11/2026 23:59:00", "11/11/2026 00:01:00"])["nb_jours"] == 2, (
        "Deux soumissions du DataFrame à deux minutes d'écart, de part et d'autre de minuit : 2 jours."
    )

    # Les horodateurs non convertibles en date (NaT dans le DataFrame) ne comptent pas dans la période.
    resultat = periode(["10/11/2026 09:00:00", "abc", "11/11/2026 10:00:00"])
    assert resultat["nb_jours"] == 2, f"Un horodateur du CSV non convertible en date (NaT dans le DataFrame) fausse la période : {resultat}."

    print("OK : période de collecte (premier et dernier jours inclus, passage de minuit, horodateurs non convertibles en date ignorés).")


# ----------------------------------------------------------------------------------------
# 5. BILAN D'UN CSV (FACULTATIF)
# ----------------------------------------------------------------------------------------

def afficher_bilan_collecte(fichier):
    """Affiche le bilan de la collecte du CSV indiqué (calculé sur le DataFrame)."""
    brutes = charger_soumissions_brutes(fichier)
    brutes_initiales = brutes.copy(deep=True)

    print(f"\nFichier CSV : {fichier}")
    print(
        f"Soumissions lues dans le CSV : {brutes.shape[0]} | "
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

    soumissions_renommees = renommer_colonnes_dataframe(brutes)

    print("\nStructure du DataFrame :")
    print("  En-têtes du CSV vérifiés ; colonnes du DataFrame renommées.")
    print(
        "  Colonnes du DataFrame :",
        ", ".join(soumissions_renommees.columns[:4]),
        "...",
        soumissions_renommees.columns[-1]
    )

    converties, anomalies = convertir_dates(soumissions_renommees)

    print(
        "  Valeurs du CSV non convertibles en date (index du DataFrame ; ligne du CSV = index + 2) :",
        anomalies if anomalies else "aucune"
    )

    print("\nBilan de la collecte (calculé sur le DataFrame) :")

    bilan_taille = bilan_taille_collecte(soumissions_renommees)

    print(
        f"  Taille de la collecte : {bilan_taille['taille_collecte']} soumissions (lignes du DataFrame) | "
        f"Taille minimale définie : {bilan_taille['taille_minimale']} "
        f"({'atteinte' if bilan_taille['taille_minimale_atteinte'] else 'non atteinte'}) | "
        f"Taille cible souhaitée : {bilan_taille['taille_cible']} "
        f"({'atteinte' if bilan_taille['taille_cible_atteinte'] else 'non atteinte'})"
    )
    print(
        f"  Soumissions manquantes pour atteindre la taille cible souhaitée : "
        f"{bilan_taille['manque_pour_taille_cible']}"
    )

    periode = periode_collecte(converties)

    print(
        f"  Période de collecte : du {periode['debut']:%d/%m/%Y} "
        f"au {periode['fin']:%d/%m/%Y} "
        f"({periode['nb_jours']} jours)"
    )

    ecarts_choix = detecter_ecarts_choix_questionnaire(soumissions_renommees)

    print(
        "  Comparaison du DataFrame au questionnaire diffusé :",
        ecarts_choix if ecarts_choix else "aucune discordance"
    )

    diversite = bilan_diversite(soumissions_renommees)

    print("  Répartition par abonnement :")

    for code, valeurs in diversite["abonnement"].items():
        print(
            f"    {code} : {valeurs['nombre']} soumissions "
            f"({valeurs['part']:.0%}) | "
            f"Proportion minimale attendue : {valeurs['part_minimale']:.0%} "
            f"({'condition respectée' if valeurs['condition_respectee'] else 'condition non respectée'})"
        )

    non_etudiants = diversite["non_etudiants"]

    print(
        f"  Non-étudiants : {non_etudiants['nombre']} soumissions "
        f"({non_etudiants['part']:.0%}) | "
        f"Proportion minimale attendue : {non_etudiants['part_minimale']:.0%} "
        f"({'condition respectée' if non_etudiants['condition_respectee'] else 'condition non respectée'})"
    )

    print(
        "\nDataFrame brut inchangé en mémoire :",
        brutes.equals(brutes_initiales)
    )


def verifier_ecriture_nombres():
    """Contrôle l'écriture des nombres avec la virgule décimale."""
    assert formater_decimal(3.5, 2) == "3,50", "Deux décimales demandées."
    assert formater_decimal(-0.001, 2) == "0,00", "Un zéro s'écrit sans signe."
    assert formater_pourcentage(0.73) == "73,0 %", "Une décimale par défaut."
    assert formater_pourcentage(0.73, 0) == "73 %", "Sans décimale."
    assert formater_nombre(4.0) == "4" and formater_nombre(3.5) == "3,5", "Pas de zéro inutile."
    assert formater_nombre(float("nan")) == "—", "Une valeur manquante s'écrit « — »."

    print("OK : écriture des nombres (virgule décimale, pourcentage, valeur manquante).")


# ----------------------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------------------

def verifier_collecte():
    """Lance tous les contrôles de collecte.py."""
    with tempfile.TemporaryDirectory() as dossier_temporaire:
        dossier = Path(dossier_temporaire)
        verifier_chargement(dossier)
        verifier_en_tetes(dossier)

    verifier_dates()
    verifier_taille()
    verifier_codes_et_ecarts()
    verifier_diversite()
    verifier_periode()
    verifier_ecriture_nombres()


if __name__ == "__main__":
    verifier_collecte()

    if len(sys.argv) > 1:
        afficher_bilan_collecte(sys.argv[1])

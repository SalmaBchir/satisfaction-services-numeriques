"""
test_app.py : vérifie l'application de prédiction (application/app.py) et son module de saisie (sources/saisie.py).

Les contrôles utilisent le modèle et la référence construits à partir des 100 observations de test_preparation_ml, enregistrés dans un
dossier temporaire : ils fonctionnent partout et ne lisent ni le CSV réel ni le texte des commentaires. Un dernier contrôle lance
l'application sur les fichiers réels du dossier modeles/ ; il est ignoré s'ils sont absents.
L'interface est testée avec le test intégré de Streamlit (AppTest), qui exécute application/app.py sans navigateur.
"""

import ast
import socket
import sys
import tempfile
from importlib import metadata
from contextlib import contextmanager
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))
sys.path.insert(0, str(RACINE / "application"))

import sources.config as config  # noqa: E402
from sources.collecte import formater_decimal, formater_pourcentage  # noqa: E402
from sources.config import (  # noqa: E402
    CODES_REPONSES,
    COLONNE_A_NOTE_ASSISTANCE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    FICHIER_MODELE_NOTE,
    FICHIER_REFERENCE_EXPLICATION,
    MOIS_COHERENCE_COMMANDE,
    PLAGES_VALIDES,
)
from sources.explicabilite import calculer_contributions, nom_variable  # noqa: E402
from sources.modelisation import charger_modele  # noqa: E402
from sources.saisie import (  # noqa: E402
    CLE_CONTACT_SERVICE_CLIENT,
    CLE_DATE_DERNIERE_COMMANDE,
    COLONNE_NOTE_ASSISTANCE,
    PAQUETS_A_VERSION_COMPATIBLE,
    VARIABLES_NOMBRES,
    calculer_recence,
    choisir_observation_initiale,
    construire_observation,
    date_limite_12_mois,
    intitule_question,
    lire_dictionnaire,
    saisie_depuis_observation,
    texte_valeur,
    variables_de_la_grille,
    verifier_ressources,
    verifier_saisie,
    verifier_versions,
)
from test_collecte import exiger_erreur  # noqa: E402
from test_explicabilite import modele_et_donnees  # noqa: E402

AUJOURDHUI = date(2026, 12, 7)
MAE_DU_MODELE_DE_TEST = 0.4321  # valeur sans rapport avec la MAE réelle : elle prouve que l'application la lit dans le fichier du modèle
FICHIER_APPLICATION = RACINE / "application" / "app.py"
FICHIER_LANCEUR = RACINE / "application" / "lancer_app.bat"
FICHIER_LANCEUR_PYTHON = RACINE / "application" / "lancer_app.py"


def saisie_valide():
    """Une saisie correcte : premières réponses du questionnaire, 5 commandes dont 1 problème, dernière commande il y a 20 jours."""
    saisie = {variable: 4 for variable in ["aisance_numerique", *variables_de_la_grille()]}
    saisie.update({variable: list(reponses)[0] for variable, reponses in CODES_REPONSES.items()})
    saisie.update(
        {
            "age": 30,
            "nombre_commandes_12_mois": 5,
            "nombre_problemes_12_mois": 1,
            "duree_session_minutes": 10,
            CLE_DATE_DERNIERE_COMMANDE: AUJOURDHUI - timedelta(days=20),
            CLE_CONTACT_SERVICE_CLIENT: False,
            COLONNE_NOTE_ASSISTANCE: None,
        }
    )
    return saisie


def modifiee(**changements):
    """La saisie correcte, avec les changements demandés."""
    return {**saisie_valide(), **changements}


@lru_cache(maxsize=1)
def ressources_de_test():
    """Modèle (LogisticAT, scénario B, encodage ordinal) et référence construits sur les 100 observations de test."""
    modele, variables, apprentissage, _ = modele_et_donnees()
    return modele, list(variables), apprentissage[list(variables)].reset_index(drop=True)


def contient(messages, fragment):
    return any(fragment in message for message in messages)


# ----------------------------------------------------------------------------------------
# 1. CONTRÔLES DU DICTIONNAIRE
# ----------------------------------------------------------------------------------------

def test_controles_du_dictionnaire():
    """La saisie reproduit les contrôles du dictionnaire : plages, échelles, choix, problèmes, dates et service client."""
    assert verifier_saisie(saisie_valide(), AUJOURDHUI) == [], verifier_saisie(saisie_valide(), AUJOURDHUI)

    # Plages du questionnaire (age 18-99, commandes 0-300, durée 1-600, problèmes 0-300), bornes comprises.
    for variable, (minimum, maximum) in PLAGES_VALIDES.items():
        for refusee in (minimum - 1, maximum + 1):
            erreurs = verifier_saisie(modifiee(**{variable: refusee}), AUJOURDHUI)
            assert contient(erreurs, f"entre {minimum} et {maximum}"), f"{variable} = {refusee} doit être refusé : {erreurs}"
        for acceptee in (minimum, maximum):
            erreurs = verifier_saisie(modifiee(**{variable: acceptee, "nombre_commandes_12_mois": 300, "nombre_problemes_12_mois": 0}), AUJOURDHUI)
            assert not contient(erreurs, f"entre {minimum} et {maximum}"), f"{variable} = {acceptee} doit être accepté : {erreurs}"
    assert contient(verifier_saisie(modifiee(age=30.5), AUJOURDHUI), "entier"), "Un âge décimal est refusé."

    # Échelles de 1 à 5 et choix du questionnaire.
    for variable in ["aisance_numerique", *variables_de_la_grille()]:
        for refusee in (0, 6):
            assert contient(verifier_saisie(modifiee(**{variable: refusee}), AUJOURDHUI), "de 1 à 5"), f"{variable} = {refusee}"
    assert contient(verifier_saisie(modifiee(zone_residence="Dans un village"), AUJOURDHUI), "réponses proposées"), "Réponse inconnue."

    # Nombre de problèmes : au plus le nombre de commandes.
    assert contient(
        verifier_saisie(modifiee(nombre_commandes_12_mois=3, nombre_problemes_12_mois=4), AUJOURDHUI), "ne peut pas dépasser"
    ), "4 problèmes pour 3 commandes."
    assert verifier_saisie(modifiee(nombre_commandes_12_mois=3, nombre_problemes_12_mois=3), AUJOURDHUI) == [], "3 problèmes pour 3 commandes."

    # Date de la dernière commande : jamais dans le futur ; cohérente avec le nombre de commandes (limite : il y a 12 mois).
    limite = date_limite_12_mois(AUJOURDHUI)
    assert limite == date(2025, 12, 7) and MOIS_COHERENCE_COMMANDE == 12, f"Limite de 12 mois : {limite}."
    assert contient(verifier_saisie(modifiee(**{CLE_DATE_DERNIERE_COMMANDE: AUJOURDHUI + timedelta(days=1)}), AUJOURDHUI), "futur"), "Date future."
    assert verifier_saisie(modifiee(**{CLE_DATE_DERNIERE_COMMANDE: AUJOURDHUI}), AUJOURDHUI) == [], "Dernière commande aujourd'hui."
    assert contient(verifier_saisie(modifiee(**{CLE_DATE_DERNIERE_COMMANDE: None}), AUJOURDHUI), "une date est attendue"), "Date absente."

    avec_commandes = {"nombre_commandes_12_mois": 4, "nombre_problemes_12_mois": 0}
    sans_commande = {"nombre_commandes_12_mois": 0, "nombre_problemes_12_mois": 0}
    veille = limite - timedelta(days=1)
    assert verifier_saisie(modifiee(**avec_commandes, **{CLE_DATE_DERNIERE_COMMANDE: limite}), AUJOURDHUI) == [], "Commandes, date à la limite."
    assert contient(
        verifier_saisie(modifiee(**avec_commandes, **{CLE_DATE_DERNIERE_COMMANDE: veille}), AUJOURDHUI), "ne peut pas dater d'avant"
    ), "Commandes, dernière commande il y a plus de 12 mois."
    assert verifier_saisie(modifiee(**sans_commande, **{CLE_DATE_DERNIERE_COMMANDE: veille}), AUJOURDHUI) == [], "Aucune commande, date ancienne."
    assert contient(
        verifier_saisie(modifiee(**sans_commande, **{CLE_DATE_DERNIERE_COMMANDE: limite}), AUJOURDHUI), "Sans commande"
    ), "Aucune commande, dernière commande à la limite."
    assert contient(
        verifier_saisie(modifiee(**sans_commande, **{CLE_DATE_DERNIERE_COMMANDE: AUJOURDHUI - timedelta(days=30)}), AUJOURDHUI), "Sans commande"
    ), "Aucune commande, dernière commande récente."

    # Service client : note obligatoire quand la case est cochée ; sans la case cochée, la note éventuelle est ignorée.
    assert contient(verifier_saisie(modifiee(**{CLE_CONTACT_SERVICE_CLIENT: True}), AUJOURDHUI), "Service client"), "Case cochée sans note."
    assert verifier_saisie(modifiee(**{CLE_CONTACT_SERVICE_CLIENT: True, COLONNE_NOTE_ASSISTANCE: 3}), AUJOURDHUI) == [], "Case cochée, note 3."
    assert contient(
        verifier_saisie(modifiee(**{CLE_CONTACT_SERVICE_CLIENT: True, COLONNE_NOTE_ASSISTANCE: 6}), AUJOURDHUI), "Service client"
    ), "Case cochée, note 6."
    assert verifier_saisie(modifiee(**{COLONNE_NOTE_ASSISTANCE: 3}), AUJOURDHUI) == [], "Note sans case cochée : ignorée."

    # Les intitulés viennent du dictionnaire : les 9 aspects de la grille, notés de 1 à 5.
    assert len(variables_de_la_grille()) == 9, variables_de_la_grille()
    assert intitule_question("age") == lire_dictionnaire().loc["age", "question"], "Intitulé d'une question."
    assert intitule_question("qualite_service").startswith("Qualité du service rendu"), "Intitulé d'un aspect de la grille."

    print("OK : contrôles du dictionnaire (plages avec bornes, échelles, choix, problèmes, date future, règle des 12 mois, service client).")


# ----------------------------------------------------------------------------------------
# 2. OBSERVATION TRANSMISE AU MODÈLE
# ----------------------------------------------------------------------------------------

def test_observation():
    """L'observation a les variables du modèle dans son ordre, les deux variables déduites sont justes et les valeurs de référence se retrouvent."""
    _, variables, reference = ressources_de_test()

    # Les variables du modèle sont exactement celles que le formulaire sait renseigner.
    attendues = {*VARIABLES_NOMBRES, *variables_de_la_grille(), *CODES_REPONSES, COLONNE_RECENCE_DERNIERE_COMMANDE, COLONNE_A_NOTE_ASSISTANCE, COLONNE_NOTE_ASSISTANCE}
    assert set(variables) == attendues, f"Variables du modèle et du formulaire : écart {set(variables) ^ attendues}."

    # Sans contact avec le service client : présence 0, note absente. Avec contact et note 3 : présence 1, note 3.
    sans_contact = construire_observation(saisie_valide(), AUJOURDHUI, variables)
    assert list(sans_contact.columns) == variables and len(sans_contact) == 1, "Colonnes dans l'ordre du modèle, une ligne."
    assert sans_contact.loc[0, COLONNE_A_NOTE_ASSISTANCE] == 0 and pd.isna(sans_contact.loc[0, COLONNE_NOTE_ASSISTANCE]), "Pas de contact."
    avec_contact = construire_observation(modifiee(**{CLE_CONTACT_SERVICE_CLIENT: True, COLONNE_NOTE_ASSISTANCE: 3}), AUJOURDHUI, variables)
    assert avec_contact.loc[0, COLONNE_A_NOTE_ASSISTANCE] == 1 and avec_contact.loc[0, COLONNE_NOTE_ASSISTANCE] == 3, "Contact, note 3."
    ignoree = construire_observation(modifiee(**{COLONNE_NOTE_ASSISTANCE: 3}), AUJOURDHUI, variables)
    pd.testing.assert_frame_equal(ignoree, sans_contact, check_exact=True)

    # Récence : date du jour moins date de la dernière commande, en jours.
    assert calculer_recence(date(2026, 11, 21), AUJOURDHUI) == 16, "Du 21/11/2026 au 07/12/2026 : 16 jours."
    assert sans_contact.loc[0, COLONNE_RECENCE_DERNIERE_COMMANDE] == 20, "Dernière commande il y a 20 jours."

    # Types et codes : réponses du questionnaire remplacées par les codes de config.py, nombres en décimaux, comme dans la référence.
    for variable, reponses in CODES_REPONSES.items():
        assert sans_contact.loc[0, variable] == list(reponses.values())[0], f"Code de {variable}."
    for variable in [*VARIABLES_NOMBRES, *variables_de_la_grille(), COLONNE_RECENCE_DERNIERE_COMMANDE]:
        assert sans_contact[variable].dtype == reference[variable].dtype == np.float64, f"Type de {variable}."
    assert sans_contact[COLONNE_A_NOTE_ASSISTANCE].dtype == reference[COLONNE_A_NOTE_ASSISTANCE].dtype, "Type de la présence d'une note."

    # Aller-retour : la saisie retrouvée à partir d'une observation de référence redonne la même observation (récence comprise).
    complets = reference.dropna(subset=["nombre_commandes_12_mois", "nombre_problemes_12_mois", COLONNE_RECENCE_DERNIERE_COMMANDE])
    for indice, ligne in complets.iterrows():
        reconstruite = construire_observation(saisie_depuis_observation(ligne, AUJOURDHUI), AUJOURDHUI, variables)
        pd.testing.assert_frame_equal(reconstruite, complets.loc[[indice]].reset_index(drop=True), check_exact=True)

    exiger_erreur(
        lambda: construire_observation(saisie_valide(), AUJOURDHUI, [*variables, "variable_inconnue"]),
        ValueError,
        "absentes de la saisie",
        "Variable du modèle sans réponse",
    )
    print(f"OK : observation transmise au modèle (variables et ordre, récence, service client, types, aller-retour sur {len(complets)} observations).")


# ----------------------------------------------------------------------------------------
# 3. VALEURS INITIALES DU FORMULAIRE
# ----------------------------------------------------------------------------------------

def test_valeurs_initiales():
    """Le formulaire part d'une observation réelle proche du profil médian, complète et correcte ; le choix est stable."""
    _, variables, reference = ressources_de_test()
    obs = choisir_observation_initiale(variables, reference, AUJOURDHUI)
    assert any(obs.equals(reference.iloc[position]) for position in range(len(reference))), "Une observation réelle de la référence."
    assert verifier_saisie(saisie_depuis_observation(obs, AUJOURDHUI), AUJOURDHUI) == [], "Saisie initiale correcte."
    assert choisir_observation_initiale(variables, reference, AUJOURDHUI).equals(obs), "Choix déterministe."

    # Profil central connu : cinq observations identiques et deux observations extrêmes (minimum et maximum de chaque nombre).
    centrale = construire_observation(saisie_depuis_observation(obs, AUJOURDHUI), AUJOURDHUI, variables)
    bas, haut = centrale.copy(), centrale.copy()
    for variable in [*VARIABLES_NOMBRES, *variables_de_la_grille()]:
        minimum, maximum = PLAGES_VALIDES.get(variable, (1, 5))
        bas[variable], haut[variable] = float(minimum), float(maximum)
    bas["nombre_problemes_12_mois"] = haut["nombre_problemes_12_mois"] = 0.0
    petite = pd.concat([bas, haut, *[centrale] * 5], ignore_index=True)
    assert choisir_observation_initiale(variables, petite, AUJOURDHUI).equals(petite.iloc[2]), "Le profil central est choisi."

    # Une observation incorrecte (plus de problèmes que de commandes) ou incomplète n'est jamais choisie, même si elle est la plus centrale.
    incorrecte = petite.copy()
    incorrecte.loc[2:4, "nombre_problemes_12_mois"] = 99.0
    incorrecte.loc[5, COLONNE_RECENCE_DERNIERE_COMMANDE] = np.nan
    choisie = choisir_observation_initiale(variables, incorrecte, AUJOURDHUI)
    assert choisie["nombre_problemes_12_mois"] <= choisie["nombre_commandes_12_mois"], "Observation correcte seulement."
    assert not pd.isna(choisie[COLONNE_RECENCE_DERNIERE_COMMANDE]), "Observation complète seulement."
    exiger_erreur(
        lambda: choisir_observation_initiale(variables, incorrecte.iloc[2:5], AUJOURDHUI), ValueError, "Aucune observation", "Aucune observation correcte"
    )

    print("OK : valeurs initiales (observation réelle, correcte et complète, la plus proche du profil central, choix stable).")


# ----------------------------------------------------------------------------------------
# 4. CONTRÔLES AU DÉMARRAGE
# ----------------------------------------------------------------------------------------

def enregistrement_de_test(modifier=None):
    """Dictionnaire du modèle enregistré et dictionnaire de la référence, comme les fichiers de modeles/ (modifiables avant les contrôles)."""
    modele, variables, reference = ressources_de_test()
    modele_enregistre = {
        "nom_modele": "LogisticAT",
        "variables": list(variables),
        "modele": modele,
        "metriques_test": {"mae": MAE_DU_MODELE_DE_TEST},
        "versions": {paquet: metadata.version(paquet) for paquet in PAQUETS_A_VERSION_COMPATIBLE},
    }
    reference_enregistree = {"variables": list(variables), "reference": reference}
    if modifier:
        modifier(modele_enregistre, reference_enregistree)
    return modele_enregistre, reference_enregistree


def test_ressources_au_demarrage():
    """Le modèle et la référence vont ensemble (mêmes variables, même ordre) ; les versions des bibliothèques sont comparées."""
    verifier_ressources(*enregistrement_de_test())

    def autre_ordre(modele_enregistre, reference_enregistree):
        reference_enregistree["variables"] = list(reversed(reference_enregistree["variables"]))

    def colonnes_melangees(modele_enregistre, reference_enregistree):
        reference_enregistree["reference"] = reference_enregistree["reference"][list(reversed(modele_enregistre["variables"]))]

    def variable_manquante(modele_enregistre, reference_enregistree):
        reference_enregistree["variables"] = reference_enregistree["variables"][:-1]

    def notes_inattendues(modele_enregistre, reference_enregistree):
        modele_enregistre["modele"] = type("Faux", (), {"classes_": np.array([0, 1, 2])})()

    def sans_mae(modele_enregistre, reference_enregistree):
        modele_enregistre["metriques_test"] = {}

    exiger_erreur(lambda: verifier_ressources(*enregistrement_de_test(autre_ordre)), ValueError, "même ordre", "Variables dans un autre ordre")
    exiger_erreur(lambda: verifier_ressources(*enregistrement_de_test(variable_manquante)), ValueError, "même ordre", "Variable manquante")
    exiger_erreur(lambda: verifier_ressources(*enregistrement_de_test(colonnes_melangees)), ValueError, "ordre des variables", "Colonnes mélangées")
    exiger_erreur(lambda: verifier_ressources(*enregistrement_de_test(notes_inattendues)), ValueError, "notes", "Notes prédites inattendues")
    exiger_erreur(lambda: verifier_ressources(*enregistrement_de_test(sans_mae)), ValueError, "MAE", "MAE absente")

    # Versions : seuls le numéro principal et le numéro secondaire comptent ; Python n'est pas comparé.
    installees = {"scikit-learn": "1.9.1", "mord": "0.7", "pandas": "3.0.5", "numpy": "2.5.3"}
    assert verifier_versions({**installees, "pandas": "3.0.9", "python": "3.11.0"}, installees) == [], "Même version secondaire."
    messages = verifier_versions({**installees, "scikit-learn": "1.8.0"}, installees)
    assert len(messages) == 1 and "scikit-learn 1.9.1" in messages[0] and "1.8.0" in messages[0], messages
    assert verifier_versions({"mord": "0.7"}, installees) == [], "Un paquet absent du fichier n'est pas comparé."
    assert verifier_versions(dict(enregistrement_de_test()[0]["versions"])) == [], "Versions installées comparées à elles-mêmes."

    print("OK : contrôles au démarrage (variables et ordre du modèle et de la référence, notes 1 à 5, MAE présente, versions).")


# ----------------------------------------------------------------------------------------
# 5. AFFICHAGE D'UNE VALEUR
# ----------------------------------------------------------------------------------------

def test_texte_valeur():
    """Les valeurs affichées sont lisibles : unités, oui/non, valeur manquante, modalités sans tiret bas."""
    assert texte_valeur("age", 46.0) == "46" and texte_valeur("qualite_service", 4.0) == "4"
    assert texte_valeur(COLONNE_RECENCE_DERNIERE_COMMANDE, 21.0) == "21 jours"
    assert texte_valeur(COLONNE_RECENCE_DERNIERE_COMMANDE, 1.0) == "1 jour" and texte_valeur(COLONNE_RECENCE_DERNIERE_COMMANDE, 0.0) == "0 jour"
    assert texte_valeur("duree_session_minutes", 10.0) == "10 min"
    assert texte_valeur(COLONNE_A_NOTE_ASSISTANCE, 1) == "oui" and texte_valeur(COLONNE_A_NOTE_ASSISTANCE, 0) == "non"
    assert texte_valeur(COLONNE_NOTE_ASSISTANCE, np.nan) == "non renseignée"
    assert texte_valeur("zone_residence", "grande_ville") == "grande ville"
    print("OK : affichage des valeurs (unités, oui/non, valeur manquante, modalités).")


# ----------------------------------------------------------------------------------------
# 6. APPLICATION
# ----------------------------------------------------------------------------------------

@contextmanager
def fichiers_de_test(modifier=None, modele_present=True):
    """Enregistre le modèle et la référence de test dans un dossier temporaire et y dirige l'application, le temps du bloc."""
    avant = (config.FICHIER_MODELE_NOTE, config.FICHIER_REFERENCE_EXPLICATION)
    modele_enregistre, reference_enregistree = enregistrement_de_test(modifier)
    with tempfile.TemporaryDirectory() as dossier:
        fichier_modele = Path(dossier) / "modele.joblib"
        fichier_reference = Path(dossier) / "reference.joblib"
        if modele_present:
            joblib.dump(modele_enregistre, fichier_modele)
        joblib.dump(reference_enregistree, fichier_reference)
        config.FICHIER_MODELE_NOTE, config.FICHIER_REFERENCE_EXPLICATION = fichier_modele, fichier_reference
        st.cache_resource.clear()
        try:
            yield modele_enregistre, reference_enregistree
        finally:
            config.FICHIER_MODELE_NOTE, config.FICHIER_REFERENCE_EXPLICATION = avant
            st.cache_resource.clear()


def lancer_application():
    """Démarre l'application (sans clic) et vérifie qu'elle ne lève aucune exception."""
    application = AppTest.from_file(str(FICHIER_APPLICATION), default_timeout=180).run()
    assert not application.exception, [exception.value for exception in application.exception]
    return application


def cles_des_widgets(application):
    """Clés des widgets du formulaire, dans l'ordre où l'application les affiche (la question sur le service client en dernier)."""
    cles = []

    def parcourir(bloc):
        for element in bloc:
            if hasattr(element, "key"):  # un widget ou un texte : élément final
                if element.key:
                    cles.append(element.key)
            elif getattr(element, "children", None):  # un bloc (colonne, conteneur) : on descend
                parcourir(element)

    parcourir(application.main)
    return cles


def nombre_du_texte(texte):
    """Lit un nombre écrit à la française (« +0,123 », « −0,05 », « 4,17 sur 5 »)."""
    return float(texte.replace("−", "-").replace(",", ".").replace("+", "").split()[0])


def textes_affiches(application):
    """Rassemble tous les textes que l'application affiche (titres, paragraphes, légendes, messages, résultat, tableau)."""
    textes = []
    for liste in (
        application.title, application.header, application.subheader, application.markdown, application.caption, application.info,
        application.warning, application.error, application.success,
    ):
        textes.extend(element.value for element in liste)
    for metrique in application.metric:
        textes.extend([metrique.label, metrique.value])
    for tableau in application.dataframe:
        textes.extend(tableau.value.columns)
    return textes


def valeurs_attendues(modele_enregistre, reference, saisie):
    """Ce que l'application doit afficher pour une saisie : calcul direct avec les fonctions des modules (même graine)."""
    variables = modele_enregistre["variables"]
    observation = construire_observation(saisie, date.today(), variables)
    contributions, valeur_reference = calculer_contributions(modele_enregistre["modele"], variables, reference, observation)
    return {
        "observation": observation.iloc[0],
        "classe": int(modele_enregistre["modele"].predict(observation)[0]),
        "contributions": contributions.iloc[0],
        "reference": valeur_reference,
        "probabilites": modele_enregistre["modele"].predict_proba(observation)[0],
    }


def saisie_initiale(modele_enregistre, reference):
    """Saisie dont part le formulaire : celle de l'observation initiale, à la date du jour."""
    return saisie_depuis_observation(
        choisir_observation_initiale(modele_enregistre["variables"], reference, date.today()), date.today()
    )


def verifier_resultat(application, modele_enregistre, reference, saisie):
    """Compare ce qu'affiche l'application après le clic à ce que donnent directement les modules."""
    assert not application.exception, [exception.value for exception in application.exception]
    assert not application.error, [erreur.value for erreur in application.error]
    attendu = valeurs_attendues(modele_enregistre, reference, saisie)

    assert np.isclose(attendu["probabilites"].sum(), 1), "Les probabilités des cinq notes font 1."
    # Un seul résultat : la note prédite par le modèle (celle de predict), présentée sans autre note.
    assert len(application.metric) == 1, "Un seul résultat : la note de satisfaction globale prédite."
    assert application.metric[0].label == "Note de satisfaction globale prédite", application.metric[0].label
    assert application.metric[0].value == f"{attendu['classe']} sur 5", application.metric[0].value
    assert 1 <= attendu["classe"] <= 5, "Note entre 1 et 5."
    assert abs(attendu["classe"] - round(attendu["classe"])) == 0, "Note entière."
    textes = textes_affiches(application)
    assert not contient(textes, "attendue") and not contient(textes, "pondérée"), "Aucune « note attendue » n'est affichée."
    nb_variables = len(modele_enregistre["variables"])
    assert contient(textes, f"Les six principales contributions parmi les {nb_variables} variables utilisées par le modèle"), "Titre des contributions."

    # La règle de prédiction est expliquée par le cumul des probabilités ; la phrase propre à la saisie n'apparaît que si la note prédite
    # n'est pas celle qui a la probabilité individuelle la plus élevée.
    legendes = [legende.value for legende in application.caption]
    assert contient(legendes, "Prédite par le modèle LogisticAT (régression logistique ordinale)"), legendes
    assert contient(legendes, "le modèle additionne les probabilités en partant de la note 1"), "Règle de prédiction expliquée."
    assert contient(legendes, "la première note pour laquelle leur somme atteint au moins 50 %."), "Seuil de 50 % expliqué."
    assert contient(legendes, "Cette note correspond à la médiane de la distribution des probabilités."), "Terme « médiane » rattaché à la règle."
    assert contient(legendes, "C'est cette règle qui est utilisée pour calculer l'erreur absolue moyenne du modèle."), "Lien avec la MAE."
    plus_probable = int(attendu["probabilites"].argmax()) + 1
    assert contient(legendes, "a la probabilité individuelle la plus élevée") == (plus_probable != attendu["classe"]), "Note la plus probable signalée si elle diffère."
    if plus_probable != attendu["classe"]:
        cumulee = formater_pourcentage(attendu["probabilites"][: attendu["classe"]].sum())
        individuelle = formater_pourcentage(attendu["probabilites"].max())
        assert contient(legendes, f"La note {plus_probable} a la probabilité individuelle la plus élevée ({individuelle})"), "Note la plus probable."
        assert contient(legendes, f"les probabilités des notes 1 à {attendu['classe']} totalisent {cumulee}"), "Probabilité cumulée de la note prédite."
        assert contient(legendes, f"Le modèle retient donc la note {attendu['classe']}."), "Conclusion."

    # Tableau des variables : valeurs transmises au modèle et contributions ; valeur de référence + somme des contributions = note prédite.
    tableau = application.dataframe[0].value.set_index("Variable")
    assert len(tableau) == len(modele_enregistre["variables"]), "Une ligne par variable du modèle."
    for variable in modele_enregistre["variables"]:
        ligne = tableau.loc[nom_variable(variable)]
        assert ligne["Valeur transmise au modèle"] == texte_valeur(variable, attendu["observation"][variable]), variable
        assert abs(nombre_du_texte(ligne["Contribution à la note prédite"]) - attendu["contributions"][variable]) <= 0.0005 + 1e-9, variable
    somme = sum(nombre_du_texte(texte) for texte in tableau["Contribution à la note prédite"])
    assert abs(attendu["reference"] + somme - attendu["classe"]) <= 0.02, "Référence + contributions = note prédite affichée."
    assert abs(attendu["reference"] + attendu["contributions"].sum() - attendu["classe"]) <= 1e-6, "Additivité exacte."
    return attendu, tableau


@contextmanager
def figures_capturees():
    """Récupère les figures que l'application envoie à st.pyplot (la liste se remplit pendant le bloc), pour en lire les valeurs tracées."""
    figures = []
    original = st.pyplot
    st.pyplot = lambda figure, *arguments, **options: figures.append(figure)
    try:
        yield figures
    finally:
        st.pyplot = original


def verifier_graphiques(figures, attendu, nb_facteurs=6):
    """Les valeurs tracées sont celles du modèle : barres, probabilités cumulées, seuil de 50 %, note prédite, six contributions."""
    assert len(figures) == 2, f"Deux graphiques : la distribution des probabilités et les contributions ({len(figures)})."
    distribution, contributions = figures
    probabilites, classe = attendu["probabilites"], attendu["classe"]
    ax = distribution.axes[0]
    assert ax.get_title(loc="left") == "Distribution des probabilités et note prédite", ax.get_title(loc="left")

    # Barres : une probabilité par note ; la barre de la note prédite est la seule d'une autre couleur.
    barres = ax.patches
    np.testing.assert_allclose([barre.get_height() for barre in barres], probabilites, atol=1e-12)
    couleurs = [barre.get_facecolor() for barre in barres]
    autres = {couleur for position, couleur in enumerate(couleurs) if position != classe - 1}
    assert len(autres) == 1 and couleurs[classe - 1] not in autres, "Seule la barre de la note prédite a une autre couleur."

    # Courbe cumulée, seuil de 50 % et repère de la note prédite.
    cumulees = probabilites.cumsum()
    courbes = [ligne for ligne in ax.lines if len(ligne.get_xdata()) == len(probabilites)]
    assert len(courbes) == 1, "Une courbe de probabilités cumulées."
    np.testing.assert_allclose(courbes[0].get_ydata(), cumulees, atol=1e-12)
    assert np.isclose(cumulees[-1], 1), "La probabilité cumulée finit à 100 %."
    seuils = [ligne for ligne in ax.lines if len(ligne.get_xdata()) == 2 and list(ligne.get_ydata()) == [0.5, 0.5]]
    assert len(seuils) == 1 and seuils[0].get_linestyle() == "--", "Seuil de 50 % en pointillés."
    reperes = [ligne for ligne in ax.lines if len(ligne.get_xdata()) == 1]
    assert len(reperes) == 1 and reperes[0].get_xdata()[0] == classe - 1, "Repère sur la note prédite."
    assert np.isclose(reperes[0].get_ydata()[0], cumulees[classe - 1]), "Le repère est sur la courbe cumulée."
    assert cumulees[classe - 1] >= 0.5 and (cumulees[: classe - 1] < 0.5).all(), "La note prédite est la première dont la probabilité cumulée atteint 50 %."
    assert len(distribution.legends) == 1 and len(distribution.legends[0].get_texts()) == 4, "Légende : barres, note prédite, courbe, seuil."

    # Six contributions principales (en valeur absolue, par ordre décroissant), puis les autres variables réunies.
    ax = contributions.axes[0]
    valeurs = attendu["contributions"]
    principales = valeurs.reindex(valeurs.abs().sort_values(ascending=False, kind="stable").index)[:nb_facteurs]
    largeurs = [barre.get_width() for barre in ax.patches]
    assert len(largeurs) == nb_facteurs + 1, f"{nb_facteurs} variables et « Autres variables » : {len(largeurs)} barres."
    np.testing.assert_allclose(largeurs[:nb_facteurs], principales.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(largeurs[-1], valeurs.drop(principales.index).sum(), atol=1e-12)
    np.testing.assert_allclose(sum(largeurs), valeurs.sum(), atol=1e-12)
    etiquettes = [texte.get_text() for texte in ax.get_yticklabels()]
    assert etiquettes[0].startswith(nom_variable(principales.index[0])) and etiquettes[-1].startswith("Autres variables"), etiquettes
    assert ax.get_xlabel() == "Contribution à la note de satisfaction globale prédite", ax.get_xlabel()
    titre = f"Note de satisfaction globale prédite : {classe} (profil saisi) ; valeur de référence du modèle : "
    assert ax.get_title(loc="left").startswith(titre), ax.get_title(loc="left")
    assert ax.get_title(loc="left") == titre + str(round(attendu["reference"], 2)).replace(".", ","), "Valeur de référence dans le titre."
    legende = [texte.get_text() for texte in contributions.legends[0].get_texts()]
    assert legende == ["Fait monter la note prédite", "Fait baisser la note prédite"], legende


@pytest.mark.slow
def test_application_de_test():
    """L'application démarre, contrôle la saisie, prédit et explique ; elle lit la MAE du fichier du modèle."""
    with fichiers_de_test() as (modele_enregistre, reference_enregistree):
        reference = reference_enregistree["reference"]
        initiale = saisie_initiale(modele_enregistre, reference)

        # Démarrage : quatre blocs, bornes du questionnaire, valeurs initiales, aucun résultat avant le clic, aucun avertissement.
        application = lancer_application()
        assert not application.error and not application.warning, "Démarrage sans erreur ni avertissement."
        assert len(application.number_input) == 4 and len(application.slider) == 10 and len(application.selectbox) == 5, "Questions du formulaire."
        assert len(application.checkbox) == 1 and len(application.date_input) == 1 and [b.label for b in application.button] == ["Prédire"]
        assert len(application.main.get("form")) == 0, "Widgets ordinaires : aucun st.form."
        # Les questions suivent l'ordre du questionnaire : commandes, durée d'une visite, problèmes, date de dernière commande.
        ordre = cles_des_widgets(application)
        usage = ["nombre_commandes_12_mois", "duree_session_minutes", "nombre_problemes_12_mois", CLE_DATE_DERNIERE_COMMANDE]
        position = ordre.index(usage[0])
        assert ordre[position : position + 4] == usage, f"Ordre du bloc « Usage » : {ordre[position : position + 4]}"
        assert ordre.index("frequence_utilisation") < position, "Le nombre de commandes suit la fréquence d'utilisation."
        assert ordre[-1] == CLE_CONTACT_SERVICE_CLIENT, "La case du service client est la dernière question."
        for variable, (minimum, maximum) in PLAGES_VALIDES.items():
            champ = application.number_input(key=variable)
            assert (champ.min, champ.max, champ.value) == (minimum, maximum, initiale[variable]), f"Champ {variable}."
        assert application.date_input(key=CLE_DATE_DERNIERE_COMMANDE).value == initiale[CLE_DATE_DERNIERE_COMMANDE], "Date initiale."
        assert application.date_input(key=CLE_DATE_DERNIERE_COMMANDE).max == date.today(), "Aucune date future proposée."
        assert application.checkbox(key=CLE_CONTACT_SERVICE_CLIENT).value is initiale[CLE_CONTACT_SERVICE_CLIENT], "Case initiale."
        assert COLONNE_NOTE_ASSISTANCE not in [champ.key for champ in application.selectbox], "Case non cochée : pas de question sur la note."
        for variable in CODES_REPONSES:
            assert application.selectbox(key=variable).options == list(CODES_REPONSES[variable]), f"Réponses de {variable}."
        assert len(application.metric) == 0, "Aucune prédiction tant qu'on n'a pas cliqué sur « Prédire »."
        # Introduction : variables retenues lors de la modélisation (nombre lu dans le modèle), modèle, SHAP, réponses non sauvegardées.
        introduction = [bloc.value for bloc in application.markdown]
        nb_variables = len(modele_enregistre["variables"])
        assert contient(introduction, f"Elle utilise les {nb_variables} variables retenues lors de la modélisation"), "Nombre de variables annoncé."
        assert contient(introduction, "Le modèle retenu est LogisticAT (régression logistique ordinale)"), "Modèle retenu."
        assert contient(introduction, "La méthode SHAP permet ensuite d'expliquer chaque prédiction"), "SHAP."
        assert contient(introduction, "Elles ne sont pas sauvegardées par l'application"), "Réponses non sauvegardées."

        # Prédiction avec les valeurs initiales (aucun contact avec le service client).
        with figures_capturees() as figures:
            application.button[0].click().run()
        attendu, tableau = verifier_resultat(application, modele_enregistre, reference, initiale)
        verifier_graphiques(figures, attendu)
        assert tableau.loc["Présence d'une note du service client", "Valeur transmise au modèle"] == "non"
        assert tableau.loc["Note du service client", "Valeur transmise au modèle"] == "non renseignée"
        mae = formater_decimal(MAE_DU_MODELE_DE_TEST, 3)
        assert contient([bloc.value for bloc in application.info], f"MAE) : {mae} point"), "MAE lue dans le fichier du modèle."
        assert contient(
            [bloc.value for bloc in application.info],
            f"Cela signifie que les notes prédites s'écartent en moyenne de {mae} point des notes réellement attribuées par les utilisateurs.",
        ), "Interprétation concrète de la MAE, avec la valeur lue dans le fichier du modèle."
        assert contient([bloc.value for bloc in application.info], "ne garantit pas la même précision pour chaque prédiction"), "Moyenne, pas garantie."
        assert contient(
            [bloc.value for bloc in application.markdown],
            f"La valeur de référence correspond à la moyenne des notes prédites par le modèle sur les {len(reference)} observations d'apprentissage. "
            "Elle sert de point de comparaison pour expliquer la prédiction du profil saisi.",
        ), "Définition de la valeur de référence (texte court)."
        assert not contient(textes_affiches(application), "peut être décimale"), "Pas d'explication sur la moyenne décimale."
        assert contient([bloc.value for bloc in application.markdown], "valeur de référence du modèle"), "Valeur de référence nommée."
        assert not contient([bloc.value for bloc in application.markdown], "note de satisfaction globale de référence"), "Pas de « note de référence »."

        # Service client : la question sur la note apparaît quand la case est cochée, disparaît quand elle est décochée,
        # et les réponses déjà saisies dans les autres blocs ne sont pas perdues.
        application = lancer_application()
        application.number_input(key="age").set_value(41)
        application.selectbox(key="statut_professionnel").select(list(CODES_REPONSES["statut_professionnel"])[1])
        application.slider(key="qualite_service").set_value(2)
        application.number_input(key="nombre_commandes_12_mois").set_value(12)
        application.checkbox(key=CLE_CONTACT_SERVICE_CLIENT).check().run()
        assert not application.exception and len(application.metric) == 0, "Cocher la case ne lance aucune prédiction."
        champ = application.selectbox(key=COLONNE_NOTE_ASSISTANCE)
        assert [str(option) for option in champ.options] == ["1", "2", "3", "4", "5"], champ.options
        assert champ.value is None, "Aucune note n'est présélectionnée."
        assert len(application.selectbox) == 6, "La question sur la note s'ajoute aux cinq questions à choix."
        assert cles_des_widgets(application)[-2:] == [CLE_CONTACT_SERVICE_CLIENT, COLONNE_NOTE_ASSISTANCE], "La note suit la case."
        assert application.number_input(key="age").value == 41 and application.slider(key="qualite_service").value == 2, "Réponses conservées."
        assert application.selectbox(key="statut_professionnel").value == list(CODES_REPONSES["statut_professionnel"])[1], "Réponses conservées."
        assert application.number_input(key="nombre_commandes_12_mois").value == 12, "Réponses conservées."
        application.checkbox(key=CLE_CONTACT_SERVICE_CLIENT).uncheck().run()
        assert COLONNE_NOTE_ASSISTANCE not in [champ.key for champ in application.selectbox], "Case décochée : la question disparaît."
        assert application.number_input(key="age").value == 41 and application.slider(key="qualite_service").value == 2, "Réponses conservées."

        # Contact avec le service client, note 3.
        application = lancer_application()
        application.checkbox(key=CLE_CONTACT_SERVICE_CLIENT).check().run()
        application.selectbox(key=COLONNE_NOTE_ASSISTANCE).select(3)
        application.button[0].click().run()
        _, tableau = verifier_resultat(
            application, modele_enregistre, reference, {**initiale, CLE_CONTACT_SERVICE_CLIENT: True, COLONNE_NOTE_ASSISTANCE: 3}
        )
        assert tableau.loc["Présence d'une note du service client", "Valeur transmise au modèle"] == "oui"
        assert tableau.loc["Note du service client", "Valeur transmise au modèle"] == "3"

        # Une valeur du formulaire (nombre de commandes et de problèmes) arrive bien au modèle.
        application = lancer_application()
        application.number_input(key="nombre_commandes_12_mois").set_value(40)
        application.number_input(key="nombre_problemes_12_mois").set_value(6)
        application.slider(key="qualite_service").set_value(1)
        application.button[0].click().run()
        _, tableau = verifier_resultat(
            application,
            modele_enregistre,
            reference,
            {**initiale, "nombre_commandes_12_mois": 40, "nombre_problemes_12_mois": 6, "qualite_service": 1},
        )
        assert tableau.loc["Nombre de problèmes", "Valeur transmise au modèle"] == "6"

        # Saisies refusées : message d'erreur, aucune prédiction.
        refus = {
            "case cochée sans note": (lambda a: a.checkbox(key=CLE_CONTACT_SERVICE_CLIENT).check(), "Service client"),
            "problèmes > commandes": (
                lambda a: (
                    a.number_input(key="nombre_commandes_12_mois").set_value(2),
                    a.number_input(key="nombre_problemes_12_mois").set_value(3),
                ),
                "ne peut pas dépasser",
            ),
            "aucune commande, dernière commande récente": (
                lambda a: (
                    a.number_input(key="nombre_commandes_12_mois").set_value(0),
                    a.number_input(key="nombre_problemes_12_mois").set_value(0),
                    a.date_input(key=CLE_DATE_DERNIERE_COMMANDE).set_value(date.today() - timedelta(days=10)),
                ),
                "Sans commande",
            ),
            "commandes, dernière commande ancienne": (
                lambda a: (
                    a.number_input(key="nombre_commandes_12_mois").set_value(5),
                    a.number_input(key="nombre_problemes_12_mois").set_value(0),
                    a.date_input(key=CLE_DATE_DERNIERE_COMMANDE).set_value(date.today() - timedelta(days=500)),
                ),
                "ne peut pas dater d'avant",
            ),
        }
        for cas, (modifier, fragment) in refus.items():
            application = lancer_application()
            modifier(application)
            application.button[0].click().run()
            assert not application.exception, cas
            assert contient([erreur.value for erreur in application.error], fragment), f"{cas} : {[e.value for e in application.error]}"
            assert len(application.metric) == 0 and len(application.dataframe) == 0, f"{cas} : aucune prédiction."

    print("OK : application (démarrage, ordre des questions, bornes, prédiction et explication, service client conditionnel, réponses conservées, MAE du fichier, quatre refus).")


def test_application_au_demarrage():
    """Au démarrage, une référence incompatible, un modèle absent ou des versions différentes sont signalés clairement."""
    with fichiers_de_test(
        lambda modele_enregistre, reference_enregistree: reference_enregistree.update(variables=list(reversed(reference_enregistree["variables"])))
    ):
        application = lancer_application()
        assert contient([erreur.value for erreur in application.error], "même ordre"), "Référence incompatible."
        assert len(application.number_input) == 0 and len(application.button) == 0, "Aucun formulaire si le démarrage échoue."

    with fichiers_de_test(modele_present=False):
        application = lancer_application()
        assert contient([erreur.value for erreur in application.error], "notebook 06"), "Modèle absent."
        assert len(application.button) == 0, "Aucun formulaire sans modèle."

    with fichiers_de_test(lambda modele_enregistre, _: modele_enregistre["versions"].update({"scikit-learn": "0.1.0"})):
        application = lancer_application()
        assert contient([avertissement.value for avertissement in application.warning], "scikit-learn"), "Version différente signalée."
        assert len(application.button) == 1, "Le formulaire reste utilisable."

    print("OK : démarrage (référence incompatible, modèle absent, versions différentes).")


def test_application_reelle():
    """L'application fonctionne avec le modèle et la référence réels de modeles/ (ignoré s'ils sont absents)."""
    if not (FICHIER_MODELE_NOTE.exists() and FICHIER_REFERENCE_EXPLICATION.exists()):
        pytest.skip("IGNORÉ : application avec les fichiers réels (modeles/modele_note_satisfaction.joblib et reference_explication.joblib absents).")
    st.cache_resource.clear()
    modele_enregistre = charger_modele(FICHIER_MODELE_NOTE)
    reference = joblib.load(FICHIER_REFERENCE_EXPLICATION)["reference"]
    application = lancer_application()
    application.button[0].click().run()
    attendu, _ = verifier_resultat(application, modele_enregistre, reference, saisie_initiale(modele_enregistre, reference))
    mae = formater_decimal(modele_enregistre["metriques_test"]["mae"], 3)
    assert contient([bloc.value for bloc in application.info], f"MAE) : {mae} point"), "MAE du modèle réel."
    st.cache_resource.clear()
    print(f"OK : application avec les fichiers réels (note prédite {attendu['classe']}, valeur de référence {formater_decimal(attendu['reference'], 2)}, MAE {mae}).")


# ----------------------------------------------------------------------------------------
# 7. LANCEUR
# ----------------------------------------------------------------------------------------

def test_lanceur():
    """Le lanceur Windows (.bat) et le lanceur Python préparent l'environnement sans manipulation ; les fins de ligne sont les bonnes."""
    # Lanceur Windows : fins de ligne Windows, ASCII, appelle le lanceur Python ; Git doit les conserver après un clone.
    contenu = FICHIER_LANCEUR.read_bytes()
    assert b"\r\n" in contenu and b"\n" not in contenu.replace(b"\r\n", b""), "Fins de ligne Windows (CRLF) partout."
    texte = contenu.decode("ascii")
    for attendu in ["cd /d", "py -3 application\\lancer_app.py", "python application\\lancer_app.py", "pause"]:
        assert attendu in texte, f"Le lanceur doit contenir : {attendu}"
    attributs = (RACINE / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "*.bat text eol=crlf" in attributs, ".gitattributes : le .bat garde ses fins de ligne Windows après un clone."

    # Lanceur Python : uniquement la bibliothèque standard, et sans effet à l'importation.
    assert FICHIER_LANCEUR_PYTHON.exists(), "application/lancer_app.py existe."
    import lancer_app

    assert lancer_app.RACINE == RACINE and lancer_app.FICHIER_APPLICATION == FICHIER_APPLICATION
    assert [(RACINE / fichier).resolve() for fichier in lancer_app.FICHIERS_DU_MODELE] == [FICHIER_MODELE_NOTE, FICHIER_REFERENCE_EXPLICATION], (
        "Les fichiers contrôlés par le lanceur sont ceux que lit l'application."
    )
    assert lancer_app.message_python((3, 11, 9)) != "" and "3.12" in lancer_app.message_python((3, 11, 9)), "Python trop ancien refusé."
    assert lancer_app.message_python((3, 12, 10)) == "" and lancer_app.message_python((3, 13, 1)) == "", "Python 3.12 et 3.13 acceptés."
    assert lancer_app.avertissement_python((3, 14, 0)) != "" and lancer_app.avertissement_python((3, 13, 1)) == "", "Avertissement après 3.13."
    with tempfile.TemporaryDirectory() as dossier:
        dossier = Path(dossier)
        assert lancer_app.fichiers_manquants(dossier) == lancer_app.FICHIERS_DU_MODELE, "Tout est signalé quand modeles/ est vide."
        (dossier / "modeles").mkdir()
        (dossier / lancer_app.FICHIERS_DU_MODELE[0]).write_bytes(b"x")
        assert lancer_app.fichiers_manquants(dossier) == lancer_app.FICHIERS_DU_MODELE[1:], "Seul le fichier absent est signalé."
        (dossier / lancer_app.FICHIERS_DU_MODELE[1]).write_bytes(b"x")
        assert lancer_app.fichiers_manquants(dossier) == [], "Rien n'est signalé quand les deux fichiers sont là."
        assert lancer_app.bibliotheques_presentes(sys.executable), "L'environnement qui lance les tests contient les bibliothèques de l'application."
        assert not lancer_app.bibliotheques_presentes(dossier / "absent"), "Un interpréteur absent n'est pas accepté."
    assert lancer_app.python_de_venv(Path("x")).parts[-2:] in [("Scripts", "python.exe"), ("bin", "python")], "Interpréteur de .venv."
    with socket.socket() as occupe:
        occupe.bind(("127.0.0.1", 0))
        occupe.listen()
        port = occupe.getsockname()[1]
        assert not lancer_app.port_libre(port) and lancer_app.choisir_port(port, 5) != port, "Un port occupé est évité."
    code = lancer_app.__file__ and Path(lancer_app.__file__).read_text(encoding="utf-8")
    assert "--server.headless" in code and 'if __name__ == "__main__":' in code, "Démarrage sans question et sans effet à l'importation."

    # Dépendances : les numéros de version du modèle sont gardés, et le README explique le lancement.
    exigences = (RACINE / "requirements.txt").read_text(encoding="utf-8")
    for ligne in ["pandas>=3.1,<3.2", "numpy>=2.5,<2.6", "scikit-learn>=1.9,<1.10", "mord==0.7"]:
        assert ligne in exigences.splitlines(), f"requirements.txt doit contenir : {ligne}"
    readme = (RACINE / "README.md").read_text(encoding="utf-8")
    for attendu in ["application\\lancer_app.bat", "python application/lancer_app.py", "n'est **pas nécessaire**", "modeles/modele_note_satisfaction.joblib"]:
        assert attendu in readme, f"Le README doit contenir : {attendu}"
    # Captures d'écran du README : trois images PNG dans application/screenshots/, affichées par le README (chemins relatifs, lisibles sur GitHub).
    for nom, legende in [("formulaire", "Formulaire de saisie"), ("prediction", "Résultat de la prédiction"), ("explicabilite", "Explications SHAP")]:
        image = RACINE / "application" / "screenshots" / f"{nom}.png"
        assert image.exists(), f"Capture manquante : {image.name}"
        contenu = image.read_bytes()
        assert contenu[:8] == b"\x89PNG\r\n\x1a\n", f"{image.name} n'est pas un fichier PNG."
        assert 20_000 < len(contenu) < 2_000_000, f"{image.name} : taille inattendue ({len(contenu)} octets)."
        assert f"![{legende}](application/screenshots/{nom}.png)" in readme, f"Le README doit afficher application/screenshots/{nom}.png."

    # L'application ne lit que modeles/ : le fichier brut n'est jamais ouvert (il n'est pas dans Git).
    application = FICHIER_APPLICATION.read_text(encoding="utf-8")
    assert "metriques_test" in application and "0,620" not in application and "0.620" not in application, (
        "La MAE est lue dans le fichier du modèle, pas écrite en dur dans l'application."
    )
    assert "SOUMISSIONS_BRUTES" not in application and "soumissions_brutes" not in application, "L'application ne lit pas le fichier brut."
    configuration = (RACINE / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "primaryColor" in configuration and "gatherUsageStats = false" in configuration, ".streamlit/config.toml à la racine du projet."
    arbre = ast.parse(application)
    appels = [
        noeud.value.func.attr
        for noeud in arbre.body
        if isinstance(noeud, ast.Expr)
        and isinstance(noeud.value, ast.Call)
        and isinstance(noeud.value.func, ast.Attribute)
        and isinstance(noeud.value.func.value, ast.Name)
        and noeud.value.func.value.id == "st"
    ]
    assert appels and appels[0] == "set_page_config", f"La première commande Streamlit du script est st.set_page_config : {appels}"
    assert "st.form" not in application.replace("sans st.form", ""), "Pas de st.form."
    assert 'f"Les six principales contributions parmi les {len(variables)} variables utilisées par le modèle"' in application, (
        "Le nombre de variables du titre est calculé à partir du modèle, pas écrit en dur."
    )
    assert application.count("afficher_graphique(tracer_contributions(") == 1, "Le graphique des contributions n'est affiché qu'une fois."
    print("OK : lanceurs (.bat en CRLF conservé par Git, lanceur Python, versions du modèle, README), config.toml, set_page_config en premier, sans fichier brut.")

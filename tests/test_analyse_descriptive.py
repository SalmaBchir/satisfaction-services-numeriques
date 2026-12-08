"""
test_analyse_descriptive.py : vérifie le fonctionnement de sources/analyse_descriptive.py.

Les contrôles sur des cas construits fonctionnent partout : les résultats attendus sont calculés à la main.
Ceux sur le CSV réel ne sont lancés que si donnees/raw/soumissions_brutes.csv est présent (il n'est pas dans Git).
Le texte des commentaires n'est jamais affiché.
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import sources.analyse_descriptive as analyse_descriptive  # noqa: E402
from sources.analyse_descriptive import (  # noqa: E402
    COLONNE_INTENTION,
    COLONNE_SERVICE_CLIENT,
    COLONNE_TRANCHE_AGE,
    COLONNE_TRANCHE_RECENCE,
    COLONNES_COMPARAISON,
    COLONNES_RELATION_CANDIDATES,
    COLONNES_TEST_RELATIONS,
    GROUPE_THEME_NON_REPERE,
    GROUPE_THEME_REPERE,
    GROUPES_VARIABLES_CANDIDATES,
    LECTURE_DISTINCTE,
    LECTURE_NON_DISTINCTE,
    LECTURE_NON_TESTABLE,
    LECTURE_THEME_AUCUN,
    LECTURE_THEME_DEUX,
    LECTURE_THEME_FAIBLE,
    LECTURE_THEME_FORT,
    LECTURES_THEMES,
    MESURE_ECART,
    MESURE_SPEARMAN,
    NIVEAU_ELEVE,
    NIVEAU_FAIBLE,
    NOMS_COMMENTAIRES,
    SITUATIONS_COMMENTAIRES,
    SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE,
    SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE,
    SITUATIONS_SERVICE_CLIENT,
    TEXTE_NON_APPLICABLE,
    TEXTE_NON_CALCULABLE,
    VARIABLES_NOTEES_EVALUATIONS,
    VARIABLES_NUMERIQUES_HORS_NOTES,
    VARIABLES_NUMERIQUES_PROFIL,
    VARIABLES_NUMERIQUES_USAGE,
    VARIABLES_QUALITATIVES_PROFIL,
    VARIABLES_QUALITATIVES_USAGE,
    commentaires_par_question,
    commentaires_sans_theme,
    comparer_themes_forts_faibles,
    constat_a_note_assistance,
    constat_commentaires,
    constat_correlation_criteres,
    constat_correlation_intention,
    constat_intention_reutilisation,
    constat_matrice_criteres,
    constat_profils,
    constat_recence,
    constat_relation_variables_candidates,
    constat_satisfaction,
    constat_satisfaction_intention,
    constat_service_client,
    constat_themes_satisfaction,
    constat_usage,
    constat_variables_numeriques,
    correlation_satisfaction_intention_reutilisation,
    correlation_satisfaction_moyenne_criteres,
    correlation_satisfaction_recence,
    correlation_spearman,
    correlations_satisfaction_usage,
    corriger_benjamini_hochberg,
    formater_p_value,
    indicateurs_intention_reutilisation,
    indicateurs_question_notee,
    indicateurs_recence,
    indicateurs_satisfaction_globale,
    indicateurs_service_client,
    matrice_spearman_criteres,
    moyenne_criteres,
    moyenne_criteres_par_note,
    niveau_satisfaction,
    normaliser_commentaire,
    plus_grand_ecart_groupes,
    qualifier_correlation,
    recence_derniere_commande,
    rediger_constats,
    relation_variables_candidates,
    repartition_intention_reutilisation,
    repartition_question_notee,
    repartition_satisfaction_globale,
    repartition_service_client,
    repartition_tranches_age,
    repartition_tranches_recence,
    resumer_matrice_spearman,
    satisfaction_selon_a_note_assistance,
    satisfaction_selon_intention,
    satisfaction_selon_notes_evaluations,
    satisfaction_selon_profil,
    satisfaction_selon_theme,
    satisfaction_selon_usage,
    situations_commentaires,
    situations_note_service_client,
    statistiques_numeriques,
    tableau_notes,
    tableau_qualitatives,
    calculer_tests_relations_candidates,
    themes_commentaires,
    trouver_themes,
    valeurs_numeriques_valides,
)
from sources.collecte import (  # noqa: E402
    charger_soumissions_brutes,
    convertir_dates,
    renommer_colonnes_dataframe,
)
from sources.config import (  # noqa: E402
    CODES_REPONSES,
    COLONNE_A_NOTE_ASSISTANCE,
    COLONNE_CIBLE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    COLONNES_CANDIDATES,
    COLONNES_EXCLUES,
    ECART_MINIMAL_THEMES_FORTS_FAIBLES,
    ECHELLE_MAX,
    ECHELLE_MIN,
    EFFECTIF_MINIMAL_COMPARAISON_GROUPES,
    ETIQUETTES_TRANCHES_AGE,
    ETIQUETTES_TRANCHES_RECENCE,
    FICHIER_SOUMISSIONS_BRUTES,
    FORMAT_DATE,
    NATURES_VARIABLES,
    NATURES_VARIABLES_DERIVEES,
    ORDRE_ORDINAL,
    COMMENTAIRES_SANS_THEME,
    SEUIL_SATISFACTION,
    THEMES_COMMENTAIRES,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_ORDINALES_LIKERT,
    VARIABLES_PROFIL,
    VARIABLES_QUALITATIVES,
    VARIABLES_QUANTITATIVES,
    VARIABLES_QUANTITATIVES_CONTINUES,
    VARIABLES_QUANTITATIVES_DISCRETES,
    VARIABLES_TEXTUELLES,
    VARIABLES_USAGE,
)
from sources.nettoyage import (  # noqa: E402
    _compter_niveaux_satisfaction,
    _compter_notes,
    nettoyer_soumissions,
)
from test_collecte import exiger_dataframe_inchange, libelle  # noqa: E402
from test_exploration_initiale import dataframe_converti  # noqa: E402


# ----------------------------------------------------------------------------------------
# THÈMES D'ESSAI
# ----------------------------------------------------------------------------------------

# Les contrôles de logique (repérage, parts, lectures, constats) tournent sur ces six thèmes d'essai, figés ici,
# et non sur ceux de config.py : changer les thèmes de config.py ne doit pas casser ces contrôles. Le contenu de config.py est
# vérifié à part (verifier_themes_de_config) et sur le CSV réel (verifier_csv_reel).
THEMES_ESSAI = {
    "Livraison et colis": [
        "livraison", "colis", "retard", "suivi", "delai", "expedition", "emballage", "carton",
        "relais", "transporteur", "livree", "livrer", "lendemain", "abime", "abimee",
    ],
    "Service client et assistance": [
        "service client", "sav", "service apres vente", "assistance", "chatbot", "remboursement",
        "rembourse", "remboursent", "rembourser", "retour", "retourner", "echange", "relance",
        "reclamation", "humain", "prise en charge", "pris en charge",
    ],
    "Application et site": [
        "appli", "application", "site", "interface", "navigation", "recherche", "page d accueil",
        "notification", "filtre", "pub", "publicite", "sponsorise", "sponsorisee",
    ],
    "Prix et promotions": [
        "prix", "cher", "promo", "promotion", "black friday", "flash", "offre", "tarif",
        "gratuit", "frais de port", "bon marche",
    ],
    "Abonnement Prime": [
        "prime", "abonnement", "mois d essai", "essai gratuit", "resilier", "resiliation",
    ],
    "Choix et qualité des produits": [
        "choix", "produit", "vendeur", "catalogue", "variete", "contrefacon", "contrefait",
        "conforme", "conformite", "introuvable",
    ],
}


# ----------------------------------------------------------------------------------------
# OUTILS DE FABRICATION DES JEUX DE TEST
# ----------------------------------------------------------------------------------------


@pytest.fixture
def themes_d_essai(monkeypatch):
    """La logique des thèmes est vérifiée sur les thèmes d'essai ; le contenu de config.py l'est à part (test_themes_de_config)."""
    monkeypatch.setattr(analyse_descriptive, "THEMES_COMMENTAIRES", THEMES_ESSAI)


def soumissions_de_test(nombre, **colonnes):
    """DataFrame de test sans anomalie (dates converties) : les colonnes données remplacent celles de base."""
    soumissions, _ = dataframe_converti(nombre=nombre, **colonnes)
    return soumissions


def soumissions_vides():
    """DataFrame de test sans aucune observation, avec les colonnes habituelles."""
    return soumissions_de_test(1).iloc[0:0]


def exiger_proche(valeur, attendu, explication, tolerance=1e-9):
    """Vérifie qu'une valeur décimale est égale à la valeur attendue, à la tolérance près."""
    assert abs(valeur - attendu) < tolerance, f"{explication} : {valeur} (attendu {attendu})."


def exiger_sans_texte(resultats, textes_interdits, explication):
    """Vérifie qu'aucun des textes interdits n'apparaît dans les résultats (tableaux, dictionnaires ou phrases)."""
    for resultat in resultats:
        if isinstance(resultat, pd.DataFrame):
            ecrit = resultat.to_csv() + " ".join(map(str, resultat.columns)) + " ".join(map(str, resultat.index))
        else:
            ecrit = str(resultat)

        for texte in textes_interdits:
            assert texte not in ecrit, f"{explication} : un texte de commentaire est visible dans un résultat."


def exiger_tableau_comparaison(tableau, variable, modalites, explication, minimum=EFFECTIF_MINIMAL_COMPARAISON_GROUPES):
    """Vérifie la forme commune des tableaux de comparaison de la satisfaction globale (COLONNES_COMPARAISON), pour une variable.

    Mêmes colonnes pour toutes les analyses ; un groupe vide a une médiane et des parts manquantes ; un groupe non vide a deux parts
    qui font 100 % ; « comparable » vaut « oui » quand l'effectif atteint l'effectif minimal (minimum, celui de config.py par défaut).
    """
    assert tableau.columns.tolist() == COLONNES_COMPARAISON, f"{explication} : colonnes inattendues : {tableau.columns.tolist()}."
    lignes = tableau[tableau["variable"] == variable]
    assert lignes["modalite"].tolist() == modalites, f"{explication} : modalités {lignes['modalite'].tolist()} (attendu {modalites})."

    for _, ligne in lignes.iterrows():
        modalite = ligne["modalite"]
        if ligne["effectif"] == 0:
            assert pd.isna(ligne["mediane"]) and pd.isna(ligne["part_elevee"]) and pd.isna(ligne["part_faible_a_moderee"]), (
                f"{explication} : le groupe vide « {modalite} » doit avoir une médiane et des parts manquantes (et non 0 %)."
            )
        else:
            exiger_proche(ligne["part_elevee"] + ligne["part_faible_a_moderee"], 1.0, f"{explication} : les deux parts de « {modalite} » font 100 %")
        attendu = "oui" if ligne["effectif"] >= minimum else "non"
        assert ligne["comparable"] == attendu, f"{explication} : « {modalite} » ({ligne['effectif']} observations) : comparable = {ligne['comparable']}."


# ----------------------------------------------------------------------------------------
# 1. DISTRIBUTIONS (NOTES, VARIABLES QUALITATIVES ET NUMÉRIQUES, TRANCHES D'ÂGE)
# ----------------------------------------------------------------------------------------

def test_accord_du_pluriel():
    """Un nombre suivi d'un nom : singulier pour 0 et 1, pluriel à partir de 2 (règle du français)."""
    resultat = [analyse_descriptive._accord(nombre, "observation") for nombre in (0, 1, 2, 12)]
    assert resultat == ["0 observation", "1 observation", "2 observations", "12 observations"], f"Obtenu : {resultat}"


def test_tableau_notes():
    """Répartition des réponses de 1 à 5 : effectifs, manquantes, absence autorisée, médiane et mode."""
    soumissions = soumissions_de_test(
        nombre=10,
        satisfaction_globale=["1", "2", "2", "5", "5", "abc", pd.NA, "6", "3,5", "0"],
    )
    tableau = exiger_dataframe_inchange(tableau_notes, soumissions, "tableau_notes")

    notes = list(range(ECHELLE_MIN, ECHELLE_MAX + 1))
    assert tableau.index.tolist() == VARIABLES_ORDINALES_LIKERT and tableau.index.name == "variable", (
        "Une ligne par variable de type Likert, indexée par « variable »."
    )
    assert tableau.columns.tolist() == notes + ["manquantes", "absence_autorisee", "mediane", "mode"], (
        f"Colonnes inattendues : {tableau.columns.tolist()}."
    )

    ligne = tableau.loc["satisfaction_globale"]
    assert ligne[notes].tolist() == [1, 2, 0, 0, 2], f"Effectifs par note inattendus : {ligne[notes].tolist()}."
    assert ligne["manquantes"] == 1, (
        "Seule la cellule vide est comptée comme manquante : « abc » et les valeurs hors plage (6, 0 et 3,5 non entière) "
        f"ne sont comptées ni parmi les notes ni parmi les manquantes (le nettoyage les écarte) : {ligne.to_dict()}."
    )
    assert (ligne["mediane"], ligne["mode"]) == (2.0, 2), (
        f"Médiane et mode des seules notes valides [1, 2, 2, 5, 5] (égalité : la plus petite note) : {ligne.to_dict()}."
    )

    attendu = ["oui" if variable in VARIABLES_FACULTATIVES else "non" for variable in VARIABLES_ORDINALES_LIKERT]
    assert tableau["absence_autorisee"].tolist() == attendu, "L'absence est autorisée pour les questions facultatives seulement."
    assert tableau.index[tableau["absence_autorisee"] == "oui"].tolist() == ["note_assistance"], (
        "Seule la question sur l'assistance est facultative parmi les questions de type Likert."
    )

    propres = tableau_notes(soumissions_de_test(nombre=10))
    assert (propres[notes + ["manquantes"]].sum(axis=1) == 10).all(), (
        "Sans valeur non convertible ni hors plage : pour chaque variable, notes + manquantes = nombre d'observations."
    )
    vide = propres.loc["note_assistance"]
    assert vide["manquantes"] == 10 and pd.isna(vide["mediane"]) and pd.isna(vide["mode"]), (
        "Une variable sans aucune note valide a une médiane et un mode manquants."
    )

    print("OK : répartition des réponses de 1 à 5 (effectifs, manquantes, absence autorisée, médiane, mode, égalité du mode).")


def test_tableau_qualitatives():
    """Variables qualitatives : effectif et part de chaque modalité, et valeurs manquantes."""
    avec = libelle("abonnement", "avec_abonnement")
    sans = libelle("abonnement", "sans_abonnement")
    soumissions = soumissions_de_test(
        nombre=5,
        abonnement=[avec, avec, sans, pd.NA, pd.NA],
        zone_residence=[libelle("zone_residence", "rural")] * 5,
    )
    tableau = exiger_dataframe_inchange(tableau_qualitatives, soumissions, "tableau_qualitatives")

    assert tableau.columns.tolist() == ["variable", "modalite", "effectif", "part"], (
        f"Colonnes inattendues : {tableau.columns.tolist()}."
    )
    nb_lignes = sum(len(ORDRE_ORDINAL.get(variable, CODES_REPONSES[variable])) + 1 for variable in VARIABLES_QUALITATIVES)
    assert len(tableau) == nb_lignes, f"Chaque variable : ses modalités et « manquante » ({len(tableau)} lignes)."

    abonnement = tableau[tableau["variable"] == "abonnement"]
    assert list(zip(abonnement["modalite"], abonnement["effectif"])) == [
        ("avec_abonnement", 2), ("sans_abonnement", 1), ("manquante", 2),
    ], f"Modalités de abonnement inattendues :\n{abonnement}"
    assert abonnement["part"].tolist()[:2] == [2 / 3, 1 / 3] and pd.isna(abonnement["part"].iloc[2]), (
        "part = effectif / réponses valides (3 sur 5) ; la ligne « manquante » n'a pas de part."
    )

    zone = tableau[tableau["variable"] == "zone_residence"]
    assert zone["modalite"].tolist()[:3] == ORDRE_ORDINAL["zone_residence"], (
        "Les modalités d'une variable ordinale suivent ORDRE_ORDINAL."
    )
    assert (tableau.groupby("variable")["effectif"].sum() == 5).all(), (
        "Pour chaque variable, la somme des effectifs est égale au nombre d'observations."
    )

    sans_soumission = tableau_qualitatives(soumissions_vides())
    modalites_sans_soumission = sans_soumission[sans_soumission["modalite"] != "manquante"]
    assert (sans_soumission["effectif"] == 0).all() and (modalites_sans_soumission["part"] == 0.0).all(), (
        "Sans observation, tous les effectifs et toutes les parts des modalités valent zéro (aucune division par zéro)."
    )
    assert sans_soumission[sans_soumission["modalite"] == "manquante"]["part"].isna().all(), "La ligne « manquante » n'a jamais de part."

    # Une variable sans aucune réponse valide : parts nulles pour les modalités, effectif « manquante » égal au nombre de soumissions.
    toutes_absentes = tableau_qualitatives(soumissions_de_test(nombre=4, abonnement=[pd.NA] * 4), ["abonnement"])
    assert toutes_absentes["effectif"].tolist() == [0, 0, 4] and toutes_absentes["part"].iloc[:2].tolist() == [0.0, 0.0], (
        f"Aucune réponse valide : {toutes_absentes.to_dict('list')}."
    )

    # Une liste de variables restreint le tableau, dans l'ordre donné : le notebook décrit le profil, puis l'usage.
    profil = tableau_qualitatives(soumissions, VARIABLES_QUALITATIVES_PROFIL)
    usage = tableau_qualitatives(soumissions, VARIABLES_QUALITATIVES_USAGE)
    assert profil["variable"].drop_duplicates().tolist() == VARIABLES_QUALITATIVES_PROFIL, "Seules les variables qualitatives du profil."
    assert usage["variable"].drop_duplicates().tolist() == VARIABLES_QUALITATIVES_USAGE, "Seules les variables qualitatives de l'usage."
    for partie in (profil, usage):
        for variable in partie["variable"].drop_duplicates():
            assert partie[partie["variable"] == variable].reset_index(drop=True).equals(
                tableau[tableau["variable"] == variable].reset_index(drop=True)
            ), f"Les lignes de {variable} sont les mêmes avec ou sans liste de variables."
    assert len(profil) + len(usage) == len(tableau), "Le profil et l'usage couvrent toutes les variables qualitatives."

    print("OK : variables qualitatives (modalités dans l'ordre, manquantes à part, parts sur les réponses valides, DataFrame sans observation, profil et usage séparés).")


def test_statistiques_numeriques():
    """Statistiques des variables quantitatives : valeurs valides seulement (ni manquantes, ni non convertibles, ni hors plage) ; aucune note de Likert."""
    soumissions = soumissions_de_test(nombre=5, age=["20", "30", "40", "abc", "150"], nombre_problemes_12_mois=["abc"] * 5)
    tableau = exiger_dataframe_inchange(statistiques_numeriques, soumissions, "statistiques_numeriques")

    assert tableau.index.tolist() == VARIABLES_QUANTITATIVES and tableau.index.name == "variable", (
        "Une ligne par variable quantitative (comptages, puis mesures), indexée par « variable »."
    )
    assert tableau.index.tolist() == VARIABLES_QUANTITATIVES_DISCRETES + VARIABLES_QUANTITATIVES_CONTINUES, (
        "Les quatre variables quantitatives de config.py : deux comptages et deux mesures."
    )
    assert not set(tableau.index) & set(VARIABLES_ORDINALES_LIKERT), (
        "Les notes de type Likert sont ordinales : ni moyenne, ni écart-type, ni asymétrie (elles se décrivent avec tableau_notes)."
    )
    assert tableau.columns.tolist() == [
        "n_valides", "moyenne", "mediane", "ecart_type", "minimum", "q1", "q3", "maximum", "asymetrie",
    ], f"Colonnes inattendues : {tableau.columns.tolist()}."

    age = tableau.loc["age"]
    assert age["n_valides"] == 3, "« abc » (non convertible) et 150 (hors plage) sont exclus comme une valeur manquante."
    assert (age["moyenne"], age["mediane"], age["minimum"], age["q1"], age["q3"], age["maximum"]) == (
        30.0, 30.0, 20.0, 25.0, 35.0, 40.0,
    ), f"Statistiques de l'âge inattendues : {age.to_dict()}."
    exiger_proche(age["ecart_type"], 10.0, "Écart-type de l'échantillon attendu")
    exiger_proche(age["asymetrie"], 0.0, "Asymétrie d'un échantillon symétrique")

    vide = tableau.loc["nombre_problemes_12_mois"]
    assert vide["n_valides"] == 0 and pd.isna(vide["moyenne"]), (
        "Une colonne sans aucune valeur valide a des statistiques manquantes."
    )

    print("OK : statistiques des variables quantitatives (quatre variables, aucune note de Likert, valeurs hors plage et non convertibles exclues comme les manquantes, colonne vide).")


def test_tranches_age():
    """Tranches d'âge : bornes basses incluses, bornes hautes exclues, âges invalides hors tranche."""
    ages = ["17", "18", "24", "25", "34", "35", "99", "100", "25,5", "abc", pd.NA, "65"]
    soumissions = soumissions_de_test(nombre=len(ages), age=ages)
    tableau = exiger_dataframe_inchange(repartition_tranches_age, soumissions, "repartition_tranches_age")

    assert tableau.columns.tolist() == ["tranche", "effectif", "part"], f"Colonnes inattendues : {tableau.columns.tolist()}."
    assert tableau["tranche"].tolist() == ETIQUETTES_TRANCHES_AGE + ["sans_tranche"], (
        "Les tranches de config.py, puis « sans_tranche »."
    )
    assert tableau["effectif"].tolist() == [2, 2, 1, 0, 0, 2, 5], (
        f"18 et 24 : première tranche ; 25 : deuxième ; 65 et 99 : dernière ; 17, 100, 25,5, « abc » et cellule vide : "
        f"sans tranche. Obtenu : {tableau['effectif'].tolist()}."
    )
    assert tableau["part"].tolist()[:6] == [effectif / 7 for effectif in tableau["effectif"][:6]] and pd.isna(tableau["part"].iloc[6]), (
        "part = effectif / observations qui ont un âge valide (7 sur 12) ; « sans_tranche » n'a pas de part."
    )
    assert abs(tableau["part"].iloc[:6].sum() - 1.0) < 1e-12, "Les parts des tranches font 100 %."

    print("OK : tranches d'âge (bornes basses incluses et hautes exclues, âges hors limites, non entiers ou non convertibles).")


def test_politique_valeurs_manquantes():
    """Une seule politique : parts sur les valeurs valides, manquantes à part, invalides traitées comme manquantes, aucune imputation."""
    # Valeurs numériques valides : une valeur manquante, non convertible, hors plage ou décimale (entier attendu) devient manquante.
    soumissions = soumissions_de_test(
        nombre=6,
        age=["20", "17", "abc", "35,5", pd.NA, "40"],
        duree_session_minutes=["10,5", "0", "700", "20", "30", pd.NA],
        nombre_commandes_12_mois=["3", "301", "-1", "2,5", pd.NA, "0"],
    )
    valides = exiger_dataframe_inchange(valeurs_numeriques_valides, soumissions, "valeurs_numeriques_valides")
    assert valides.columns.tolist() == VARIABLES_QUANTITATIVES and valides.index.equals(soumissions.index), (
        "Une colonne par variable quantitative, indexée comme les observations."
    )
    assert valides["age"].fillna(-1).tolist() == [20, -1, -1, -1, -1, 40], f"Âges valides : {valides['age'].tolist()}."
    assert valides["duree_session_minutes"].fillna(-1).tolist() == [10.5, -1, -1, 20, 30, -1], (
        "La durée de session accepte les décimales ; 0 et 700 sont hors plage."
    )
    assert valides["nombre_commandes_12_mois"].fillna(-1).tolist() == [3, -1, -1, -1, -1, 0], (
        "Un nombre de commandes hors plage ou décimal est exclu ; 0 est valide."
    )
    restreint = valeurs_numeriques_valides(soumissions, ["age"])
    assert restreint.columns.tolist() == ["age"], "Une liste de variables restreint les colonnes."

    # Les statistiques et les valeurs valides sont d'accord : n_valides compte les valeurs valides.
    statistiques = statistiques_numeriques(soumissions)
    assert statistiques["n_valides"].tolist() == [valides[variable].notna().sum() for variable in statistiques.index], (
        "n_valides = nombre de valeurs valides de la variable."
    )

    # Distributions : la base des parts est le nombre de valeurs valides, jamais le nombre de soumissions.
    zones = [libelle("zone_residence", "rural"), libelle("zone_residence", "grande_ville"), pd.NA, pd.NA]
    qualitatives = tableau_qualitatives(soumissions_de_test(nombre=4, zone_residence=zones), ["zone_residence"])
    parts = qualitatives.set_index("modalite")["part"]
    assert parts["rural"] == 0.5 and parts["grande_ville"] == 0.5 and parts["ville_moyenne"] == 0.0 and pd.isna(parts["manquante"]), (
        f"Parts sur les 2 réponses valides sur 4 ; « manquante » sans part : {parts.to_dict()}."
    )

    tranches = repartition_tranches_age(soumissions_de_test(nombre=4, age=["20", "30", pd.NA, "abc"]))
    assert tranches["part"].iloc[:2].tolist() == [0.5, 0.5] and tranches["effectif"].iloc[-1] == 2 and pd.isna(tranches["part"].iloc[-1]), (
        f"Tranches d'âge : parts sur les 2 âges valides ; « sans_tranche » compte les 2 autres sans part : {tranches.to_dict('list')}."
    )

    # Les parts des distributions font 100 % des valeurs valides, quel que soit le nombre de valeurs manquantes.
    for resultat in (qualitatives.iloc[:-1], tranches.iloc[:-1]):
        assert abs(resultat["part"].sum() - 1.0) < 1e-12, "Les parts des modalités valides font 100 %."

    # Notes de 1 à 5 : même règle (parts sur les notes valides, manquantes comptées à part).
    notes = soumissions_de_test(nombre=5, satisfaction_globale=["5", "4", pd.NA, "abc", "4"])
    repartition = repartition_satisfaction_globale(notes)
    assert repartition["effectif"].tolist() == [0, 0, 0, 2, 1] and repartition["part"].tolist() == [0.0, 0.0, 0.0, 2 / 3, 1 / 3], (
        f"Parts sur les 3 notes valides (la note manquante et la note invalide sont exclues) : {repartition.to_dict('list')}."
    )

    # Le DataFrame reçu n'est jamais modifié : aucune imputation.
    for fonction in (tableau_qualitatives, statistiques_numeriques, repartition_tranches_age, repartition_tranches_recence):
        exiger_dataframe_inchange(fonction, soumissions, fonction.__name__)

    print("OK : politique des valeurs manquantes ou invalides (valeurs valides seulement, parts sur le nombre de valeurs valides, manquantes à part, aucune imputation).")


def test_familles_profil_et_usage():
    """Profil et usage : chaque variable est rangée dans une seule famille et décrite selon sa nature (qualitative, numérique ou note)."""
    assert VARIABLES_QUALITATIVES_PROFIL == ["statut_professionnel", "zone_residence", "abonnement"], (
        f"Variables qualitatives du profil : {VARIABLES_QUALITATIVES_PROFIL}."
    )
    assert VARIABLES_QUALITATIVES_USAGE == ["equipement_numerique", "frequence_utilisation"], (
        f"Variables qualitatives de l'usage : {VARIABLES_QUALITATIVES_USAGE}."
    )
    assert sorted(VARIABLES_QUALITATIVES_PROFIL + VARIABLES_QUALITATIVES_USAGE) == sorted(VARIABLES_QUALITATIVES), (
        "Les variables qualitatives du profil et de l'usage sont toutes les variables qualitatives, sans doublon."
    )
    assert VARIABLES_NUMERIQUES_PROFIL == ["age"], f"Variables numériques du profil : {VARIABLES_NUMERIQUES_PROFIL}."
    assert VARIABLES_NUMERIQUES_USAGE == ["nombre_commandes_12_mois", "duree_session_minutes", "nombre_problemes_12_mois"], (
        f"Variables numériques de l'usage : {VARIABLES_NUMERIQUES_USAGE}."
    )
    assert VARIABLES_NUMERIQUES_HORS_NOTES == [
        "age", "nombre_commandes_12_mois", "duree_session_minutes", "nombre_problemes_12_mois",
    ], f"Variables numériques hors notes inattendues : {VARIABLES_NUMERIQUES_HORS_NOTES}."
    assert not set(VARIABLES_NUMERIQUES_HORS_NOTES) & set(VARIABLES_ORDINALES_LIKERT), (
        "Aucune note de 1 à 5 parmi les variables numériques hors notes."
    )
    assert set(VARIABLES_NUMERIQUES_HORS_NOTES) == set(VARIABLES_QUANTITATIVES_CONTINUES) | set(VARIABLES_QUANTITATIVES_DISCRETES), (
        "Les variables numériques hors notes sont les variables quantitatives continues et discrètes de config.py."
    )

    # Chaque variable de profil et d'usage est décrite : variable qualitative, variable numérique, note de 1 à 5 (aisance) ou récence.
    for variable in VARIABLES_PROFIL + VARIABLES_USAGE:
        rangements = [
            variable in VARIABLES_QUALITATIVES, variable in VARIABLES_NUMERIQUES_HORS_NOTES,
            variable in VARIABLES_ORDINALES_LIKERT, variable == COLONNE_RECENCE_DERNIERE_COMMANDE,
        ]
        assert sum(rangements) == 1, f"{variable} doit être décrite d'une seule façon : {rangements}."
    assert [variable for variable in VARIABLES_PROFIL if variable in VARIABLES_ORDINALES_LIKERT] == ["aisance_numerique"], (
        "L'aisance numérique est la seule note de 1 à 5 du profil ; aucune note de 1 à 5 dans l'usage."
    )
    assert not set(VARIABLES_USAGE) & set(VARIABLES_ORDINALES_LIKERT), "Aucune variable d'usage n'est une note de 1 à 5."

    print("OK : profil et usage (variables qualitatives, numériques, notes et récence rangées une seule fois).")


# ----------------------------------------------------------------------------------------
# 2. SATISFACTION GLOBALE
# ----------------------------------------------------------------------------------------

def test_satisfaction_globale():
    """Répartition de la satisfaction globale : notes valides, niveaux, bornes du seuil, parts et DataFrame sans observation."""
    assert niveau_satisfaction(SEUIL_SATISFACTION - 1) == NIVEAU_FAIBLE, "Une note juste sous le seuil est faible à modérée."
    assert niveau_satisfaction(SEUIL_SATISFACTION) == NIVEAU_ELEVE, "Une note égale au seuil est élevée."
    assert niveau_satisfaction(ECHELLE_MAX) == NIVEAU_ELEVE and niveau_satisfaction(ECHELLE_MIN) == NIVEAU_FAIBLE, (
        "Les notes extrêmes ont chacune leur niveau."
    )

    notes = ["1", "2", "2", "3", "4", "4", "4", "5", "5", "abc", pd.NA, "6"]
    soumissions = soumissions_de_test(nombre=len(notes), satisfaction_globale=notes)
    repartition = exiger_dataframe_inchange(repartition_satisfaction_globale, soumissions, "repartition_satisfaction_globale")

    assert repartition.columns.tolist() == ["note", "niveau", "effectif", "part"], (
        f"Colonnes inattendues : {repartition.columns.tolist()}."
    )
    assert repartition["note"].tolist() == [1, 2, 3, 4, 5], "Une ligne par note de 1 à 5, même sans observation."
    assert repartition["effectif"].tolist() == [1, 2, 1, 3, 2], (
        f"« abc », la cellule vide et 6 (hors plage) ne sont pas comptés : {repartition['effectif'].tolist()}."
    )
    assert repartition["niveau"].tolist() == [NIVEAU_FAIBLE] * 3 + [NIVEAU_ELEVE] * 2, (
        "Les notes 1 à 3 sont faibles à modérées, les notes 4 et 5 sont élevées."
    )
    assert repartition["part"].tolist() == [effectif / 9 for effectif in repartition["effectif"]], (
        "part = effectif / notes valides (9 notes valides)."
    )

    indicateurs = exiger_dataframe_inchange(indicateurs_satisfaction_globale, soumissions, "indicateurs_satisfaction_globale")
    assert (indicateurs["n"], indicateurs["manquantes"], indicateurs["absence_autorisee"]) == (9, 1, "non"), (
        f"9 notes valides, une cellule vide, question obligatoire : {indicateurs}."
    )
    assert (indicateurs["effectif_faible"], indicateurs["effectif_eleve"]) == (4, 5), (
        f"4 notes faibles à modérées (1, 2, 2, 3) et 5 élevées : {indicateurs}."
    )
    assert (indicateurs["part_faible_a_moderee"], indicateurs["part_elevee"]) == (4 / 9, 5 / 9), f"Parts des deux niveaux : {indicateurs}."
    assert (indicateurs["mediane"], indicateurs["mode"]) == (4.0, 4), f"Notes triées : médiane 4 ; la note 4 est la plus fréquente : {indicateurs}."

    # La règle des niveaux est la même qu'au nettoyage : les deux comptages doivent toujours concorder.
    attendu = _compter_niveaux_satisfaction(_compter_notes(soumissions))
    assert [indicateurs["effectif_faible"], indicateurs["effectif_eleve"]] == [attendu["faible à modérée"], attendu["élevée"]], (
        "Les niveaux comptés ici doivent être ceux comptés par nettoyage.py."
    )

    sans_soumission = repartition_satisfaction_globale(soumissions_vides())
    assert sans_soumission["effectif"].tolist() == [0] * 5 and sans_soumission["part"].tolist() == [0.0] * 5, (
        "Sans observation, effectifs et parts valent zéro (aucune division par zéro)."
    )
    sans_note = indicateurs_satisfaction_globale(soumissions_vides())
    assert sans_note["n"] == 0 and sans_note["effectif_eleve"] == 0 and sans_note["effectif_faible"] == 0, f"Sans observation : {sans_note}."
    assert pd.isna(sans_note["part_elevee"]) and pd.isna(sans_note["part_faible_a_moderee"]), (
        "Sans note valide, les parts de niveaux sont manquantes (et non 0 %)."
    )

    print("OK : satisfaction globale (notes valides seules, niveaux, bornes du seuil, parts, accord avec nettoyage.py, sans observation).")


def test_question_notee():
    """Fonctions communes aux questions notées : mêmes résultats que les fonctions de chaque question, seuil et absence lus à chaque appel."""
    reponses = ["1", "2", "2", "3", "4", "4", "4", "5", "5", "abc", pd.NA, "6"]
    soumissions = soumissions_de_test(
        nombre=12, satisfaction_globale=reponses, intention_reutilisation=reponses, note_assistance=reponses, facilite_utilisation=reponses
    )

    for colonne, repartir, resumer in (
        (COLONNE_CIBLE, repartition_satisfaction_globale, indicateurs_satisfaction_globale),
        (COLONNE_SERVICE_CLIENT, repartition_service_client, indicateurs_service_client),
        (COLONNE_INTENTION, repartition_intention_reutilisation, indicateurs_intention_reutilisation),
    ):
        commune = exiger_dataframe_inchange(
            lambda donnees, colonne=colonne: repartition_question_notee(donnees, colonne), soumissions, f"repartition_question_notee ({colonne})"
        )
        assert commune.equals(repartir(soumissions)), f"{colonne} : la répartition de la question doit être celle de la fonction commune."
        assert indicateurs_question_notee(soumissions, colonne) == resumer(soumissions), (
            f"{colonne} : les indicateurs de la question doivent être ceux de la fonction commune."
        )

    for colonne, autorisee in (("satisfaction_globale", "non"), ("note_assistance", "oui"), ("intention_reutilisation", "non"), ("facilite_utilisation", "non")):
        indicateurs = indicateurs_question_notee(soumissions, colonne)
        assert indicateurs["absence_autorisee"] == autorisee, f"{colonne} : absence autorisée = {autorisee} attendu : {indicateurs}."
        assert set(indicateurs) == {
            "n", "manquantes", "absence_autorisee", "mediane", "mode", "effectif_eleve", "part_elevee", "effectif_faible", "part_faible_a_moderee",
        }, f"Clés inattendues : {sorted(indicateurs)}."

    # Le seuil de config.py est lu à chaque appel : à 5, seules les deux notes de 5 sont élevées.
    with mock.patch.object(analyse_descriptive, "SEUIL_SATISFACTION", 5):
        assert indicateurs_question_notee(soumissions, "facilite_utilisation")["effectif_eleve"] == 2, "Le seuil de config.py doit s'appliquer."
        assert repartition_question_notee(soumissions, "facilite_utilisation")["niveau"].tolist() == [NIVEAU_FAIBLE] * 4 + [NIVEAU_ELEVE], (
            "Les niveaux doivent suivre le seuil de config.py."
        )

    print("OK : fonctions communes aux questions notées (mêmes résultats que chaque question, absence autorisée, clés, seuil de config.py).")


# ----------------------------------------------------------------------------------------
# 3. CORRÉLATIONS DE SPEARMAN
# ----------------------------------------------------------------------------------------

def test_qualification_correlation():
    """Qualification de la force d'une corrélation : bornes, signe ignoré, valeur non calculable."""
    attendus = [
        (0.0, "faible"), (0.29, "faible"), (0.3, "modérée"), (0.49, "modérée"),
        (0.5, "assez forte"), (0.69, "assez forte"), (0.7, "forte"), (1.0, "forte"),
        (-0.29, "faible"), (-0.3, "modérée"), (-0.5, "assez forte"), (-0.7, "forte"), (-1.0, "forte"),
    ]
    for rho, etiquette in attendus:
        assert qualifier_correlation(rho) == etiquette, (
            f"Corrélation {rho} : « {etiquette} » attendu, obtenu « {qualifier_correlation(rho)} »."
        )
    assert qualifier_correlation(float("nan")) == analyse_descriptive.TEXTE_NON_CALCULABLE, (
        "Une corrélation manquante n'est pas qualifiée."
    )

    print("OK : qualification des corrélations (bornes incluses dans la classe supérieure, signe ignoré, valeur manquante).")


def test_correlation_spearman():
    """Corrélation de Spearman : monotone, inversée, ex æquo, valeurs manquantes, cas non calculables."""
    croissante = pd.Series([1, 2, 3, 4, 5])

    rho, nombre = correlation_spearman(croissante, pd.Series([10, 20, 30, 40, 50]))
    exiger_proche(rho, 1.0, "Deux séries qui montent ensemble")
    assert nombre == 5, f"Nombre d'observations utilisées : {nombre} (attendu 5)."

    rho, _ = correlation_spearman(croissante, pd.Series([5, 4, 3, 2, 1]))
    exiger_proche(rho, -1.0, "Une série qui monte quand l'autre descend")

    rho, _ = correlation_spearman(croissante, pd.Series([1, 100, 101, 102, 1000]))
    exiger_proche(rho, 1.0, "Seul le rang compte : une relation monotone non linéaire vaut 1")

    rho, _ = correlation_spearman(pd.Series([1, 2, 3, 4]), pd.Series([1, 3, 2, 4]))
    exiger_proche(rho, 0.8, "1 - 6 x 2 / (4 x 15)")

    rho, _ = correlation_spearman(pd.Series([1, 1, 2, 3]), pd.Series([1, 2, 2, 3]))
    exiger_proche(rho, 3.75 / 4.5, "Ex æquo : rangs moyens (1,5 ; 1,5 ; 3 ; 4 contre 1 ; 2,5 ; 2,5 ; 4)")

    rho, nombre = correlation_spearman(
        pd.Series([1, 2, float("nan"), 4, 5, 3]), pd.Series([1, 2, 3, float("nan"), 5, 4])
    )
    assert nombre == 4, f"Les couples avec une valeur manquante sont écartés : {nombre} couples (attendu 4)."
    exiger_proche(rho, 1.0, "Sur les quatre couples complets (1,1) (2,2) (5,5) (3,4), les rangs sont les mêmes")

    for premiere, seconde, explication in (
        (pd.Series([3, 3, 3]), pd.Series([1, 2, 3]), "Une série constante"),
        (pd.Series([1.0]), pd.Series([2.0]), "Un seul couple"),
        (pd.Series([], dtype=float), pd.Series([], dtype=float), "Aucun couple"),
    ):
        rho, _ = correlation_spearman(premiere, seconde)
        assert pd.isna(rho), f"{explication} : la corrélation n'est pas calculable."

    print("OK : corrélation de Spearman (monotone, inversée, ex æquo, couples incomplets écartés, cas non calculables).")


def test_moyenne_criteres():
    """Moyenne des neuf critères : calculée seulement si les neuf notes sont valides."""
    soumissions = soumissions_de_test(
        nombre=5,
        facilite_utilisation=["5", "4", "3", "3", "3"],
        qualite_service=["1", "3", pd.NA, "6", "abc"],
    )
    moyenne = exiger_dataframe_inchange(moyenne_criteres, soumissions, "moyenne_criteres")

    assert moyenne.name == "moyenne_criteres" and moyenne.index.tolist() == soumissions.index.tolist(), (
        "Une valeur par observation, dans l'ordre et avec l'index reçus."
    )
    exiger_proche(moyenne.iloc[0], (5 + 7 * 3 + 1) / 9, "Moyenne des neuf notes (5, sept fois 3, puis 1)")
    exiger_proche(moyenne.iloc[1], (4 + 7 * 3 + 3) / 9, "Moyenne des neuf notes (4, sept fois 3, puis 3)")
    assert moyenne.iloc[2:].isna().all(), (
        "Une note manquante, hors plage (6) ou non convertible (abc) rend la moyenne manquante : "
        "elle n'est jamais calculée sur moins de neuf notes."
    )
    assert moyenne.dropna().between(ECHELLE_MIN, ECHELLE_MAX).all(), "Une moyenne reste entre 1 et 5."

    print("OK : moyenne des neuf critères (neuf notes valides exigées, manquante, hors plage et non convertible exclues).")


def test_correlation_satisfaction_criteres():
    """Corrélation entre la satisfaction globale et la moyenne des critères : valeur, qualification, sens et effectif."""
    notes = ["1", "2", "3", "4", "5"]
    montante = soumissions_de_test(nombre=5, satisfaction_globale=notes, facilite_utilisation=notes)
    resultat = exiger_dataframe_inchange(
        correlation_satisfaction_moyenne_criteres, montante, "correlation_satisfaction_moyenne_criteres"
    )

    assert set(resultat) == {"n", "rho", "qualification", "sens"}, f"Clés inattendues : {sorted(resultat)}."
    assert resultat["n"] == 5 and resultat["qualification"] == "forte" and resultat["sens"] == "positive", (
        f"Résultat inattendu : {resultat}."
    )
    exiger_proche(resultat["rho"], 1.0, "Satisfaction et critère qui montent ensemble")

    descendante = soumissions_de_test(nombre=5, satisfaction_globale=notes, facilite_utilisation=notes[::-1])
    resultat = correlation_satisfaction_moyenne_criteres(descendante)
    exiger_proche(resultat["rho"], -1.0, "Satisfaction et critère inversés")
    assert resultat["sens"] == "négative" and resultat["qualification"] == "forte", f"Résultat inattendu : {resultat}."

    incomplete = soumissions_de_test(
        nombre=5, satisfaction_globale=notes, facilite_utilisation=notes, qualite_service=["3", "3", pd.NA, "3", "3"]
    )
    resultat = correlation_satisfaction_moyenne_criteres(incomplete)
    assert resultat["n"] == 4, f"Une observation sans les neuf notes est écartée : {resultat['n']} (attendu 4)."

    constante = correlation_satisfaction_moyenne_criteres(soumissions_de_test(nombre=5))
    assert pd.isna(constante["rho"]) and constante["qualification"] == "non calculable" and constante["sens"] == "non calculable", (
        f"Des notes toutes identiques : corrélation non calculable : {constante}."
    )

    print("OK : corrélation satisfaction globale / moyenne des critères (positive, négative, observation incomplète écartée, non calculable).")


def test_moyenne_criteres_par_note():
    """Moyenne des critères par note de satisfaction : effectif, médiane et quartiles, note sans observation."""
    notes = ["1", "1", "3", "3", "3", "5"]
    soumissions = soumissions_de_test(
        nombre=6, satisfaction_globale=notes, facilite_utilisation=["1", "3", "3", "3", "5", "5"]
    )
    tableau = exiger_dataframe_inchange(moyenne_criteres_par_note, soumissions, "moyenne_criteres_par_note")

    assert tableau.columns.tolist() == ["note", "effectif", "q1", "mediane", "q3"], (
        f"Colonnes inattendues : {tableau.columns.tolist()}."
    )
    assert tableau["note"].tolist() == [1, 2, 3, 4, 5] and tableau["effectif"].tolist() == [2, 0, 3, 0, 1], (
        f"Effectifs par note inattendus : {tableau['effectif'].tolist()}."
    )

    # Notes 1 : moyennes (1 + 8 x 3) / 9 et (3 + 8 x 3) / 9 ; note 3 : 3 / 3 / (5 + 24) / 9.
    exiger_proche(tableau.loc[0, "mediane"], ((25 / 9) + 3.0) / 2, "Médiane des deux moyennes de la note 1")
    exiger_proche(tableau.loc[2, "mediane"], 3.0, "Médiane des trois moyennes de la note 3")
    exiger_proche(tableau.loc[4, "q1"], 29 / 9, "Une seule observation : tous ses indicateurs valent sa moyenne")
    assert tableau.loc[[1, 3], ["q1", "mediane", "q3"]].isna().all().all(), "Une note sans observation a des indicateurs manquants."

    print("OK : moyenne des critères par note de satisfaction (effectifs, médiane, quartiles, note sans observation).")


def test_matrice_spearman():
    """Matrice de Spearman 9 x 9 : forme, symétrie, relations parfaites, critère constant et résumé des paires."""
    notes = ["1", "2", "3", "4", "5", "4", "3", "2"]
    soumissions = soumissions_de_test(
        nombre=8,
        facilite_utilisation=notes,
        facilite_navigation=notes,
        temps_reponse=["5", "4", "3", "2", "1", "2", "3", "4"],
    )
    matrice = exiger_dataframe_inchange(matrice_spearman_criteres, soumissions, "matrice_spearman_criteres")

    assert matrice.index.tolist() == VARIABLES_GRILLE_EVALUATION and matrice.columns.tolist() == VARIABLES_GRILLE_EVALUATION, (
        "Matrice carrée : les neuf critères, dans l'ordre de config.py, en lignes et en colonnes."
    )
    exiger_proche(matrice.loc["facilite_utilisation", "facilite_navigation"], 1.0, "Deux critères identiques")
    exiger_proche(matrice.loc["facilite_utilisation", "temps_reponse"], -1.0, "Deux critères inversés")
    exiger_proche(matrice.loc["facilite_utilisation", "facilite_utilisation"], 1.0, "Diagonale")

    variables = ["facilite_utilisation", "facilite_navigation", "temps_reponse"]
    calculable = matrice.loc[variables, variables]
    assert calculable.notna().all().all() and (calculable.values == calculable.values.T).all(), (
        "Les trois critères qui varient ont des corrélations calculables, et la matrice est exactement symétrique."
    )
    assert matrice.loc["disponibilite"].drop("disponibilite").isna().all(), (
        "Un critère dont toutes les notes sont identiques n'a pas de corrélation calculable."
    )

    # Une valeur manquante écarte le couple, puis les rangs sont recalculés sur les couples restants :
    # les couples complets sont (1, 1), (3, 3) et (4, 2) ; une fois classés ils deviennent (1, 1), (2, 3) et (3, 2),
    # d'où une corrélation de 1 - 6 x 2 / (3 x 8) = 0,5. En classant la colonne entière (2 compris), on obtiendrait 0,65.
    incomplete = soumissions_de_test(
        nombre=4,
        facilite_utilisation=["1", "2", "3", "4"],
        facilite_navigation=["1", pd.NA, "3", "2"],
    )
    exiger_proche(
        matrice_spearman_criteres(incomplete).loc["facilite_utilisation", "facilite_navigation"], 0.5,
        "Corrélation sur les trois couples complets, rangs recalculés sur ces couples",
    )

    # Résumé des paires distinctes, sur une matrice écrite à la main.
    a_la_main = pd.DataFrame(
        [[1.0, 0.4, -0.1], [0.4, 1.0, 0.2], [-0.1, 0.2, 1.0]], index=list("xyz"), columns=list("xyz")
    )
    resume = resumer_matrice_spearman(a_la_main)
    assert resume["nombre_paires"] == 3 and resume["nombre_negatives_ou_nulles"] == 1, f"Résumé inattendu : {resume}."
    assert (resume["minimum"], resume["paire_minimum"]) == (-0.1, ("x", "z")), f"Plus faible corrélation : {resume}."
    assert (resume["maximum"], resume["paire_maximum"]) == (0.4, ("x", "y")), f"Plus forte corrélation : {resume}."

    sans_valeur = pd.DataFrame(float("nan"), index=list("xy"), columns=list("xy"))
    assert resumer_matrice_spearman(sans_valeur) == {"nombre_paires": 0}, "Sans corrélation calculable : zéro paire."

    print("OK : matrice de Spearman (9 x 9, symétrique, relations parfaites, critère constant, résumé des paires).")


# ----------------------------------------------------------------------------------------
# 4. SATISFACTION SELON LE PROFIL ET SELON L'USAGE
# ----------------------------------------------------------------------------------------

def test_satisfaction_selon_profil():
    """Satisfaction par groupe : effectifs, parts élevée et faible à modérée, effectif minimal, notes invalides exclues."""
    avec = libelle("abonnement", "avec_abonnement")
    sans = libelle("abonnement", "sans_abonnement")
    soumissions = soumissions_de_test(
        nombre=9,
        abonnement=[avec] * 4 + [sans] * 4 + [avec],
        satisfaction_globale=["5", "4", "3", "2", "5", "5", "4", "1", "abc"],
        age=["20", "20", "20", "20", "30", "30", "30", "30", "30"],
        aisance_numerique=["5", "5", "5", "4", "3", "2", "1", "6", "1"],
    )

    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 4):
        tableau = exiger_dataframe_inchange(satisfaction_selon_profil, soumissions, "satisfaction_selon_profil")

    # Les cinq variables de profil de config.py, dans son ordre : l'âge entre par ses tranches, l'aisance numérique par ses cinq notes.
    variables_profil = [COLONNE_TRANCHE_AGE if variable == "age" else variable for variable in VARIABLES_PROFIL]
    assert variables_profil == [COLONNE_TRANCHE_AGE, "statut_professionnel", "zone_residence", "aisance_numerique", "abonnement"], (
        f"Variables de profil comparées : {variables_profil}."
    )
    assert tableau["variable"].drop_duplicates().tolist() == variables_profil, "Les variables de profil dans l'ordre de config.py."
    for variable in variables_profil:
        modalites = tableau.loc[tableau["variable"] == variable, "modalite"].tolist()
        exiger_tableau_comparaison(tableau, variable, modalites, f"satisfaction_selon_profil ({variable})", minimum=4)

    attendues = (
        sum(len(ORDRE_ORDINAL.get(v, CODES_REPONSES[v])) for v in VARIABLES_QUALITATIVES_PROFIL)
        + len(ETIQUETTES_TRANCHES_AGE) + (ECHELLE_MAX - ECHELLE_MIN + 1)
    )
    assert len(tableau) == attendues, f"Une ligne par groupe de chaque variable de profil ({len(tableau)} lignes, attendu {attendues})."
    assert not set(tableau["variable"]) & set(VARIABLES_USAGE), "Aucune variable d'usage dans la comparaison selon le profil."

    # Aisance numérique : une ligne par note de 1 à 5. Les lignes 0 à 2 ont la note 5 (satisfaction 5, 4, 3), la ligne 3 la note 4 (2),
    # la ligne 4 la note 3 (5), la ligne 5 la note 2 (5), la ligne 6 la note 1 (4) ; la ligne 7 (aisance 6, hors plage) et la ligne 8
    # (satisfaction invalide) ne sont comptées nulle part.
    aisance = tableau[tableau["variable"] == "aisance_numerique"].set_index("modalite")
    assert aisance.index.tolist() == [1, 2, 3, 4, 5], f"Une ligne par note de 1 à 5 : {aisance.index.tolist()}."
    assert aisance["effectif"].tolist() == [1, 1, 1, 1, 3], f"Effectifs par note d'aisance : {aisance['effectif'].tolist()}."
    assert aisance["part_elevee"].tolist() == [1.0, 1.0, 1.0, 0.0, 2 / 3], f"Parts élevées par note d'aisance : {aisance['part_elevee'].tolist()}."
    assert aisance.loc[5, "mediane"] == 4.0, "Médiane de la satisfaction pour la note d'aisance 5 : 5, 4 et 3."

    abonnement = tableau[tableau["variable"] == "abonnement"].set_index("modalite")
    assert abonnement.loc["avec_abonnement", "effectif"] == 4 and abonnement.loc["sans_abonnement", "effectif"] == 4, (
        "La note « abc » de la 9e observation est exclue : 4 observations avec abonnement (notes 5, 4, 3, 2) et 4 sans."
    )
    assert abonnement.loc["avec_abonnement", "part_elevee"] == 0.5 and abonnement.loc["sans_abonnement", "part_elevee"] == 0.75, (
        f"Part élevée : 2 sur 4 avec abonnement (5 et 4), 3 sur 4 sans (5, 5, 4) : {abonnement}."
    )
    assert (abonnement.loc["avec_abonnement", "mediane"], abonnement.loc["sans_abonnement", "mediane"]) == (3.5, 4.5), (
        f"Médiane de la satisfaction globale : 5, 4, 3, 2 avec abonnement (3,5) et 5, 5, 4, 1 sans abonnement (4,5) : {abonnement}."
    )
    assert (abonnement["comparable"] == "oui").all(), "Un groupe qui atteint exactement l'effectif minimal est comparable."

    age = tableau[tableau["variable"] == "tranche_age"].set_index("modalite")
    assert age.loc["18 à 24 ans", "effectif"] == 4 and age.loc["25 à 34 ans", "effectif"] == 4, (
        "Les tranches d'âge se calculent comme repartition_tranches_age ; la note invalide est exclue."
    )

    vide = tableau[(tableau["variable"] == "zone_residence") & (tableau["modalite"] == "rural")].iloc[0]
    assert vide["effectif"] == 0 and pd.isna(vide["mediane"]) and pd.isna(vide["part_elevee"]) and pd.isna(vide["part_faible_a_moderee"]), (
        "Un groupe sans observation a une médiane et des parts manquantes (pas 0 % : il n'y a rien à comparer)."
    )
    assert vide["comparable"] == "non", "Un groupe vide n'est pas comparable."

    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 5):
        trop_petits = satisfaction_selon_profil(soumissions)
    assert (trop_petits.loc[trop_petits["variable"] == "abonnement", "comparable"] == "non").all(), (
        "Un groupe d'un effectif juste inférieur au minimum n'est pas comparable."
    )

    sans_soumission = satisfaction_selon_profil(soumissions_vides())
    assert (sans_soumission["effectif"] == 0).all() and (sans_soumission["comparable"] == "non").all(), (
        "Sans observation, aucun groupe n'est comparable."
    )

    print("OK : satisfaction selon le profil (âge en tranches, aisance par note, forme commune, effectifs, médiane, parts, effectif minimal, notes invalides exclues, groupe vide).")


def test_satisfaction_selon_usage():
    """Satisfaction par groupe d'usage : équipement, fréquence et tranche de récence ; les nombres ne forment pas de groupes."""
    equipement = [libelle("equipement_numerique", code) for code in ["smartphone"] * 3 + ["ordinateur"] * 3 + ["les_deux"] * 2]
    frequence = [libelle("frequence_utilisation", code) for code in ORDRE_ORDINAL["frequence_utilisation"][:1] * 4 + ORDRE_ORDINAL["frequence_utilisation"][1:2] * 4]
    soumissions = soumissions_de_test(
        nombre=8,
        equipement_numerique=equipement,
        frequence_utilisation=frequence,
        satisfaction_globale=["5", "4", "1", "5", "2", "3", "abc", "4"],
        date_derniere_commande=dates_il_y_a([5, 40, 100, 200, 10, 35, 20, None]),
    )

    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 2):
        tableau = exiger_dataframe_inchange(satisfaction_selon_usage, soumissions, "satisfaction_selon_usage")

    # Les variables d'usage de config.py qui forment des groupes, dans son ordre : la récence entre par ses tranches ; le nombre de
    # commandes, le nombre de problèmes et la durée d'une session n'ont pas de tranches.
    variables_usage = ["equipement_numerique", "frequence_utilisation", COLONNE_TRANCHE_RECENCE]
    assert tableau["variable"].drop_duplicates().tolist() == variables_usage, f"Variables d'usage comparées : {tableau['variable'].drop_duplicates().tolist()}."
    assert not set(tableau["variable"]) & (set(VARIABLES_PROFIL) | set(VARIABLES_NUMERIQUES_USAGE)), (
        "Ni variable de profil ni nombre dans la comparaison selon l'usage."
    )
    modalites = {
        "equipement_numerique": list(CODES_REPONSES["equipement_numerique"].values()),
        "frequence_utilisation": ORDRE_ORDINAL["frequence_utilisation"],
        COLONNE_TRANCHE_RECENCE: ETIQUETTES_TRANCHES_RECENCE,
    }
    for variable, attendues in modalites.items():
        exiger_tableau_comparaison(tableau, variable, attendues, f"satisfaction_selon_usage ({variable})", minimum=2)
    assert len(tableau) == sum(len(attendues) for attendues in modalites.values()), "Une ligne par groupe de chaque variable d'usage."

    # Équipement : smartphone (lignes 0 à 2 : 5, 4, 1), ordinateur (lignes 3 à 5 : 5, 2, 3), les deux (ligne 6 invalide, ligne 7 : 4).
    equipements = tableau[tableau["variable"] == "equipement_numerique"].set_index("modalite")
    assert equipements["effectif"].to_dict() == {"smartphone": 3, "ordinateur": 3, "les_deux": 1}, f"Effectifs : {equipements['effectif'].to_dict()}."
    exiger_proche(equipements.loc["smartphone", "part_elevee"], 2 / 3, "Part élevée des utilisateurs de smartphone")
    exiger_proche(equipements.loc["ordinateur", "part_elevee"], 1 / 3, "Part élevée des utilisateurs d'ordinateur")
    assert equipements["comparable"].to_dict() == {"smartphone": "oui", "ordinateur": "oui", "les_deux": "non"}, (
        "Avec un effectif minimal de 2, un groupe d'une observation n'est pas comparable."
    )

    # Récence : lignes 0 et 4 (moins de 30 jours : 5, 2), 1 et 5 (30 à 89 jours : 4, 3), 2 (90 à 179 : 1), 3 (180 et plus : 5) ;
    # la ligne 6 a une satisfaction invalide et la ligne 7 n'a pas de récence : aucune n'est comptée.
    recence = tableau[tableau["variable"] == COLONNE_TRANCHE_RECENCE]
    assert recence["effectif"].tolist() == [2, 2, 1, 1], f"Effectifs par tranche de récence : {recence['effectif'].tolist()}."
    assert recence["mediane"].tolist() == [3.5, 3.5, 1.0, 5.0], f"Médianes par tranche de récence : {recence['mediane'].tolist()}."
    assert recence["part_elevee"].tolist() == [0.5, 0.5, 0.0, 1.0], f"Parts élevées par tranche de récence : {recence['part_elevee'].tolist()}."

    # Les groupes viennent de config.py à chaque appel.
    with mock.patch.multiple(analyse_descriptive, VARIABLES_USAGE=["equipement_numerique"]):
        seulement_equipement = satisfaction_selon_usage(soumissions)
    assert seulement_equipement["variable"].drop_duplicates().tolist() == ["equipement_numerique"], (
        "La comparaison selon l'usage suit VARIABLES_USAGE."
    )

    sans_soumission = satisfaction_selon_usage(soumissions_vides())
    assert (sans_soumission["effectif"] == 0).all() and (sans_soumission["comparable"] == "non").all(), (
        "Sans observation, aucun groupe n'est comparable."
    )
    assert sans_soumission[sans_soumission["variable"] == COLONNE_TRANCHE_RECENCE]["effectif"].tolist() == [0] * 4, (
        "Sans observation, quatre groupes de récence vides."
    )

    print("OK : satisfaction selon l'usage (équipement, fréquence, tranches de récence, effectif minimal, groupes vides, nombres sans groupes).")


def test_correlations_usage():
    """Corrélation de Spearman de la satisfaction globale avec les variables d'usage qui se comptent : nombres, durée et récence."""
    soumissions = soumissions_de_test(
        nombre=6,
        satisfaction_globale=["1", "2", "3", "4", "5", "4"],
        nombre_commandes_12_mois=["1", "2", "3", "4", "5", "abc"],
        nombre_problemes_12_mois=["5", "4", "3", "2", "1", "2"],
        date_derniere_commande=dates_il_y_a([5, 4, 3, 2, 1, None]),
    )
    tableau = exiger_dataframe_inchange(correlations_satisfaction_usage, soumissions, "correlations_satisfaction_usage")

    assert tableau.columns.tolist() == ["variable", "n", "rho", "qualification", "sens"], f"Colonnes : {tableau.columns.tolist()}."
    assert tableau["variable"].tolist() == [
        "nombre_commandes_12_mois", "duree_session_minutes", "nombre_problemes_12_mois", COLONNE_RECENCE_DERNIERE_COMMANDE,
    ], f"Les variables d'usage qui se comptent, dans l'ordre de config.py : {tableau['variable'].tolist()}."
    assert not set(tableau["variable"]) & set(VARIABLES_PROFIL), "Aucune variable de profil dans les corrélations d'usage."

    ligne = tableau.set_index("variable")
    # Commandes : 1 à 5 pour une satisfaction de 1 à 5 (rho = 1) ; la sixième valeur « abc » est écartée (5 couples).
    exiger_proche(ligne.loc["nombre_commandes_12_mois", "rho"], 1.0, "Corrélation du nombre de commandes")
    assert (ligne.loc["nombre_commandes_12_mois", "n"], ligne.loc["nombre_commandes_12_mois", "sens"]) == (5, "positive"), (
        f"Commandes : {ligne.loc['nombre_commandes_12_mois'].to_dict()}."
    )
    # Problèmes : 5 à 1 pour une satisfaction de 1 à 5, puis 2 pour 4 : les six soumissions comptent, rho négatif.
    assert ligne.loc["nombre_problemes_12_mois", "n"] == 6 and ligne.loc["nombre_problemes_12_mois", "sens"] == "négative", (
        f"Problèmes : {ligne.loc['nombre_problemes_12_mois'].to_dict()}."
    )
    # Récence : 5 à 1 jour pour une satisfaction de 1 à 5 (rho = -1) ; la sixième date est manquante (5 couples).
    exiger_proche(ligne.loc[COLONNE_RECENCE_DERNIERE_COMMANDE, "rho"], -1.0, "Corrélation de la récence")
    assert ligne.loc[COLONNE_RECENCE_DERNIERE_COMMANDE, "n"] == 5, "Une récence manquante est écartée."
    # Durée : la même valeur pour tous (valeur par défaut des soumissions de test) : corrélation non calculable.
    assert pd.isna(ligne.loc["duree_session_minutes", "rho"]) and ligne.loc["duree_session_minutes", "sens"] == TEXTE_NON_CALCULABLE, (
        f"Durée constante : corrélation non calculable : {ligne.loc['duree_session_minutes'].to_dict()}."
    )
    assert ligne.loc[COLONNE_RECENCE_DERNIERE_COMMANDE, "qualification"] == qualifier_correlation(-1.0), "Qualification de la récence."

    # Même résultat que la corrélation de la récence calculée seule.
    seule = correlation_satisfaction_recence(soumissions)
    exiger_proche(ligne.loc[COLONNE_RECENCE_DERNIERE_COMMANDE, "rho"], seule["rho"], "Récence : même corrélation que correlation_satisfaction_recence")

    sans_soumission = correlations_satisfaction_usage(soumissions_vides())
    assert sans_soumission["variable"].tolist() == tableau["variable"].tolist() and (sans_soumission["n"] == 0).all(), (
        "Sans observation : une ligne par variable, aucun couple."
    )
    assert sans_soumission["rho"].isna().all(), "Sans observation, aucune corrélation n'est calculable."

    print("OK : corrélations de la satisfaction globale avec l'usage (nombres, durée, récence ; couples invalides écartés, variable constante non calculable).")


def test_plus_grand_ecart_groupes():
    """Plus grand écart de satisfaction entre groupes comparables : choix, groupes non comparables ignorés, absence d'écart."""
    def ligne(variable, modalite, effectif, part, comparable="oui"):
        return {
            "variable": variable, "modalite": modalite, "effectif": effectif, "mediane": 4.0, "part_elevee": part,
            "part_faible_a_moderee": 1 - part, "comparable": comparable,
        }

    tableau = pd.DataFrame(
        [
            ligne("a", "a1", 50, 0.60), ligne("a", "a2", 40, 0.70),
            ligne("b", "b1", 50, 0.50), ligne("b", "b2", 45, 0.80), ligne("b", "b3", 10, 0.99, "non"),
            ligne("c", "c1", 60, 0.40), ligne("c", "c2", 5, 0.95, "non"),
        ]
    )
    ecart = plus_grand_ecart_groupes(tableau)

    assert (ecart["variable"], ecart["groupe_haut"], ecart["groupe_bas"]) == ("b", "b2", "b1"), (
        f"Le plus grand écart (0,30) est celui de b, entre b2 et b1 ; le groupe b3 (non comparable) est ignoré : {ecart}."
    )
    exiger_proche(ecart["ecart"], 0.30, "Écart de b")
    assert (ecart["effectif_haut"], ecart["effectif_bas"]) == (45, 50), f"Effectifs des deux groupes : {ecart}."

    egalite = pd.DataFrame([ligne("a", "a1", 50, 0.5), ligne("a", "a2", 50, 0.7), ligne("b", "b1", 50, 0.5), ligne("b", "b2", 50, 0.7)])
    assert plus_grand_ecart_groupes(egalite)["variable"] == "a", "À écart égal, la première variable est retenue."

    assert plus_grand_ecart_groupes(tableau[tableau["variable"] == "c"]) is None, (
        "Une variable avec un seul groupe comparable n'a pas d'écart."
    )
    assert plus_grand_ecart_groupes(tableau.iloc[0:0]) is None, "Sans groupe, aucun écart."

    print("OK : plus grand écart entre groupes (groupes non comparables ignorés, égalité, aucun écart).")


# ----------------------------------------------------------------------------------------
# 5. SERVICE CLIENT (NOTE_ASSISTANCE)
# ----------------------------------------------------------------------------------------

# 12 soumissions : 7 notes valides (5, 4, 4, 3, 1, 2, 5), 2 cellules vides et 3 valeurs invalides (abc, 6 et 3,5 non entière).
REPONSES_SERVICE_CLIENT = ["5", "4", "4", "3", "1", "2", "5", "abc", pd.NA, "6", "3,5", pd.NA]


def test_service_client():
    """Service client : note renseignée ou non, répartition des cinq notes et indicateurs calculés sur les seules notes renseignées."""
    echelle = list(range(ECHELLE_MIN, ECHELLE_MAX + 1))
    soumissions = soumissions_de_test(nombre=12, note_assistance=REPONSES_SERVICE_CLIENT)

    situations_note = exiger_dataframe_inchange(situations_note_service_client, soumissions, "situations_note_service_client")
    assert situations_note.columns.tolist() == ["situation", "effectif", "part"], f"Colonnes inattendues : {situations_note.columns.tolist()}."
    assert situations_note["situation"].tolist() == SITUATIONS_SERVICE_CLIENT, "Note renseignée, puis note non renseignée."
    assert situations_note["effectif"].tolist() == [7, 5], (
        "7 notes valides ; les 2 cellules vides et les 3 valeurs invalides (abc, 6, 3,5) ne sont pas des notes renseignées : "
        f"{situations_note['effectif'].tolist()}."
    )
    assert situations_note["effectif"].sum() == 12, "Les deux situations s'excluent : leurs effectifs font le nombre d'observations."
    assert situations_note["part"].tolist() == [7 / 12, 5 / 12], "Ici, la part est celle de toutes les observations (12)."

    repartition = exiger_dataframe_inchange(repartition_service_client, soumissions, "repartition_service_client")
    assert repartition.columns.tolist() == ["note", "niveau", "effectif", "part"], f"Colonnes inattendues : {repartition.columns.tolist()}."
    assert repartition["note"].tolist() == echelle, "Une ligne par note de 1 à 5, même sans observation."
    assert repartition["effectif"].tolist() == [1, 1, 1, 2, 2], f"Effectifs par note inattendus : {repartition['effectif'].tolist()}."
    assert repartition["niveau"].tolist() == [NIVEAU_FAIBLE] * 3 + [NIVEAU_ELEVE] * 2, (
        "Les notes 1 à 3 sont faibles à modérées, les notes 4 et 5 sont élevées."
    )
    assert repartition["part"].tolist() == [effectif / 7 for effectif in repartition["effectif"]], (
        "part = effectif / notes renseignées (7), et non / toutes les observations (12) : une note manquante n'est pas une mauvaise note."
    )
    exiger_proche(repartition["part"].sum(), 1.0, "Les parts des cinq notes font 100 %")

    indicateurs = exiger_dataframe_inchange(indicateurs_service_client, soumissions, "indicateurs_service_client")
    assert set(indicateurs) == {
        "n", "manquantes", "absence_autorisee", "mediane", "mode", "effectif_eleve", "part_elevee", "effectif_faible", "part_faible_a_moderee",
    }, f"Clés inattendues : {sorted(indicateurs)}."
    assert indicateurs["manquantes"] == 2 and indicateurs["absence_autorisee"] == "oui", (
        f"Deux cellules vides (les valeurs invalides ne sont pas des cellules vides) ; question facultative : {indicateurs}."
    )
    assert indicateurs["n"] == 7 and indicateurs["mediane"] == 4.0, f"Notes triées 1, 2, 3, 4, 4, 5, 5 : médiane 4 : {indicateurs}."
    assert indicateurs["mode"] == 4, f"4 et 5 sont aussi fréquents : le mode est la plus petite note : {indicateurs}."
    assert indicateurs["effectif_eleve"] == 4 and indicateurs["part_elevee"] == 4 / 7, (
        f"Notes 4 et 5 : 4 notes sur 7 renseignées (et non sur 12) : {indicateurs}."
    )
    assert indicateurs["effectif_faible"] == 3 and indicateurs["part_faible_a_moderee"] == 3 / 7, (
        f"Notes 1 à 3 : 3 notes sur 7 renseignées : {indicateurs}."
    )
    assert repartition.loc[repartition["niveau"] == NIVEAU_ELEVE, "effectif"].sum() == indicateurs["effectif_eleve"], (
        "L'effectif de satisfaction élevée doit être celui de la répartition."
    )

    # Même question que dans la section 1 : les deux calculs doivent toujours concorder.
    ligne = tableau_notes(soumissions).loc[COLONNE_SERVICE_CLIENT]
    assert ligne[echelle].tolist() == repartition["effectif"].tolist(), "Les effectifs doivent être ceux de tableau_notes."
    assert (ligne["mediane"], ligne["mode"]) == (indicateurs["mediane"], indicateurs["mode"]), (
        "La médiane et le mode doivent être ceux de tableau_notes."
    )

    # Une soumission sans note n'est pas une mauvaise note : en ajouter ne change ni la répartition ni les indicateurs.
    renseignees = soumissions_de_test(nombre=7, note_assistance=REPONSES_SERVICE_CLIENT[:7])
    assert repartition_service_client(renseignees).equals(repartition), (
        "Des observations sans note (vides ou invalides) ne doivent pas modifier la répartition des notes."
    )
    sans_manquantes = {cle: valeur for cle, valeur in indicateurs.items() if cle != "manquantes"}
    assert {cle: valeur for cle, valeur in indicateurs_service_client(renseignees).items() if cle != "manquantes"} == sans_manquantes, (
        "Des observations sans note ne doivent pas modifier les indicateurs (hors décompte des réponses manquantes)."
    )

    # Le seuil est celui de config.py : à 5, seules les deux notes de 5 sont élevées.
    with mock.patch.object(analyse_descriptive, "SEUIL_SATISFACTION", 5):
        assert indicateurs_service_client(soumissions)["effectif_eleve"] == 2, "Le seuil de config.py doit s'appliquer."
        assert repartition_service_client(soumissions)["niveau"].tolist() == [NIVEAU_FAIBLE] * 4 + [NIVEAU_ELEVE], (
            "Les niveaux doivent suivre le seuil de config.py."
        )

    # Aucune note renseignée : effectifs à zéro, mais médiane, mode et part de satisfaction manquants (jamais 0 %).
    aucune = soumissions_de_test(nombre=4)
    assert situations_note_service_client(aucune)["effectif"].tolist() == [0, 4], "Aucune note renseignée : 0 et 4."
    assert situations_note_service_client(aucune)["part"].tolist() == [0.0, 1.0], "Aucune note renseignée : 0 % et 100 %."
    assert repartition_service_client(aucune)["effectif"].tolist() == [0] * 5, "Aucune note renseignée : cinq effectifs à zéro."
    assert repartition_service_client(aucune)["part"].tolist() == [0.0] * 5, "Aucune note renseignée : aucune division par zéro."
    sans_note = indicateurs_service_client(aucune)
    assert sans_note["n"] == 0 and sans_note["effectif_eleve"] == 0 and sans_note["manquantes"] == 4, f"Aucune note renseignée : {sans_note}."
    assert pd.isna(sans_note["mediane"]) and pd.isna(sans_note["mode"]) and pd.isna(sans_note["part_elevee"]), (
        "Sans note, la médiane, le mode et la part de satisfaction élevée sont manquants (et non 0 %)."
    )
    assert pd.isna(sans_note["part_faible_a_moderee"]), "Sans note, la part faible à modérée est manquante (et non 0 %)."

    sans_soumission = soumissions_vides()
    assert situations_note_service_client(sans_soumission)["effectif"].tolist() == [0, 0], "Sans observation : deux effectifs à zéro."
    assert situations_note_service_client(sans_soumission)["part"].tolist() == [0.0, 0.0], "Sans observation : aucune division par zéro."
    assert indicateurs_service_client(sans_soumission)["n"] == 0, "Sans observation : aucune note."

    # La note du service client n'est jamais une dixième dimension de la grille : elle ne modifie pas la moyenne des neuf critères.
    assert COLONNE_SERVICE_CLIENT not in VARIABLES_GRILLE_EVALUATION, "La note du service client ne fait pas partie de la grille."
    assert COLONNE_SERVICE_CLIENT in VARIABLES_FACULTATIVES and COLONNE_SERVICE_CLIENT in VARIABLES_ORDINALES_LIKERT, (
        "La question du service client est facultative et de type Likert."
    )
    avec_note = soumissions_de_test(
        nombre=3, facilite_utilisation=["5", "4", "3"], satisfaction_globale=["5", "4", "3"], note_assistance=["1", "5", "3"]
    )
    sans_note_service = soumissions_de_test(
        nombre=3, facilite_utilisation=["5", "4", "3"], satisfaction_globale=["5", "4", "3"], note_assistance=[pd.NA] * 3
    )
    assert moyenne_criteres(avec_note).equals(moyenne_criteres(sans_note_service)), (
        "La note du service client ne doit pas entrer dans la moyenne des neuf critères."
    )
    assert matrice_spearman_criteres(avec_note).equals(matrice_spearman_criteres(sans_note_service)), (
        "La note du service client ne doit pas entrer dans la matrice des corrélations entre les neuf critères."
    )
    assert correlation_satisfaction_moyenne_criteres(avec_note) == correlation_satisfaction_moyenne_criteres(sans_note_service), (
        "La note du service client ne doit pas modifier le lien entre la satisfaction globale et la moyenne des critères."
    )

    print(
        "OK : service client (note renseignée ou non, cinq notes sur les seules notes renseignées, médiane, mode, part de satisfaction élevée, "
        "seuil de config.py, sans note, jamais dans la moyenne des neuf critères)."
    )


# 8 soumissions : note du service client renseignée aux lignes 0, 1, 4 et 7 ; la ligne 6 (« abc ») n'a pas de note valide.
# La satisfaction globale de la ligne 7 est une cellule vide : elle n'est comptée dans aucun groupe.
SATISFACTION_NOTE_ASSISTANCE = ["5", "2", "3", "4", "3", "1", "5", pd.NA]
NOTES_NOTE_ASSISTANCE = ["5", "2", pd.NA, pd.NA, "3", pd.NA, "abc", "4"]


def test_satisfaction_selon_a_note_assistance():
    """Satisfaction globale selon que la note du service client est renseignée ou non : deux groupes, effectif, médiane, parts, effectif minimal."""
    soumissions = soumissions_de_test(nombre=8, satisfaction_globale=SATISFACTION_NOTE_ASSISTANCE, note_assistance=NOTES_NOTE_ASSISTANCE)
    comparaison = exiger_dataframe_inchange(satisfaction_selon_a_note_assistance, soumissions, "satisfaction_selon_a_note_assistance")

    exiger_tableau_comparaison(
        comparaison, COLONNE_A_NOTE_ASSISTANCE, [SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE, SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE], "satisfaction_selon_a_note_assistance"
    )
    sans, avec = comparaison.iloc[0], comparaison.iloc[1]
    assert (sans["effectif"], avec["effectif"]) == (4, 3), (
        "Sans note : lignes 2, 3, 5 et 6 (« abc » n'est pas une note du service client) ; avec note : lignes 0, 1, 4 et 7, "
        "mais la satisfaction globale de la ligne 7 est vide : elle n'est comptée dans aucun groupe. "
        f"Obtenu : {sans['effectif']} et {avec['effectif']}."
    )
    assert (sans["mediane"], avec["mediane"]) == (3.5, 3.0), (
        f"Satisfaction globale 3, 4, 1, 5 sans note (médiane 3,5) et 5, 2, 3 avec note (médiane 3) : {sans['mediane']}, {avec['mediane']}."
    )
    assert (sans["part_elevee"], avec["part_elevee"]) == (2 / 4, 1 / 3), (
        f"Notes 4 et 5 : 2 sur 4 sans note, 1 sur 3 avec note : {sans['part_elevee']}, {avec['part_elevee']}."
    )
    assert (sans["part_faible_a_moderee"], avec["part_faible_a_moderee"]) == (2 / 4, 2 / 3), "Les notes de 1 à 3 font le complément."

    # L'effectif minimal de config.py est lu à chaque appel et inclus : à 4, le groupe de 4 est comparable, celui de 3 ne l'est pas.
    assert comparaison["comparable"].tolist() == ["non", "non"], "Avec 30 observations au minimum, aucun des deux groupes n'est comparable."
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 4):
        assert satisfaction_selon_a_note_assistance(soumissions)["comparable"].tolist() == ["oui", "non"], "Effectif minimal inclus."
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        assert satisfaction_selon_a_note_assistance(soumissions)["comparable"].tolist() == ["oui", "oui"], "Effectif minimal de 3."

    # Le seuil est celui de config.py : à 5, seules les notes de 5 sont élevées (1 sur 4 sans note, 1 sur 3 avec note).
    with mock.patch.object(analyse_descriptive, "SEUIL_SATISFACTION", 5):
        seuil = satisfaction_selon_a_note_assistance(soumissions)
        assert (seuil.loc[0, "part_elevee"], seuil.loc[1, "part_elevee"]) == (1 / 4, 1 / 3), "Le seuil de config.py doit s'appliquer."

    # Quand toutes les satisfactions sont valides, les deux groupes ont les effectifs des deux situations (sans note, puis avec).
    valides = soumissions_de_test(
        nombre=8, satisfaction_globale=["5", "2", "3", "4", "3", "1", "5", "2"], note_assistance=NOTES_NOTE_ASSISTANCE
    )
    situations_note = situations_note_service_client(valides)
    assert satisfaction_selon_a_note_assistance(valides)["effectif"].tolist() == [situations_note.loc[1, "effectif"], situations_note.loc[0, "effectif"]], (
        "Les groupes doivent compter les observations sans et avec note du service client."
    )

    # Aucune note renseignée : le groupe avec note est vide, ses indicateurs sont manquants (et non 0 %) et il n'est pas comparable.
    aucun = satisfaction_selon_a_note_assistance(soumissions_de_test(nombre=4))
    assert aucun.loc[0, "effectif"] == 4 and aucun.loc[1, "effectif"] == 0, f"Sans note du service client : tout le monde est dans le groupe sans note : {aucun}."
    exiger_tableau_comparaison(aucun, COLONNE_A_NOTE_ASSISTANCE, [SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE, SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE], "satisfaction_selon_a_note_assistance (sans note)")

    sans_soumission = satisfaction_selon_a_note_assistance(soumissions_vides())
    assert sans_soumission["effectif"].tolist() == [0, 0] and sans_soumission["comparable"].tolist() == ["non", "non"], (
        "Sans observation, les deux groupes sont vides et non comparables."
    )

    print("OK : satisfaction selon la note du service client renseignée ou non (forme commune, deux groupes, effectifs, médiane, parts, effectif minimal inclus, seuil de config.py, groupe vide).")


# ----------------------------------------------------------------------------------------
# 6. INTENTION DE RÉUTILISATION (INTENTION_REUTILISATION)
# ----------------------------------------------------------------------------------------

# 12 soumissions : 9 notes valides (1, 2, 2, 3, 4, 4, 4, 5, 5), une cellule vide et 2 valeurs invalides (abc, 6).
REPONSES_INTENTION = ["1", "2", "2", "3", "4", "4", "4", "5", "5", "abc", pd.NA, "6"]


def test_intention_reutilisation():
    """Intention de réutilisation : exclue des variables explicatives, mais décrite comme le service client (notes, groupes, Spearman)."""
    echelle = list(range(ECHELLE_MIN, ECHELLE_MAX + 1))

    assert COLONNE_INTENTION in COLONNES_EXCLUES, "L'intention de réutilisation est exclue des variables explicatives (config.py), mais étudiée ici."
    assert COLONNE_INTENTION in VARIABLES_ORDINALES_LIKERT and COLONNE_INTENTION not in VARIABLES_FACULTATIVES, (
        "La question sur l'intention de réutilisation est de type Likert et obligatoire."
    )
    assert COLONNE_INTENTION not in VARIABLES_GRILLE_EVALUATION, "L'intention de réutilisation ne fait pas partie des neuf critères de la grille."

    soumissions = soumissions_de_test(nombre=12, intention_reutilisation=REPONSES_INTENTION)
    repartition = exiger_dataframe_inchange(repartition_intention_reutilisation, soumissions, "repartition_intention_reutilisation")
    assert repartition.columns.tolist() == ["note", "niveau", "effectif", "part"], f"Colonnes inattendues : {repartition.columns.tolist()}."
    assert repartition["note"].tolist() == echelle, "Une ligne par note de 1 à 5, même sans observation."
    assert repartition["effectif"].tolist() == [1, 2, 1, 3, 2], (
        f"« abc », la cellule vide et 6 (hors plage) ne sont pas comptés : {repartition['effectif'].tolist()}."
    )
    assert repartition["niveau"].tolist() == [NIVEAU_FAIBLE] * 3 + [NIVEAU_ELEVE] * 2, "Les niveaux sont ceux de la satisfaction globale."
    assert repartition["part"].tolist() == [effectif / 9 for effectif in repartition["effectif"]], "part = effectif / notes valides (9)."

    indicateurs = exiger_dataframe_inchange(indicateurs_intention_reutilisation, soumissions, "indicateurs_intention_reutilisation")
    assert (indicateurs["n"], indicateurs["manquantes"], indicateurs["absence_autorisee"]) == (9, 1, "non"), (
        f"9 notes valides, une cellule vide, question obligatoire : {indicateurs}."
    )
    assert (indicateurs["mediane"], indicateurs["mode"]) == (4.0, 4), f"Médiane 4 ; la note 4 est la plus fréquente : {indicateurs}."
    assert (indicateurs["effectif_faible"], indicateurs["effectif_eleve"]) == (4, 5), f"Notes 1 à 3 : 4 ; notes 4 et 5 : 5 : {indicateurs}."
    assert (indicateurs["part_faible_a_moderee"], indicateurs["part_elevee"]) == (4 / 9, 5 / 9), f"Parts des deux niveaux : {indicateurs}."

    # Même question que dans la section 1 : les deux calculs doivent toujours concorder.
    ligne = tableau_notes(soumissions).loc[COLONNE_INTENTION]
    assert ligne[echelle].tolist() == repartition["effectif"].tolist(), "Les effectifs doivent être ceux de tableau_notes."
    assert (ligne["mediane"], ligne["mode"], ligne["manquantes"]) == (indicateurs["mediane"], indicateurs["mode"], indicateurs["manquantes"]), (
        "La médiane, le mode et les réponses manquantes doivent être ceux de tableau_notes."
    )

    # Satisfaction globale selon la note d'intention : la ligne 6 a une intention invalide, la ligne 7 une satisfaction vide.
    par_intention = soumissions_de_test(
        nombre=8,
        intention_reutilisation=["5", "5", "4", "4", "1", "1", "abc", "5"],
        satisfaction_globale=["5", "4", "5", "2", "1", "3", "5", pd.NA],
    )
    comparaison = exiger_dataframe_inchange(satisfaction_selon_intention, par_intention, "satisfaction_selon_intention")
    exiger_tableau_comparaison(comparaison, COLONNE_INTENTION, echelle, "satisfaction_selon_intention")
    assert comparaison["effectif"].tolist() == [2, 0, 0, 2, 2], (
        "Intention 1 : lignes 4 et 5 ; 4 : lignes 2 et 3 ; 5 : lignes 0 et 1 (la ligne 7 a une satisfaction vide). "
        f"L'intention invalide (ligne 6) n'est dans aucun groupe : {comparaison['effectif'].tolist()}."
    )
    assert comparaison["mediane"].fillna(-1).tolist() == [2.0, -1, -1, 3.5, 4.5], f"Médianes par note d'intention : {comparaison['mediane'].tolist()}."
    assert comparaison["part_elevee"].fillna(-1).tolist() == [0.0, -1, -1, 0.5, 1.0], (
        f"Part de satisfaction élevée par note d'intention : {comparaison['part_elevee'].tolist()}."
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 2):
        avec_minimum = satisfaction_selon_intention(par_intention)
    exiger_tableau_comparaison(avec_minimum, COLONNE_INTENTION, echelle, "satisfaction_selon_intention (effectif minimal de 2)", minimum=2)
    assert avec_minimum["comparable"].tolist() == ["oui", "non", "non", "oui", "oui"], "Effectif minimal inclus."

    sans_soumission = satisfaction_selon_intention(soumissions_vides())
    exiger_tableau_comparaison(sans_soumission, COLONNE_INTENTION, echelle, "satisfaction_selon_intention (sans observation)")
    assert (sans_soumission["effectif"] == 0).all(), "Sans observation, aucun groupe n'a d'observation."

    # Corrélation de Spearman entre la satisfaction globale et l'intention de réutilisation.
    notes = ["1", "2", "3", "4", "5"]
    montante = soumissions_de_test(nombre=5, satisfaction_globale=notes, intention_reutilisation=notes)
    resultat = exiger_dataframe_inchange(
        correlation_satisfaction_intention_reutilisation, montante, "correlation_satisfaction_intention_reutilisation"
    )
    assert set(resultat) == {"n", "rho", "qualification", "sens"}, f"Clés inattendues : {sorted(resultat)}."
    assert resultat["n"] == 5 and resultat["qualification"] == "forte" and resultat["sens"] == "positive", f"Résultat inattendu : {resultat}."
    exiger_proche(resultat["rho"], 1.0, "Satisfaction et intention qui montent ensemble")

    descendante = correlation_satisfaction_intention_reutilisation(
        soumissions_de_test(nombre=5, satisfaction_globale=notes, intention_reutilisation=notes[::-1])
    )
    exiger_proche(descendante["rho"], -1.0, "Satisfaction et intention inversées")
    assert descendante["sens"] == "négative" and descendante["qualification"] == "forte", f"Résultat inattendu : {descendante}."

    nulle = correlation_satisfaction_intention_reutilisation(
        soumissions_de_test(nombre=5, satisfaction_globale=notes, intention_reutilisation=["2", "4", "5", "4", "2"])
    )
    exiger_proche(nulle["rho"], 0.0, "Rangs sans lien")
    assert nulle["sens"] == "nulle" and nulle["qualification"] == qualifier_correlation(0.0), f"Corrélation nulle : {nulle}."

    incomplete = correlation_satisfaction_intention_reutilisation(
        soumissions_de_test(nombre=5, satisfaction_globale=notes, intention_reutilisation=["1", "2", pd.NA, "4", "abc"])
    )
    assert incomplete["n"] == 3, f"Une intention vide ou invalide est écartée : {incomplete['n']} couples (attendu 3)."

    constante = correlation_satisfaction_intention_reutilisation(soumissions_de_test(nombre=5))
    assert pd.isna(constante["rho"]) and constante["qualification"] == "non calculable" and constante["sens"] == "non calculable", (
        f"Des notes toutes identiques : corrélation non calculable : {constante}."
    )

    # L'intention n'entre jamais dans la moyenne des neuf critères.
    avec_intention = soumissions_de_test(nombre=3, facilite_utilisation=["5", "4", "3"], satisfaction_globale=["5", "4", "3"], intention_reutilisation=["1", "5", "3"])
    sans_intention = soumissions_de_test(nombre=3, facilite_utilisation=["5", "4", "3"], satisfaction_globale=["5", "4", "3"], intention_reutilisation=[pd.NA] * 3)
    assert moyenne_criteres(avec_intention).equals(moyenne_criteres(sans_intention)), (
        "L'intention de réutilisation ne doit pas entrer dans la moyenne des neuf critères."
    )

    print(
        "OK : intention de réutilisation (exclue des variables explicatives, cinq notes, médiane, mode, réponses manquantes, "
        "satisfaction selon la note, corrélation de Spearman, jamais dans la moyenne des neuf critères)."
    )


# ----------------------------------------------------------------------------------------
# 7. COMMENTAIRES LIBRES
# ----------------------------------------------------------------------------------------

@pytest.mark.usefixtures("themes_d_essai")
def test_normalisation_et_themes():
    """Repérage des thèmes : normalisation du texte, mots entiers, pluriels, plusieurs thèmes, lecture de config.py."""
    assert normaliser_commentaire("  Livraison RAPIDE !! ") == "livraison rapide", "Minuscules, ponctuation retirée, espaces simples."
    assert normaliser_commentaire("L'appli, très bien") == "l appli tres bien", "Apostrophe, virgule et accent."
    assert normaliser_commentaire("L’abonnement “Prime”") == "l abonnement prime", "Apostrophe et guillemets typographiques."
    assert normaliser_commentaire("Service après-vente [supprimé]") == "service apres vente supprime", "Trait d'union et crochets."
    assert normaliser_commentaire("Ça, garçon") == "ca garcon", "Cédille."

    base = {
        "Livraison rapide avec Prime étudiant, et les prix sont corrects": [
            "Livraison et colis", "Prix et promotions", "Abonnement Prime",
        ],
        "LIVRAISON RAPIDE": ["Livraison et colis"],
        "Les livraisons arrivent en retard": ["Livraison et colis"],
        "le service client est nul": ["Service client et assistance"],
        "Service après-vente efficace": ["Service client et assistance"],
        "SAV au top": ["Service client et assistance"],
        "La page d'accueil est trop chargée": ["Application et site"],
        "une application utile": ["Application et site"],
        "trop de pubs": ["Application et site"],
        "les promos du Black Friday": ["Prix et promotions"],
        "beaucoup de choix": ["Choix et qualité des produits"],
        "les vendeurs externes": ["Choix et qualité des produits"],
        "les livres pas chers": ["Prix et promotions"],
        "Prime vidéo": ["Abonnement Prime"],
    }
    for texte, themes in base.items():
        assert trouver_themes(texte) == themes, f"« {texte} » : {themes} attendu, obtenu {trouver_themes(texte)}."

    # Mots entiers : un mot-clé n'est jamais cherché à l'intérieur d'un autre mot.
    for texte, explication in (
        ("je cherche un produit", "« cher » dans « cherche » (mais « produit » est un mot-clé)"),
        ("les livres de cours", "« livre » n'est pas un mot-clé (livre ou livraison)"),
        ("un website", "« site » dans « website »"),
        ("des premiers jours", "« prime » dans « premiers »"),
        ("ras", "commentaire sans thème"),
        ("", "commentaire vide"),
    ):
        themes = trouver_themes(texte)
        if texte == "je cherche un produit":
            assert themes == ["Choix et qualité des produits"], f"{explication} : {themes}."
        else:
            assert themes == [], f"{explication} : aucun thème attendu, obtenu {themes}."

    # Les thèmes sortent dans l'ordre de config.py, quelle que soit leur place dans le texte.
    assert trouver_themes("prime puis livraison") == ["Livraison et colis", "Abonnement Prime"], (
        "Ordre de config.py, pas ordre du texte."
    )

    # Le repérage lit THEMES_COMMENTAIRES de config.py : changer les mots-clés change le résultat.
    with mock.patch.object(analyse_descriptive, "THEMES_COMMENTAIRES", {"Thème d'essai": ["zebre"]}):
        assert trouver_themes("un zebre rapide") == ["Thème d'essai"], "Le mot-clé du thème d'essai doit être repéré."
        assert trouver_themes("livraison rapide") == [], "Les mots-clés de config.py ne sont plus utilisés : aucun thème attendu."

    print("OK : repérage des thèmes (normalisation, mots entiers, pluriels, plusieurs thèmes, ordre de config.py, config.py lu à chaque appel).")


@pytest.mark.usefixtures("themes_d_essai")
def test_situations_commentaires():
    """Situations des commentaires (quatre cas qui s'excluent) et effectifs séparés de chaque question ouverte."""
    soumissions = soumissions_de_test(
        nombre=6,
        points_forts=["a", pd.NA, "b", pd.NA, "   ", "c"],
        points_faibles=[pd.NA, pd.NA, "d", "e", pd.NA, "f"],
    )
    situations = exiger_dataframe_inchange(situations_commentaires, soumissions, "situations_commentaires")

    assert situations["situation"].tolist() == SITUATIONS_COMMENTAIRES, "Les quatre situations, dans l'ordre prévu."
    assert situations["effectif"].tolist() == [2, 1, 1, 2], (
        "Aucun : ligne 1 et ligne 4 (une cellule d'espaces n'est pas un commentaire) ; forts seuls : ligne 0 ; "
        f"faibles seuls : ligne 3 ; les deux : lignes 2 et 5. Obtenu : {situations['effectif'].tolist()}."
    )
    assert situations["effectif"].sum() == 6, "Les quatre situations s'excluent : leurs effectifs font le nombre d'observations."
    assert situations["part"].tolist() == [effectif / 6 for effectif in situations["effectif"]], "part = effectif / observations."

    sans_soumission = situations_commentaires(soumissions_vides())
    assert sans_soumission["effectif"].tolist() == [0, 0, 0, 0] and sans_soumission["part"].tolist() == [0.0] * 4, (
        "Sans observation, effectifs et parts valent zéro."
    )

    # Les deux questions n'ont pas le même effectif : forts = lignes 0, 1 ; faibles = ligne 0 seule ; la cellule d'espaces n'est pas un commentaire.
    inegales = soumissions_de_test(
        nombre=5,
        points_forts=["a", "b", pd.NA, "  ", pd.NA],
        points_faibles=["c", pd.NA, pd.NA, pd.NA, pd.NA],
    )
    par_question = exiger_dataframe_inchange(commentaires_par_question, inegales, "commentaires_par_question")
    assert par_question.columns.tolist() == ["variable", "effectif", "part"], f"Colonnes inattendues : {par_question.columns.tolist()}."
    assert par_question["variable"].tolist() == VARIABLES_TEXTUELLES == list(NOMS_COMMENTAIRES), "Une ligne par question ouverte."
    assert par_question["effectif"].tolist() == [2, 1], f"Commentaires renseignés par question : {par_question['effectif'].tolist()}."
    assert par_question["part"].tolist() == [2 / 5, 1 / 5], "part = effectif / toutes les observations (5)."
    sans_commentaire = commentaires_par_question(soumissions_vides())
    assert sans_commentaire["effectif"].tolist() == [0, 0] and sans_commentaire["part"].tolist() == [0.0, 0.0], (
        "Sans observation, effectifs et parts valent zéro."
    )

    # Les deux comptages sont cohérents : forts = « forts seulement » + « les deux ».
    effectifs = situations.set_index("situation")["effectif"]
    forts_et_faibles = commentaires_par_question(soumissions).set_index("variable")["effectif"]
    assert forts_et_faibles["points_forts"] == effectifs["points forts seulement"] + effectifs["points forts et points faibles"], (
        "Les commentaires sur les points forts sont ceux des situations « points forts seulement » et « les deux »."
    )
    assert forts_et_faibles["points_faibles"] == effectifs["points faibles seulement"] + effectifs["points forts et points faibles"], (
        "Les commentaires sur les points faibles sont ceux des situations « points faibles seulement » et « les deux »."
    )

    print("OK : situations des commentaires (quatre cas exclusifs, cellule d'espaces ignorée) et effectifs séparés de chaque question.")


@pytest.mark.usefixtures("themes_d_essai")
def test_themes_commentaires():
    """Thèmes par colonne : effectifs, parts sur les commentaires renseignés et plusieurs thèmes."""
    soumissions = soumissions_de_test(
        nombre=4,
        points_forts=["Livraison rapide", "Prix et livraison", "super", pd.NA],
        points_faibles=["Trop de pubs", pd.NA, pd.NA, pd.NA],
    )
    tableau = exiger_dataframe_inchange(themes_commentaires, soumissions, "themes_commentaires")

    assert tableau.columns.tolist() == [
        "theme",
        "points_forts_effectif", "points_forts_part", "points_faibles_effectif", "points_faibles_part",
    ], f"Colonnes inattendues : {tableau.columns.tolist()}."
    assert tableau["theme"].tolist() == list(THEMES_ESSAI), "Les thèmes de config.py (ici, les thèmes d'essai), dans leur ordre."
    lignes = tableau.set_index("theme")
    assert lignes.loc["Livraison et colis", "points_forts_effectif"] == 2, "Deux commentaires sur trois parlent de livraison."
    assert lignes.loc["Prix et promotions", "points_forts_effectif"] == 1, (
        "« Prix et livraison » compte pour deux thèmes : le total des effectifs peut dépasser le nombre de commentaires."
    )
    exiger_proche(lignes.loc["Livraison et colis", "points_forts_part"], 2 / 3, "Part sur les 3 commentaires renseignés (pas sur 4 observations)")
    assert lignes.loc["Application et site", "points_faibles_effectif"] == 1, "« pubs » relève de l'application et du site."
    assert lignes.loc["Application et site", "points_faibles_part"] == 1.0, "Un seul commentaire renseigné, qui parle de ce thème."
    assert lignes["points_forts_effectif"].sum() == 3 > 2, "Les thèmes ne s'excluent pas."

    sans_commentaire = themes_commentaires(soumissions_de_test(nombre=2, points_forts=[pd.NA] * 2, points_faibles=[pd.NA] * 2))
    assert (sans_commentaire["points_forts_effectif"] == 0).all() and (sans_commentaire["points_forts_part"] == 0.0).all(), (
        "Sans commentaire renseigné, effectifs et parts valent zéro (aucune division par zéro)."
    )

    sans_theme = exiger_dataframe_inchange(commentaires_sans_theme, soumissions, "commentaires_sans_theme")
    assert sans_theme.columns.tolist() == [
        "variable", "n_renseignes", "effectif_sans_theme", "part_sans_theme",
        "effectif_sans_theme_connu", "effectif_a_examiner", "part_a_examiner",
    ], f"Colonnes inattendues : {sans_theme.columns.tolist()}."
    assert sans_theme["variable"].tolist() == VARIABLES_TEXTUELLES, "Une ligne par colonne de commentaires."
    assert sans_theme["n_renseignes"].tolist() == [3, 1] and sans_theme["effectif_sans_theme"].tolist() == [1, 0], (
        f"« super » n'a aucun thème : {sans_theme.to_dict('list')}."
    )
    exiger_proche(sans_theme.loc[0, "part_sans_theme"], 1 / 3, "Part sans thème sur les commentaires renseignés")
    assert sans_theme["effectif_sans_theme_connu"].tolist() == [1, 0] and sans_theme["effectif_a_examiner"].tolist() == [0, 0], (
        f"« super » ne nomme aucun sujet : il n'est pas à examiner. Obtenu : {sans_theme.to_dict('list')}."
    )

    # Réponses sans thème connu : réponse entière de COMMENTAIRES_SANS_THEME (casse, ponctuation et espaces ignorés) ou texte sans
    # lettre ni chiffre. Un commentaire avec un thème n'est jamais compté ; un commentaire sans thème et sans réponse de la liste
    # est à examiner, même s'il contient une réponse de la liste dans une phrase plus longue.
    controle = soumissions_de_test(
        nombre=8,
        points_forts=["Rien", "  Tout va bien !! ", "-", "ça dépend des jours", "livraison", "rien de rien du tout", pd.NA, "ras"],
        points_faibles=["???", "zébu", pd.NA, pd.NA, "rien", pd.NA, pd.NA, pd.NA],
    )
    reponses = exiger_dataframe_inchange(commentaires_sans_theme, controle, "commentaires_sans_theme (réponses sans thème connu)")
    assert reponses["n_renseignes"].tolist() == [7, 3], f"Commentaires renseignés : {reponses['n_renseignes'].tolist()}."
    assert reponses["effectif_sans_theme"].tolist() == [6, 3], (
        "Points forts : tous sauf « livraison » n'ont aucun thème ; points faibles : les trois n'en ont pas. "
        f"Obtenu : {reponses['effectif_sans_theme'].tolist()}."
    )
    assert reponses["effectif_sans_theme_connu"].tolist() == [4, 2], (
        "Points forts : « Rien », « Tout va bien », « - » et « ras » ; points faibles : « ??? » et « rien ». "
        f"Obtenu : {reponses['effectif_sans_theme_connu'].tolist()}."
    )
    assert reponses["effectif_a_examiner"].tolist() == [2, 1], (
        "À examiner = sans thème moins sans thème connu : « ça dépend des jours » et « rien de rien du tout » ; « zébu ». "
        f"Obtenu : {reponses['effectif_a_examiner'].tolist()}."
    )
    exiger_proche(reponses.loc[0, "part_a_examiner"], 2 / 7, "Part à examiner sur les commentaires renseignés")
    assert (reponses["effectif_sans_theme_connu"] + reponses["effectif_a_examiner"] == reponses["effectif_sans_theme"]).all(), (
        "Les commentaires sans thème sont soit sans thème connu, soit à examiner."
    )

    # La liste de config.py est lue à chaque appel.
    with mock.patch.object(analyse_descriptive, "COMMENTAIRES_SANS_THEME", ["zebu", "livraison"]):
        autre_liste = commentaires_sans_theme(controle)
    assert autre_liste["effectif_sans_theme_connu"].tolist() == [1, 2], (
        "Avec la liste d'essai [« zebu », « livraison »], seuls « - » (points forts), « ??? » et « zébu » (points faibles) sont sans thème connu "
        "nommé : « livraison » a un thème, il n'est donc pas un commentaire sans thème, même s'il figure dans la liste. "
        f"Obtenu : {autre_liste['effectif_sans_theme_connu'].tolist()}."
    )

    sans_commentaire = commentaires_sans_theme(soumissions_de_test(nombre=2, points_forts=[pd.NA] * 2, points_faibles=[pd.NA] * 2))
    assert sans_commentaire[["effectif_sans_theme", "effectif_sans_theme_connu", "effectif_a_examiner"]].to_numpy().sum() == 0 and (
        sans_commentaire["part_a_examiner"] == 0.0
    ).all(), "Sans commentaire renseigné, tout vaut zéro (aucune division par zéro)."

    print("OK : thèmes des commentaires (effectifs, parts sur les commentaires renseignés, plusieurs thèmes, sans thème).")


@pytest.mark.usefixtures("themes_d_essai")
def test_comparaison_themes_forts_faibles():
    """Comparaison des parts d'un thème dans les points forts et les points faibles : lecture, bornes de l'écart minimal."""
    # 10 commentaires renseignés par question. Parts dans les points forts / faibles (config.py : Livraison, Service client,
    # Application, Prix, Prime, Choix) : 0,5 / 0,3 ; 0,1 / 0,4 ; 0,2 / 0,2 ; 0,3 / 0,2 ; 0 / 0 ; 0,2 / 0,3.
    forts = [
        "livraison prix choix", "livraison prix", "livraison prix appli", "livraison sav", "livraison appli",
        "choix", "rien", "rien", "rien", "rien",
    ]
    faibles = [
        "livraison sav prix", "livraison sav prix choix", "livraison sav appli choix", "sav appli choix",
        "rien", "rien", "rien", "rien", "rien", "rien",
    ]
    soumissions = soumissions_de_test(nombre=10, points_forts=forts, points_faibles=faibles)
    tableau = exiger_dataframe_inchange(comparer_themes_forts_faibles, soumissions, "comparer_themes_forts_faibles")

    assert tableau.columns.tolist() == ["theme", "points_forts_part", "points_faibles_part", "ecart", "lecture"], (
        f"Colonnes inattendues : {tableau.columns.tolist()}."
    )
    assert tableau["theme"].tolist() == list(THEMES_ESSAI), "Les thèmes de config.py (ici, les thèmes d'essai), dans leur ordre."
    assert ECART_MINIMAL_THEMES_FORTS_FAIBLES == 0.10, "Le jeu de test suppose un écart minimal de 0,10 (config.py)."
    assert tableau["lecture"].tolist() == [
        LECTURE_THEME_FORT, LECTURE_THEME_FAIBLE, LECTURE_THEME_DEUX, LECTURE_THEME_FORT, LECTURE_THEME_AUCUN, LECTURE_THEME_FAIBLE,
    ], (
        "Livraison (+0,2) : fort ; service client (-0,3) : faible ; application (0) : dans les deux ; "
        "prix (+0,1, exactement l'écart minimal) : fort ; prime : non repéré ; "
        f"choix (-0,1, exactement l'écart minimal) : faible. Obtenu : {tableau['lecture'].tolist()}."
    )
    assert tableau["points_forts_part"].round(10).tolist() == [0.5, 0.1, 0.2, 0.3, 0.0, 0.2], (
        f"Part parmi les points forts : {tableau['points_forts_part'].tolist()}."
    )
    assert tableau["points_faibles_part"].round(10).tolist() == [0.3, 0.4, 0.2, 0.2, 0.0, 0.3], (
        f"Part parmi les points faibles : {tableau['points_faibles_part'].tolist()}."
    )
    exiger_proche(tableau.loc[0, "ecart"], 0.2, "Écart de la livraison (points forts moins points faibles)")
    exiger_proche(tableau.loc[1, "ecart"], -0.3, "Écart du service client")
    assert set(tableau["lecture"]) <= set(LECTURES_THEMES), "Chaque lecture est l'une des quatre lectures prévues."

    # Un thème cité d'un seul côté est lu de ce côté, même avec un petit écart ; l'écart minimal de config.py est lu à chaque appel.
    with mock.patch.object(analyse_descriptive, "ECART_MINIMAL_THEMES_FORTS_FAIBLES", 0.5):
        large = comparer_themes_forts_faibles(soumissions)
    assert large["lecture"].tolist() == [
        LECTURE_THEME_DEUX, LECTURE_THEME_DEUX, LECTURE_THEME_DEUX, LECTURE_THEME_DEUX, LECTURE_THEME_AUCUN, LECTURE_THEME_DEUX,
    ], f"Avec un écart minimal de 0,5, aucun écart n'est assez grand : {large['lecture'].tolist()}."
    # Prime est cité dans 1 point fort sur 10 et jamais dans les points faibles ; le service client l'est dans 1 point faible sur 10
    # et jamais dans les points forts : écart de 0,1 seulement, mais cités d'un seul côté.
    d_un_cote = soumissions_de_test(nombre=10, points_forts=["prime"] + ["rien"] * 9, points_faibles=["sav"] + ["rien"] * 9)
    with mock.patch.object(analyse_descriptive, "ECART_MINIMAL_THEMES_FORTS_FAIBLES", 0.5):
        petit = comparer_themes_forts_faibles(d_un_cote)
    petites = dict(zip(petit["theme"], petit["lecture"]))
    assert (petites["Abonnement Prime"], petites["Service client et assistance"]) == (LECTURE_THEME_FORT, LECTURE_THEME_FAIBLE), (
        "Un thème cité seulement dans les points forts (ou seulement dans les points faibles) est lu comme tel, même avec un petit écart : "
        f"{petites}."
    )

    aucun = comparer_themes_forts_faibles(soumissions_de_test(nombre=2, points_forts=[pd.NA] * 2, points_faibles=[pd.NA] * 2))
    assert (aucun["lecture"] == LECTURE_THEME_AUCUN).all() and (aucun["ecart"] == 0.0).all(), (
        "Sans commentaire renseigné, aucun thème n'est repéré (et aucune division par zéro)."
    )

    print("OK : comparaison des thèmes entre points forts et points faibles (lecture, bornes de l'écart minimal, thème d'un seul côté, aucun thème).")


@pytest.mark.usefixtures("themes_d_essai")
def test_satisfaction_selon_theme():
    """Satisfaction globale selon qu'un thème est repéré ou non : seuls les répondants qui ont commenté, une variable par thème et question."""
    # Points forts : lignes 0, 1, 2, 4, 5 ont commenté (la ligne 3 n'a pas écrit de points forts). La satisfaction de la ligne 5 est invalide.
    soumissions = soumissions_de_test(
        nombre=6,
        points_forts=["livraison", "livraison", "rien", pd.NA, "prix", "livraison"],
        points_faibles=[pd.NA, "sav", pd.NA, "sav", pd.NA, pd.NA],
        satisfaction_globale=["5", "4", "2", "3", "1", "abc"],
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 2):
        tableau = exiger_dataframe_inchange(satisfaction_selon_theme, soumissions, "satisfaction_selon_theme")

    themes = list(THEMES_ESSAI)
    variables = [f"{theme} ({NOMS_COMMENTAIRES[colonne]})" for colonne in VARIABLES_TEXTUELLES for theme in themes]
    assert len(tableau) == 2 * len(variables), "Deux groupes (repéré, non repéré) par thème et par question."
    assert tableau["variable"].drop_duplicates().tolist() == variables, "Les questions, puis les thèmes dans l'ordre de config.py."
    for variable in variables:
        exiger_tableau_comparaison(
            tableau, variable, [GROUPE_THEME_REPERE, GROUPE_THEME_NON_REPERE], f"satisfaction_selon_theme ({variable})", minimum=2
        )

    par_variable = tableau.set_index(["variable", "modalite"])
    livraison = par_variable.loc["Livraison et colis (points forts)"]
    assert (livraison.loc[GROUPE_THEME_REPERE, "effectif"], livraison.loc[GROUPE_THEME_NON_REPERE, "effectif"]) == (2, 2), (
        "Repéré : lignes 0 et 1 (la ligne 5 a une satisfaction invalide) ; non repéré : lignes 2 et 4. "
        "La ligne 3, sans commentaire sur les points forts, n'est dans aucun groupe : ne pas écrire n'est pas ne pas parler du thème."
    )
    assert (livraison.loc[GROUPE_THEME_REPERE, "mediane"], livraison.loc[GROUPE_THEME_NON_REPERE, "mediane"]) == (4.5, 1.5), (
        f"Médianes : 5 et 4 (repéré), 2 et 1 (non repéré) : {livraison}."
    )
    assert (livraison.loc[GROUPE_THEME_REPERE, "part_elevee"], livraison.loc[GROUPE_THEME_NON_REPERE, "part_elevee"]) == (1.0, 0.0), (
        f"Part de satisfaction élevée : 2 sur 2 (repéré), 0 sur 2 (non repéré) : {livraison}."
    )
    prix = par_variable.loc["Prix et promotions (points forts)"]
    assert (prix.loc[GROUPE_THEME_REPERE, "effectif"], prix.loc[GROUPE_THEME_NON_REPERE, "effectif"]) == (1, 3), (
        f"Prix repéré : ligne 4 ; non repéré : lignes 0, 1 et 2 (4 commentateurs, dont 1 sans satisfaction valide : ligne 5) : {prix}."
    )
    service = par_variable.loc["Service client et assistance (points faibles)"]
    assert (service.loc[GROUPE_THEME_REPERE, "effectif"], service.loc[GROUPE_THEME_NON_REPERE, "effectif"]) == (2, 0), (
        "Les deux commentaires sur les points faibles parlent du service client : le groupe non repéré est vide."
    )
    assert pd.isna(service.loc[GROUPE_THEME_NON_REPERE, "part_elevee"]) and service.loc[GROUPE_THEME_NON_REPERE, "comparable"] == "non", (
        "Un groupe vide a des parts manquantes et n'est pas comparable."
    )
    jamais = par_variable.loc["Abonnement Prime (points forts)"]
    assert jamais.loc[GROUPE_THEME_REPERE, "effectif"] == 0 and jamais.loc[GROUPE_THEME_NON_REPERE, "effectif"] == 4, (
        "Un thème jamais repéré : tous les commentateurs sont dans le groupe non repéré."
    )

    # Les deux groupes d'une question comptent les mêmes répondants pour tous les thèmes.
    for colonne in VARIABLES_TEXTUELLES:
        totaux = {
            tableau[tableau["variable"] == f"{theme} ({NOMS_COMMENTAIRES[colonne]})"]["effectif"].sum() for theme in themes
        }
        assert len(totaux) == 1, f"Pour {colonne}, repéré + non repéré doit donner le même effectif pour tous les thèmes : {totaux}."

    sans_soumission = satisfaction_selon_theme(soumissions_vides())
    assert (sans_soumission["effectif"] == 0).all() and (sans_soumission["comparable"] == "non").all(), "Sans observation, aucun groupe n'est comparable."
    sans_commentaire = satisfaction_selon_theme(soumissions_de_test(nombre=3, points_forts=[pd.NA] * 3, points_faibles=[pd.NA] * 3))
    assert (sans_commentaire["effectif"] == 0).all(), "Sans commentaire renseigné, aucun répondant n'est comparé."

    print("OK : satisfaction selon les thèmes des commentaires (seuls les commentateurs, groupes repéré et non repéré, satisfaction invalide exclue, groupe vide).")


@pytest.mark.usefixtures("themes_d_essai")
def test_aucun_texte_de_commentaire():
    """Aucun résultat, tableau ou phrase, ne montre le texte d'un commentaire."""
    secrets = ["ZQXJ4 secret livraison", "Jean Dupont trouve le prix cher", "mot inedit zorglub"]
    soumissions = soumissions_de_test(
        nombre=4,
        points_forts=[secrets[0], secrets[1], pd.NA, pd.NA],
        points_faibles=[pd.NA, secrets[2], "colis perdu", pd.NA],
    )
    mots_distinctifs = ["ZQXJ4", "Dupont", "zorglub", *secrets]

    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 1):
        resultats = [
            situations_commentaires(soumissions),
            commentaires_par_question(soumissions),
            themes_commentaires(soumissions),
            comparer_themes_forts_faibles(soumissions),
            satisfaction_selon_theme(soumissions),
            commentaires_sans_theme(soumissions),
            satisfaction_selon_profil(soumissions),
            satisfaction_selon_a_note_assistance(soumissions),
            satisfaction_selon_intention(soumissions),
            tableau_notes(soumissions),
            tableau_qualitatives(soumissions),
            statistiques_numeriques(soumissions),
            rediger_constats(soumissions),
            *rediger_constats(soumissions).values(),
        ]

    exiger_sans_texte(resultats, mots_distinctifs, "Résultats de l'analyse descriptive")
    assert any("ZQXJ4" in str(valeur) for valeur in soumissions["points_forts"].dropna()), (
        "Contrôle du contrôle : le texte secret est bien dans le DataFrame de départ."
    )

    print("OK : aucun texte de commentaire dans les tableaux ni dans les constats (effectifs et parts seulement).")


# ----------------------------------------------------------------------------------------
# 7 bis. THÈMES DE CONFIG.PY
# ----------------------------------------------------------------------------------------

def test_themes_de_config():
    """Les vrais thèmes de config.py : chaque mot-clé est repéré, et des cas précis donnent les thèmes attendus."""
    # Chaque mot-clé, écrit seul, doit faire repérer son thème : il est bien trouvé comme mot entier après la normalisation.
    for theme, mots_cles in THEMES_COMMENTAIRES.items():
        for mot in mots_cles:
            assert theme in trouver_themes(mot), f"Le mot-clé « {mot} » devrait faire repérer le thème « {theme} »."

    assert len(THEMES_COMMENTAIRES) == 12, "La nomenclature retenue compte douze thèmes, communs aux points forts et aux points faibles."
    livraison, service, produits, variete, recherche, avis, prix, prime, site, publicite, confiance, impact = THEMES_COMMENTAIRES
    cas = {
        # Les quatre exemples d'affectation de la nomenclature : plusieurs thèmes quand le commentaire aborde plusieurs sujets.
        "Mon colis est arrivé abîmé": [livraison],
        "Mon colis est arrivé abîmé et Amazon a refusé de me rembourser": [livraison, service],
        "Le livreur a laissé mon colis sous la pluie, le produit était endommagé": [livraison],
        "Le produit était cassé et le vendeur refuse de le remplacer": [service, produits],
        # Vendeurs tiers, arnaques, non-conformité, remboursement, Prime Video, faux avis.
        "les vendeurs tiers ne répondent pas": [produits],
        "trop d'arnaques et de contrefaçons": [produits],
        "la description n'est pas conforme": [produits],
        "les photos ne correspondent pas à l'article": [produits],
        "des faux mails qui imitent Amazon": [confiance],
        "beaucoup de faux avis": [avis],
        "les avis aident à choisir": [avis],
        "le remboursement a pris trois semaines": [service],
        "Prime Video et musique": [prime],
        "livraison gratuite avec Prime": [livraison, prime],
        # Un thème par commentaire simple.
        "livraison en retard": [livraison],
        "le colis est perdu": [livraison],
        "colis livrés abîmés": [livraison],
        "j'habite à la campagne": [livraison],
        "qualité du service": [service],
        "le SAV est joignable": [service],
        "retours gratuits": [service],
        "un service rapide": [service],
        "la qualité des produits varie": [produits],
        "des vendeurs pas fiables": [produits, confiance],
        "on trouve de tout": [variete],
        "j'achète des livres": [variete],
        "la recherche est mauvaise": [recherche],
        "le moteur de recherche est nul": [recherche],
        "les filtres sont pratiques": [recherche, site],
        "on trouve vite ce qu'on cherche": [variete, recherche],
        "des résultats sponsorisés dans la recherche": [recherche, publicite],
        "produit en rupture de stock": [variete],
        "les prix changent": [prix],
        "des promos toute l'année": [prix],
        "les frais de port": [prix],
        "l'abonnement a augmenté": [prime],
        "l'essai gratuit se termine": [prime],
        "la page d'accueil est lourde": [site],
        "c'est pratique": [site],
        "trop de notifications": [publicite],
        "paiement sécurisé": [confiance],
        "des emballages trop grands": [impact],
        "colis bien emballé": [livraison],
        "l'impact écologique": [impact],
        # Sans thème.
        "rien": [],
        "pas de souci": [],
        "rapide": [],
        "": [],
    }
    for texte, attendus in cas.items():
        assert trouver_themes(texte) == attendus, f"« {texte} » : {attendus} attendu, obtenu {trouver_themes(texte)}."

    vus = {theme for attendus in cas.values() for theme in attendus}
    assert vus == set(THEMES_COMMENTAIRES), (
        f"Chaque thème de config.py doit avoir un cas de test : manquants {sorted(set(THEMES_COMMENTAIRES) - vus)}."
    )

    # « livre » (livre ou livraison), « gratuit » (essai gratuit) et les qualificatifs de vitesse seuls sont ambigus : pas des mots-clés.
    tous = {mot for mots_cles in THEMES_COMMENTAIRES.values() for mot in mots_cles}
    assert not ({"livre", "gratuit", "rapide", "rapidite", "vite"} & tous), "Ces mots seuls sont ambigus : ils ne sont pas des mots-clés."

    # Les réponses sans thème connu ne contiennent aucun thème : elles ne peuvent pas être un thème manqué.
    for reponse in COMMENTAIRES_SANS_THEME:
        assert trouver_themes(reponse) == [], f"La réponse sans thème connu « {reponse} » ne doit faire repérer aucun thème."

    print(
        f"OK : thèmes de config.py ({len(THEMES_COMMENTAIRES)} thèmes, chaque mot-clé repéré, {len(cas)} cas dont les quatre exemples "
        "d'affectation, vendeurs tiers, arnaques, non-conformité, remboursement, Prime Video et faux avis ; réponses sans thème connu sans thème)."
    )


# ----------------------------------------------------------------------------------------
# 7 bis. RÉCENCE DE LA DERNIÈRE COMMANDE ET RELATION DES VARIABLES CANDIDATES
# ----------------------------------------------------------------------------------------

def date_il_y_a(jours):
    """Date de la dernière commande, au format du CSV, située ce nombre de jours avant le 10/11/2026, jour d'observation des jeux de test.

    Un nombre négatif donne une date postérieure à la soumission. Le calcul est fait ici, sans passer par le module testé.
    """
    return (date(2026, 11, 10) - timedelta(days=jours)).strftime(FORMAT_DATE)


def dates_il_y_a(jours):
    """Liste de dates de dernière commande (voir date_il_y_a) ; None donne une date manquante."""
    return [pd.NA if nombre is None else date_il_y_a(nombre) for nombre in jours]


def test_recence():
    """Récence de la dernière commande : calcul en jours, dates postérieures, indicateurs, tranches, satisfaction, corrélation."""
    # Récence = jour de soumission moins jour de la dernière commande ; une date postérieure donne un nombre négatif.
    jours = [0, 1, 10, -1, None, 92]
    soumissions = soumissions_de_test(nombre=6, date_derniere_commande=dates_il_y_a(jours))
    recence = exiger_dataframe_inchange(recence_derniere_commande, soumissions, "recence_derniere_commande")
    assert recence.name == COLONNE_RECENCE_DERNIERE_COMMANDE and recence.index.equals(soumissions.index), (
        "La récence porte le nom de config.py et l'index des observations."
    )
    assert recence.fillna(-999).tolist() == [0, 1, 10, -1, -999, 92], f"Récences : {recence.tolist()}."

    # L'heure de la soumission ne change pas le nombre de jours : seule compte la date.
    heures = soumissions_de_test(
        nombre=4,
        horodateur=["10/11/2026 23:59:59", "11/11/2026 00:00:01", "10/11/2026 00:00:01", "10/11/2026 12:00:00"],
        date_derniere_commande=["10/11/2026", "10/11/2026", "11/11/2026", "09/11/2026"],
    )
    assert recence_derniere_commande(heures).tolist() == [0, 1, -1, 1], "Seule la date compte, pas l'heure de l'observation."

    # Indicateurs : récences valides 0, 1, 10 et 92 ; une manquante ; une postérieure (écartée, comptée à part).
    # Q1 = 0,75 et Q3 = 30,5 (interpolation linéaire) ; seuil des valeurs extrêmes = 30,5 + 1,5 x (30,5 - 0,75) = 75,125 ; 92 le dépasse.
    indicateurs = exiger_dataframe_inchange(indicateurs_recence, soumissions, "indicateurs_recence")
    attendu = {"n": 4, "manquantes": 1, "posterieures": 1, "minimum": 0, "q1": 0.75, "mediane": 5.5, "q3": 30.5, "maximum": 92,
               "seuil_valeurs_extremes": 75.125, "effectif_valeurs_extremes": 1}
    assert list(indicateurs) == list(attendu), f"Indicateurs : {list(indicateurs)}."
    for nom, valeur in attendu.items():
        exiger_proche(indicateurs[nom], valeur, f"Indicateur de récence « {nom} »")

    # Une valeur égale au seuil n'est pas extrême : récences 0, 0, 0, 4 et 10 (Q1 = 0, Q3 = 4, seuil = 4 + 1,5 x 4 = 10), puis 11 le dépasse.
    egal_au_seuil = indicateurs_recence(soumissions_de_test(nombre=5, date_derniere_commande=dates_il_y_a([0, 0, 0, 4, 10])))
    assert (egal_au_seuil["seuil_valeurs_extremes"], egal_au_seuil["effectif_valeurs_extremes"]) == (10.0, 0), (
        f"10 est égal au seuil : il n'est pas une valeur extrême. Obtenu : {egal_au_seuil}."
    )
    au_dessus = indicateurs_recence(soumissions_de_test(nombre=5, date_derniere_commande=dates_il_y_a([0, 0, 0, 4, 11])))
    assert au_dessus["effectif_valeurs_extremes"] == 1, f"11 dépasse le seuil de 10 : {au_dessus}."

    sans_recence = indicateurs_recence(soumissions_de_test(nombre=3, date_derniere_commande=[pd.NA] * 3))
    assert (sans_recence["n"], sans_recence["manquantes"], sans_recence["effectif_valeurs_extremes"]) == (0, 3, 0), (
        f"Sans récence calculable : {sans_recence}."
    )
    assert pd.isna(sans_recence["mediane"]) and pd.isna(sans_recence["maximum"]), "Sans récence valide, les indicateurs de position sont manquants."
    vide = indicateurs_recence(soumissions_vides())
    assert (vide["n"], vide["manquantes"], vide["posterieures"]) == (0, 0, 0), f"Sans observation : {vide}."

    # Tranches : une borne appartient à la tranche supérieure (30 jours est dans « 30 à 89 jours »).
    limites = soumissions_de_test(
        nombre=10, date_derniere_commande=dates_il_y_a([0, 29, 30, 89, 90, 179, 180, 5000, -3, None])
    )
    repartition = exiger_dataframe_inchange(repartition_tranches_recence, limites, "repartition_tranches_recence")
    assert repartition.columns.tolist() == ["tranche", "effectif", "part"], f"Colonnes : {repartition.columns.tolist()}."
    assert repartition["tranche"].tolist() == ETIQUETTES_TRANCHES_RECENCE + ["sans_tranche"], "Tranches de config.py, puis « sans_tranche »."
    assert repartition["effectif"].tolist() == [2, 2, 2, 2, 2], (
        f"0 et 29 ; 30 et 89 ; 90 et 179 ; 180 et 5000 ; la date postérieure et la date manquante sans tranche : {repartition['effectif'].tolist()}."
    )
    assert repartition["part"].tolist()[:4] == [0.25] * 4 and pd.isna(repartition["part"].iloc[4]), (
        "Parts sur les 8 observations qui ont une récence valide ; « sans_tranche » (2 observations) n'a pas de part."
    )
    sans_soumission = repartition_tranches_recence(soumissions_vides())["part"]
    assert sans_soumission.iloc[:4].tolist() == [0.0] * 4 and pd.isna(sans_soumission.iloc[4]), "Sans observation : aucune division par zéro."

    # Les bornes et les étiquettes sont lues dans config.py à chaque appel.
    with mock.patch.multiple(
        analyse_descriptive, BORNES_TRANCHES_RECENCE_JOURS=[0, 10, float("inf")], ETIQUETTES_TRANCHES_RECENCE=["court", "long"]
    ):
        essai = repartition_tranches_recence(soumissions_de_test(nombre=3, date_derniere_commande=dates_il_y_a([5, 10, 400])))
    assert essai["tranche"].tolist() == ["court", "long", "sans_tranche"] and essai["effectif"].tolist() == [1, 2, 0], (
        f"Avec des bornes d'essai (0, 10), 5 jours est « court », 10 et 400 jours sont « long » : {essai.to_dict('list')}."
    )

    # Satisfaction globale par tranche : lignes 0 et 4 (moins de 30 jours), 1 et 5 (30 à 89), 2 (90 à 179), 3 (180 et plus) ;
    # la ligne 6 a une satisfaction invalide, la ligne 7 n'a pas de récence : aucune n'est comptée.
    selon_tranche = soumissions_de_test(
        nombre=8,
        satisfaction_globale=["5", "4", "2", "3", "5", "1", "abc", "4"],
        date_derniere_commande=dates_il_y_a([5, 40, 100, 200, 10, 35, 20, None]),
    )
    usage = exiger_dataframe_inchange(satisfaction_selon_usage, selon_tranche, "satisfaction_selon_usage")
    comparaison = usage[usage["variable"] == COLONNE_TRANCHE_RECENCE].reset_index(drop=True)
    exiger_tableau_comparaison(usage, COLONNE_TRANCHE_RECENCE, ETIQUETTES_TRANCHES_RECENCE, "satisfaction_selon_usage (récence)")
    assert comparaison["effectif"].tolist() == [2, 2, 1, 1], f"Effectifs : {comparaison['effectif'].tolist()}."
    assert comparaison["mediane"].tolist() == [5.0, 2.5, 2.0, 3.0], f"Médianes : {comparaison['mediane'].tolist()}."
    assert comparaison["part_elevee"].tolist() == [1.0, 0.5, 0.0, 0.0], f"Parts de satisfaction élevée : {comparaison['part_elevee'].tolist()}."
    assert comparaison["comparable"].tolist() == ["non"] * 4, "Aucune tranche n'a 30 observations."

    # Corrélation : plus la commande est ancienne, plus la satisfaction baisse (rho = -1) ; une date postérieure ou manquante est écartée.
    correlee = soumissions_de_test(
        nombre=7,
        satisfaction_globale=["5", "4", "3", "2", "1", "4", "3"],
        date_derniere_commande=dates_il_y_a([1, 2, 3, 4, 5, -2, None]),
    )
    correlation = exiger_dataframe_inchange(correlation_satisfaction_recence, correlee, "correlation_satisfaction_recence")
    assert (correlation["n"], correlation["qualification"], correlation["sens"]) == (5, "forte", "négative"), f"Corrélation : {correlation}."
    exiger_proche(correlation["rho"], -1.0, "Corrélation de Spearman de la satisfaction et de la récence")
    inverse = soumissions_de_test(
        nombre=5, satisfaction_globale=["5", "4", "3", "2", "1"], date_derniere_commande=dates_il_y_a([5, 4, 3, 2, 1])
    )
    exiger_proche(correlation_satisfaction_recence(inverse)["rho"], 1.0, "Corrélation positive")
    constante = correlation_satisfaction_recence(soumissions_de_test(nombre=4))
    assert pd.isna(constante["rho"]) and constante["n"] == 4 and constante["sens"] == "non calculable", (
        f"Récence identique pour tous : corrélation non calculable : {constante}."
    )

    # Chaîne complète CSV -> DataFrame -> nettoyage -> récence : le nettoyage neutralise la date postérieure à la soumission, la récence
    # est alors manquante (et non négative) ; une date valide garde sa récence. Le DataFrame de départ n'est pas modifié.
    avant_nettoyage = soumissions_de_test(nombre=3, date_derniere_commande=["11/11/2026", "01/11/2026", "10/11/2026"])
    assert recence_derniere_commande(avant_nettoyage).tolist() == [-1, 9, 0], "Avant nettoyage, la date postérieure donne une récence négative."
    nettoyees, _ = nettoyer_soumissions(avant_nettoyage)
    assert recence_derniere_commande(nettoyees).fillna(-999).tolist() == [-999, 9, 0], (
        f"Après nettoyage, la date postérieure est neutralisée : récence manquante. Obtenu : {recence_derniere_commande(nettoyees).tolist()}."
    )
    assert indicateurs_recence(nettoyees)["posterieures"] == 0 and indicateurs_recence(nettoyees)["manquantes"] == 1, (
        "Après nettoyage, plus aucune date postérieure : elle devient une récence manquante."
    )

    print("OK : récence de la dernière commande (jours, dates postérieures, indicateurs, tranches, satisfaction par tranche, corrélation, chaîne avec le nettoyage).")


def jeu_relations():
    """Six observations dont les relations avec la satisfaction globale se calculent à la main (les lignes 0 à 4 comptent, la ligne 5 non).

    Satisfaction globale 1, 2, 3, 4, 5 puis une valeur invalide. Les variables non modifiées sont constantes (corrélation non calculable).
    """
    return soumissions_de_test(
        nombre=6,
        satisfaction_globale=["1", "2", "3", "4", "5", "abc"],
        facilite_utilisation=["1", "2", "3", "4", "5", "3"],
        disponibilite=["5", "4", "3", "2", "1", "3"],
        note_assistance=["4", pd.NA, "2", pd.NA, "1", "3"],
        nombre_commandes_12_mois=["1", "5", "10", "20", "3", "abc"],
        nombre_problemes_12_mois=["5", "3", "4", "1", "0", "2"],
        frequence_utilisation=[
            libelle("frequence_utilisation", code)
            for code in ("occasionnelle", "mensuelle", "plusieurs_par_mois", "quotidienne", "quotidienne", "occasionnelle")
        ],
        equipement_numerique=[
            libelle("equipement_numerique", code)
            for code in ("smartphone", "smartphone", "ordinateur", "ordinateur", "ordinateur", "smartphone")
        ],
        date_derniere_commande=dates_il_y_a([30, 20, 10, 5, 1, -1]),
    )


def test_formulations_des_ecarts():
    """Formulation des écarts en points et des modalités ambiguës : singulier sous deux points, « les deux équipements »."""
    assert analyse_descriptive._points(1.8) == "1,8 point" and analyse_descriptive._points(0.0) == "0,0 point", (
        "Sous deux points, « point » reste au singulier."
    )
    assert analyse_descriptive._points(2.0) == "2,0 points" and analyse_descriptive._points(33.33) == "33,3 points", (
        "À partir de deux points, « points » prend le pluriel."
    )
    assert analyse_descriptive._points(1.96) == "2,0 points", "L'accord suit la valeur arrondie écrite dans la phrase (1,96 s'écrit 2,0)."
    assert analyse_descriptive._points(-1.8) == "-1,8 point" and analyse_descriptive._points(-3.0) == "-3,0 points", (
        "L'accord suit la valeur absolue."
    )

    assert analyse_descriptive._nommer_modalite("les_deux") == "les deux équipements", "« les deux » seul est ambigu : nom complet."
    assert analyse_descriptive._nommer_modalite("sans_abonnement") == "sans abonnement", "Les autres modalités perdent leurs tirets bas."

    # Équipement : trois soumissions « les deux » très satisfaites contre trois « ordinateur » peu satisfaites (effectif minimal de 3).
    equipements = soumissions_de_test(
        nombre=6,
        equipement_numerique=[libelle("equipement_numerique", code) for code in ["les_deux"] * 3 + ["ordinateur"] * 3],
        satisfaction_globale=["5", "5", "5", "1", "1", "5"],
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_usage(equipements)
        ligne = relation_variables_candidates(equipements).set_index("variable").loc["equipement_numerique"]
    assert "100,0 % pour les deux équipements (3 observations) contre 33,3 % pour ordinateur (3 observations)" in phrase, (
        f"Constat de l'usage :\n{phrase}"
    )
    assert ligne["association_observee"] == "écart de 66,7 points entre les deux équipements (100,0 %) et ordinateur (33,3 %)", (
        f"Association observée de l'équipement : {ligne['association_observee']}"
    )

    # Même jeu, satisfactions inversées : « les deux équipements » est cette fois le groupe bas (même nom complet).
    inverses = soumissions_de_test(
        nombre=6,
        equipement_numerique=[libelle("equipement_numerique", code) for code in ["les_deux"] * 3 + ["ordinateur"] * 3],
        satisfaction_globale=["1", "1", "5", "5", "5", "5"],
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_usage(inverses)
        ligne = relation_variables_candidates(inverses).set_index("variable").loc["equipement_numerique"]
    assert "100,0 % pour ordinateur (3 observations) contre 33,3 % pour les deux équipements (3 observations)" in phrase, (
        f"Constat de l'usage, groupe bas :\n{phrase}"
    )
    assert ligne["association_observee"] == "écart de 66,7 points entre ordinateur (100,0 %) et les deux équipements (33,3 %)", (
        f"Association observée de l'équipement, groupe bas : {ligne['association_observee']}"
    )

    # Écart de 1,8 point : « 1,8 point d'écart » dans les quatre phrases qui écrivent un écart entre groupes (profil, usage, note du service client, relation).
    ecart = {
        "variable": "abonnement", "groupe_haut": "avec_abonnement", "effectif_haut": 40, "part_haut": 0.75,
        "groupe_bas": "sans_abonnement", "effectif_bas": 35, "part_bas": 0.732, "ecart": 0.018,
    }
    with mock.patch.object(analyse_descriptive, "plus_grand_ecart_groupes", return_value=ecart):
        phrase = constat_profils(equipements)
        phrase_usage = constat_usage(equipements)
    assert "soit 1,8 point d'écart." in phrase, f"Constat des profils, écart de 1,8 point :\n{phrase}"
    assert "soit 1,8 point d'écart." in phrase_usage, f"Constat de l'usage, écart de 1,8 point :\n{phrase_usage}"

    # Les deux autres constats qui écrivent un écart : note du service client renseignée ou non, puis relation des variables candidates.
    tableau_note_assistance = pd.DataFrame(
        [
            {"variable": COLONNE_A_NOTE_ASSISTANCE, "modalite": SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE, "effectif": 40, "mediane": 4.0, "part_elevee": 0.75,
             "part_faible_a_moderee": 0.25, "comparable": "oui"},
            {"variable": COLONNE_A_NOTE_ASSISTANCE, "modalite": SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE, "effectif": 35, "mediane": 4.0, "part_elevee": 0.732,
             "part_faible_a_moderee": 0.268, "comparable": "oui"},
        ],
        columns=COLONNES_COMPARAISON,
    )
    with mock.patch.object(analyse_descriptive, "satisfaction_selon_a_note_assistance", return_value=tableau_note_assistance):
        phrase = constat_a_note_assistance(equipements)
    assert "soit 1,8 point d'écart ;" in phrase, f"Constat de la note renseignée, écart de 1,8 point :\n{phrase}"
    tableau_note_assistance.loc[:, "part_elevee"] = [0.75, 0.5]
    with mock.patch.object(analyse_descriptive, "satisfaction_selon_a_note_assistance", return_value=tableau_note_assistance):
        phrase = constat_a_note_assistance(equipements)
    assert "soit 25,0 points d'écart ;" in phrase, f"Constat de la note renseignée, écart de 25 points :\n{phrase}"

    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_relation_variables_candidates(equipements)
        phrase_inversee = constat_relation_variables_candidates(inverses)
        tableau = relation_variables_candidates(equipements)
    assert "100,0 % de satisfaction élevée pour les deux équipements contre 33,3 % pour ordinateur, soit 66,7 points d'écart." in phrase, (
        f"Constat de la relation, groupe haut :\n{phrase}"
    )
    assert "100,0 % de satisfaction élevée pour ordinateur contre 33,3 % pour les deux équipements, soit 66,7 points d'écart." in phrase_inversee, (
        f"Constat de la relation, groupe bas :\n{phrase_inversee}"
    )
    petit_ecart = tableau.copy()
    petit_ecart.loc[petit_ecart["variable"] == "equipement_numerique", "ecart_part_elevee"] = 0.018
    with mock.patch.object(analyse_descriptive, "relation_variables_candidates", return_value=petit_ecart):
        phrase = constat_relation_variables_candidates(equipements)
    assert ", soit 1,8 point d'écart." in phrase, f"Constat de la relation, écart de 1,8 point :\n{phrase}"

    print("OK : formulation des écarts (singulier sous deux points, accord sur la valeur arrondie, « les deux équipements » nommé en entier).")


@pytest.mark.slow
def test_relation_variables_candidates():
    """Relation de chaque variable candidate avec la satisfaction globale : structure, mesures calculées à la main, effectifs, groupes."""
    variables = [variable for _, liste in GROUPES_VARIABLES_CANDIDATES for variable in liste]
    groupes = [groupe for groupe, liste in GROUPES_VARIABLES_CANDIDATES for _ in liste]

    # Les 22 variables étudiées : les candidates de config.py, sans les commentaires libres (étudiés par thèmes) ni la date brute
    # (remplacée par sa récence), plus les deux variables dérivées. Aucune variable exclue, aucune en double.
    candidates = (set(COLONNES_CANDIDATES) - set(VARIABLES_TEXTUELLES) - {"date_derniere_commande"}) | {
        COLONNE_RECENCE_DERNIERE_COMMANDE, COLONNE_A_NOTE_ASSISTANCE,
    }
    assert len(variables) == len(set(variables)) == 22 and set(variables) == candidates, (
        f"Variables étudiées : {sorted(set(variables) ^ candidates)} en écart avec les candidates de config.py."
    )
    assert not set(variables) & set(COLONNES_EXCLUES), "Aucune variable exclue (cible, horodateur, intention) n'est étudiée."
    assert [groupe for groupe, _ in GROUPES_VARIABLES_CANDIDATES] == ["profil", "usage", "évaluations de la grille", "assistance"], (
        "Quatre groupes, dans l'ordre : profil, usage, évaluations de la grille, assistance."
    )
    assert dict(GROUPES_VARIABLES_CANDIDATES)["profil"] == VARIABLES_PROFIL and dict(GROUPES_VARIABLES_CANDIDATES)["usage"] == VARIABLES_USAGE, (
        "Les groupes profil et usage sont les listes de config.py."
    )
    assert COLONNE_A_NOTE_ASSISTANCE == "a_note_assistance", "Le nom a_note_assistance est le même partout."

    soumissions = jeu_relations()
    tableau = exiger_dataframe_inchange(relation_variables_candidates, soumissions, "relation_variables_candidates")
    assert tableau.columns.tolist() == COLONNES_RELATION_CANDIDATES, f"Colonnes inattendues : {tableau.columns.tolist()}."
    assert tableau["variable"].tolist() == variables and tableau["groupe"].tolist() == groupes, "Une ligne par variable, dans l'ordre des groupes."
    ligne = tableau.set_index("variable")

    nominales = {"equipement_numerique", "statut_professionnel", "abonnement", COLONNE_A_NOTE_ASSISTANCE}
    for variable in variables:
        # La nature affichée est celle de config.py (NATURES_VARIABLES, ou NATURES_VARIABLES_DERIVEES pour les deux variables dérivées).
        attendue = NATURES_VARIABLES_DERIVEES[variable] if variable in NATURES_VARIABLES_DERIVEES else NATURES_VARIABLES[variable]
        assert ligne.loc[variable, "nature"] == attendue, f"Nature de {variable} : {ligne.loc[variable, 'nature']} (attendu {attendue})."
        assert ligne.loc[variable, "mesure"] == (MESURE_ECART if variable in nominales else MESURE_SPEARMAN), f"Mesure de {variable}."

    # Libellés attendus, écrits en toutes lettres : ce sont ceux du notebook 02 (decrire_variables), plus « (dérivée) » pour deux variables.
    libelles = {
        "age": "quantitative continue",
        "duree_session_minutes": "quantitative continue",
        "nombre_commandes_12_mois": "quantitative discrète",
        "nombre_problemes_12_mois": "quantitative discrète",
        "aisance_numerique": "ordinale (Likert)",
        "qualite_service": "ordinale (Likert)",
        "note_assistance": "ordinale (Likert)",
        "zone_residence": "qualitative ordinale",
        "frequence_utilisation": "qualitative ordinale",
        "statut_professionnel": "qualitative nominale",
        "abonnement": "qualitative nominale",
        "equipement_numerique": "qualitative nominale",
        COLONNE_RECENCE_DERNIERE_COMMANDE: "quantitative continue (dérivée)",
        COLONNE_A_NOTE_ASSISTANCE: "qualitative nominale binaire (dérivée)",
    }
    for variable, libelle_attendu in libelles.items():
        assert ligne.loc[variable, "nature"] == libelle_attendu, f"Nature de {variable} : {ligne.loc[variable, 'nature']} (attendu {libelle_attendu})."

    # Corrélations de Spearman recalculées à la main sur les lignes 0 à 4 (satisfaction 1 à 5, rangs 1 à 5) :
    # rho = 1 - 6 x (somme des carrés des écarts de rang) / (n x (n^2 - 1)), ou corrélation des rangs en cas d'ex æquo.
    attendues = {
        "facilite_utilisation": (1.0, 5, 0),      # mêmes rangs
        "disponibilite": (-1.0, 5, 0),            # rangs inversés
        "note_assistance": (-1.0, 3, 2),          # lignes 0, 2 et 4 seulement : satisfaction 1, 3, 5 et notes 4, 2, 1 ; 2 notes manquantes
        "nombre_commandes_12_mois": (0.4, 5, 1),  # rangs 1, 3, 4, 5, 2 : écarts 0, -1, -1, -1, 3 -> 12 -> 1 - 72/120 ; « abc » manquante
        "nombre_problemes_12_mois": (-0.9, 5, 0), # rangs 5, 3, 4, 2, 1 : écarts -4, -1, -1, 2, 4 -> 38 -> 1 - 228/120
        "frequence_utilisation": (0.95 ** 0.5, 5, 0),  # rangs 1, 2, 3, 4,5, 4,5 : 9,5 / racine(10 x 9,5)
        COLONNE_RECENCE_DERNIERE_COMMANDE: (-1.0, 5, 1),  # récences 30, 20, 10, 5, 1 ; la date postérieure de la ligne 5 est écartée
        "age": (1.0, 5, 0),                       # âges 25 à 29 pour les lignes 0 à 4
    }
    for variable, (rho, effectif, manquantes) in attendues.items():
        exiger_proche(ligne.loc[variable, "rho"], rho, f"Corrélation de Spearman de {variable}")
        assert (ligne.loc[variable, "effectif_exploitable"], ligne.loc[variable, "valeurs_manquantes"]) == (effectif, manquantes), (
            f"{variable} : effectif exploitable et valeurs manquantes {ligne.loc[variable, ['effectif_exploitable', 'valeurs_manquantes']].tolist()} "
            f"(attendu {[effectif, manquantes]})."
        )
        assert ligne.loc[variable, "qualification"] == qualifier_correlation(rho), f"Qualification de {variable}."

    assert ligne.loc["nombre_commandes_12_mois", ["qualification", "sens"]].tolist() == ["modérée", "positive"], "rho = 0,4 : modérée, positive."
    assert ligne.loc["nombre_problemes_12_mois", ["qualification", "sens"]].tolist() == ["forte", "négative"], "rho = -0,9 : forte, négative."
    assert ligne.loc["nombre_commandes_12_mois", "association_observee"] == "corrélation positive modérée (rho = 0,40)", (
        ligne.loc["nombre_commandes_12_mois", "association_observee"]
    )
    assert ligne.loc["nombre_problemes_12_mois", "association_observee"] == "corrélation négative forte (rho = -0,90)", (
        ligne.loc["nombre_problemes_12_mois", "association_observee"]
    )
    assert ligne.loc["facilite_utilisation", ["groupe_haut", "groupe_bas"]].tolist() == [TEXTE_NON_APPLICABLE] * 2, (
        "Une corrélation n'a ni groupe haut ni groupe bas."
    )

    # Variables constantes : corrélation non calculable, mais l'effectif des couples complets est donné.
    for constante in ("facilite_navigation", "temps_reponse", "duree_session_minutes", "aisance_numerique", "zone_residence"):
        assert pd.isna(ligne.loc[constante, "rho"]) and ligne.loc[constante, "association_observee"] == TEXTE_NON_CALCULABLE, (
            f"{constante} est constante : corrélation non calculable."
        )
        assert ligne.loc[constante, "effectif_exploitable"] == 5 and ligne.loc[constante, "qualification"] == TEXTE_NON_CALCULABLE, (
            f"{constante} : cinq couples complets, qualification non calculable."
        )

    # Une corrélation qui s'arrondit à 0,00 n'a pas de sens : « aucune tendance », jamais « -0,00 ».
    nulle = soumissions_de_test(
        nombre=8,
        satisfaction_globale=["1", "2", "3", "4", "4", "3", "2", "1"],
        nombre_commandes_12_mois=["1", "2", "3", "4", "1", "2", "3", "4"],
    )
    ligne_nulle = relation_variables_candidates(nulle).set_index("variable").loc["nombre_commandes_12_mois"]
    assert ligne_nulle["association_observee"] == "aucune tendance (rho = 0,00)", ligne_nulle["association_observee"]

    # Libellé d'une corrélation proche de zéro : -0,004 s'arrondit à 0,00 (aucune tendance) ; -0,006 s'arrondit à -0,01 (négative faible).
    for rho, attendu in ((-0.004, "aucune tendance (rho = 0,00)"), (0.004, "aucune tendance (rho = 0,00)"), (-0.006, "corrélation négative faible (rho = -0,01)")):
        faux = {"n": 5, "rho": rho, "qualification": "faible", "sens": "négative" if rho < 0 else "positive"}
        with mock.patch.object(analyse_descriptive, "_correlation_avec_satisfaction", return_value=faux):
            ligne_proche_de_zero = relation_variables_candidates(soumissions).set_index("variable").loc["age"]
        assert ligne_proche_de_zero["association_observee"] == attendu, f"rho = {rho} : {ligne_proche_de_zero['association_observee']}."

    # Variables sans ordre : écart de satisfaction élevée entre les groupes d'au moins l'effectif minimal de config.py.
    for variable in nominales:
        assert pd.isna(ligne.loc[variable, "rho"]) and ligne.loc[variable, "qualification"] == TEXTE_NON_APPLICABLE, (
            f"{variable} : pas de corrélation de Spearman."
        )
        assert ligne.loc[variable, "association_observee"] == "aucun couple de groupes d'au moins 30 observations", (
            f"Aucun groupe de 30 observations : {ligne.loc[variable, 'association_observee']}."
        )
        assert ligne.loc[variable, "effectif_exploitable"] == 5 and ligne.loc[variable, "valeurs_manquantes"] == 0, (
            f"{variable} : 5 observations avec une satisfaction valide, aucune valeur manquante."
        )

    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 2):
        petit_minimum = relation_variables_candidates(soumissions).set_index("variable")

    # Équipement : smartphone (lignes 0 et 1, satisfaction 1 et 2, aucune élevée) contre ordinateur (lignes 2 à 4, 3, 4 et 5 : 2 sur 3).
    equipement = petit_minimum.loc["equipement_numerique"]
    assert (equipement["groupe_haut"], equipement["groupe_bas"]) == ("ordinateur", "smartphone"), f"Groupes : {equipement.to_dict()}."
    exiger_proche(equipement["part_haut"], 2 / 3, "Part de satisfaction élevée des utilisateurs d'ordinateur")
    exiger_proche(equipement["part_bas"], 0.0, "Part de satisfaction élevée des utilisateurs de smartphone")
    exiger_proche(equipement["ecart_part_elevee"], 2 / 3, "Écart selon l'équipement")
    assert equipement["association_observee"] == "écart de 66,7 points entre ordinateur (66,7 %) et smartphone (0,0 %)", (
        equipement["association_observee"]
    )
    # a_note_assistance : sans note (lignes 1 et 3, satisfaction 2 et 4 : 1 sur 2) contre avec note (lignes 0, 2 et 4, satisfaction 1, 3 et 5 : 1 sur 3).
    ligne_note = petit_minimum.loc[COLONNE_A_NOTE_ASSISTANCE]
    assert (ligne_note["groupe_haut"], ligne_note["groupe_bas"]) == (SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE, SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE), f"Groupes : {ligne_note.to_dict()}."
    exiger_proche(ligne_note["ecart_part_elevee"], 0.5 - 1 / 3, "Écart selon la note renseignée ou non")
    assert ligne_note["association_observee"] == (
        f"écart de 16,7 points entre {SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE} (50,0 %) et {SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE} (33,3 %)"
    ), ligne_note["association_observee"]
    # Statut et abonnement n'ont qu'un groupe : pas d'écart, même avec un effectif minimal de 2.
    assert petit_minimum.loc["statut_professionnel", "association_observee"] == "aucun couple de groupes d'au moins 2 observations", (
        "L'effectif minimal est lu dans config.py à chaque appel, et un seul groupe ne se compare pas."
    )

    # Satisfaction globale selon chaque note de 1 à 5 : les 9 critères et la note du service client (10 variables). L'aisance numérique,
    # autre note de 1 à 5, est une variable de profil : elle est comparée avec le profil (verifier_satisfaction_selon_profil).
    assert list(VARIABLES_GRILLE_EVALUATION) + ["note_assistance"] == VARIABLES_NOTEES_EVALUATIONS, (
        f"Variables notées comparées : {VARIABLES_NOTEES_EVALUATIONS}."
    )
    assert "aisance_numerique" not in VARIABLES_NOTEES_EVALUATIONS, "L'aisance numérique est comparée avec le profil, pas deux fois."
    selon_notes = exiger_dataframe_inchange(satisfaction_selon_notes_evaluations, soumissions, "satisfaction_selon_notes_evaluations")
    assert selon_notes["variable"].drop_duplicates().tolist() == VARIABLES_NOTEES_EVALUATIONS and len(selon_notes) == 50, (
        "Dix variables, cinq notes chacune, dans l'ordre des évaluations."
    )
    for variable in VARIABLES_NOTEES_EVALUATIONS:
        exiger_tableau_comparaison(selon_notes, variable, [1, 2, 3, 4, 5], f"satisfaction_selon_notes_evaluations ({variable})")
    par_variable = {variable: selon_notes[selon_notes["variable"] == variable].reset_index(drop=True) for variable in VARIABLES_NOTEES_EVALUATIONS}
    # facilite_utilisation 1, 2, 3, 4, 5 pour une satisfaction de 1, 2, 3, 4, 5 : un seul répondant par note ; la ligne 5 (satisfaction invalide) n'est comptée nulle part.
    assert par_variable["facilite_utilisation"]["effectif"].tolist() == [1, 1, 1, 1, 1], "Un répondant par note."
    assert par_variable["facilite_utilisation"]["mediane"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0], "La médiane suit la note."
    assert par_variable["facilite_utilisation"]["part_elevee"].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0], "Satisfaction élevée : notes 4 et 5."
    # disponibilite 5, 4, 3, 2, 1 : la note 5 correspond à la satisfaction 1, la note 1 à la satisfaction 5.
    assert par_variable["disponibilite"]["mediane"].tolist() == [5.0, 4.0, 3.0, 2.0, 1.0], "Notes inversées : satisfaction 5, 4, 3, 2, 1."
    # note_assistance 4, absente, 2, absente, 1, 3 : note 1 -> satisfaction 5 ; note 2 -> 3 ; note 3 -> ligne 5 (satisfaction invalide) ; note 4 -> 1 ; note 5 -> personne.
    assert par_variable["note_assistance"]["effectif"].tolist() == [1, 1, 0, 1, 0], "Notes du service client : une seule par groupe, aucune pour 3 et 5."
    assert par_variable["note_assistance"]["part_elevee"].fillna(-1).tolist() == [1.0, 0.0, -1, 0.0, -1], "Groupes vides : parts manquantes."
    # facilite_navigation vaut 3 pour tout le monde : le groupe « 3 » compte les cinq soumissions de satisfaction valide (médiane 3, 2 sur 5 élevées).
    assert par_variable["facilite_navigation"]["effectif"].tolist() == [0, 0, 5, 0, 0], "Tout le monde a donné la note 3."
    assert par_variable["facilite_navigation"].loc[2, ["mediane", "part_elevee"]].tolist() == [3.0, 0.4], "Médiane 3 ; notes 4 et 5 : 2 sur 5."
    assert satisfaction_selon_notes_evaluations(soumissions_vides())["effectif"].tolist() == [0] * 50, "Sans observation : 50 groupes vides."

    # Aucune soumission : une ligne par variable, tout est vide ou non calculable, sans erreur.
    vide = relation_variables_candidates(soumissions_vides())
    assert vide["variable"].tolist() == variables and (vide["effectif_exploitable"] == 0).all(), "Sans observation : effectifs nuls."

    print("OK : relation des variables candidates (22 variables, mesures recalculées à la main, effectifs, variables constantes, groupes, effectif minimal).")


def test_tests_d_association():
    """Tests d'association : correction de Benjamini-Hochberg, p-values calculées à la main, lecture au seuil de config.py."""
    # Benjamini-Hochberg : p = 0,01 ; 0,04 ; 0,03 ; 0,005 (m = 4). Rangées : 0,005 (rang 1), 0,01 (rang 2), 0,03 (rang 3), 0,04 (rang 4).
    # p x m / rang = 0,02 ; 0,02 ; 0,04 ; 0,04, puis la plus petite valeur parmi celles du même rang et des rangs suivants (déjà croissantes).
    donnees = [0.01, 0.04, 0.03, 0.005]
    corrigees = corriger_benjamini_hochberg(donnees)
    assert corrigees.round(10).tolist() == [0.02, 0.04, 0.04, 0.02], f"p-values corrigées, dans l'ordre d'origine : {corrigees.tolist()}."
    assert donnees == [0.01, 0.04, 0.03, 0.005], "La liste donnée n'est pas modifiée."

    # Les p-values manquantes restent manquantes et ne comptent pas parmi les tests (m reste 4).
    avec_manquante = corriger_benjamini_hochberg([0.01, float("nan"), 0.04, 0.03, 0.005])
    assert avec_manquante.isna().tolist() == [False, True, False, False, False], "Seule la p-value manquante reste manquante."
    assert avec_manquante.dropna().round(10).tolist() == [0.02, 0.04, 0.04, 0.02], "Les autres p-values sont corrigées comme sans la manquante."

    # Une p-value corrigée ne dépasse jamais celle d'un rang supérieur : 0,01 x 3 / 1 = 0,03 mais 0,011 x 3 / 2 = 0,0165, qui s'applique aux deux.
    monotone = corriger_benjamini_hochberg([0.01, 0.011, 0.5])
    assert monotone.round(10).tolist() == [0.0165, 0.0165, 0.5], f"Correction monotone : {monotone.tolist()}."

    # Jamais au-dessus de 1, et deux p-values égales ont la même correction.
    assert corriger_benjamini_hochberg([0.8, 0.9]).round(10).tolist() == [0.9, 0.9], "Plafond de 1 et monotonie."
    assert corriger_benjamini_hochberg([1.0]).tolist() == [1.0], "Une seule p-value de 1 reste 1."
    assert corriger_benjamini_hochberg([0.2, 0.2]).round(10).tolist() == [0.2, 0.2], "Deux p-values égales : même correction."
    assert len(corriger_benjamini_hochberg([])) == 0, "Aucune p-value : rien à corriger, sans erreur."
    assert corriger_benjamini_hochberg([float("nan"), float("nan")]).isna().all(), "Que des p-values manquantes : elles restent manquantes."

    # Écriture des p-values : virgule décimale, trois décimales, « < 0,001 » en dessous, « — » si manquante.
    assert formater_p_value(0.0415) == "0,042" and formater_p_value(0.5) == "0,500" and formater_p_value(1.0) == "1,000", "Trois décimales."
    assert formater_p_value(0.001) == "0,001" and formater_p_value(0.00099) == "< 0,001" and formater_p_value(0.0) == "< 0,001", "Seuil de 0,001."
    assert formater_p_value(float("nan")) == "—", "P-value manquante."

    # Spearman : n = 6, rangs 1 à 6 contre 2 1 4 3 6 5 : écarts de rang de ±1, somme des carrés = 6,
    # rho = 1 - 6 x 6 / (6 x 35) = 0,8286 ; t = rho x racine(4 / (1 - rho^2)) = 2,96 pour 4 degrés de liberté, p bilatérale = 0,0416.
    notes = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, float("nan")])
    valeurs = pd.Series([2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 9.0])
    exiger_proche(analyse_descriptive._p_value_spearman(notes, valeurs), 0.0416, "P-value de Spearman (couple incomplet exclu)", tolerance=5e-4)
    assert analyse_descriptive._p_value_spearman(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])) < 1e-9, (
        "Mêmes rangs : la p-value est nulle."
    )
    assert pd.isna(analyse_descriptive._p_value_spearman(pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([3.0] * 4))), "Variable constante : pas de test."
    assert pd.isna(analyse_descriptive._p_value_spearman(pd.Series([1.0]), pd.Series([2.0]))), "Un seul couple : pas de test."

    # Khi-deux : groupe A 40 observations dont 75 % de satisfaction élevée (30 élevées, 10 faibles à modérées), groupe B 60 observations
    # dont 50 % (30 et 30). Effectifs attendus sous indépendance : 24 et 36 (élevées), 16 et 24 (faibles) ;
    # khi-deux = 36/24 + 36/36 + 36/16 + 36/24 = 6,25, soit z = 2,5 : p = 0,0124 (1 degré de liberté, sans correction de continuité).
    tableau = pd.DataFrame(
        {
            "variable": ["v"] * 3,
            "modalite": ["A", "B", "C"],
            "effectif": [40, 60, 10],
            "part_elevee": [0.75, 0.5, 0.0],
            "comparable": ["oui", "oui", "non"],
        }
    )
    exiger_proche(analyse_descriptive._p_value_khi_deux(tableau), 0.0124193, "P-value du khi-deux (le groupe non comparable est ignoré)", tolerance=1e-6)
    assert pd.isna(analyse_descriptive._p_value_khi_deux(tableau.iloc[[0, 2]])), "Un seul groupe comparable : pas de test."
    identiques = tableau.assign(part_elevee=[1.0, 1.0, 1.0])
    assert pd.isna(analyse_descriptive._p_value_khi_deux(identiques)), "Tous les répondants testés ont le même niveau : pas de test."
    assert pd.isna(analyse_descriptive._p_value_khi_deux(tableau.iloc[0:0])), "Aucun groupe : pas de test."

    # Tableau des variables candidates : même ordre que relation_variables_candidates, mêmes mesures et mêmes associations.
    soumissions = jeu_relations()
    tests = exiger_dataframe_inchange(calculer_tests_relations_candidates, soumissions, "calculer_tests_relations_candidates")
    relation = relation_variables_candidates(soumissions)
    assert tests.columns.tolist() == COLONNES_TEST_RELATIONS, f"Colonnes inattendues : {tests.columns.tolist()}."
    assert tests["variable"].tolist() == relation["variable"].tolist() and tests["groupe"].tolist() == relation["groupe"].tolist(), (
        "Une ligne par variable, dans l'ordre de relation_variables_candidates."
    )
    assert tests["mesure"].tolist() == relation["mesure"].tolist() and tests["association_observee"].tolist() == relation["association_observee"].tolist(), (
        "Mêmes mesures et mêmes associations observées que le tableau des relations."
    )
    ligne = tests.set_index("variable")
    assert ligne.loc["facilite_utilisation", "test"] == "test de Spearman" and ligne.loc["equipement_numerique", "test"] == "test du khi-deux", (
        "Spearman pour les variables qui se classent, khi-deux pour les variables nominales."
    )
    assert ligne.loc["facilite_utilisation", "p_value"] < 1e-9 and ligne.loc["facilite_utilisation", "lecture"] == LECTURE_DISTINCTE, (
        "Mêmes rangs que la satisfaction (5 observations) : association distincte du hasard."
    )
    assert ligne.loc["disponibilite", "lecture"] == LECTURE_DISTINCTE, "Rangs inversés : association distincte du hasard."
    # Huit variables testables (m = 8) : une p-value nulle (note du service client), quatre quasi nulles (rangs identiques ou inversés),
    # puis 0,0048 (rang 6), 0,0374 (rang 7) et 0,5046 (rang 8). p corrigée = p x 8 / rang : 0,0374 x 8 / 7 = 0,0427 ; la plus petite
    # des valeurs des rangs 6 à 8 pour 0,0048 est 0,0048 x 8 / 6 = 0,0064.
    assert ligne["p_value"].notna().sum() == 8, "Huit variables ont une p-value."
    exiger_proche(ligne.loc["nombre_problemes_12_mois", "p_corrigee"], ligne.loc["nombre_problemes_12_mois", "p_value"] * 8 / 7, "Rang 7 sur 8")
    exiger_proche(ligne.loc["frequence_utilisation", "p_corrigee"], ligne.loc["frequence_utilisation", "p_value"] * 8 / 6, "Rang 6 sur 8")
    assert ligne.loc["nombre_problemes_12_mois", "lecture"] == LECTURE_DISTINCTE, "0,043 est sous le seuil de 0,05 : association distincte du hasard."
    # rho = 0,4 sur 5 observations : t = 0,4 x racine(3 / (1 - 0,16)) = 0,756 pour 3 degrés de liberté, p bilatérale = 0,50.
    exiger_proche(ligne.loc["nombre_commandes_12_mois", "p_value"], 0.5046, "P-value de rho = 0,4 sur 5 observations", tolerance=5e-4)
    assert ligne.loc["nombre_commandes_12_mois", "lecture"] == LECTURE_NON_DISTINCTE, "Une p-value de 0,50 : association non distinguée du hasard."
    # Variable constante (corrélation non calculable) ou groupes trop petits (effectif minimal de 30) : pas de test.
    assert ligne.loc["zone_residence", "lecture"] == LECTURE_NON_TESTABLE and pd.isna(ligne.loc["zone_residence", "p_value"]), (
        "Variable constante : non testable."
    )
    assert ligne.loc["equipement_numerique", "lecture"] == LECTURE_NON_TESTABLE, "Aucun groupe d'au moins 30 observations : non testable."

    # Lecture au seuil de config.py : trois « les deux » très satisfaits contre trois « ordinateur » (effectif minimal ramené à 3).
    # Élevées 3 et 1, faibles 0 et 2 ; attendus 2, 2, 1, 1 ; khi-deux = (1 + 1) / 2 + (1 + 1) / 1 = 3 ; p = 0,0833 (1 degré de liberté).
    # L'âge est aussi testable (p = 0,41) : l'équipement est de rang 1 sur 2 tests, sa p-value corrigée vaut 0,0833 x 2 / 1 = 0,1665.
    equipements = soumissions_de_test(
        nombre=6,
        equipement_numerique=[libelle("equipement_numerique", code) for code in ["les_deux"] * 3 + ["ordinateur"] * 3],
        satisfaction_globale=["5", "5", "5", "1", "1", "5"],
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        petit_effectif = calculer_tests_relations_candidates(equipements).set_index("variable").loc["equipement_numerique"]
        with mock.patch.object(analyse_descriptive, "SEUIL_PROBABILITE_TEST", 0.2):
            lecture_large = calculer_tests_relations_candidates(equipements).set_index("variable").loc["equipement_numerique", "lecture"]
    exiger_proche(petit_effectif["p_value"], 0.0833, "P-value du khi-deux sur trois contre trois", tolerance=5e-4)
    exiger_proche(petit_effectif["p_corrigee"], petit_effectif["p_value"] * 2, "Rang 1 sur 2 tests : la p-value est doublée")
    assert petit_effectif["lecture"] == LECTURE_NON_DISTINCTE, "0,167 dépasse le seuil de 0,05 : association non distinguée du hasard."
    assert lecture_large == LECTURE_DISTINCTE, "Avec un seuil de 0,2, la même association se distingue du hasard : la lecture suit config.py."

    # Aucune soumission : une ligne par variable, rien n'est testable, sans erreur.
    vide = calculer_tests_relations_candidates(soumissions_vides())
    assert len(vide) == 22 and (vide["lecture"] == LECTURE_NON_TESTABLE).all() and vide["p_value"].isna().all(), "Sans observation : tout est non testable."

    print("OK : tests d'association (correction de Benjamini-Hochberg, p-values de Spearman et du khi-deux calculées à la main, lecture au seuil).")


# ----------------------------------------------------------------------------------------
# 8. CONSTATS
# ----------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.usefixtures("themes_d_essai")
def test_constats():
    """Constats : chaque chiffre vient du calcul ; les phrases s'adaptent au résultat ; aucun texte « nan »."""
    notes = ["1", "2", "2", "3", "3", "3", "4", "4", "5", "5"]
    soumissions = soumissions_de_test(nombre=10, satisfaction_globale=notes, facilite_utilisation=notes)

    phrase = exiger_dataframe_inchange(constat_satisfaction, soumissions, "constat_satisfaction")
    for attendu in (
        "Sur 10 observations", "40,0 % donnent une satisfaction élevée", "60,0 % une satisfaction faible à modérée",
        "note de 4 à 5", "note de 1 à 3", "la note 1 (1 observation) et la note 2 (2 observations)", "30,0 %",
    ):
        assert attendu in phrase, f"Constat de satisfaction : « {attendu} » attendu dans :\n{phrase}"
    assert "Aucune note" in constat_satisfaction(soumissions_vides()), "Sans note valide, le constat le dit."
    assert "Sur 1 observation," in constat_satisfaction(soumissions_de_test(nombre=1)), "Accord au singulier."

    phrase = constat_correlation_criteres(soumissions)
    assert "1,00 (forte, positive)" in phrase and "sur 10 observations" in phrase and "tend à l'être" in phrase, (
        f"Constat de corrélation inattendu :\n{phrase}"
    )
    assert "pas une cause" in phrase and "seuils indicatifs" in phrase, "Le constat rappelle association et seuils indicatifs."
    inversee = constat_correlation_criteres(
        soumissions_de_test(nombre=5, satisfaction_globale=notes[::2], facilite_utilisation=notes[::2][::-1])
    )
    assert "-1,00 (forte, négative)" in inversee and "tend à être basse" in inversee, f"Corrélation négative :\n{inversee}"
    assert "pas calculable" in constat_correlation_criteres(soumissions_de_test(nombre=5)), "Corrélation non calculable : dit."

    deux_criteres = soumissions_de_test(
        nombre=10, satisfaction_globale=notes, facilite_utilisation=notes, facilite_navigation=notes
    )
    phrase = constat_matrice_criteres(deux_criteres)
    assert "calculables (1 paire)" in phrase and "elles sont toutes positives" in phrase and "entre la facilité d'utilisation et la facilité de navigation" in phrase, (
        f"Constat sur la matrice inattendu :\n{phrase}"
    )
    assert "Au moins un couple de critères atteint 0,7" in phrase, "Une paire à 1,00 dépasse le seuil de 0,7."
    assert "La plus forte est qualifiée de « forte »" in phrase, f"La qualification de la plus forte corrélation s'écrit entre guillemets :\n{phrase}"
    soumissions_variees = soumissions_de_test(
        nombre=6,
        facilite_utilisation=["1", "2", "3", "4", "5", "3"],
        facilite_navigation=["5", "4", "3", "2", "1", "3"],
        temps_reponse=["3", "1", "2", "5", "4", "1"],
    )
    assert "négatives ou nulles" in constat_matrice_criteres(soumissions_variees), "Des corrélations négatives sont signalées."
    assert "pas calculables" in constat_matrice_criteres(soumissions_de_test(nombre=5)), "Matrice non calculable : dit."

    petit = constat_profils(soumissions)
    assert "Aucune variable de profil n'a deux groupes d'au moins 30 observations" in petit, (
        f"Avec 10 observations, aucun groupe n'atteint 30 :\n{petit}"
    )
    avec = libelle("abonnement", "avec_abonnement")
    sans = libelle("abonnement", "sans_abonnement")
    profils = soumissions_de_test(
        nombre=6, abonnement=[avec] * 3 + [sans] * 3, satisfaction_globale=["5", "4", "1", "5", "5", "4"]
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_profils(profils)
    assert "selon l'abonnement Prime" in phrase and "100,0 % pour sans abonnement (3 observations)" in phrase, f"Constat profils :\n{phrase}"
    assert "66,7 % pour avec abonnement" in phrase and "33,3 points d'écart" in phrase and "pas une cause" in phrase, (
        f"Constat profils :\n{phrase}"
    )

    # Aisance numérique : les groupes sont des notes (« la note 5 ») et la variable porte son nom lisible ; tranche d'âge : « la tranche d'âge ».
    aisances = soumissions_de_test(
        nombre=6, aisance_numerique=["5", "5", "5", "2", "2", "2"], satisfaction_globale=["5", "5", "4", "1", "2", "5"]
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_profils(aisances)
    assert "selon l'aisance numérique" in phrase and "100,0 % pour la note 5 (3 observations) contre 33,3 % pour la note 2 (3 observations)" in phrase, (
        f"Constat des profils selon l'aisance numérique :\n{phrase}"
    )
    ages = soumissions_de_test(
        nombre=6, age=["20", "20", "20", "30", "30", "30"], satisfaction_globale=["5", "5", "4", "1", "2", "5"]
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_profils(ages)
    assert "selon la tranche d'âge" in phrase and "pour 18 à 24 ans (3 observations) contre 33,3 % pour 25 à 34 ans" in phrase, (
        f"Constat des profils selon la tranche d'âge :\n{phrase}"
    )

    # Usage : récence en tranches, avec la précision sur les nombres sans tranches.
    recentes = soumissions_de_test(
        nombre=6, date_derniere_commande=dates_il_y_a([5, 6, 7, 100, 110, 120]), satisfaction_globale=["5", "5", "4", "1", "2", "5"]
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = constat_usage(recentes)
    assert "selon la tranche de récence de la dernière commande" in phrase and "pour moins de 30 jours (3 observations)" in phrase, (
        f"Constat de l'usage selon la récence :\n{phrase}"
    )
    assert "n'ont pas de tranches" in phrase and "corrélation de Spearman" in phrase, f"Précision sur les nombres :\n{phrase}"
    petit_usage = constat_usage(soumissions)
    assert "Aucune variable d'usage n'a deux groupes d'au moins 30 observations" in petit_usage, (
        f"Avec 10 observations, aucun groupe n'atteint 30 :\n{petit_usage}"
    )

    service = soumissions_de_test(nombre=12, note_assistance=REPONSES_SERVICE_CLIENT)
    phrase = exiger_dataframe_inchange(constat_service_client, service, "constat_service_client")
    for attendu in (
        "58,3 % des observations contiennent une note du service client (7 sur 12)",
        "57,1 % donnent une satisfaction élevée (note de 4 à 5)", "42,9 % une satisfaction faible à modérée (note de 1 à 3)",
        "la médiane est de 4 et le mode de 4", "pas comptée comme une mauvaise note",
    ):
        assert attendu in phrase, f"Constat du service client : « {attendu} » attendu dans :\n{phrase}"
    sans_note = constat_service_client(soumissions_de_test(nombre=4))
    assert sans_note == "Aucune note du service client n'est renseignée : il n'y a rien à décrire.", f"Sans note : {sans_note}"
    assert "Aucune note du service client" in constat_service_client(soumissions_vides()), "Sans observation, le constat le dit."

    assert "la médiane est de 3,5 et le mode de 3" in constat_service_client(soumissions_de_test(nombre=2, note_assistance=["3", "4"])), (
        "Une médiane décimale s'écrit avec la virgule, et le mode est la plus petite note en cas d'égalité."
    )

    notees = soumissions_de_test(nombre=8, satisfaction_globale=SATISFACTION_NOTE_ASSISTANCE, note_assistance=NOTES_NOTE_ASSISTANCE)
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 3):
        phrase = exiger_dataframe_inchange(constat_a_note_assistance, notees, "constat_a_note_assistance")
        plus_haut = constat_a_note_assistance(
            soumissions_de_test(nombre=8, satisfaction_globale=["5", "5", "3", "1", "5", "1", "1", pd.NA], note_assistance=NOTES_NOTE_ASSISTANCE)
        )
    for attendu in (
        "33,3 % des observations avec une note du service client renseignée (3 observations)",
        "50,0 % des observations sans cette note (4 observations)",
        "soit 16,7 points d'écart", "médiane de la satisfaction globale est de 3 avec la note et de 3,5 sans la note",
        "association observée", "pas une cause", "problème particulier",
    ):
        assert attendu in phrase, f"Constat de la note renseignée : « {attendu} » attendu dans :\n{phrase}"
    assert "100,0 % des observations avec une note" in plus_haut and "0,0 % des observations sans cette note" in plus_haut, (
        f"Chaque part est donnée avec son groupe :\n{plus_haut}"
    )
    assert "soit 100,0 points d'écart" in plus_haut, (
        f"Écart écrit en valeur positive, même quand le groupe sans note est le moins satisfait :\n{plus_haut}"
    )
    petit = constat_a_note_assistance(notees)
    assert "moins de 30 observations" in petit and "note du service client non renseignée : 4 observations ; note du service client renseignée : 3 observations" in petit, (
        f"Avec des groupes de moins de 30 observations, le constat le dit :\n{petit}"
    )
    assert "aucun écart de satisfaction globale n'est commenté" in petit and "pas une cause" not in petit, (
        "Sans groupe comparable, aucun écart n'est commenté."
    )
    assert "moins de 30 observations" in constat_a_note_assistance(soumissions_vides()), "Sans observation, le constat le dit."
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 4):
        un_seul = constat_a_note_assistance(notees)
    assert "moins de 4 observations" in un_seul and "pas une cause" not in un_seul, (
        f"Un seul groupe trop petit (3 observations avec note) suffit pour ne commenter aucun écart :\n{un_seul}"
    )

    commentaires = soumissions_de_test(
        nombre=4,
        points_forts=["Livraison rapide", "Livraison et prix", "super", pd.NA],
        points_faibles=["rien", pd.NA, pd.NA, pd.NA],
    )
    phrase = exiger_dataframe_inchange(constat_commentaires, commentaires, "constat_commentaires")
    for attendu in (
        "75,0 % des observations contiennent au moins un commentaire (3 sur 4)",
        "Pour les points forts (3 commentaires), le thème le plus repéré est « Livraison et colis » (2 commentaires, 66,7 %)",
        "(2 commentaires, 66,7 %) ; 33,3 % de ces commentaires n'ont aucun thème repéré.",
        "Pour les points faibles (1 commentaire), aucun thème n'a été repéré",
        "(au moins 10 points), les 6 thèmes se répartissent ainsi : 2 davantage cités comme points forts et 4 non repérés.",
        "pas forcément le sujet principal",
    ):
        assert attendu in phrase, f"Constat des commentaires : « {attendu} » attendu dans :\n{phrase}"
    assert "longueur" not in phrase and "mot" not in phrase.replace("mot-clé", ""), "Le constat ne parle plus de la longueur des commentaires."
    # Commentaires sans thème repéré : 3 sur 4 (« ça dépend des jours », « super » et « zébu »).
    vagues = soumissions_de_test(
        nombre=5,
        points_forts=["Livraison rapide", "ça dépend des jours", "super", "zébu", pd.NA],
        points_faibles=["rien", pd.NA, pd.NA, pd.NA, pd.NA],
    )
    phrase = constat_commentaires(vagues)
    assert "75,0 % de ces commentaires n'ont aucun thème repéré." in phrase, (
        f"Constat : 3 commentaires sans thème repéré sur 4 :\n{phrase}"
    )
    sans_commentaire = constat_commentaires(soumissions_de_test(nombre=2, points_forts=[pd.NA] * 2, points_faibles=[pd.NA] * 2))
    assert sans_commentaire == "Aucune observation ne contient de commentaire libre.", f"Sans commentaire : {sans_commentaire}"

    # Intention de réutilisation : distribution, écart de satisfaction globale selon la note et corrélation.
    intention = soumissions_de_test(nombre=12, intention_reutilisation=REPONSES_INTENTION)
    phrase = exiger_dataframe_inchange(constat_intention_reutilisation, intention, "constat_intention_reutilisation")
    for attendu in (
        "Sur 9 observations avec une note d'intention de réutilisation valide",
        "55,6 % donnent une intention de réutilisation élevée (note de 4 à 5)",
        "44,4 % une intention de réutilisation faible à modérée (note de 1 à 3)", "la médiane est de 4 et le mode de 4",
    ):
        assert attendu in phrase, f"Constat de l'intention de réutilisation : « {attendu} » attendu dans :\n{phrase}"
    assert "Aucune note d'intention de réutilisation valide" in constat_intention_reutilisation(soumissions_vides()), (
        "Sans observation, le constat le dit."
    )

    ecart_intention = soumissions_de_test(
        nombre=8,
        intention_reutilisation=["5", "5", "5", "5", "2", "2", "2", "2"],
        satisfaction_globale=["5", "5", "4", "3", "4", "1", "2", "3"],
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 4):
        phrase = exiger_dataframe_inchange(constat_satisfaction_intention, ecart_intention, "constat_satisfaction_intention")
    for attendu in (
        "Parmi les groupes d'au moins 4 observations", "s'observe selon la note de l'intention de réutilisation",
        "75,0 % pour une intention de 5 (4 observations) contre 25,0 % pour une intention de 2 (4 observations)",
        "soit 50,0 points d'écart", "pas une cause", "mesurée en même temps que la satisfaction globale",
    ):
        assert attendu in phrase, f"Constat de la satisfaction selon l'intention : « {attendu} » attendu dans :\n{phrase}"
    petit = constat_satisfaction_intention(ecart_intention)
    assert "Moins de deux notes d'intention de réutilisation comptent au moins 30 observations" in petit and "pas une cause" not in petit, (
        f"Avec des groupes de moins de 30 observations, aucun écart n'est commenté :\n{petit}"
    )

    notes_correlation = ["1", "2", "3", "4", "5"]
    phrase = constat_correlation_intention(
        soumissions_de_test(nombre=5, satisfaction_globale=notes_correlation, intention_reutilisation=notes_correlation)
    )
    assert "entre la satisfaction globale et l'intention de réutilisation est de 1,00 (forte, positive)" in phrase, f"Corrélation positive :\n{phrase}"
    assert "sur 5 observations" in phrase and "plus l'intention de réutilisation est élevée, plus la satisfaction globale tend à l'être" in phrase, (
        f"Corrélation positive :\n{phrase}"
    )
    assert "pas une cause" in phrase and "seuils indicatifs" in phrase, "Le constat rappelle association et seuils indicatifs."
    inversee = constat_correlation_intention(
        soumissions_de_test(nombre=5, satisfaction_globale=notes_correlation, intention_reutilisation=notes_correlation[::-1])
    )
    assert "-1,00 (forte, négative)" in inversee and "plus la satisfaction globale tend à être basse" in inversee, f"Corrélation négative :\n{inversee}"
    nulle = constat_correlation_intention(
        soumissions_de_test(nombre=5, satisfaction_globale=notes_correlation, intention_reutilisation=["2", "4", "5", "4", "2"])
    )
    assert "nulle" in nulle and "aucune tendance ne se dégage" in nulle and "tend à" not in nulle, f"Corrélation nulle :\n{nulle}"
    assert "n'est pas calculable (5 observations avec les deux notes)" in constat_correlation_intention(soumissions_de_test(nombre=5)), (
        "Corrélation non calculable : dit, avec les deux notes."
    )

    # Thèmes des commentaires : écart de satisfaction globale entre commentaires où le thème est repéré ou non.
    themes_satisfaction = soumissions_de_test(
        nombre=8,
        points_forts=["livraison"] * 4 + ["rien"] * 4,
        points_faibles=[pd.NA] * 8,
        satisfaction_globale=["5", "5", "4", "3", "4", "1", "2", "3"],
    )
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 4):
        phrase = exiger_dataframe_inchange(constat_themes_satisfaction, themes_satisfaction, "constat_themes_satisfaction")
    for attendu in (
        "s'observe selon le thème Livraison et colis (points forts)",
        "75,0 % pour les commentaires où le thème est repéré (4 observations) contre 25,0 % pour les commentaires où il ne l'est pas (4 observations)",
        "soit 50,0 points d'écart", "pas une cause", "ne veut pas dire que le répondant ne l'a pas vécu",
    ):
        assert attendu in phrase, f"Constat des thèmes et de la satisfaction : « {attendu} » attendu dans :\n{phrase}"
    petit = constat_themes_satisfaction(themes_satisfaction)
    assert "Aucun thème n'a deux groupes (repéré, non repéré) d'au moins 30 observations" in petit and "pas une cause" not in petit, (
        f"Avec des groupes de moins de 30 observations, aucun écart n'est commenté :\n{petit}"
    )

    asymetrique = soumissions_de_test(
        nombre=6, duree_session_minutes=["10", "12", "11", "9", "13", "400"]
    )
    phrase = constat_variables_numeriques(asymetrique)
    assert "la durée d'une session" in phrase and "maximum 400" in phrase and "au-dessus de la médiane" in phrase, (
        f"Constat sur la variable la plus asymétrique :\n{phrase}"
    )
    assert "Aucune variable numérique" in constat_variables_numeriques(soumissions_vides()), "Sans valeur, le constat le dit."

    # Constat de la récence : médiane, moitié centrale, maximum, valeurs extrêmes (Q3 + 1,5 x écart interquartile), dates écartées, corrélation.
    # Récences valides 0, 1, 10 et 92 : médiane 5,5 ; Q1 0,75 ; Q3 30,5 ; seuil 75,125 ; 92 le dépasse. Une date manquante, une postérieure.
    recences = soumissions_de_test(nombre=6, date_derniere_commande=dates_il_y_a([0, 1, 10, -1, None, 92]))
    phrase = exiger_dataframe_inchange(constat_recence, recences, "constat_recence")
    for attendu in (
        "Sur 4 observations avec une récence calculable, la dernière commande date de 5,5 jours en médiane avant la soumission du questionnaire",
        "moitié centrale de 0,75 jour à 30,5 jours, maximum 92 jours",
        "1 récence dépasse 75,125 jours (valeurs extrêmes au sens de Q3 + 1,5 fois l'écart interquartile), signalée et conservée",
        "1 observation sans récence calculable (une des deux dates manque) et 1 observation dont la dernière commande est postérieure "
        "à la soumission, écartée.",
        "La corrélation entre la satisfaction globale et la récence de la dernière commande n'est pas calculable "
        "(4 observations avec une récence calculable).",
    ):
        assert attendu in phrase, f"Constat de la récence : « {attendu} » attendu dans :\n{phrase}"

    # Accord au pluriel, valeurs extrêmes absentes, corrélation calculable, un seul jour.
    plusieurs = constat_recence(
        soumissions_de_test(
            nombre=8,
            satisfaction_globale=["5", "4", "3", "2", "1", "2", "3", "4"],
            date_derniere_commande=dates_il_y_a([0, 1, 2, 3, 4, 5, 200, 300]),
        )
    )
    assert "2 récences dépassent 131,75 jours" in plusieurs and "signalées et conservées" in plusieurs, (
        f"Quartiles 1,75 et 53,75 : seuil 131,75 ; 200 et 300 le dépassent :\n{plusieurs}"
    )
    sans_extreme = constat_recence(soumissions_de_test(nombre=4, date_derniere_commande=dates_il_y_a([0, 1, 10, 12])))
    assert "aucune récence ne dépasse 25,125 jours (valeurs extrêmes au sens de Q3 + 1,5 fois l'écart interquartile)" in sans_extreme, (
        f"Quartiles 0,75 et 10,5 : seuil 25,125 ; aucune valeur ne le dépasse :\n{sans_extreme}"
    )
    assert "0 observation sans récence calculable" in sans_extreme and "postérieure" not in sans_extreme, (
        "Sans date manquante ni postérieure, aucune observation écartée n'est citée."
    )
    correlee = constat_recence(
        soumissions_de_test(
            nombre=5, satisfaction_globale=["5", "4", "3", "2", "1"], date_derniere_commande=dates_il_y_a([1, 2, 3, 4, 5])
        )
    )
    assert (
        "La corrélation de Spearman entre la satisfaction globale et la récence de la dernière commande est de -1,00 (forte, négative), "
        "sur 5 observations : plus la dernière commande est ancienne, plus la satisfaction globale tend à être basse. "
        "C'est une association observée, pas une cause"
    ) in correlee, f"Corrélation négative de la satisfaction et de la récence :\n{correlee}"
    un_jour = constat_recence(soumissions_de_test(nombre=1, date_derniere_commande=dates_il_y_a([1])))
    assert "Sur 1 observation avec une récence calculable, la dernière commande date de 1 jour en médiane" in un_jour, (
        f"Au singulier : « 1 observation », « 1 jour » :\n{un_jour}"
    )
    assert constat_recence(soumissions_vides()) == "Aucune récence de la dernière commande n'est calculable : il n'y a rien à décrire.", (
        "Sans observation, le constat le dit."
    )

    # Constat de la relation des variables candidates : plus forte corrélation, plus grand écart, répartition par force, réserve.
    # Seule facilite_utilisation varie : une seule corrélation calculable (forte, positive) ; aucun groupe n'a 30 soumissions.
    une_seule = soumissions_de_test(
        nombre=6,
        satisfaction_globale=["1", "2", "3", "4", "5", "5"],
        facilite_utilisation=["1", "2", "3", "4", "5", "5"],
        age=["30"] * 6,
    )
    phrase = exiger_dataframe_inchange(constat_relation_variables_candidates, une_seule, "constat_relation_variables_candidates")
    assert phrase == (
        "Sur les 18 variables mesurées par une corrélation de Spearman (1 calculable), la plus forte en valeur absolue concerne "
        "la facilité d'utilisation (1,00, forte, positive) ; répartition par force : faible 0, modérée 0, assez forte 0, forte 1. "
        "Aucune des 4 variables mesurées par un écart entre groupes n'a deux groupes d'au moins 30 observations : aucun écart n'est commenté. "
        "Ces associations décrivent l'échantillon : ce ne sont pas des causes, les seuils de force sont indicatifs, "
        "et aucune variable n'est retenue ni écartée d'après un coefficient seul."
    ), f"Constat de la relation des variables candidates :\n{phrase}"

    # La corrélation la plus forte se lit en valeur absolue : facilite_utilisation (rho = -1) devance disponibilite (rho = 16/17 = 0,94).
    negative = soumissions_de_test(
        nombre=6,
        satisfaction_globale=["1", "2", "3", "4", "5", "5"],
        facilite_utilisation=["5", "4", "3", "2", "1", "1"],
        disponibilite=["1", "3", "2", "4", "5", "5"],
        age=["30"] * 6,
    )
    phrase = constat_relation_variables_candidates(negative)
    assert "(2 calculables), la plus forte en valeur absolue concerne la facilité d'utilisation (-1,00, forte, négative)" in phrase, (
        f"La plus forte corrélation en valeur absolue est négative :\n{phrase}"
    )

    # Avec un effectif minimal de 2 : écart selon l'équipement (66,7 % contre 0,0 %) ; huit corrélations calculables dont une modérée (0,4).
    with mock.patch.object(analyse_descriptive, "EFFECTIF_MINIMAL_COMPARAISON_GROUPES", 2):
        phrase = constat_relation_variables_candidates(jeu_relations())
    for attendu in (
        "Sur les 18 variables mesurées par une corrélation de Spearman (8 calculables)",
        "répartition par force : faible 0, modérée 1, assez forte 0, forte 7.",
        "Parmi les 4 variables mesurées par un écart entre groupes, le plus marqué s'observe selon l'équipement numérique : "
        "66,7 % de satisfaction élevée pour ordinateur contre 0,0 % pour smartphone, soit 66,7 points d'écart.",
    ):
        assert attendu in phrase, f"Constat de la relation des variables candidates : « {attendu} » attendu dans :\n{phrase}"
    assert "p-value" not in phrase and "significatif" not in phrase, "Aucun seuil de p-value : le constat ne parle pas de significativité."

    sans_soumission = constat_relation_variables_candidates(soumissions_vides())
    assert "Aucune des 18 variables mesurées par une corrélation de Spearman n'a de corrélation calculable" in sans_soumission, (
        f"Sans observation, aucune corrélation n'est calculable :\n{sans_soumission}"
    )

    for nom, jeu in (("jeu complet", soumissions), ("DataFrame sans observation", soumissions_vides())):
        constats = rediger_constats(jeu)
        assert list(constats) == [
            "Variables numériques", "Satisfaction globale", "Satisfaction globale et critères", "Critères entre eux",
            "Satisfaction selon le profil", "Satisfaction selon l'usage", "Récence de la dernière commande",
            "Service client", "Satisfaction selon la note du service client renseignée ou non",
            "Intention de réutilisation", "Satisfaction selon l'intention de réutilisation",
            "Satisfaction globale et intention de réutilisation", "Commentaires libres",
            "Satisfaction selon les thèmes des commentaires",
            "Relation des variables candidates avec la satisfaction globale",
        ], f"{nom} : rubriques inattendues : {list(constats)}."
        for rubrique, texte in constats.items():
            assert isinstance(texte, str) and texte.strip().endswith("."), f"{nom} : rubrique « {rubrique} » : phrase attendue."
            assert "nan" not in texte.lower().split() and "NaN" not in texte, f"{nom} : rubrique « {rubrique} » : « nan » écrit."

    print("OK : constats (chiffres recalculés à la main, accord, adaptation au résultat, cas non calculables, aucun « nan »).")


# ----------------------------------------------------------------------------------------
# 8. CSV RÉEL
# ----------------------------------------------------------------------------------------

# Totaux attendus pour l'export connu de 501 soumissions (500 après nettoyage).
TOTAUX_ATTENDUS = {
    501: {
        "notes": [23, 31, 81, 161, 204],
        "niveaux": [135, 365],
        "situations": [179, 154, 106, 61],
        "service_client": [199, 301],
        # Thèmes de config.py, dans l'ordre de config.py (12), recomptés à part, sans passer par le module : le texte de chaque
        # commentaire est découpé en mots et chaque mot-clé est cherché comme suite de mots consécutifs.
        "themes_forts": [60, 35, 0, 49, 1, 5, 32, 19, 34, 0, 12, 0],
        "themes_faibles": [38, 25, 31, 2, 4, 5, 21, 10, 10, 18, 3, 10],
        # Commentaires sans thème repéré, dont sans thème connu, puis à examiner (points forts, points faibles).
        "sans_theme": [16, 39],
        "sans_theme_connu": [14, 38],
        "a_examiner": [2, 1],
        "rho": 0.502,
        # Récence de la dernière commande (après nettoyage, aucune date postérieure) et tranches de config.py, puis sans tranche.
        "recence": {"n": 489, "manquantes": 11, "posterieures": 0, "minimum": 0, "q1": 5, "mediane": 21, "q3": 63, "maximum": 682,
                    "effectif_valeurs_extremes": 67},
        "tranches_recence": [281, 101, 45, 62, 11],
        # Relation avec la satisfaction globale, recomptée à part avec scipy (corrélation de Spearman, couples complets) :
        # variable -> (rho arrondi à 3 décimales, effectif exploitable, valeurs manquantes).
        "relation_spearman": {
            "facilite_utilisation": (0.283, 500, 0), "facilite_navigation": (0.283, 500, 0), "temps_reponse": (0.234, 500, 0),
            "disponibilite": (0.366, 500, 0), "design_interface": (0.196, 500, 0), "securite_percue": (0.396, 500, 0),
            "accessibilite": (0.258, 500, 0), "fiabilite": (0.384, 500, 0), "qualite_service": (0.494, 500, 0),
            "note_assistance": (0.427, 199, 301), "nombre_commandes_12_mois": (-0.152, 491, 9),
            "nombre_problemes_12_mois": (-0.320, 495, 5), "frequence_utilisation": (-0.105, 500, 0),
            "duree_session_minutes": (0.055, 500, 0), "recence_derniere_commande_jours": (0.103, 489, 11),
            "age": (-0.003, 500, 0), "aisance_numerique": (-0.021, 500, 0), "zone_residence": (-0.007, 500, 0),
        },
        # Variables sans ordre : (groupe haut, groupe bas, écart de part de satisfaction élevée entre eux, arrondi à 3 décimales).
        "relation_ecarts": {
            "equipement_numerique": ("les_deux", "ordinateur", 0.018),
            "statut_professionnel": ("etudiant", "emploi", 0.021),
            "abonnement": ("sans_abonnement", "avec_abonnement", 0.028),
            "a_note_assistance": (SITUATION_NOTE_SERVICE_CLIENT_NON_RENSEIGNEE, SITUATION_NOTE_SERVICE_CLIENT_RENSEIGNEE, 0.052),
        },
    },
}


def test_csv_reel():
    """Contrôles sur le CSV réel : identités entre les comptages, puis totaux attendus pour l'export connu."""
    if not FICHIER_SOUMISSIONS_BRUTES.exists():
        pytest.skip(f"IGNORÉ : {FICHIER_SOUMISSIONS_BRUTES} est absent (il n'est pas dans Git) : contrôles sur le CSV réel non lancés.")

    # CSV -> DataFrame -> noms courts -> dates converties -> nettoyage. Le texte des commentaires n'est jamais affiché.
    soumissions, _ = convertir_dates(renommer_colonnes_dataframe(charger_soumissions_brutes(FICHIER_SOUMISSIONS_BRUTES)))
    nettoyees, _ = nettoyer_soumissions(soumissions)
    nombre = len(nettoyees)

    repartition = exiger_dataframe_inchange(repartition_satisfaction_globale, nettoyees, "repartition_satisfaction_globale (CSV réel)")
    indicateurs = indicateurs_satisfaction_globale(nettoyees)
    situations = situations_commentaires(nettoyees)
    par_question = commentaires_par_question(nettoyees)
    situations_note = situations_note_service_client(nettoyees)
    comparaison_note_assistance = satisfaction_selon_a_note_assistance(nettoyees)
    notes_service_client = repartition_service_client(nettoyees)
    intention = repartition_intention_reutilisation(nettoyees)
    comparaison_intention = satisfaction_selon_intention(nettoyees)
    correlation_intention = correlation_satisfaction_intention_reutilisation(nettoyees)
    themes = themes_commentaires(nettoyees)
    comparaison_themes = satisfaction_selon_theme(nettoyees)
    lectures = comparer_themes_forts_faibles(nettoyees)
    matrice = matrice_spearman_criteres(nettoyees)
    correlation = correlation_satisfaction_moyenne_criteres(nettoyees)
    profil = satisfaction_selon_profil(nettoyees)

    # Identités vraies pour tout export.
    assert repartition["effectif"].sum() == nombre and indicateurs["n"] == nombre, (
        "Chaque observation nettoyée a une note de satisfaction globale valide."
    )
    attendu = _compter_niveaux_satisfaction(_compter_notes(nettoyees))
    assert [indicateurs["effectif_faible"], indicateurs["effectif_eleve"]] == [attendu["faible à modérée"], attendu["élevée"]], (
        "Les niveaux doivent être ceux comptés par nettoyage.py."
    )
    assert situations["effectif"].sum() == nombre, "Les quatre situations de commentaires s'excluent et couvrent toutes les observations."
    effectifs_situations = situations.set_index("situation")["effectif"]
    assert par_question["effectif"].tolist() == [
        effectifs_situations["points forts seulement"] + effectifs_situations["points forts et points faibles"],
        effectifs_situations["points faibles seulement"] + effectifs_situations["points forts et points faibles"],
    ], "Les commentaires de chaque question doivent être ceux des situations qui la contiennent."
    assert situations_note["effectif"].sum() == nombre, "Une observation a une note du service client, ou n'en a pas."
    assert comparaison_note_assistance["effectif"].tolist() == [situations_note.loc[1, "effectif"], situations_note.loc[0, "effectif"]], (
        "Les deux groupes doivent compter les observations sans et avec note du service client."
    )
    assert notes_service_client["effectif"].sum() == situations_note.loc[0, "effectif"], (
        "Les cinq notes du service client doivent totaliser les notes renseignées."
    )
    assert tableau_notes(nettoyees).loc[COLONNE_SERVICE_CLIENT, "manquantes"] == situations_note.loc[1, "effectif"], (
        "Les valeurs manquantes de la section 1 doivent être les notes non renseignées du service client."
    )
    assert intention["effectif"].sum() == nombre and comparaison_intention["effectif"].sum() == nombre, (
        "Après nettoyage, chaque observation a une note d'intention de réutilisation et une satisfaction globale valides."
    )
    assert correlation_intention["n"] == nombre, "La corrélation avec l'intention porte sur toutes les observations nettoyées."
    assert moyenne_criteres(nettoyees).notna().all() and correlation["n"] == nombre, (
        "Après nettoyage, les neuf critères sont renseignés pour chaque observation."
    )
    assert matrice.shape == (9, 9) and abs(matrice.values - matrice.values.T).max() < 1e-12, "Matrice 9 x 9 symétrique."
    assert abs(matrice.values.diagonal() - 1.0).max() < 1e-12 and matrice.abs().max().max() <= 1.0 + 1e-12, (
        "Diagonale égale à 1, corrélations comprises entre -1 et 1."
    )
    for variable, groupes in profil.groupby("variable", sort=False):
        assert groupes["effectif"].sum() == nombre, f"Les groupes de {variable} couvrent toutes les observations."
    assert not (themes[["points_forts_part", "points_faibles_part"]] > 1).any().any(), "Une part de thème ne dépasse pas 100 %."
    for colonne, effectif in zip(VARIABLES_TEXTUELLES, par_question["effectif"]):
        for variable, groupes in comparaison_themes[comparaison_themes["variable"].str.endswith(f"({NOMS_COMMENTAIRES[colonne]})")].groupby("variable"):
            assert groupes["effectif"].sum() == effectif, (
                f"{variable} : les groupes repéré et non repéré comptent les répondants qui ont commenté ({effectif})."
            )
    # Récence et relations : identités vraies pour tout export nettoyé.
    indicateurs_de_recence = indicateurs_recence(nettoyees)
    assert indicateurs_de_recence["posterieures"] == 0, "Le nettoyage neutralise les dates postérieures à l'observation : aucune récence négative."
    assert indicateurs_de_recence["n"] + indicateurs_de_recence["manquantes"] == nombre, "Une observation a une récence valide ou n'en a pas."
    tranches_de_recence = repartition_tranches_recence(nettoyees)
    assert tranches_de_recence["effectif"].sum() == nombre and tranches_de_recence["effectif"].iloc[:-1].sum() == indicateurs_de_recence["n"], (
        "Les tranches de récence couvrent toutes les observations, et celles qui ont une récence valide sont dans une tranche."
    )
    usage = satisfaction_selon_usage(nettoyees)
    assert usage[usage["variable"] == COLONNE_TRANCHE_RECENCE]["effectif"].sum() == indicateurs_de_recence["n"], (
        "Chaque récence valide est dans une tranche, avec une satisfaction globale valide après nettoyage."
    )
    for variable, groupes in usage.groupby("variable", sort=False):
        assert groupes["effectif"].sum() <= nombre, f"Les groupes de {variable} comptent au plus une fois chaque observation."
    relation = relation_variables_candidates(nettoyees).set_index("variable")
    assert len(relation) == 22 and (relation["effectif_exploitable"] <= nombre).all(), "22 variables, au plus une valeur par observation."
    assert relation.loc["note_assistance", "effectif_exploitable"] == situations_note.loc[0, "effectif"], (
        "Les notes du service client exploitables sont les notes renseignées."
    )
    assert relation.loc[COLONNE_A_NOTE_ASSISTANCE, "effectif_exploitable"] == nombre, "Toute observation a une valeur pour a_note_assistance."
    assert not (relation["rho"].abs() > 1).any(), "Une corrélation est comprise entre -1 et 1."
    selon_notes_reel = satisfaction_selon_notes_evaluations(nettoyees)
    assert (selon_notes_reel.groupby("variable", sort=False)["effectif"].sum() == relation.loc[VARIABLES_NOTEES_EVALUATIONS, "effectif_exploitable"]).all(), (
        "Pour chaque variable notée, les cinq groupes comptent les observations où la note et la satisfaction globale sont valides."
    )
    assert set(lectures["lecture"]) <= set(LECTURES_THEMES), "Chaque thème a l'une des quatre lectures."

    # Aucun commentaire ne doit être visible dans les résultats.
    commentaires = [
        texte
        for colonne in VARIABLES_TEXTUELLES
        for texte in nettoyees[colonne].dropna().astype(str)
        if len(texte.strip()) >= 20
    ]
    exiger_sans_texte(
        [situations, par_question, themes, lectures, comparaison_themes, commentaires_sans_theme(nettoyees), profil,
         comparaison_intention, relation_variables_candidates(nettoyees), usage, satisfaction_selon_notes_evaluations(nettoyees),
         *rediger_constats(nettoyees).values()],
        commentaires,
        "CSV réel",
    )

    # Totaux attendus pour l'export connu.
    if len(soumissions) in TOTAUX_ATTENDUS:
        totaux = TOTAUX_ATTENDUS[len(soumissions)]
        assert repartition["effectif"].tolist() == totaux["notes"], f"Notes : {repartition['effectif'].tolist()} (attendu {totaux['notes']})."
        niveaux = [indicateurs["effectif_faible"], indicateurs["effectif_eleve"]]
        assert niveaux == totaux["niveaux"], f"Niveaux : {niveaux} (attendu {totaux['niveaux']})."
        assert situations_note["effectif"].tolist() == totaux["service_client"], (
            f"Notes du service client renseignées et non renseignées : {situations_note['effectif'].tolist()} (attendu {totaux['service_client']})."
        )
        assert situations["effectif"].tolist() == totaux["situations"], (
            f"Situations des commentaires : {situations['effectif'].tolist()} (attendu {totaux['situations']})."
        )
        assert themes["points_forts_effectif"].tolist() == totaux["themes_forts"], (
            f"Thèmes des points forts : {themes['points_forts_effectif'].tolist()} (attendu {totaux['themes_forts']})."
        )
        assert themes["points_faibles_effectif"].tolist() == totaux["themes_faibles"], (
            f"Thèmes des points faibles : {themes['points_faibles_effectif'].tolist()} (attendu {totaux['themes_faibles']})."
        )
        sans_theme_reel = commentaires_sans_theme(nettoyees)
        for nom, colonne in (("sans_theme", "effectif_sans_theme"), ("sans_theme_connu", "effectif_sans_theme_connu"), ("a_examiner", "effectif_a_examiner")):
            assert sans_theme_reel[colonne].tolist() == totaux[nom], (
                f"Commentaires {nom} : {sans_theme_reel[colonne].tolist()} (attendu {totaux[nom]})."
            )
        exiger_proche(correlation["rho"], totaux["rho"], "Corrélation satisfaction globale / moyenne des critères", tolerance=5e-4)

        for nom, valeur in totaux["recence"].items():
            exiger_proche(indicateurs_de_recence[nom], valeur, f"Récence de la dernière commande « {nom} »")
        assert tranches_de_recence["effectif"].tolist() == totaux["tranches_recence"], (
            f"Tranches de récence : {tranches_de_recence['effectif'].tolist()} (attendu {totaux['tranches_recence']})."
        )
        for variable, (rho, effectif, manquantes) in totaux["relation_spearman"].items():
            exiger_proche(relation.loc[variable, "rho"], rho, f"Corrélation de Spearman de {variable}", tolerance=5e-4)
            assert (relation.loc[variable, "effectif_exploitable"], relation.loc[variable, "valeurs_manquantes"]) == (effectif, manquantes), (
                f"{variable} : effectif et valeurs manquantes {relation.loc[variable, ['effectif_exploitable', 'valeurs_manquantes']].tolist()} "
                f"(attendu {[effectif, manquantes]})."
            )
        for variable, (haut, bas, ecart) in totaux["relation_ecarts"].items():
            assert (relation.loc[variable, "groupe_haut"], relation.loc[variable, "groupe_bas"]) == (haut, bas), (
                f"{variable} : groupes {relation.loc[variable, ['groupe_haut', 'groupe_bas']].tolist()} (attendu {[haut, bas]})."
            )
            exiger_proche(relation.loc[variable, "ecart_part_elevee"], ecart, f"Écart de satisfaction élevée selon {variable}", tolerance=5e-4)
        controle = f"totaux attendus de l'export de {len(soumissions)} observations retrouvés"
    else:
        controle = f"totaux attendus non contrôlés ({len(soumissions)} observations, export inconnu)"

    print(
        f"OK : CSV réel ({nombre} observations nettoyées : notes, niveaux, service client, intention de réutilisation, situations de commentaires, "
        f"thèmes et satisfaction, matrice 9 x 9, profils, aucun texte de commentaire dans les résultats) ; {controle}."
    )

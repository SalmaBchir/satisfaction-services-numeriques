"""
test_config.py : vérifie la cohérence de sources/config.py.
"""

import csv
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
import pytest


RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from sources.config import (  # noqa: E402
    BORNES_TRANCHES_AGE,
    BORNES_TRANCHES_RECENCE_JOURS,
    CODES_REPONSES,
    COLONNE_A_NOTE_ASSISTANCE,
    COLONNE_CIBLE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    COLONNE_SATISFACTION_ELEVEE,
    COLONNES_CANDIDATES,
    COLONNES_EXCLUES,
    CONDITIONS_COLLECTE,
    ECART_MINIMAL_THEMES_FORTS_FAIBLES,
    ECART_SATISFACTION_INTENTION,
    ECHELLE_MAX,
    ECHELLE_MIN,
    EFFECTIF_MINIMAL_COMPARAISON_GROUPES,
    EFFECTIF_MINIMAL_INDICATEUR_THEME,
    EFFECTIF_REFERENCE_INDICATEUR_THEME,
    ENCODAGE_CSV,
    ETIQUETTES_QUALIFICATION_CORRELATION,
    ETIQUETTES_TRANCHES_AGE,
    ETIQUETTES_TRANCHES_RECENCE,
    DOSSIER_MODELES,
    FICHIER_DICTIONNAIRE,
    FICHIER_MODELE_NOTE,
    FICHIER_REFERENCE_EXPLICATION,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    GRAINE_DECOUPAGE,
    GRAINE_EXPLICATION,
    GRAINE_CIBLE_PERMUTEE,
    GRAINE_MODELISATION,
    MOIS_COHERENCE_COMMANDE,
    MOTIFS_DONNEES_PERSONNELLES,
    NATURES_VARIABLES,
    NATURES_VARIABLES_DERIVEES,
    ALTERNATIVES_NB_ARBRES,
    ALTERNATIVES_NB_REPETITIONS,
    ALTERNATIVES_PENALITE,
    ALTERNATIVES_PLIS_REGLAGE,
    ALTERNATIVES_PLIS_VALIDATION,
    ALTERNATIVES_PROFONDEUR,
    NB_ARBRES,
    NB_COLONNES_ATTENDU,
    NB_ERREURS_TYPES_MARGE,
    NB_PERMUTATIONS,
    NB_PERMUTATIONS_CIBLE,
    NB_PLIS_REGLAGE,
    NB_PLIS_VALIDATION,
    GRILLES_PENALITE,
    GRILLES_PROFONDEUR,
    NB_REPETITIONS_VALIDATION,
    PENALITE,
    PROFONDEUR_FORET,
    SEUIL_HAUSSE_INCERTITUDE,
    NOMS_COLONNES_DATAFRAME,
    NOMS_COURTS_THEMES,
    ORDRE_ORDINAL,
    PART_TEST,
    PLAGES_VALIDES,
    PREFIXES_INDICATEURS_THEMES,
    RACINE as RACINE_CONFIG,
    COMMENTAIRES_SANS_THEME,
    SEUIL_PROBABILITE_TEST,
    SEUIL_SATISFACTION,
    SEUILS_QUALIFICATION_CORRELATION,
    SEUILS_VIGILANCE,
    THEMES_COMMENTAIRES,
    VALEUR_NOTE_ASSISTANCE_ABSENTE,
    VARIABLES_A_ENCODER_NUMERIQUEMENT,
    VARIABLES_COMPLETEES_PAR_LA_MEDIANE,
    VARIABLES_DECIMALES_ACCEPTEES,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_ORDINALES_LIKERT,
    VARIABLES_PROFIL,
    VARIABLES_QUALITATIVES,
    VARIABLES_QUALITATIVES_NOMINALES,
    VARIABLES_QUALITATIVES_ORDINALES,
    VARIABLES_QUANTITATIVES,
    VARIABLES_QUANTITATIVES_CONTINUES,
    VARIABLES_QUANTITATIVES_DISCRETES,
    VARIABLES_SCENARIO_A,
    VARIABLES_SCENARIO_B,
    VARIABLES_TEMPORELLES,
    VARIABLES_TEXTUELLES,
    VARIABLES_TRANSFORMEES_PAR_LOG,
    VARIABLES_USAGE,
)


# ----------------------------------------------------------------------------------------
# 1. CONCORDANCE AVEC LE DICTIONNAIRE DES VARIABLES (CSV)
# ----------------------------------------------------------------------------------------

def test_dictionnaire():
    """Compare config.py et questionnaire/dictionnaire_variables.csv (noms, ordre, nature, rôle, codes, etc.)."""
    if not FICHIER_DICTIONNAIRE.exists():
        pytest.skip(f"Dictionnaire introuvable : {FICHIER_DICTIONNAIRE}")
    with open(FICHIER_DICTIONNAIRE, encoding=ENCODAGE_CSV, newline="") as fichier:
        lignes = list(csv.DictReader(fichier))

    variables = [ligne["variable"] for ligne in lignes]
    assert variables == NOMS_COLONNES_DATAFRAME, (
        "NOMS_COLONNES_DATAFRAME ne correspond pas au dictionnaire des variables :\n"
        f"  dictionnaire : {variables}\n"
        f"  config.py    : {NOMS_COLONNES_DATAFRAME}"
    )

    # Tranches envisageables pour les graphiques mais non retenues dans le notebook 04 (leurs valeurs brutes sont comparées par Spearman) :
    # le dictionnaire le dit, pour ne pas laisser penser que ces variables ne sont pas analysées.
    par_variable = {ligne["variable"]: ligne for ligne in lignes}
    for variable in ("nombre_commandes_12_mois", "nombre_problemes_12_mois", "duree_session_minutes"):
        texte = par_variable[variable]["discretisation"]
        assert "envisageables" in texte and "non retenues dans le notebook 04" in texte and "Spearman" in texte, (
            f"{variable} : le dictionnaire doit dire que les tranches sont envisageables mais non retenues (valeurs brutes, Spearman) : « {texte} »."
        )

    # Nature : début du texte attendu dans le dictionnaire, selon la famille définie dans config.py.
    nature_attendue = {}
    nature_attendue.update(dict.fromkeys(VARIABLES_TEMPORELLES, "Date"))
    nature_attendue.update(dict.fromkeys(VARIABLES_QUANTITATIVES_DISCRETES, "Quantitative discrète"))
    nature_attendue.update(dict.fromkeys(VARIABLES_QUANTITATIVES_CONTINUES, "Quantitative continue"))
    nature_attendue.update(dict.fromkeys(VARIABLES_ORDINALES_LIKERT, "Qualitative ordinale"))
    nature_attendue.update(dict.fromkeys(VARIABLES_QUALITATIVES_NOMINALES, "Qualitative nominale"))
    nature_attendue.update(dict.fromkeys(VARIABLES_QUALITATIVES_ORDINALES, "Qualitative ordinale"))
    nature_attendue.update(dict.fromkeys(VARIABLES_TEXTUELLES, "Texte"))

    for ligne in lignes:
        variable = ligne["variable"]

        # Rôle : Cible, Exclue ou Candidate (la sélection des variables vient après l'analyse descriptive).
        if variable == COLONNE_CIBLE:
            role_attendu = "Cible"
        elif variable in COLONNES_EXCLUES:
            role_attendu = "Exclue"
        else:
            role_attendu = "Candidate"

        assert ligne["nature"].startswith(nature_attendue[variable]), (
            f"Nature incohérente pour {variable} : dictionnaire « {ligne['nature']} », "
            f"config.py attend « {nature_attendue[variable]} »."
        )
        assert ligne["role"].startswith(role_attendu), (
            f"Rôle incohérent pour {variable} : dictionnaire « {ligne['role']} », "
            f"config.py attend « {role_attendu} »."
        )

        # Famille : le rôle du dictionnaire précise « (profil) » ou « (usage) » comme VARIABLES_PROFIL et VARIABLES_USAGE.
        # La récence est dérivée de date_derniere_commande : c'est cette colonne source qui porte le rôle dans le dictionnaire.
        source_usage = {
            "date_derniere_commande" if colonne == COLONNE_RECENCE_DERNIERE_COMMANDE else colonne for colonne in VARIABLES_USAGE
        }
        if variable in VARIABLES_PROFIL:
            assert ligne["role"] == "Candidate (profil)", (
                f"Rôle incohérent pour {variable} : dictionnaire « {ligne['role']} », attendu « Candidate (profil) » (VARIABLES_PROFIL)."
            )
        elif variable in source_usage:
            assert ligne["role"].startswith("Candidate (usage"), (
                f"Rôle incohérent pour {variable} : dictionnaire « {ligne['role']} », attendu « Candidate (usage… » (VARIABLES_USAGE)."
            )
        else:
            assert "(profil)" not in ligne["role"] and "(usage" not in ligne["role"], (
                f"{variable} n'est ni dans VARIABLES_PROFIL ni dans VARIABLES_USAGE : son rôle « {ligne['role']} » ne doit pas les citer."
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

    # Variables dérivées : le dictionnaire porte exactement les noms de config.py, et plus les anciens noms.
    ligne_note_assistance = next(ligne for ligne in lignes if ligne["variable"] == "note_assistance")
    assert COLONNE_RECENCE_DERNIERE_COMMANDE in ligne_date["encodage"] and "jours_depuis" not in ligne_date["encodage"], (
        f"L'encodage de date_derniere_commande doit citer {COLONNE_RECENCE_DERNIERE_COMMANDE} (nom de config.py) : {ligne_date['encodage']}."
    )
    assert COLONNE_A_NOTE_ASSISTANCE in ligne_note_assistance["controle"] and "a_evalue_assistance" not in ligne_note_assistance["controle"], (
        f"Le contrôle de note_assistance doit citer {COLONNE_A_NOTE_ASSISTANCE} (nom de config.py) : {ligne_note_assistance['controle']}."
    )
    for nom in (COLONNE_RECENCE_DERNIERE_COMMANDE, COLONNE_A_NOTE_ASSISTANCE):
        assert not any(ligne["variable"] == nom for ligne in lignes), (
            f"{nom} est une variable dérivée : elle n'a pas de ligne propre dans le dictionnaire (une ligne par colonne du DataFrame)."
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

    # Préparation : l'encodage annonce la médiane et log(1 + x) pour les mêmes variables que config.py
    # (la récence, dérivée, est décrite par sa colonne source date_derniere_commande).
    for traitement, variables in (
        ("médiane du jeu d’apprentissage", VARIABLES_COMPLETEES_PAR_LA_MEDIANE),
        ("log(1 + x)", VARIABLES_TRANSFORMEES_PAR_LOG),
    ):
        attendues = {
            "date_derniere_commande" if variable == COLONNE_RECENCE_DERNIERE_COMMANDE else variable for variable in variables
        }
        citees = {ligne["variable"] for ligne in lignes if traitement in ligne["encodage"]}
        assert citees == attendues, (
            f"Variables dont l'encodage cite « {traitement} » : dictionnaire {sorted(citees)}, config.py {sorted(attendues)}."
        )

    assert COLONNE_SATISFACTION_ELEVEE in par_variable[COLONNE_CIBLE]["encodage"], (
        f"L'encodage de {COLONNE_CIBLE} doit citer {COLONNE_SATISFACTION_ELEVEE} (nom de config.py)."
    )
    for source, prefixe in PREFIXES_INDICATEURS_THEMES.items():
        encodage = par_variable[source]["encodage"]
        seuil = f"au moins {EFFECTIF_MINIMAL_INDICATEUR_THEME} observations sur {EFFECTIF_REFERENCE_INDICATEUR_THEME}"
        assert prefixe in encodage and seuil in encodage, (
            f"L'encodage de {source} doit citer le préfixe {prefixe} et le seuil de config.py (« {seuil} ») : {encodage}."
        )

    print(
        "Dictionnaire des variables : noms, ordre, natures, rôles, codes, plages, "
        "variables facultatives, seuils de vigilance, mois de cohérence, écart des notes et préparation cohérents."
    )


# ----------------------------------------------------------------------------------------
# 2. PARAMÈTRES DE L'ANALYSE DESCRIPTIVE (THÈMES DES COMMENTAIRES, SEUILS)
# ----------------------------------------------------------------------------------------

def test_parametres_analyse_descriptive():
    """Vérifie les thèmes des commentaires et les seuils de l'analyse descriptive."""
    assert THEMES_COMMENTAIRES and all(isinstance(theme, str) and theme for theme in THEMES_COMMENTAIRES), (
        "THEMES_COMMENTAIRES doit contenir au moins un thème, nommé par un texte non vide."
    )

    deja_vus = {}
    for theme, mots_cles in THEMES_COMMENTAIRES.items():
        assert mots_cles, f"Le thème « {theme} » doit avoir au moins un mot-clé."
        assert len(set(mots_cles)) == len(mots_cles), f"Le thème « {theme} » contient un mot-clé en double."

        for mot in mots_cles:
            # Un mot-clé est écrit sous la forme où le commentaire est mis avant la recherche :
            # minuscules, sans accent, lettres et chiffres séparés par des espaces simples.
            sans_accent = "".join(
                caractere for caractere in unicodedata.normalize("NFD", mot) if not unicodedata.combining(caractere)
            )
            assert sans_accent == mot and re.fullmatch(r"[a-z0-9]+( [a-z0-9]+)*", mot), (
                f"Mot-clé « {mot} » (thème « {theme} ») : attendu en minuscules, sans accent ni ponctuation, "
                "avec des espaces simples."
            )
            assert mot not in deja_vus, (
                f"Le mot-clé « {mot} » est dans deux thèmes (« {deja_vus[mot]} » et « {theme} ») : "
                "un commentaire serait compté deux fois pour un seul mot."
            )
            deja_vus[mot] = theme

    assert COMMENTAIRES_SANS_THEME and len(set(COMMENTAIRES_SANS_THEME)) == len(COMMENTAIRES_SANS_THEME), (
        "COMMENTAIRES_SANS_THEME doit contenir au moins une réponse, sans doublon."
    )
    for reponse in COMMENTAIRES_SANS_THEME:
        # Une réponse est écrite sous la forme normalisée des commentaires : comparée au commentaire entier, elle doit lui ressembler.
        assert re.fullmatch(r"[a-z0-9]+( [a-z0-9]+)*", reponse), (
            f"Réponse sans thème connu « {reponse} » : attendue en minuscules, sans accent ni ponctuation, avec des espaces simples."
        )

    seuils = SEUILS_QUALIFICATION_CORRELATION
    assert all(0 < seuil < 1 for seuil in seuils) and seuils == sorted(set(seuils)), (
        f"Les seuils de qualification des corrélations doivent être strictement croissants et compris entre 0 et 1 : {seuils}."
    )
    assert len(ETIQUETTES_QUALIFICATION_CORRELATION) == len(seuils) + 1, (
        "Il faut une étiquette de plus que de seuils de corrélation."
    )
    assert len(set(ETIQUETTES_QUALIFICATION_CORRELATION)) == len(ETIQUETTES_QUALIFICATION_CORRELATION) and all(
        ETIQUETTES_QUALIFICATION_CORRELATION
    ), "Les étiquettes de qualification des corrélations doivent être distinctes et non vides."

    assert isinstance(EFFECTIF_MINIMAL_COMPARAISON_GROUPES, int) and EFFECTIF_MINIMAL_COMPARAISON_GROUPES >= 2, (
        "L'effectif minimal d'un groupe doit être un entier au moins égal à 2."
    )
    assert isinstance(ECART_MINIMAL_THEMES_FORTS_FAIBLES, float) and 0 < ECART_MINIMAL_THEMES_FORTS_FAIBLES < 1, (
        "L'écart minimal entre points forts et points faibles doit être une part strictement comprise entre 0 et 1."
    )
    assert isinstance(SEUIL_PROBABILITE_TEST, float) and 0 < SEUIL_PROBABILITE_TEST < 1, (
        "Le seuil de probabilité des tests d'association doit être une probabilité strictement comprise entre 0 et 1."
    )

    print(
        f"OK : analyse descriptive ({len(THEMES_COMMENTAIRES)} thèmes de commentaires sans mot-clé en double, "
        f"{len(COMMENTAIRES_SANS_THEME)} réponses sans thème connu, seuils de corrélation {seuils}, effectif minimal d'un groupe, écart minimal des thèmes)."
    )


# ----------------------------------------------------------------------------------------
# 3. PARAMÈTRES DE LA PRÉPARATION DES DONNÉES ET SCÉNARIOS
# ----------------------------------------------------------------------------------------

def test_parametres_preparation():
    """Vérifie les paramètres de la préparation des données et les scénarios de modélisation."""
    assert COLONNE_SATISFACTION_ELEVEE not in NOMS_COLONNES_DATAFRAME, (
        "La cible binaire est une colonne créée : son nom ne doit pas exister parmi les colonnes du questionnaire."
    )
    assert 0 < PART_TEST < 0.5, "La part de test doit laisser la majorité des observations à l'apprentissage."
    assert isinstance(GRAINE_DECOUPAGE, int), "La graine du découpage doit être un nombre entier."

    # Scénarios : 11 puis 22 variables, emboîtés, sans cible, variable exclue, texte brut ni date brute.
    for variables, nombre in ((VARIABLES_SCENARIO_A, 11), (VARIABLES_SCENARIO_B, 22)):
        assert len(variables) == len(set(variables)) == nombre, f"{nombre} variables distinctes attendues : {variables}."
    assert set(VARIABLES_SCENARIO_A) < set(VARIABLES_SCENARIO_B), "Le scénario A doit être inclus dans le scénario B."
    ajouts_de_b = set(VARIABLES_GRILLE_EVALUATION) | {COLONNE_A_NOTE_ASSISTANCE, "note_assistance"}
    assert set(VARIABLES_SCENARIO_B) - set(VARIABLES_SCENARIO_A) == ajouts_de_b, (
        "Le scénario B ajoute à A les neuf critères de la grille, a_note_assistance et note_assistance, rien d'autre."
    )
    assert set(VARIABLES_SCENARIO_B) <= set(COLONNES_CANDIDATES) | set(NATURES_VARIABLES_DERIVEES), (
        "Un scénario ne contient que des variables candidates ou dérivées."
    )
    interdites = set(COLONNES_EXCLUES) | set(VARIABLES_TEXTUELLES) | set(VARIABLES_TEMPORELLES)
    assert not set(VARIABLES_SCENARIO_B) & interdites, (
        f"Variables interdites dans un scénario : {sorted(set(VARIABLES_SCENARIO_B) & interdites)}."
    )

    # Médiane et logarithme : des variables numériques du scénario A.
    numeriques_a = set(VARIABLES_SCENARIO_A) & (set(VARIABLES_QUANTITATIVES) | {COLONNE_RECENCE_DERNIERE_COMMANDE})
    for variables in (VARIABLES_COMPLETEES_PAR_LA_MEDIANE, VARIABLES_TRANSFORMEES_PAR_LOG):
        assert variables and len(variables) == len(set(variables)) and set(variables) <= numeriques_a, (
            f"Liste attendue : des variables numériques du scénario A, sans doublon : {variables}."
        )
    assert VALEUR_NOTE_ASSISTANCE_ABSENTE < ECHELLE_MIN, (
        "La valeur d'une note du service client absente doit être hors de l'échelle, pour ne pas ressembler à une note."
    )

    # Indicateurs de thèmes : un nom court par thème (dans le même ordre) et un préfixe par question ouverte.
    assert list(NOMS_COURTS_THEMES) == list(THEMES_COMMENTAIRES), "Il faut un nom court par thème, dans le même ordre."
    noms = list(NOMS_COURTS_THEMES.values())
    assert len(set(noms)) == len(noms) and all(re.fullmatch(r"[a-z]+(_[a-z]+)*", nom) for nom in noms), (
        f"Noms courts attendus distincts, en minuscules, sans accent, avec des tirets bas : {noms}."
    )
    assert list(PREFIXES_INDICATEURS_THEMES) == VARIABLES_TEXTUELLES, "Il faut un préfixe par question ouverte."
    assert len(set(PREFIXES_INDICATEURS_THEMES.values())) == len(PREFIXES_INDICATEURS_THEMES), "Les préfixes doivent différer."
    assert isinstance(EFFECTIF_MINIMAL_INDICATEUR_THEME, int) and EFFECTIF_MINIMAL_INDICATEUR_THEME >= 1, (
        "L'effectif minimal d'un indicateur de thème doit être un entier positif."
    )
    assert EFFECTIF_REFERENCE_INDICATEUR_THEME > EFFECTIF_MINIMAL_INDICATEUR_THEME, (
        "L'effectif de référence du seuil doit dépasser l'effectif minimal d'un indicateur."
    )

    print(
        f"OK : préparation (scénarios A de {len(VARIABLES_SCENARIO_A)} et B de {len(VARIABLES_SCENARIO_B)} variables, "
        f"part de test {PART_TEST * 100:.0f} %, graine {GRAINE_DECOUPAGE}, {len(noms)} noms courts de thèmes, "
        f"seuil d'un indicateur {EFFECTIF_MINIMAL_INDICATEUR_THEME} sur {EFFECTIF_REFERENCE_INDICATEUR_THEME})."
    )


# ----------------------------------------------------------------------------------------
# 4. PARAMÈTRES DE LA MODÉLISATION
# ----------------------------------------------------------------------------------------

def test_parametres_modelisation():
    """Vérifie les paramètres de la validation croisée, les hyperparamètres des modèles et les alternatives essayées."""
    for nom, valeur in (
        ("NB_PLIS_VALIDATION", NB_PLIS_VALIDATION),
        ("NB_PLIS_REGLAGE", NB_PLIS_REGLAGE),
        ("NB_REPETITIONS_VALIDATION", NB_REPETITIONS_VALIDATION),
        ("NB_ARBRES", NB_ARBRES),
        ("GRAINE_MODELISATION", GRAINE_MODELISATION),
        ("GRAINE_EXPLICATION", GRAINE_EXPLICATION),
        ("NB_PERMUTATIONS", NB_PERMUTATIONS),
        ("NB_PERMUTATIONS_CIBLE", NB_PERMUTATIONS_CIBLE),
        ("GRAINE_CIBLE_PERMUTEE", GRAINE_CIBLE_PERMUTEE),
    ):
        assert isinstance(valeur, int) and valeur >= 1, f"{nom} doit être un entier positif : {valeur}."
    assert NB_PLIS_VALIDATION >= 2 and NB_PLIS_REGLAGE >= 2, "Il faut au moins deux plis pour valider et pour régler."
    assert 0 < SEUIL_HAUSSE_INCERTITUDE < 1, f"SEUIL_HAUSSE_INCERTITUDE : part entre 0 et 1 attendue : {SEUIL_HAUSSE_INCERTITUDE}."
    assert NB_ERREURS_TYPES_MARGE > 0, f"NB_ERREURS_TYPES_MARGE : valeur positive attendue : {NB_ERREURS_TYPES_MARGE}."
    assert PENALITE > 0, f"PENALITE : valeur positive attendue : {PENALITE}."
    assert isinstance(PROFONDEUR_FORET, int) and PROFONDEUR_FORET >= 1, f"PROFONDEUR_FORET : entier positif attendu : {PROFONDEUR_FORET}."

    # Alternatives : au moins deux, sans doublon ; la valeur retenue en fait partie.
    for nom, retenue, alternatives in (
        ("NB_PLIS_VALIDATION", NB_PLIS_VALIDATION, ALTERNATIVES_PLIS_VALIDATION),
        ("NB_REPETITIONS_VALIDATION", NB_REPETITIONS_VALIDATION, ALTERNATIVES_NB_REPETITIONS),
        ("PENALITE", PENALITE, ALTERNATIVES_PENALITE),
        ("PROFONDEUR_FORET", PROFONDEUR_FORET, ALTERNATIVES_PROFONDEUR),
        ("NB_ARBRES", NB_ARBRES, ALTERNATIVES_NB_ARBRES),
    ):
        assert len(alternatives) >= 2 and len(set(alternatives)) == len(alternatives), f"Alternatives de {nom} : au moins deux, sans doublon."
        assert retenue in alternatives, f"La valeur retenue pour {nom} ({retenue}) doit figurer parmi ses alternatives."
    assert NB_PLIS_REGLAGE in ALTERNATIVES_PLIS_REGLAGE, "NB_PLIS_REGLAGE doit figurer parmi ses alternatives."
    assert all(plis >= 2 for plis in ALTERNATIVES_PLIS_REGLAGE + ALTERNATIVES_PLIS_VALIDATION), "Au moins deux plis."
    assert ALTERNATIVES_NB_REPETITIONS == sorted(ALTERNATIVES_NB_REPETITIONS), "Répétitions essayées : rangées."

    # Grilles de réglage : au moins deux valeurs distinctes et rangées (« sans limite », None, en dernier pour la profondeur).
    for nom, grilles in (("GRILLES_PENALITE", GRILLES_PENALITE), ("GRILLES_PROFONDEUR", GRILLES_PROFONDEUR)):
        for grille in grilles:
            valeurs = [valeur for valeur in grille if valeur is not None]
            assert len(grille) >= 2 and valeurs == sorted(set(valeurs)), f"{nom} : au moins deux valeurs distinctes, rangées : {grille}."
            assert all(valeur > 0 for valeur in valeurs), f"{nom} : valeurs positives attendues : {grille}."
            assert None not in grille[:-1], f"{nom} : « sans limite » (None) en dernier : {grille}."
        assert len({str(grille) for grille in grilles}) == len(grilles), f"{nom} : pas de doublon."
    assert all(isinstance(valeur, int) for grille in GRILLES_PROFONDEUR for valeur in grille if valeur is not None), "Profondeurs entières."

    # Fichier du modèle retenu : un fichier joblib, dans le dossier des modèles.
    assert FICHIER_MODELE_NOTE.parent == DOSSIER_MODELES and FICHIER_MODELE_NOTE.suffix == ".joblib", (
        f"Fichier de modèle attendu en .joblib dans {DOSSIER_MODELES} : {FICHIER_MODELE_NOTE}."
    )
    assert FICHIER_REFERENCE_EXPLICATION.parent == DOSSIER_MODELES and FICHIER_REFERENCE_EXPLICATION.suffix == ".joblib", (
        f"Fichier de référence attendu en .joblib dans {DOSSIER_MODELES} : {FICHIER_REFERENCE_EXPLICATION}."
    )
    assert FICHIER_REFERENCE_EXPLICATION != FICHIER_MODELE_NOTE, "Le fichier de référence et le fichier du modèle sont distincts."

    print(
        f"OK : modélisation ({NB_PLIS_VALIDATION} plis x {NB_REPETITIONS_VALIDATION} répétitions, graine {GRAINE_MODELISATION}, "
        f"pénalité {PENALITE}, profondeur {PROFONDEUR_FORET}, {NB_ARBRES} arbres ; réglage essayé sur {NB_PLIS_REGLAGE} plis)."
    )


# ----------------------------------------------------------------------------------------
# 5. COHÉRENCE INTERNE DE CONFIG.PY
# ----------------------------------------------------------------------------------------


def test_configuration():
    """Vérifie la cohérence des paramètres définis dans sources/config.py."""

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
        VARIABLES_QUANTITATIVES,
        VARIABLES_ORDINALES_LIKERT,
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

    # Périmètre quantitatif et variables représentées numériquement : 4 quantitatives + 13 variables de type Likert = 17.
    assert VARIABLES_QUANTITATIVES == VARIABLES_QUANTITATIVES_DISCRETES + VARIABLES_QUANTITATIVES_CONTINUES, (
        "Les variables quantitatives sont les comptages puis les mesures."
    )
    assert len(VARIABLES_QUANTITATIVES) == 4 and len(VARIABLES_ORDINALES_LIKERT) == 13, (
        f"4 variables quantitatives et 13 de type Likert attendues : {len(VARIABLES_QUANTITATIVES)} et {len(VARIABLES_ORDINALES_LIKERT)}."
    )
    assert VARIABLES_A_ENCODER_NUMERIQUEMENT == VARIABLES_QUANTITATIVES + VARIABLES_ORDINALES_LIKERT and len(VARIABLES_A_ENCODER_NUMERIQUEMENT) == 17, (
        "Les 17 variables représentées numériquement pour la modélisation sont les 4 quantitatives et les 13 variables de type Likert."
    )
    assert not set(VARIABLES_QUANTITATIVES) & set(VARIABLES_ORDINALES_LIKERT), (
        "Une variable de type Likert est ordinale : elle n'est pas quantitative, même si elle est représentée par des nombres."
    )

    # Nature de chaque colonne : un seul libellé par colonne, défini dans config.py (utilisé par les notebooks 02 et 04).
    assert set(NATURES_VARIABLES) == set(NOMS_COLONNES_DATAFRAME) and len(NATURES_VARIABLES) == NB_COLONNES_ATTENDU, (
        "NATURES_VARIABLES doit donner la nature des 26 colonnes du DataFrame, sans oubli ni doublon."
    )
    natures_attendues = {
        "horodateur": "temporelle",
        "date_derniere_commande": "temporelle",
        "nombre_commandes_12_mois": "quantitative discrète",
        "nombre_problemes_12_mois": "quantitative discrète",
        "age": "quantitative continue",
        "duree_session_minutes": "quantitative continue",
        "aisance_numerique": "ordinale (Likert)",
        "satisfaction_globale": "ordinale (Likert)",
        "note_assistance": "ordinale (Likert)",
        "statut_professionnel": "qualitative nominale",
        "abonnement": "qualitative nominale",
        "equipement_numerique": "qualitative nominale",
        "zone_residence": "qualitative ordinale",
        "frequence_utilisation": "qualitative ordinale",
        "points_forts": "textuelle",
        "points_faibles": "textuelle",
    }
    for colonne, nature in natures_attendues.items():
        assert NATURES_VARIABLES[colonne] == nature, f"Nature de {colonne} : « {NATURES_VARIABLES[colonne]} » (attendu « {nature} »)."
    assert NATURES_VARIABLES_DERIVEES == {
        COLONNE_RECENCE_DERNIERE_COMMANDE: "quantitative continue (dérivée)",
        COLONNE_A_NOTE_ASSISTANCE: "qualitative nominale binaire (dérivée)",
    }, f"Nature des variables dérivées inattendue : {NATURES_VARIABLES_DERIVEES}."
    assert not set(NATURES_VARIABLES_DERIVEES) & set(NATURES_VARIABLES), "Une variable dérivée n'est pas une colonne du DataFrame."

    # Vérification des rôles des variables
    assert COLONNE_CIBLE in NOMS_COLONNES_DATAFRAME, (
        "La variable cible n'existe pas dans la liste des colonnes."
    )

    assert all(colonne in NOMS_COLONNES_DATAFRAME for colonne in COLONNES_EXCLUES), (
        "Une variable exclue n'existe pas dans la liste des colonnes."
    )

    assert COLONNE_CIBLE in COLONNES_EXCLUES, (
        "La variable cible doit figurer parmi les variables exclues des variables explicatives."
    )
    assert COLONNE_CIBLE not in COLONNES_CANDIDATES, (
        "La variable cible ne doit pas figurer parmi les variables candidates."
    )

    assert not set(COLONNES_EXCLUES) & set(COLONNES_CANDIDATES), (
        "Une variable exclue figure parmi les variables candidates."
    )

    assert set(COLONNES_CANDIDATES) | set(COLONNES_EXCLUES) == set(NOMS_COLONNES_DATAFRAME), (
        "Chaque colonne doit être exclue ou candidate."
    )
    assert len(COLONNES_CANDIDATES) == len(NOMS_COLONNES_DATAFRAME) - len(COLONNES_EXCLUES), (
        "Les variables candidates sont toutes les colonnes sauf les variables exclues."
    )

    # Exclusions décidées pour une raison de méthode : la cible, l'horodateur (métadonnée) et l'intention de réutilisation
    # (mesurée en même temps que la cible, plutôt une conséquence de la satisfaction qu'un facteur explicatif).
    # Les neuf critères, la note du service client et les commentaires libres restent candidats : ils sont examinés
    # dans l'analyse descriptive avant d'être retenus ou écartés.
    assert COLONNES_EXCLUES == [COLONNE_CIBLE, "horodateur", "intention_reutilisation"], (
        f"Variables exclues inattendues : {COLONNES_EXCLUES}. Toute autre exclusion vient après l'analyse descriptive."
    )
    for variable in ("note_assistance", *VARIABLES_GRILLE_EVALUATION, *VARIABLES_TEXTUELLES):
        assert variable in COLONNES_CANDIDATES, f"{variable} doit rester candidate : elle est examinée avant d'être retenue ou écartée."

    # Familles profil et usage : chaque variable candidate étudiée appartient à une seule famille, sans oubli ni doublon.
    # La note du service client, son indicateur, les neuf critères et les commentaires libres ont leurs propres groupes.
    assert VARIABLES_PROFIL == ["age", "statut_professionnel", "zone_residence", "aisance_numerique", "abonnement"], (
        f"Variables de profil inattendues : {VARIABLES_PROFIL}."
    )
    assert VARIABLES_USAGE == [
        "equipement_numerique",
        "frequence_utilisation",
        "nombre_commandes_12_mois",
        "duree_session_minutes",
        "nombre_problemes_12_mois",
        COLONNE_RECENCE_DERNIERE_COMMANDE,
    ], f"Variables d'usage inattendues : {VARIABLES_USAGE}."
    assert not set(VARIABLES_PROFIL) & set(VARIABLES_USAGE), (
        f"Une variable ne peut pas être à la fois du profil et de l'usage : {sorted(set(VARIABLES_PROFIL) & set(VARIABLES_USAGE))}."
    )
    assert set(VARIABLES_PROFIL) | (set(VARIABLES_USAGE) - {COLONNE_RECENCE_DERNIERE_COMMANDE}) <= set(COLONNES_CANDIDATES), (
        "Chaque variable de profil ou d'usage (sauf la récence, dérivée) doit être une variable candidate."
    )
    autres_groupes = (
        {COLONNE_A_NOTE_ASSISTANCE, "note_assistance", "date_derniere_commande"}
        | set(VARIABLES_GRILLE_EVALUATION)
        | set(VARIABLES_TEXTUELLES)
    )
    assert not set(VARIABLES_PROFIL + VARIABLES_USAGE) & autres_groupes, (
        "Le service client, les neuf critères, les commentaires libres et la date brute de dernière commande "
        "ne sont ni du profil ni de l'usage."
    )
    assert set(COLONNES_CANDIDATES) == (
        set(VARIABLES_PROFIL)
        | (set(VARIABLES_USAGE) - {COLONNE_RECENCE_DERNIERE_COMMANDE} | {"date_derniere_commande"})
        | (autres_groupes - {COLONNE_A_NOTE_ASSISTANCE})
    ), "Chaque variable candidate doit appartenir à une famille : profil, usage, critères, service client ou commentaires."
    assert set(VARIABLES_QUANTITATIVES_CONTINUES) == {"age", "duree_session_minutes"}, (
        "L'âge et la durée d'une session sont les variables quantitatives continues (grandeurs mesurées)."
    )
    assert "age" in VARIABLES_PROFIL and "duree_session_minutes" in VARIABLES_USAGE, (
        "L'âge est une variable de profil ; la durée d'une session est une variable d'usage."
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

    # Tranches de récence de la dernière commande : bornes strictement croissantes, de zéro jour à l'infini (borne haute exclue).
    assert len(BORNES_TRANCHES_RECENCE_JOURS) == len(ETIQUETTES_TRANCHES_RECENCE) + 1, (
        "Le nombre de bornes ne correspond pas au nombre de tranches de récence."
    )
    assert all(
        precedente < suivante
        for precedente, suivante in zip(BORNES_TRANCHES_RECENCE_JOURS, BORNES_TRANCHES_RECENCE_JOURS[1:])
    ), "Les bornes des tranches de récence doivent être strictement croissantes."
    assert BORNES_TRANCHES_RECENCE_JOURS[0] == 0 and BORNES_TRANCHES_RECENCE_JOURS[-1] == float("inf"), (
        "Les tranches de récence couvrent de 0 jour à l'infini : une commande ancienne ne doit échapper à aucune tranche."
    )
    assert len(set(ETIQUETTES_TRANCHES_RECENCE)) == len(ETIQUETTES_TRANCHES_RECENCE) and all(ETIQUETTES_TRANCHES_RECENCE), (
        "Les étiquettes des tranches de récence doivent être distinctes et non vides."
    )

    # Variables dérivées : noms fixés une seule fois, différents de toute colonne du DataFrame et de l'autre variable dérivée.
    assert COLONNE_RECENCE_DERNIERE_COMMANDE == "recence_derniere_commande_jours" and COLONNE_A_NOTE_ASSISTANCE == "a_note_assistance", (
        "Noms des variables dérivées décidés avec le dictionnaire, le dossier de référence et les notebooks."
    )
    assert not {COLONNE_RECENCE_DERNIERE_COMMANDE, COLONNE_A_NOTE_ASSISTANCE} & set(NOMS_COLONNES_DATAFRAME), (
        "Une variable dérivée ne porte pas le nom d'une colonne du DataFrame."
    )
    assert {"date_derniere_commande", "note_assistance"} <= set(COLONNES_CANDIDATES), (
        "Les colonnes sources date_derniere_commande et note_assistance restent des candidates (les variables dérivées s'en déduisent)."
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
        f"{len(VARIABLES_A_ENCODER_NUMERIQUEMENT)} représentées numériquement ({len(VARIABLES_QUANTITATIVES)} quantitatives et {len(VARIABLES_ORDINALES_LIKERT)} de type Likert) | "
        f"{len(VARIABLES_QUALITATIVES)} qualitatives | "
        f"{len(VARIABLES_TEMPORELLES)} temporelles | "
        f"{len(VARIABLES_TEXTUELLES)} textuelles"
    )

    print(
        f"Cible : {COLONNE_CIBLE} | "
        f"candidates : {len(COLONNES_CANDIDATES)} | "
        f"exclues : {COLONNES_EXCLUES}"
    )

    print(f"Racine du projet : {RACINE_CONFIG}")

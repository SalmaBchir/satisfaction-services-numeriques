"""
verifier_preparation_ml.py : vérifie le fonctionnement de src/preparation_ml.py.

Les contrôles sur des cas construits fonctionnent partout : les résultats attendus sont calculés à la main.
Ceux sur le CSV réel ne sont lancés que si data/raw/soumissions_brutes.csv est présent (il n'est pas dans Git).
Le texte des commentaires n'est jamais affiché.
"""

import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from src.collecte import (  # noqa: E402
    charger_soumissions_brutes,
    convertir_dates,
    renommer_colonnes_dataframe,
)
from src.config import (  # noqa: E402
    COLONNE_A_NOTE_ASSISTANCE,
    COLONNE_CIBLE,
    COLONNE_RECENCE_DERNIERE_COMMANDE,
    COLONNE_SATISFACTION_ELEVEE,
    FICHIER_SOUMISSIONS_BRUTES,
    VARIABLES_COMPLETEES_PAR_LA_MEDIANE,
    VARIABLES_FACULTATIVES,
    VARIABLES_SCENARIO_A,
    VARIABLES_SCENARIO_B,
    VARIABLES_TEXTUELLES,
)
from src.nettoyage import COLONNES_NEUTRALISEES, nettoyer_soumissions  # noqa: E402
from src.preparation_ml import (  # noqa: E402
    INDICATEURS_THEMES,
    asymetries_avant_apres_log,
    bilan_valeurs_manquantes,
    compter_indicateurs_themes,
    construire_donnees,
    construire_preparation,
    construire_variables,
    controler_preparation,
    repartition_notes_par_jeu,
    separer_apprentissage_test,
    seuil_indicateur_theme,
    variables_des_scenarios,
)
from verifier_analyse_descriptive import (  # noqa: E402
    dates_il_y_a,
    exiger_proche,
    exiger_sans_texte,
    soumissions_de_test,
)
from verifier_collecte import exiger_dataframe_inchange, exiger_erreur, libelle  # noqa: E402

# Variables qui ne doivent jamais entrer dans un modèle : les cibles, l'intention, l'horodateur et le texte des commentaires.
VARIABLES_INTERDITES = [COLONNE_CIBLE, COLONNE_SATISFACTION_ELEVEE, "intention_reutilisation", "horodateur"] + VARIABLES_TEXTUELLES


# ----------------------------------------------------------------------------------------
# OUTILS DE FABRICATION DES JEUX DE TEST
# ----------------------------------------------------------------------------------------

def libelles(variable, *codes):
    """Textes des réponses du questionnaire pour une suite de codes."""
    return [libelle(variable, code) for code in codes]


def cent_soumissions():
    """100 soumissions : 10, 10, 20, 30 et 30 pour les notes de satisfaction globale 1 à 5, avec des valeurs manquantes."""
    notes = ["1"] * 10 + ["2"] * 10 + ["3"] * 20 + ["4"] * 30 + ["5"] * 30
    return soumissions_de_test(
        100,
        age=[str(20 + numero % 40) for numero in range(100)],
        satisfaction_globale=notes,
        nombre_commandes_12_mois=[pd.NA if numero % 11 == 0 else str(numero % 7) for numero in range(100)],
        note_assistance=[pd.NA if numero % 3 else "4" for numero in range(100)],
    )


def valeurs_arrondies(tableau, colonne):
    """Valeurs d'une colonne préparée, arrondies pour la comparaison avec le calcul à la main."""
    return [round(float(valeur), 6) for valeur in tableau[colonne]]


# ----------------------------------------------------------------------------------------
# 1. VARIABLES ET CIBLES
# ----------------------------------------------------------------------------------------

def verifier_variables():
    """Conversion en nombres et en codes, récence, a_note_assistance et indicateurs de thèmes."""
    soumissions = soumissions_de_test(
        3,
        nombre_commandes_12_mois=["10", pd.NA, "0"],
        date_derniere_commande=dates_il_y_a([3, None, 40]),
        note_assistance=["5", pd.NA, "2"],
        statut_professionnel=libelles("statut_professionnel", "etudiant", "emploi", "sans_emploi_autre"),
        points_forts=["Livraison rapide.", pd.NA, "Les prix."],
        points_faibles=[pd.NA, "Trop de publicité.", pd.NA],
    )
    variables = exiger_dataframe_inchange(construire_variables, soumissions, "construire_variables")

    assert list(variables.columns) == VARIABLES_SCENARIO_B + list(INDICATEURS_THEMES), "Colonnes : scénario B puis indicateurs."
    assert variables.index.equals(soumissions.index), "Une ligne par soumission, avec le même index."
    assert not set(VARIABLES_INTERDITES) & set(variables.columns), "Aucune variable interdite dans les variables explicatives."

    np.testing.assert_array_equal(variables["nombre_commandes_12_mois"], [10, np.nan, 0])
    np.testing.assert_array_equal(variables[COLONNE_RECENCE_DERNIERE_COMMANDE], [3, np.nan, 40])
    np.testing.assert_array_equal(variables["note_assistance"], [5, np.nan, 2])
    assert variables[COLONNE_A_NOTE_ASSISTANCE].tolist() == [1, 0, 1], "a_note_assistance vaut 1 si la note est renseignée."
    assert variables["statut_professionnel"].tolist() == ["etudiant", "emploi", "sans_emploi_autre"], "Réponses converties en codes."

    assert len(INDICATEURS_THEMES) == 24, "12 thèmes pour les points forts et 12 pour les points faibles."
    attendus = {
        "point_fort_livraison": [1, 0, 0],
        "point_fort_prix": [0, 0, 1],
        "point_faible_publicite": [0, 1, 0],
    }
    for indicateur in INDICATEURS_THEMES:
        assert variables[indicateur].tolist() == attendus.get(indicateur, [0, 0, 0]), (
            f"{indicateur} : 1 seulement si le thème est repéré dans le commentaire de la bonne question, 0 sans commentaire."
        )

    print("OK : variables explicatives (nombres, codes, récence, a_note_assistance, 24 indicateurs de thèmes).")


def verifier_cibles():
    """La note de satisfaction globale est entière, satisfaction_elevee vaut 1 à partir de 4, et la cible est obligatoire."""
    donnees = construire_donnees(soumissions_de_test(5, satisfaction_globale=["1", "2", "3", "4", "5"]))

    assert donnees[COLONNE_CIBLE].tolist() == [1, 2, 3, 4, 5], "La note de satisfaction globale est conservée de 1 à 5."
    assert donnees[COLONNE_SATISFACTION_ELEVEE].tolist() == [0, 0, 0, 1, 1], "Satisfaction élevée : notes 4 et 5."

    for valeur in (pd.NA, "6"):
        soumissions = soumissions_de_test(2, satisfaction_globale=["4", valeur])
        exiger_erreur(lambda: construire_donnees(soumissions), ValueError, "satisfaction globale", f"Cible {valeur!r}")

    print("OK : cibles (satisfaction globale de 1 à 5, satisfaction élevée à partir de 4, cible manquante ou invalide refusée).")


# ----------------------------------------------------------------------------------------
# 2. DÉCOUPAGE EN JEUX D'APPRENTISSAGE ET DE TEST
# ----------------------------------------------------------------------------------------

def verifier_decoupage():
    """70 % et 30 %, même répartition des notes, découpage reproductible et sans soumission commune."""
    donnees = construire_donnees(cent_soumissions())
    apprentissage, test = separer_apprentissage_test(donnees)
    repartition = repartition_notes_par_jeu(apprentissage, test)

    assert (len(apprentissage), len(test)) == (70, 30), "70 soumissions pour apprendre, 30 pour tester."
    assert repartition["effectif_apprentissage"].tolist() == [7, 7, 14, 21, 21], "Répartition des notes en apprentissage."
    assert repartition["effectif_test"].tolist() == [3, 3, 6, 9, 9], "Répartition des notes en test."
    assert not set(apprentissage.index) & set(test.index), "Aucune soumission dans les deux jeux."
    assert sorted([*apprentissage.index, *test.index]) == sorted(donnees.index), "Aucune soumission perdue."

    encore_apprentissage, encore_test = separer_apprentissage_test(donnees)
    assert encore_apprentissage.index.equals(apprentissage.index) and encore_test.index.equals(test.index), "Découpage reproductible."

    print("OK : découpage 70/30 stratifié sur la satisfaction globale, reproductible et sans soumission commune.")


# ----------------------------------------------------------------------------------------
# 3. INDICATEURS DE THÈMES ET SCÉNARIOS
# ----------------------------------------------------------------------------------------

def verifier_indicateurs_et_scenarios():
    """Seuil de 10 sur 350, même proportion sur un autre effectif ; les scénarios sont emboîtés."""
    seuils = [seuil_indicateur_theme(effectif) for effectif in (350, 315, 281, 280, 70)]
    assert seuils == [10, 9, 9, 8, 2], f"Seuil proportionnel, arrondi au-dessus : {seuils}."

    apprentissage = pd.DataFrame(0, index=range(350), columns=list(INDICATEURS_THEMES))
    apprentissage.loc[:9, "point_fort_prix"] = 1      # 10 soumissions : gardé
    apprentissage.loc[:8, "point_faible_prix"] = 1    # 9 soumissions : écarté

    comptes = compter_indicateurs_themes(apprentissage).set_index("indicateur")
    assert comptes.loc[["point_fort_prix", "point_faible_prix"], "effectif"].tolist() == [10, 9], "Effectifs comptés."
    assert comptes.index[comptes["garde"]].tolist() == ["point_fort_prix"], "Seuil de 10 sur 350."

    scenarios = variables_des_scenarios()
    assert scenarios["A"] == VARIABLES_SCENARIO_A and len(scenarios["A"]) == 11, "Scénario A : 11 variables."
    assert scenarios["B"] == VARIABLES_SCENARIO_B and len(scenarios["B"]) == 22, "Scénario B : 22 variables."
    assert scenarios["C"] == VARIABLES_SCENARIO_B + list(INDICATEURS_THEMES), "Scénario C : B et les 24 indicateurs candidats."
    assert set(scenarios["A"]) < set(scenarios["B"]) < set(scenarios["C"]), "Scénarios emboîtés."
    assert not set(VARIABLES_INTERDITES) & set(scenarios["C"]), "Aucune variable interdite dans les scénarios."

    print("OK : seuil des indicateurs de thèmes (10 sur 350, proportionnel ailleurs), scénarios A, B et C emboîtés.")


def verifier_selection_par_pli():
    """Les indicateurs sont choisis sur les soumissions d'ajustement seules, à chaque pli de la validation croisée."""
    # 100 soumissions, 5 plis de 20 : 80 pour apprendre (seuil 3) et 20 pour valider.
    indicateurs = ["point_fort_prix", "point_fort_livraison", "point_faible_prix"]
    donnees = pd.DataFrame(0, index=range(100), columns=indicateurs)
    donnees.loc[[0, 1, 2], "point_fort_prix"] = 1           # tous dans la validation du 1er pli
    donnees.loc[[0, 20, 40], "point_fort_livraison"] = 1    # un dans la validation de chacun des 3 premiers plis
    donnees.loc[range(0, 100, 2), "point_faible_prix"] = 1  # fréquent partout
    cible = pd.Series([0, 1] * 50)

    modele = make_pipeline(construire_preparation(indicateurs, "ordinal"), DummyClassifier())
    plis = cross_validate(modele, donnees, cible, cv=KFold(5), return_estimator=True)["estimator"]
    gardes = [list(pli[0].get_feature_names_out()) for pli in plis]

    assert gardes == [
        ["point_faible_prix"],
        ["point_fort_prix", "point_faible_prix"],
        ["point_fort_prix", "point_faible_prix"],
        indicateurs,
        indicateurs,
    ], f"Sélection de chaque pli, d'après sa seule partie d'apprentissage : {gardes}."

    # La validation du 1er pli contient les trois « point_fort_prix » : ils ne sont pas recomptés.
    assert list(plis[0][0].transform(donnees.iloc[:20]).columns) == gardes[0], "Même sélection en validation."

    # Ajustée sur les 100 soumissions (seuil 3), la préparation garde les trois indicateurs.
    assert list(construire_preparation(indicateurs, "ordinal").fit_transform(donnees).columns) == indicateurs, "Réajustement."

    print("OK : indicateurs de thèmes choisis dans chaque pli sur sa partie d'apprentissage, puis appliqués sans recompter.")


# ----------------------------------------------------------------------------------------
# 4. PRÉPARATION
# ----------------------------------------------------------------------------------------

def verifier_refus():
    """Un encodage inconnu ou une variable interdite arrête la construction de la préparation."""
    exiger_erreur(lambda: construire_preparation(["age"], "autre"), ValueError, "Encodage inconnu", "Encodage inconnu")

    for variable in VARIABLES_INTERDITES:
        exiger_erreur(
            lambda: construire_preparation(["age", variable], "ordinal"), ValueError, "ne peuvent pas entrer", variable
        )

    print("OK : encodage inconnu et variables interdites (cibles, intention, horodateur, commentaires) refusés.")


def verifier_encodages():
    """One-hot des variables nominales, rangs ou one-hot des variables ordinales."""
    variables = construire_variables(
        soumissions_de_test(
            4,
            statut_professionnel=libelles("statut_professionnel", "etudiant", "emploi", "sans_emploi_autre", "emploi"),
            abonnement=libelles("abonnement", "avec_abonnement", "sans_abonnement", "avec_abonnement", "sans_abonnement"),
            zone_residence=libelles("zone_residence", "rural", "ville_moyenne", "grande_ville", "grande_ville"),
            frequence_utilisation=libelles(
                "frequence_utilisation", "occasionnelle", "mensuelle", "plusieurs_par_mois", "quotidienne"
            ),
        )
    )
    qualitatives = ["statut_professionnel", "zone_residence", "abonnement", "frequence_utilisation"]
    colonnes_statut = [f"statut_professionnel_{code}" for code in ("etudiant", "emploi", "sans_emploi_autre")]

    ordinal = construire_preparation(qualitatives, "ordinal").fit_transform(variables[qualitatives])
    assert list(ordinal.columns) == colonnes_statut + ["zone_residence", "abonnement_avec_abonnement", "frequence_utilisation"], (
        f"Colonnes de l'encodage ordinal : {list(ordinal.columns)}."
    )
    assert valeurs_arrondies(ordinal, "zone_residence") == [0, 0.5, 1, 1], "Rural < ville moyenne < grande ville."
    assert valeurs_arrondies(ordinal, "frequence_utilisation") == [0, 0.333333, 0.666667, 1], "Fréquences dans l'ordre."
    assert valeurs_arrondies(ordinal, "abonnement_avec_abonnement") == [1, 0, 1, 0], "Une seule colonne : 1 = abonné(e)."
    assert valeurs_arrondies(ordinal, "statut_professionnel_emploi") == [0, 1, 0, 1], "Une colonne par statut."

    # Les colonnes ne dépendent pas des réponses présentes à l'apprentissage.
    one_hot = construire_preparation(qualitatives, "one_hot").fit(variables[qualitatives].iloc[:1]).transform(variables[qualitatives])
    assert list(one_hot.columns) == (
        colonnes_statut
        + [f"zone_residence_{code}" for code in ("rural", "ville_moyenne", "grande_ville")]
        + ["abonnement_avec_abonnement"]
        + [f"frequence_utilisation_{code}" for code in ("occasionnelle", "mensuelle", "plusieurs_par_mois", "quotidienne")]
    ), f"Colonnes de l'encodage one-hot : {list(one_hot.columns)}."
    assert valeurs_arrondies(one_hot, "zone_residence_grande_ville") == [0, 0, 1, 1], "One-hot de la zone de résidence."

    print("OK : encodages (one-hot des variables nominales, rangs ou one-hot des variables ordinales).")


def verifier_valeurs_apprises():
    """Médiane, log(1 + x), 0 pour la note du service client, Min-Max : tout est appris sur l'apprentissage seul."""
    apprentissage = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 60.0],
            "nombre_commandes_12_mois": [1.0, 3.0, 7.0, np.nan],
            "note_assistance": [np.nan, 1.0, 5.0, np.nan],
            COLONNE_A_NOTE_ASSISTANCE: [0, 1, 1, 0],
            "point_fort_prix": [1, 0, 0, 1],
        }
    )
    test = pd.DataFrame(
        {
            "age": [80.0, 10.0],
            "nombre_commandes_12_mois": [np.nan, 100.0],
            "note_assistance": [np.nan, 3.0],
            COLONNE_A_NOTE_ASSISTANCE: [0, 1],
            "point_fort_prix": [0, 1],
        }
    )
    preparation = construire_preparation(list(apprentissage.columns), "ordinal").fit(apprentissage)
    prepare = preparation.transform(apprentissage)

    assert list(prepare.columns) == list(apprentissage.columns), "Une colonne par variable."
    # Médiane des commandes : 3 ; (log 4 - log 2) / (log 8 - log 2) = 0,5.
    assert valeurs_arrondies(prepare, "nombre_commandes_12_mois") == [0, 0.5, 1, 0.5], "Médiane, puis log, puis Min-Max."
    assert valeurs_arrondies(prepare, "note_assistance") == [0, 0.2, 1, 0], "Note absente = 0, puis Min-Max."
    assert valeurs_arrondies(prepare, "age") == [0, 0.25, 0.5, 1], "Âge : Min-Max seul."
    assert valeurs_arrondies(prepare, COLONNE_A_NOTE_ASSISTANCE) == [0, 1, 1, 0], "a_note_assistance inchangée."
    assert valeurs_arrondies(prepare, "point_fort_prix") == [1, 0, 0, 1], "Indicateur de thème inchangé."

    # Le test utilise la médiane, le minimum et le maximum de l'apprentissage : ses valeurs peuvent sortir de 0 à 1.
    prepare_test = preparation.transform(test)
    assert valeurs_arrondies(prepare_test, "age") == [1.5, -0.25], "Minimum et maximum appris sur l'apprentissage."
    assert valeurs_arrondies(prepare_test, "nombre_commandes_12_mois")[0] == 0.5, "Médiane apprise sur l'apprentissage."
    assert prepare_test["nombre_commandes_12_mois"].iloc[1] > 1, "Valeur au-delà du maximum appris."
    assert preparation.transform(apprentissage).equals(prepare), "Préparer le test ne change rien aux valeurs apprises."

    # La préparation ajustée s'enregistre avec joblib et redonne les mêmes valeurs.
    fichier = io.BytesIO()
    joblib.dump(preparation, fichier)
    fichier.seek(0)
    assert joblib.load(fichier).transform(test).equals(prepare_test), "Préparation relue identique."

    print("OK : médiane, log(1 + x), 0 sans note du service client et Min-Max appris sur l'apprentissage ; préparation enregistrable.")


def verifier_couverture_des_valeurs_manquantes():
    """Chaque valeur que le nettoyage ou le questionnaire peut laisser manquante a un remplacement."""
    noms_derives = {"date_derniere_commande": COLONNE_RECENCE_DERNIERE_COMMANDE}
    neutralisees = {noms_derives.get(colonne, colonne) for colonnes in COLONNES_NEUTRALISEES.values() for colonne in colonnes}

    assert neutralisees == set(VARIABLES_COMPLETEES_PAR_LA_MEDIANE), (
        f"Variables neutralisées par le nettoyage : {sorted(neutralisees)} ; toutes doivent être complétées par la médiane."
    )
    assert set(VARIABLES_FACULTATIVES) & set(VARIABLES_SCENARIO_B) == {"note_assistance"}, (
        "La note du service client est la seule réponse facultative utilisée telle quelle."
    )

    print("OK : chaque valeur pouvant manquer (neutralisée au nettoyage ou facultative) a un remplacement.")


def verifier_bilans():
    """Bilans des valeurs manquantes, de l'asymétrie et des trois scénarios."""
    apprentissage, test = separer_apprentissage_test(construire_donnees(cent_soumissions()))

    manquantes = bilan_valeurs_manquantes(apprentissage, test).set_index("variable")
    assert list(manquantes.index) == VARIABLES_COMPLETEES_PAR_LA_MEDIANE + ["note_assistance"], "Variables à compléter."
    commandes = manquantes.loc["nombre_commandes_12_mois"]
    assert commandes["manquantes_apprentissage"] + commandes["manquantes_test"] == 10, "10 soumissions sans nombre de commandes."
    exiger_proche(commandes["valeur_de_remplacement"], apprentissage["nombre_commandes_12_mois"].median(), "Médiane d'apprentissage")
    assert manquantes.loc["note_assistance", "valeur_de_remplacement"] == 0, "Note du service client absente = 0."

    autre_test = test.assign(nombre_commandes_12_mois=1000.0)
    assert bilan_valeurs_manquantes(apprentissage, autre_test)["valeur_de_remplacement"].tolist() == (
        manquantes["valeur_de_remplacement"].tolist()
    ), "Les valeurs de remplacement ne dépendent pas du test."

    asymetries = asymetries_avant_apres_log(apprentissage).set_index("variable")
    exiger_proche(
        asymetries.loc["nombre_commandes_12_mois", "asymetrie_apres"],
        np.log1p(apprentissage["nombre_commandes_12_mois"]).skew(),
        "Asymétrie après log(1 + x)",
    )

    controle = controler_preparation(apprentissage, test)
    assert controle[["scenario", "encodage"]].apply(tuple, axis=1).tolist() == [
        (scenario, encodage) for scenario in ("A", "B", "C") for encodage in ("ordinal", "one_hot")
    ], "Trois scénarios et deux encodages."
    assert (controle["valeurs_manquantes"] == 0).all(), "Aucune valeur manquante après préparation."
    assert (controle["lignes_apprentissage"] == 70).all() and (controle["lignes_test"] == 30).all(), "Mêmes soumissions partout."
    gardes = int(compter_indicateurs_themes(apprentissage)["garde"].sum())
    assert controle["variables"].tolist()[::2] == [11, 22, 22 + gardes], "Les indicateurs écartés ne sont pas comptés."

    print("OK : bilans des valeurs manquantes, de l'asymétrie et des scénarios préparés.")


# ----------------------------------------------------------------------------------------
# 5. CSV RÉEL
# ----------------------------------------------------------------------------------------

# Totaux attendus pour l'export connu (501 soumissions avant nettoyage).
TOTAUX_ATTENDUS = {
    501: {
        "notes_apprentissage": [16, 21, 57, 113, 143],
        "notes_test": [7, 10, 24, 48, 61],
        "satisfaction_elevee": [256, 109],
        # Commandes, problèmes, récence, note du service client.
        "manquantes_apprentissage": [3, 1, 4, 211],
        "manquantes_test": [6, 4, 7, 90],
        "remplacements": [7, 0, 21, 0],
        "indicateurs_gardes": 11,
        "variables": {"A": 11, "B": 22, "C": 33},
        "colonnes": {"ordinal": [15, 26, 37], "one_hot": [20, 31, 42]},
    },
}


def verifier_csv_reel():
    """Contrôles sur le CSV réel : découpage, valeurs apprises sur l'apprentissage, scénarios préparés."""
    if not FICHIER_SOUMISSIONS_BRUTES.exists():
        print(f"IGNORÉ : {FICHIER_SOUMISSIONS_BRUTES} est absent (il n'est pas dans Git) : contrôles sur le CSV réel non lancés.")
        return

    # CSV -> DataFrame -> noms courts -> dates converties -> nettoyage. Le texte des commentaires n'est jamais affiché.
    soumissions, _ = convertir_dates(renommer_colonnes_dataframe(charger_soumissions_brutes(FICHIER_SOUMISSIONS_BRUTES)))
    nettoyees, _ = nettoyer_soumissions(soumissions)
    donnees = exiger_dataframe_inchange(construire_donnees, nettoyees, "construire_donnees (CSV réel)")
    apprentissage, test = separer_apprentissage_test(donnees)
    repartition = repartition_notes_par_jeu(apprentissage, test)
    comptes = compter_indicateurs_themes(apprentissage)
    manquantes = bilan_valeurs_manquantes(apprentissage, test)
    asymetries = asymetries_avant_apres_log(apprentissage)
    scenarios = variables_des_scenarios()
    controle = controler_preparation(apprentissage, test)

    # Identités vraies pour tout export.
    assert len(donnees) == len(nettoyees) == len(apprentissage) + len(test), "Aucune soumission perdue."
    assert (repartition["effectif_apprentissage"] + repartition["effectif_test"]).sum() == len(nettoyees), "Notes toutes comptées."
    for variable, valeur in zip(manquantes["variable"], manquantes["valeur_de_remplacement"]):
        attendu = 0 if variable == "note_assistance" else apprentissage[variable].median()
        exiger_proche(valeur, attendu, f"Valeur de remplacement de {variable}")
    assert (asymetries["asymetrie_apres"].abs() < asymetries["asymetrie_avant"].abs()).all(), "Le log réduit l'asymétrie."
    assert (controle["valeurs_manquantes"] == 0).all(), "Aucune valeur manquante après préparation."

    # Min-Max appris sur l'apprentissage : toutes les colonnes préparées y vont de 0 à 1 au plus.
    for variables in scenarios.values():
        for encodage in ("ordinal", "one_hot"):
            prepare = construire_preparation(variables, encodage).fit_transform(apprentissage[variables])
            assert prepare.min().min() >= -1e-12 and prepare.max().max() <= 1 + 1e-12, "Apprentissage entre 0 et 1."

    # Aucun commentaire ne doit être visible dans les résultats.
    commentaires = [
        texte
        for colonne in VARIABLES_TEXTUELLES
        for texte in nettoyees[colonne].dropna().astype(str)
        if len(texte.strip()) >= 20
    ]
    exiger_sans_texte([donnees, repartition, comptes, manquantes, asymetries, controle], commentaires, "CSV réel")

    # Totaux attendus pour l'export connu.
    if len(soumissions) in TOTAUX_ATTENDUS:
        totaux = TOTAUX_ATTENDUS[len(soumissions)]
        assert repartition["effectif_apprentissage"].tolist() == totaux["notes_apprentissage"], "Notes en apprentissage."
        assert repartition["effectif_test"].tolist() == totaux["notes_test"], "Notes en test."
        elevees = [int(jeu[COLONNE_SATISFACTION_ELEVEE].sum()) for jeu in (apprentissage, test)]
        assert elevees == totaux["satisfaction_elevee"], f"Satisfaction élevée : {elevees}."
        for colonne in ("manquantes_apprentissage", "manquantes_test"):
            assert manquantes[colonne].tolist() == totaux[colonne], f"{colonne} : {manquantes[colonne].tolist()}."
        assert manquantes["valeur_de_remplacement"].tolist() == totaux["remplacements"], "Valeurs de remplacement."
        assert int(comptes["garde"].sum()) == totaux["indicateurs_gardes"], f"Indicateurs gardés : {int(comptes['garde'].sum())}."
        for encodage, colonnes in totaux["colonnes"].items():
            lignes = controle[controle["encodage"] == encodage]
            retenues = dict(zip(lignes["scenario"], lignes["variables"]))
            assert retenues == totaux["variables"], f"Variables retenues ({encodage}) : {retenues}."
            assert lignes["colonnes"].tolist() == colonnes, f"Colonnes préparées ({encodage}) : {lignes['colonnes'].tolist()}."
        bilan = f"totaux attendus de l'export de {len(soumissions)} soumissions retrouvés"
    else:
        bilan = f"totaux attendus non contrôlés ({len(soumissions)} soumissions, export inconnu)"

    print(
        f"OK : CSV réel ({len(apprentissage)} soumissions d'apprentissage, {len(test)} de test, valeurs apprises sur "
        f"l'apprentissage, aucune valeur manquante, aucun texte de commentaire dans les résultats) ; {bilan}."
    )


# ----------------------------------------------------------------------------------------
# LANCEMENT DE TOUS LES CONTRÔLES
# ----------------------------------------------------------------------------------------

def verifier_preparation_ml():
    """Lance tous les contrôles."""
    verifier_variables()
    verifier_cibles()
    verifier_decoupage()
    verifier_indicateurs_et_scenarios()
    verifier_selection_par_pli()
    verifier_refus()
    verifier_encodages()
    verifier_valeurs_apprises()
    verifier_couverture_des_valeurs_manquantes()
    verifier_bilans()
    verifier_csv_reel()


if __name__ == "__main__":
    verifier_preparation_ml()

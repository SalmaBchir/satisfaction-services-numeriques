"""
verifier_nettoyage.py : vérifie le fonctionnement de src/nettoyage.py.

Les contrôles sur des cas construits fonctionnent partout.
Ceux sur le CSV réel ne sont lancés que si data/raw/soumissions_brutes.csv est présent (il n'est pas dans Git).
"""

import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from verifier_collecte import dataframe_renomme, exiger_dataframe_inchange, exiger_erreur  # noqa: E402

from src.collecte import (  # noqa: E402
    charger_soumissions_brutes,
    convertir_dates,
    formater_pourcentage,
    renommer_colonnes_dataframe,
)
from src.config import (  # noqa: E402
    FICHIER_SOUMISSIONS_BRUTES,
    NOMS_COLONNES_DATAFRAME,
    VARIABLES_FACULTATIVES,
    VARIABLES_TEXTUELLES,
)
from src.exploration_initiale import (  # noqa: E402
    LIBELLES_INCOHERENCES,
    detecter_donnees_personnelles,
    detecter_doublons,
    detecter_incoherences,
    lister_doublons_a_retirer,
    synthese_anomalies,
)
from src.nettoyage import (  # noqa: E402
    ACTION_MASQUAGE,
    ACTION_RETRAIT,
    ACTION_NEUTRALISATION,
    COLONNES_JOURNAL,
    COLONNES_NEUTRALISEES,
    DECISIONS_NETTOYAGE,
    POINTS_SANS_REGLE,
    TEXTE_MASQUE,
    ajouter_part_du_total,
    bilan_nettoyage,
    nettoyer_soumissions,
    reperer_points,
    resumer_decisions,
    resumer_points_sans_regle,
    variation_apres_nettoyage,
)


# ----------------------------------------------------------------------------------------
# OUTILS DE FABRICATION DES JEUX DE TEST
# ----------------------------------------------------------------------------------------

# Dans tous les jeux de test, les soumissions sont envoyées le 10/11/2026 : la limite des 12 mois est le 10/11/2025.

def dataframe_a_nettoyer(nombre=4, **remplacements):
    """DataFrame de test (dates converties), prêt à être nettoyé.

    Chaque soumission a un commentaire différent : sinon deux soumissions seraient des doublons probables.
    """
    remplacements = {"points_forts": [f"Commentaire {numero}." for numero in range(nombre)], **remplacements}
    converties, _ = convertir_dates(dataframe_renomme(nombre=nombre, **remplacements))
    return converties


def colonne_de_test(nombre, defaut, changements):
    """Liste de `nombre` valeurs égales à `defaut`, sauf aux positions indiquées dans `changements`."""
    valeurs = [defaut] * nombre
    for position, valeur in changements.items():
        valeurs[position] = valeur
    return valeurs


def bilan_de_reference():
    """DataFrame de test de 10 soumissions, dont le bilan est connu d'avance (voir verifier_journal_et_bilan)."""
    return dataframe_a_nettoyer(
        10,
        points_forts=["Doublon.", "Doublon."] + [f"Commentaire {numero}." for numero in range(2, 10)],
        satisfaction_globale=["5", "5", "4", "3", "2", "1", "5", "4", "4", "3"],
        date_derniere_commande=colonne_de_test(10, "01/11/2026", {2: "11/11/2026", 5: "01/01/2025", 7: "01/01/2025"}),
        nombre_commandes_12_mois=colonne_de_test(10, "10", {4: "0", 5: "5", 7: "2"}),
        nombre_problemes_12_mois=colonne_de_test(10, "0", {3: "12", 7: "9"}),
        points_faibles=colonne_de_test(10, pd.NA, {6: "Écrire à prenom.nom@exemple.org ou au 06 12 34 56 78."}),
    )


def cellules_modifiees(avant, apres):
    """Ensemble des (index, colonne) dont la valeur diffère entre deux DataFrames (les soumissions retirées sont ignorées)."""
    avant = avant.loc[apres.index]
    modifiees = set()

    for colonne in apres.columns:
        identiques = (avant[colonne] == apres[colonne]).fillna(False).astype(bool) | (
            avant[colonne].isna() & apres[colonne].isna()
        )
        modifiees |= {(index, colonne) for index in apres.index[~identiques]}

    return modifiees


def lignes_du_journal(journal):
    """Le journal sous forme de liste de dictionnaires (valeurs Python simples), pour les comparaisons."""
    return [
        {**ligne, "index": int(ligne["index"])}
        for ligne in journal.to_dict("records")
    ]


# ----------------------------------------------------------------------------------------
# 1. RÈGLES DE NETTOYAGE, UNE À LA FOIS
# ----------------------------------------------------------------------------------------

def verifier_donnees_valides():
    """Des soumissions sans anomalie ne sont pas modifiées et le journal est vide."""
    soumissions = dataframe_a_nettoyer(4)
    nettoyees, journal = exiger_dataframe_inchange(nettoyer_soumissions, soumissions, "nettoyer_soumissions")

    assert nettoyees.equals(soumissions), "Un DataFrame sans anomalie ne doit pas être modifié par le nettoyage."
    assert nettoyees is not soumissions, "Le nettoyage doit renvoyer une copie du DataFrame."
    assert list(journal.columns) == COLONNES_JOURNAL, f"Colonnes du journal : {list(journal.columns)}."
    assert journal.empty, f"Le journal devrait être vide :\n{journal}"

    # La copie est indépendante : modifier le DataFrame nettoyé ne modifie pas celui d'origine.
    avant = soumissions.copy(deep=True)
    nettoyees.loc[0, "age"] = "99"
    assert soumissions.equals(avant), "Modifier le DataFrame nettoyé a modifié le DataFrame d'origine."

    print("OK : soumissions sans anomalie (rien n'est modifié, journal vide, copie indépendante).")


def verifier_derniere_commande_apres_la_soumission():
    """Dernière commande après le jour de la soumission : date neutralisée ; le jour même est accepté."""
    soumissions = dataframe_a_nettoyer(
        4, date_derniere_commande=["11/11/2026", "10/11/2026", "09/11/2026", "01/11/2026"],
    )
    nettoyees, journal = nettoyer_soumissions(soumissions)

    assert cellules_modifiees(soumissions, nettoyees) == {(0, "date_derniere_commande")}, (
        f"Seule la date de la soumission 0 devrait être modifiée : {cellules_modifiees(soumissions, nettoyees)}."
    )
    assert pd.isna(nettoyees.at[0, "date_derniere_commande"]), "La date postérieure à la soumission doit devenir NaT."
    assert len(nettoyees) == 4, "Aucune soumission ne doit être retirée par cette règle."
    assert lignes_du_journal(journal) == [{
        "regle": "derniere_commande_apres_la_soumission", "index": 0, "colonne": "date_derniere_commande",
        "avant": "11/11/2026", "apres": "manquante", "action": ACTION_NEUTRALISATION,
    }], f"Journal inattendu :\n{journal}"

    print("OK : dernière commande postérieure à la soumission (date neutralisée, le jour même accepté).")


def verifier_problemes_plus_nombreux_que_commandes():
    """Plus de problèmes que de commandes : nombre de problèmes neutralisé ; l'égalité est acceptée."""
    soumissions = dataframe_a_nettoyer(
        4,
        nombre_commandes_12_mois=["10", "10", "10", "10"],
        nombre_problemes_12_mois=["11", "10", "0", "9"],
    )
    nettoyees, journal = nettoyer_soumissions(soumissions)

    assert cellules_modifiees(soumissions, nettoyees) == {(0, "nombre_problemes_12_mois")}, (
        f"Seul le nombre de problèmes de la soumission 0 devrait être modifié : {cellules_modifiees(soumissions, nettoyees)}."
    )
    assert pd.isna(nettoyees.at[0, "nombre_problemes_12_mois"]), "Le nombre de problèmes doit devenir NaN."
    assert nettoyees.at[0, "nombre_commandes_12_mois"] == "10", "Le nombre de commandes ne doit pas être modifié."
    assert lignes_du_journal(journal) == [{
        "regle": "problemes_plus_nombreux_que_commandes", "index": 0, "colonne": "nombre_problemes_12_mois",
        "avant": "11", "apres": "manquante", "action": ACTION_NEUTRALISATION,
    }], f"Journal inattendu :\n{journal}"

    print("OK : problèmes plus nombreux que les commandes (nombre de problèmes neutralisé, égalité acceptée).")


def verifier_aucune_commande_mais_derniere_commande_recente():
    """Aucune commande mais dernière commande dans les 12 mois : les deux valeurs sont neutralisées."""
    soumissions = dataframe_a_nettoyer(
        4,
        nombre_commandes_12_mois=["0", "0", "0", "10"],
        date_derniere_commande=["10/11/2025", "09/11/2025", "10/11/2026", "10/11/2025"],
    )
    nettoyees, journal = nettoyer_soumissions(soumissions)

    # 0 : exactement à la limite des 12 mois (incohérent) ; 1 : un jour de plus (cohérent) ;
    # 2 : le jour même (incohérent) ; 3 : une commande déclarée (autre règle, cohérent ici).
    attendues = {
        (0, "nombre_commandes_12_mois"), (0, "date_derniere_commande"),
        (2, "nombre_commandes_12_mois"), (2, "date_derniere_commande"),
    }
    assert cellules_modifiees(soumissions, nettoyees) == attendues, (
        f"Cellules modifiées : {cellules_modifiees(soumissions, nettoyees)}."
    )
    assert set(journal["regle"]) == {"aucune_commande_mais_derniere_commande_recente"} and len(journal) == 4, (
        f"Journal inattendu :\n{journal}"
    )
    assert pd.isna(nettoyees.at[0, "nombre_commandes_12_mois"]) and pd.isna(nettoyees.at[0, "date_derniere_commande"]), (
        "Le nombre de commandes devient NaN et la date devient NaT."
    )

    print("OK : aucune commande mais dernière commande récente (les deux valeurs neutralisées, limite des 12 mois).")


def verifier_commandes_mais_derniere_commande_ancienne():
    """Au moins une commande mais dernière commande de plus de 12 mois : les deux valeurs sont neutralisées."""
    soumissions = dataframe_a_nettoyer(
        3,
        nombre_commandes_12_mois=["1", "1", "0"],
        date_derniere_commande=["09/11/2025", "10/11/2025", "09/11/2025"],
    )
    nettoyees, journal = nettoyer_soumissions(soumissions)

    # 0 : un jour au-delà de la limite (incohérent) ; 1 : exactement à la limite (cohérent) ;
    # 2 : aucune commande et dernière commande ancienne (cohérent).
    assert cellules_modifiees(soumissions, nettoyees) == {(0, "nombre_commandes_12_mois"), (0, "date_derniere_commande")}, (
        f"Cellules modifiées : {cellules_modifiees(soumissions, nettoyees)}."
    )
    assert set(journal["regle"]) == {"commandes_mais_derniere_commande_ancienne"} and len(journal) == 2, (
        f"Journal inattendu :\n{journal}"
    )

    print("OK : commandes mais dernière commande ancienne (les deux valeurs neutralisées, limite des 12 mois).")


def verifier_regles_independantes():
    """Une soumission concernée par deux règles voit chaque règle appliquée, sans que l'une dépende de l'autre."""
    soumissions = dataframe_a_nettoyer(
        3,
        nombre_commandes_12_mois=["1", "10", "10"],
        nombre_problemes_12_mois=["5", "0", "0"],
        date_derniere_commande=["01/01/2025", "01/11/2026", "01/11/2026"],
    )
    nettoyees, journal = nettoyer_soumissions(soumissions)

    # Soumission 0 : plus de problèmes que de commandes ET dernière commande trop ancienne.
    attendues = {(0, "nombre_commandes_12_mois"), (0, "nombre_problemes_12_mois"), (0, "date_derniere_commande")}
    assert cellules_modifiees(soumissions, nettoyees) == attendues, f"Cellules modifiées : {cellules_modifiees(soumissions, nettoyees)}."
    assert set(journal["regle"]) == {"problemes_plus_nombreux_que_commandes", "commandes_mais_derniere_commande_ancienne"}, (
        f"Règles du journal : {set(journal['regle'])}."
    )
    assert len(journal) == 3, f"Trois valeurs neutralisées attendues :\n{journal}"

    print("OK : deux règles sur une même soumission (chacune appliquée, trois valeurs neutralisées).")


def verifier_points_conserves():
    """Valeurs à examiner, écarts de satisfaction et notes uniformes sont repérés mais jamais modifiés."""
    soumissions = dataframe_a_nettoyer(
        5,
        age=["85", "80", "30", "30", "30"],                          # 85 dépasse le seuil de 80, 80 ne le dépasse pas
        satisfaction_globale=["1", "4", "4", "3", "4"],
        intention_reutilisation=["4", "4", "4", "1", "2"],           # écarts de 3, 0, 0, 2, 2
        facilite_utilisation=["3", "3", "4", "3", "3"],              # la soumission 2 n'a pas neuf notes identiques
    )
    points = reperer_points(soumissions)

    assert points["valeurs_a_examiner"] == [0], f"Valeurs à examiner : {points['valeurs_a_examiner']}."
    assert points["grand_ecart_satisfaction_reutilisation"] == [0], (
        f"Écarts : {points['grand_ecart_satisfaction_reutilisation']}."
    )
    assert points["grille_uniforme"] == [0, 1, 3, 4], f"Notes uniformes : {points['grille_uniforme']}."

    nettoyees, journal = nettoyer_soumissions(soumissions)
    assert nettoyees.equals(soumissions) and journal.empty, (
        "Ces trois points doivent être conservés sans aucune modification."
    )

    print("OK : valeurs à examiner, écarts de satisfaction et notes uniformes (repérés, conservés sans modification).")


# ----------------------------------------------------------------------------------------
# 2. DOUBLONS PROBABLES ET DONNÉES PERSONNELLES
# ----------------------------------------------------------------------------------------

def verifier_doublons():
    """Doublon probable : une seule soumission de chaque ensemble est conservée (la première), index d'origine gardés."""
    soumissions = dataframe_a_nettoyer(
        5, points_forts=["Commentaire A.", "Commentaire A.", "Commentaire B.", "Commentaire A.", "Commentaire C."],
    )
    nettoyees, journal = exiger_dataframe_inchange(nettoyer_soumissions, soumissions, "nettoyer_soumissions")

    assert list(nettoyees.index) == [0, 2, 4], f"Index conservés : {list(nettoyees.index)} (attendu [0, 2, 4])."
    assert nettoyees.loc[[0, 2, 4]].equals(soumissions.loc[[0, 2, 4]]), "Les soumissions conservées ne doivent pas être modifiées."
    assert lignes_du_journal(journal) == [
        {"regle": "doublon_probable", "index": index, "colonne": "(soumission entière)",
         "avant": "présente", "apres": "retirée", "action": ACTION_RETRAIT}
        for index in (1, 3)
    ], f"Journal inattendu :\n{journal}"
    assert [ligne["index"] for ligne in lignes_du_journal(journal)] == lister_doublons_a_retirer(soumissions), (
        "Les soumissions retirées doivent être celles que l'exploration désigne."
    )

    # Soumissions identiques sans aucun commentaire : pas un doublon probable, donc aucune soumission retirée.
    sans_commentaire = dataframe_a_nettoyer(3, points_forts=[pd.NA] * 3)
    assert len(sans_commentaire.drop(columns="horodateur").drop_duplicates()) == 1, "Jeu de test : trois soumissions identiques attendues."
    nettoyees, journal = nettoyer_soumissions(sans_commentaire)
    assert len(nettoyees) == 3 and journal.empty, "Des soumissions identiques sans commentaire ne doivent pas être retirées."

    # Les index d'un DataFrame qui ne commence pas à 0 sont conservés dans le journal.
    decale = soumissions.set_axis([100, 101, 102, 103, 104])
    nettoyees, journal = nettoyer_soumissions(decale)
    assert list(nettoyees.index) == [100, 102, 104] and list(journal["index"]) == [101, 103], (
        f"Index conservés : {list(nettoyees.index)} ; index du journal : {list(journal['index'])}."
    )

    print("OK : doublons probables (première soumission conservée, index d'origine gardés, sans commentaire non retiré).")


def verifier_doublon_et_incoherence():
    """Une soumission retirée n'est pas modifiée : seule la soumission conservée l'est."""
    soumissions = dataframe_a_nettoyer(
        3,
        points_forts=["Appelez le 06 12 34 56 78.", "Appelez le 06 12 34 56 78.", "Commentaire B."],
        nombre_problemes_12_mois=["12", "12", "0"],      # plus de problèmes que de commandes, dans le doublon
    )
    nettoyees, journal = nettoyer_soumissions(soumissions)

    assert list(nettoyees.index) == [0, 2], f"Index conservés : {list(nettoyees.index)}."
    assert pd.isna(nettoyees.at[0, "nombre_problemes_12_mois"]), "La soumission conservée doit être modifiée."
    assert nettoyees.at[0, "points_forts"] == f"Appelez le {TEXTE_MASQUE}.", "Le commentaire de la soumission conservée doit être masqué."
    assert sorted(zip(journal["action"], journal["index"])) == [
        (ACTION_MASQUAGE, 0), (ACTION_NEUTRALISATION, 0), (ACTION_RETRAIT, 1),
    ], f"La soumission retirée ne doit avoir que sa ligne de retrait dans le journal :\n{journal}"

    print("OK : doublon avec incohérence et donnée personnelle (la soumission retirée n'est pas modifiée, la conservée l'est).")


def verifier_donnees_personnelles():
    """Données personnelles : seuls les éléments sont remplacés, le journal et les résultats n'en contiennent aucune."""
    courriel, telephone, lien = "prenom.nom@exemple.org", "06 12 34 56 78", "https://exemple.fr/profil"
    soumissions = dataframe_a_nettoyer(
        5,
        points_forts=[
            f"Écrivez-moi à {courriel}.", "Aucune donnée ici.", pd.NA,
            f"Appelez le {telephone} ou allez sur {lien} !", "Commentaire 4.",
        ],
        points_faibles=[pd.NA, pd.NA, f"Mon numéro : {telephone}", pd.NA, pd.NA],
    )
    nettoyees, journal = exiger_dataframe_inchange(nettoyer_soumissions, soumissions, "nettoyer_soumissions")

    assert len(nettoyees) == 5, "Aucune soumission ne doit être retirée : seuls les éléments sont masqués."
    assert nettoyees.at[0, "points_forts"] == f"Écrivez-moi à {TEXTE_MASQUE}.", (
        f"E-mail : le point final du commentaire doit être conservé : {nettoyees.at[0, 'points_forts']!r}"
    )
    assert nettoyees.at[3, "points_forts"] == f"Appelez le {TEXTE_MASQUE} ou allez sur {TEXTE_MASQUE} !", (
        "Deux éléments d'un même commentaire doivent être masqués, le reste du texte étant conservé."
    )
    assert nettoyees.at[2, "points_faibles"] == f"Mon numéro : {TEXTE_MASQUE}", "Téléphone dans points_faibles non masqué."
    assert nettoyees.at[1, "points_forts"] == "Aucune donnée ici.", "Un commentaire sans donnée personnelle ne doit pas changer."
    assert pd.isna(nettoyees.at[2, "points_forts"]), "Un commentaire absent doit rester absent."
    assert cellules_modifiees(soumissions, nettoyees) == {
        (0, "points_forts"), (3, "points_forts"), (2, "points_faibles"),
    }, f"Cellules modifiées : {cellules_modifiees(soumissions, nettoyees)}."

    # Un élément masqué = une ligne du journal, qui ne contient jamais le texte masqué.
    assert len(journal) == 4 and set(journal["action"]) == {ACTION_MASQUAGE}, f"Journal inattendu :\n{journal}"
    assert set(journal["avant"]) == {"élément masqué"} and set(journal["apres"]) == {TEXTE_MASQUE}, (
        f"Le journal ne doit contenir ni le texte masqué ni son type :\n{journal}"
    )

    bilan = bilan_nettoyage(soumissions, nettoyees, journal)
    affichages = [
        nettoyees[VARIABLES_TEXTUELLES].to_string(), journal.to_string(),
        resumer_decisions(soumissions).to_string(), str(bilan),
    ]
    for secret in (courriel, telephone, lien):
        assert not any(secret in texte for texte in affichages), (
            "Une donnée personnelle est encore visible dans le DataFrame nettoyé, le journal ou un résumé."
        )
    assert bilan["elements_masques"] == 4 and bilan["soumissions_modifiees"] == 3, (
        f"4 éléments sur 3 soumissions attendus : {bilan['elements_masques']} sur {bilan['soumissions_modifiees']}."
    )

    print("OK : données personnelles (éléments masqués, reste du texte conservé, aucun texte dans le journal ni dans les résultats affichés).")


# ----------------------------------------------------------------------------------------
# 3. VALEURS SANS RÈGLE, DÉCISIONS, JOURNAL ET BILAN
# ----------------------------------------------------------------------------------------

def verifier_valeurs_sans_regle():
    """Valeur manquante obligatoire, non convertible ou hors plage : le nettoyage s'arrête avec un message clair."""
    cas = [
        (dict(aisance_numerique=["4", pd.NA, "4"]), "Valeur manquante dans une variable obligatoire", "variable obligatoire manquante"),
        (dict(date_derniere_commande=["01/11/2026", "abc", "01/11/2026"]), "Valeur manquante dans une variable obligatoire", "date non convertible"),
        (dict(nombre_commandes_12_mois=["10", "abc", "10"]), "non convertible en nombre ou en date", "nombre non convertible"),
        (dict(age=["30", "150", "30"]), "en dehors des limites autorisées", "âge hors plage"),
        (dict(nombre_problemes_12_mois=["0", "1.5", "0"]), "en dehors des limites autorisées", "nombre décimal à la place d'un entier"),
    ]

    for remplacements, message, description in cas:
        soumissions = dataframe_a_nettoyer(3, **remplacements)
        exiger_erreur(lambda: nettoyer_soumissions(soumissions), ValueError, message, description)
        exiger_erreur(lambda: nettoyer_soumissions(soumissions), ValueError, "1 soumission(s)", description + " (nombre de soumissions)")

    # Le tableau des points sans règle compte les soumissions concernées, sans rien modifier.
    valide = dataframe_a_nettoyer(3)
    tableau = exiger_dataframe_inchange(resumer_points_sans_regle, valide, "resumer_points_sans_regle")
    assert tableau.columns.tolist() == ["Point concerné", "Nombre de soumissions concernées"], (
        f"Colonnes inattendues : {tableau.columns.tolist()}."
    )
    assert tableau["Point concerné"].tolist() == list(POINTS_SANS_REGLE.values()), "Une ligne par point sans règle, dans l'ordre."
    assert tableau["Nombre de soumissions concernées"].tolist() == [0, 0, 0], "Aucun cas dans un DataFrame valide."

    avec_cas = dataframe_a_nettoyer(
        4,
        aisance_numerique=["4", pd.NA, "4", "4"],                  # 1 manquante obligatoire (soumission 1)
        nombre_commandes_12_mois=["10", "10", "abc", "10"],       # 1 non convertible (soumission 2)
        age=["30", "150", "30", "200"],                            # 2 hors plage (soumissions 1 et 3)
    )
    tableau = resumer_points_sans_regle(avec_cas)
    assert tableau["Nombre de soumissions concernées"].tolist() == [1, 1, 2], (
        f"Soumissions concernées inattendues : {tableau['Nombre de soumissions concernées'].tolist()}, attendu [1, 1, 2]."
    )

    # Une valeur manquante facultative n'est pas un problème.
    facultatives = dataframe_a_nettoyer(
        3, note_assistance=[pd.NA, "4", pd.NA], points_forts=[pd.NA, "Commentaire 1.", pd.NA], points_faibles=[pd.NA] * 3,
    )
    nettoyer_soumissions(facultatives)

    # Dates non converties : le nettoyage demande de les convertir d'abord.
    exiger_erreur(
        lambda: nettoyer_soumissions(dataframe_renomme(3)), ValueError, "convertir_dates",
        "DataFrame dont les dates ne sont pas converties",
    )

    print("OK : valeurs sans règle (manquante obligatoire, non convertible, hors plage : arrêt avec message, comptage ; facultatives acceptées).")


def verifier_dataframe_nettoye_coherent():
    """Après nettoyage, plus aucune incohérence, doublon probable ni donnée personnelle ne peut être détecté."""
    soumissions = bilan_de_reference()
    nettoyees, _ = nettoyer_soumissions(soumissions)

    assert sorted(detecter_incoherences(soumissions)) == sorted(LIBELLES_INCOHERENCES), "Jeu de test : quatre règles attendues."
    assert all(len(indices) > 0 for indices in detecter_incoherences(soumissions).values()), (
        "Jeu de test : chaque incohérence doit concerner au moins une soumission."
    )
    assert all(len(indices) == 0 for indices in detecter_incoherences(nettoyees).values()), (
        f"Incohérences restantes : {detecter_incoherences(nettoyees)}."
    )
    assert detecter_doublons(nettoyees) == [], "Doublon probable restant après nettoyage."
    assert detecter_donnees_personnelles(nettoyees) == [], "Donnée personnelle restante après nettoyage."

    print("OK : DataFrame nettoyé (plus d'incohérence, de doublon probable ni de donnée personnelle détectables).")


def verifier_decisions():
    """Chaque point repéré a une décision et une justification, et elles concordent avec l'exploration."""
    soumissions = bilan_de_reference()
    points = reperer_points(soumissions)

    assert list(points) == list(POINTS_SANS_REGLE) + list(DECISIONS_NETTOYAGE), (
        "Points repérés et points décrits différents :\n"
        f"  repérés   {list(points)}\n  sans règle {list(POINTS_SANS_REGLE)}\n  décisions {list(DECISIONS_NETTOYAGE)}"
    )
    for cle, decision in DECISIONS_NETTOYAGE.items():
        for champ in ("point", "decision", "justification"):
            assert isinstance(decision[champ], str) and decision[champ].strip(), f"« {champ} » manquant pour le point {cle}."
    for cle, libelle in POINTS_SANS_REGLE.items():
        assert isinstance(libelle, str) and libelle.strip(), f"Libellé manquant pour le point sans règle {cle}."
    assert all(cle.isascii() for cle in points), (
        f"Les identifiants des points s'écrivent sans accent : {[cle for cle in points if not cle.isascii()]}."
    )

    # Chaque incohérence de l'exploration a des colonnes à neutraliser, et ces colonnes existent.
    assert set(COLONNES_NEUTRALISEES) == set(LIBELLES_INCOHERENCES), (
        "Les règles du nettoyage et les incohérences de l'exploration ne sont pas les mêmes."
    )
    for regle, colonnes in COLONNES_NEUTRALISEES.items():
        assert colonnes and all(colonne in NOMS_COLONNES_DATAFRAME for colonne in colonnes), f"Colonnes inconnues pour {regle}."

    # Chaque règle qui neutralise des valeurs le dit dans sa décision : elle nomme chaque valeur rendue manquante (la récence, variable
    # dérivée de date_derniere_commande, devient alors elle aussi manquante, ce que le notebook 04 explique). Une règle qui ne neutralise
    # rien ne parle pas de valeur rendue manquante.
    libelles_neutralises = {
        "date_derniere_commande": "date de dernière commande",
        "nombre_commandes_12_mois": "nombre de commandes",
        "nombre_problemes_12_mois": "nombre de problèmes",
    }
    assert {colonne for colonnes in COLONNES_NEUTRALISEES.values() for colonne in colonnes} == set(libelles_neutralises), (
        "Les colonnes neutralisées par les règles ne sont pas celles dont le test connaît le libellé."
    )
    for regle, decision in DECISIONS_NETTOYAGE.items():
        texte = " ".join(decision["decision"].split())
        if regle in COLONNES_NEUTRALISEES:
            assert texte.startswith("Neutralisation") and "manquante" in texte, (
                f"Règle {regle} : la décision doit dire que les valeurs sont neutralisées (rendues manquantes) : {texte}"
            )
            for colonne in COLONNES_NEUTRALISEES[regle]:
                assert libelles_neutralises[colonne] in texte, (
                    f"Règle {regle} : la décision doit nommer la valeur neutralisée « {libelles_neutralises[colonne]} » ({colonne}) : {texte}"
                )
        else:
            assert "manquante" not in texte, f"Point {regle} : aucune valeur n'est neutralisée, la décision ne parle pas de valeur manquante : {texte}"

    # Les points du nettoyage sont ceux de la synthèse de l'exploration (mêmes libellés).
    synthese = synthese_anomalies(soumissions, {})
    points_exploration = {point for tableau in synthese.values() for point in tableau["Point repéré"]}
    points_nettoyage = {decision["point"] for decision in DECISIONS_NETTOYAGE.values()} | set(POINTS_SANS_REGLE.values())
    assert points_nettoyage == points_exploration, (
        f"Points de la synthèse sans décision : {points_exploration - points_nettoyage} ; "
        f"décisions sans point de la synthèse : {points_nettoyage - points_exploration}."
    )

    tableau = resumer_decisions(soumissions)
    assert list(tableau["Nombre de soumissions concernées"]) == [len(points[cle]) for cle in DECISIONS_NETTOYAGE], (
        "Le nombre de soumissions du tableau des décisions diffère de celui du repérage."
    )
    assert len(tableau) == len(DECISIONS_NETTOYAGE), "Une ligne par point traité attendue."
    assert not set(tableau["Point concerné"]) & set(POINTS_SANS_REGLE.values()), (
        "Les points sans règle ne figurent pas dans le tableau des décisions."
    )

    print("OK : décisions (un point traité = une décision et une justification, mêmes libellés que l'exploration).")


def verifier_journal_et_bilan():
    """Journal et bilan sur 10 soumissions dont les résultats sont connus d'avance."""
    # Soumission 1 : doublon de 0 (retirée) ; 2 : règle 1 ; 3 : règle 2 ; 4 : règle 3 ; 5 : règle 4 ;
    # 6 : deux données personnelles ; 7 : règles 2 et 4 ; 8 et 9 : rien.
    soumissions = bilan_de_reference()
    nettoyees, journal = nettoyer_soumissions(soumissions)
    bilan = bilan_nettoyage(soumissions, nettoyees, journal)

    assert (ACTION_RETRAIT, ACTION_NEUTRALISATION, ACTION_MASQUAGE) == ("retrait", "neutralisation d'une valeur", "masquage"), (
        "Les actions du journal sont : retrait, neutralisation d'une valeur, masquage."
    )
    assert (bilan["soumissions_avant"], bilan["soumissions_apres"], bilan["soumissions_retirees"]) == (10, 9, 1), (
        f"Soumissions avant, après, retirées : {bilan['soumissions_avant']}, {bilan['soumissions_apres']}, {bilan['soumissions_retirees']}."
    )
    assert bilan["soumissions_avant"] - bilan["soumissions_retirees"] == len(nettoyees), "Avant - retirées doit être égal au nombre final."

    assert bilan["soumissions_avec_valeur_neutralisee"] == 5, f"Soumissions avec valeur neutralisée : {bilan['soumissions_avec_valeur_neutralisee']}."
    assert bilan["part_soumissions_avec_valeur_neutralisee"] == 5 / 10, "La part se calcule sur les soumissions de départ."
    assert bilan["valeurs_neutralisees"].to_dict() == {
        "nombre_commandes_12_mois": 3, "nombre_problemes_12_mois": 2, "date_derniere_commande": 4,
    }, f"Valeurs neutralisées : {bilan['valeurs_neutralisees'].to_dict()}."

    # Identité : une valeur pour la règle 1 et la règle 2, deux valeurs pour les règles 3 et 4 (nombre de commandes et date).
    points = reperer_points(soumissions)
    attendues = (
        len(points["derniere_commande_apres_la_soumission"]) + len(points["problemes_plus_nombreux_que_commandes"])
        + 2 * (len(points["aucune_commande_mais_derniere_commande_recente"]) + len(points["commandes_mais_derniere_commande_ancienne"]))
    )
    assert bilan["valeurs_neutralisees"].sum() == attendues == 9, (
        f"Valeurs neutralisées : {bilan['valeurs_neutralisees'].sum()}, attendues : {attendues}."
    )

    assert bilan["elements_masques"] == 2, f"Deux éléments masqués attendus : {bilan['elements_masques']}."
    assert bilan["soumissions_modifiees"] == 6, (
        f"Soumissions conservées et modifiées (neutralisation ou masquage) : {bilan['soumissions_modifiees']}, attendu 6."
    )
    assert bilan["soumissions_modifiees"] + bilan["soumissions_retirees"] == journal["index"].nunique() == 7, (
        "Soumissions modifiées + retirées = soumissions présentes dans le journal (7 sur 10)."
    )

    assert bilan["notes_avant"].to_dict() == {1: 1, 2: 1, 3: 2, 4: 3, 5: 3}, f"Notes avant : {bilan['notes_avant'].to_dict()}."
    assert bilan["notes_apres"].to_dict() == {1: 1, 2: 1, 3: 2, 4: 3, 5: 2}, f"Notes après : {bilan['notes_apres'].to_dict()}."
    assert bilan["niveaux_avant"].to_dict() == {"faible à modérée": 4, "élevée": 6}, f"Niveaux avant : {bilan['niveaux_avant'].to_dict()}."
    assert bilan["niveaux_apres"].to_dict() == {"faible à modérée": 4, "élevée": 5}, f"Niveaux après : {bilan['niveaux_apres'].to_dict()}."
    assert bilan["notes_avant"].sum() == 10 and bilan["notes_apres"].sum() == 9, "Chaque soumission a une note de satisfaction globale."

    # Après nettoyage, les seules valeurs manquantes des variables obligatoires sont les valeurs neutralisées.
    manquantes = nettoyees.drop(columns=VARIABLES_FACULTATIVES).isna().sum()
    assert manquantes[manquantes > 0].to_dict() == bilan["valeurs_neutralisees"].to_dict(), (
        f"Valeurs manquantes après nettoyage : {manquantes[manquantes > 0].to_dict()}."
    )

    # Le journal compte une ligne par retrait, par valeur neutralisée et par élément masqué.
    assert len(journal) == 1 + 9 + 2, f"Lignes du journal : {len(journal)} (attendu 1 retrait + 9 neutralisations + 2 masquages)."

    print("OK : journal et bilan (soumissions retirées ou modifiées, valeurs neutralisées, éléments masqués, notes, valeurs manquantes restantes).")


def verifier_bilan_sans_modification():
    """Bilan quand rien n'est modifié : tout vaut zéro, sans erreur."""
    soumissions = dataframe_a_nettoyer(4)
    nettoyees, journal = nettoyer_soumissions(soumissions)
    bilan = bilan_nettoyage(soumissions, nettoyees, journal)

    assert (bilan["soumissions_avant"], bilan["soumissions_apres"], bilan["soumissions_retirees"]) == (4, 4, 0), "Aucune soumission retirée attendue."
    assert bilan["soumissions_avec_valeur_neutralisee"] == 0 and bilan["part_soumissions_avec_valeur_neutralisee"] == 0.0, "Aucune valeur neutralisée attendue."
    assert bilan["valeurs_neutralisees"].sum() == 0, "Aucune valeur neutralisée attendue."
    assert (bilan["elements_masques"], bilan["soumissions_modifiees"]) == (0, 0), "Aucune modification attendue."
    assert bilan["notes_avant"].equals(bilan["notes_apres"]), "Rien ne doit changer."

    # Aucune soumission : les parts valent zéro au lieu de provoquer une division par zéro.
    vide = soumissions.iloc[0:0]
    bilan_vide = bilan_nettoyage(vide, vide, journal)
    assert bilan_vide["part_soumissions_avec_valeur_neutralisee"] == 0.0, f"Part sans aucune soumission : {bilan_vide}."

    print("OK : bilan sans modification (tout vaut zéro, aucune division par zéro).")


def verifier_part_du_total():
    """Chaque nombre est écrit avec sa part du total entre parenthèses ; sans soumission, la part vaut zéro."""
    nombres = pd.Series([9, 0, 2, 498], index=["a", "b", "c", "d"], name="Nombre de soumissions concernées")
    avant = nombres.copy()
    resultat = ajouter_part_du_total(nombres, 498)

    assert resultat.tolist() == ["9 (1,8 %)", "0 (0,0 %)", "2 (0,4 %)", "498 (100,0 %)"], f"Nombres avec leur part : {resultat.tolist()}."
    assert nombres.equals(avant), "Les nombres reçus ne doivent pas être modifiés."
    assert resultat.index.equals(nombres.index) and resultat.name == nombres.name, "L'index et le nom de la colonne sont conservés."
    assert ajouter_part_du_total(pd.Series([0]), 0).tolist() == ["0 (0,0 %)"], "Sans soumission : une part nulle, sans division par zéro."

    # Les tableaux du notebook : la part se calcule sur les soumissions du DataFrame de départ.
    soumissions = bilan_de_reference()
    decisions = resumer_decisions(soumissions)
    avec_parts = ajouter_part_du_total(decisions["Nombre de soumissions concernées"], len(soumissions))
    assert avec_parts.tolist() == [f"{nombre} ({formater_pourcentage(nombre / len(soumissions))})" for nombre in decisions["Nombre de soumissions concernées"]], (
        "Chaque ligne du tableau des décisions : le nombre de soumissions concernées et sa part des soumissions de départ."
    )

    print("OK : nombre et part du total (nombre suivi de sa part entre parenthèses, sans division par zéro).")


def verifier_variation_apres_nettoyage():
    """Variation en pourcentage du nombre de soumissions de chaque ligne, entre avant et après nettoyage."""
    # Une ligne passe de 2 à 1 soumission (-50 %), l'autre ne change pas, la dernière passe de 4 à 5 (+25 %).
    avant = pd.Series([2, 4, 4], index=["a", "b", "c"])
    apres = pd.Series([1, 4, 5], index=["a", "b", "c"])
    copies = avant.copy(), apres.copy()
    resultat = variation_apres_nettoyage(avant, apres)

    assert resultat.tolist() == ["-50,0 %", "0,0 %", "+25,0 %"], f"Variations inattendues : {resultat.tolist()}."
    assert resultat.index.equals(avant.index), "Le résultat garde l'index des lignes reçues."
    assert avant.equals(copies[0]) and apres.equals(copies[1]), "Les nombres reçus ne doivent pas être modifiés."

    # Une ligne dont le nombre ne change pas vaut 0 %, même si le total des autres lignes diminue.
    assert variation_apres_nettoyage(pd.Series([23, 205]), pd.Series([23, 204])).tolist() == ["0,0 %", "-0,5 %"], (
        "23 -> 23 : 0 % ; 205 -> 204 : -1 / 205 = -0,49 %, arrondi à -0,5 %."
    )
    # Retirer la moitié de chaque ligne : -50 % partout (la variation porte sur les nombres, pas sur les parts).
    assert variation_apres_nettoyage(pd.Series([10, 20]), pd.Series([5, 10])).tolist() == ["-50,0 %", "-50,0 %"], (
        "La variation se calcule sur le nombre de soumissions de chaque ligne, divisé par son nombre avant nettoyage."
    )

    # Un zéro négatif ne s'affiche jamais : 100 000 -> 99 999 varie de -0,001 %.
    assert variation_apres_nettoyage(pd.Series([100000]), pd.Series([99999])).tolist() == ["0,0 %"], (
        "Une variation arrondie à zéro s'écrit « 0,0 % », sans signe."
    )

    # Une ligne sans soumission avant nettoyage : 0 %, sans division par zéro.
    assert variation_apres_nettoyage(pd.Series([0, 5]), pd.Series([0, 5])).tolist() == ["0,0 %", "0,0 %"], (
        "Sans soumission avant nettoyage : une variation nulle, sans division par zéro."
    )

    # Les tableaux du notebook : les notes de bilan_de_reference (10 soumissions avant, 9 après : la note 5 perd un doublon).
    soumissions = bilan_de_reference()
    nettoyees, journal = nettoyer_soumissions(soumissions)
    bilan = bilan_nettoyage(soumissions, nettoyees, journal)
    notes = variation_apres_nettoyage(bilan["notes_avant"], bilan["notes_apres"])
    assert notes.index.tolist() == [1, 2, 3, 4, 5] and notes.tolist() == ["0,0 %", "0,0 %", "0,0 %", "0,0 %", "-33,3 %"], (
        f"Variations des cinq notes (la note 5 passe de 3 à 2 soumissions : -33,3 %) : {notes.tolist()}."
    )
    # Deux niveaux : faible à modérée 4 -> 4 ; élevée 6 -> 5 (-16,7 %).
    niveaux = variation_apres_nettoyage(bilan["niveaux_avant"], bilan["niveaux_apres"])
    assert niveaux.index.tolist() == ["faible à modérée", "élevée"] and niveaux.tolist() == ["0,0 %", "-16,7 %"], (
        f"Variations des deux niveaux : {niveaux.tolist()}."
    )

    print("OK : variation après nettoyage (en pourcentage, signe, calculée sur les nombres, zéro sans signe négatif, sans division par zéro).")


# ----------------------------------------------------------------------------------------
# 4. CSV RÉEL (FACULTATIF)
# ----------------------------------------------------------------------------------------

# Totaux attendus selon le nombre de soumissions de l'export (les totaux d'un autre export ne sont pas contrôlés) :
# (soumissions après nettoyage, valeurs neutralisées, soumissions avec valeur neutralisée, soumissions modifiées,
#  répartition des notes 1 à 5 après nettoyage, répartition faible à modérée / élevée après nettoyage)
TOTAUX_ATTENDUS = {
    498: (497, 25, 16, 17, [23, 29, 80, 161, 204], [132, 365]),
    501: (500, 25, 16, 17, [23, 31, 81, 161, 204], [135, 365]),
}


def verifier_csv_reel():
    """Contrôles sur le CSV réel : identités entre les comptages, puis totaux attendus pour les exports connus."""
    if not FICHIER_SOUMISSIONS_BRUTES.exists():
        print(f"IGNORÉ : {FICHIER_SOUMISSIONS_BRUTES} est absent (il n'est pas dans Git) : contrôles sur le CSV réel non lancés.")
        return

    # CSV -> DataFrame -> noms courts -> dates converties. Le texte des commentaires n'est jamais affiché.
    soumissions, _ = convertir_dates(renommer_colonnes_dataframe(charger_soumissions_brutes(FICHIER_SOUMISSIONS_BRUTES)))
    nettoyees, journal = exiger_dataframe_inchange(nettoyer_soumissions, soumissions, "nettoyer_soumissions (CSV réel)")
    bilan = bilan_nettoyage(soumissions, nettoyees, journal)
    points = reperer_points(soumissions)
    retirees = set(lister_doublons_a_retirer(soumissions))

    # Identités vraies pour tout export.
    assert len(nettoyees) == bilan["soumissions_avant"] - bilan["soumissions_retirees"], "Avant - retirées doit être égal au nombre final."
    attendues = sum(
        len([index for index in points[regle] if index not in retirees]) * len(colonnes)
        for regle, colonnes in COLONNES_NEUTRALISEES.items()
    )
    assert bilan["valeurs_neutralisees"].sum() == attendues, (
        f"Valeurs neutralisées : {bilan['valeurs_neutralisees'].sum()} ; somme des règles : {attendues}."
    )
    assert bilan["notes_avant"].sum() == len(soumissions) and bilan["notes_apres"].sum() == len(nettoyees), (
        "Chaque soumission doit avoir une note de satisfaction globale."
    )
    assert all(len(indices) == 0 for indices in detecter_incoherences(nettoyees).values()), "Incohérence restante après nettoyage."
    assert detecter_donnees_personnelles(nettoyees) == [] and detecter_doublons(nettoyees) == [], (
        "Donnée personnelle ou doublon probable restant après nettoyage."
    )

    # Totaux attendus pour les exports connus (498 soumissions le 21/11, 501 le 22/11).
    if len(soumissions) in TOTAUX_ATTENDUS:
        apres, valeurs, avec_valeur, modifiees, notes, niveaux = TOTAUX_ATTENDUS[len(soumissions)]
        assert len(nettoyees) == apres, f"Soumissions après nettoyage : {len(nettoyees)} (attendu {apres})."
        assert bilan["valeurs_neutralisees"].sum() == valeurs, f"Valeurs neutralisées : {bilan['valeurs_neutralisees'].sum()} (attendu {valeurs})."
        assert bilan["soumissions_avec_valeur_neutralisee"] == avec_valeur, f"Soumissions avec valeur neutralisée : {bilan['soumissions_avec_valeur_neutralisee']} (attendu {avec_valeur})."
        assert bilan["elements_masques"] == 1, f"Un élément masqué attendu : {bilan['elements_masques']}."
        assert bilan["soumissions_modifiees"] == modifiees, f"Soumissions modifiées : {bilan['soumissions_modifiees']} (attendu {modifiees})."
        assert bilan["notes_apres"].tolist() == notes, f"Notes après nettoyage : {bilan['notes_apres'].tolist()} (attendu {notes})."
        assert bilan["niveaux_apres"].tolist() == niveaux, f"Niveaux après nettoyage : {bilan['niveaux_apres'].tolist()} (attendu {niveaux})."
        totaux = f"totaux attendus {apres} / {valeurs} / {modifiees} retrouvés"
    else:
        totaux = f"totaux attendus non contrôlés ({len(soumissions)} soumissions, export inconnu)"

    print(
        f"OK : CSV réel ({bilan['soumissions_avant']} -> {bilan['soumissions_apres']} soumissions, "
        f"{bilan['valeurs_neutralisees'].sum()} valeurs neutralisées, "
        f"{bilan['soumissions_modifiees']} soumissions modifiées ; {totaux})."
    )


# ----------------------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------------------

def verifier_nettoyage():
    """Lance tous les contrôles de nettoyage.py."""
    verifier_donnees_valides()
    verifier_derniere_commande_apres_la_soumission()
    verifier_problemes_plus_nombreux_que_commandes()
    verifier_aucune_commande_mais_derniere_commande_recente()
    verifier_commandes_mais_derniere_commande_ancienne()
    verifier_regles_independantes()
    verifier_points_conserves()
    verifier_doublons()
    verifier_doublon_et_incoherence()
    verifier_donnees_personnelles()
    verifier_valeurs_sans_regle()
    verifier_dataframe_nettoye_coherent()
    verifier_decisions()
    verifier_journal_et_bilan()
    verifier_bilan_sans_modification()
    verifier_part_du_total()
    verifier_variation_apres_nettoyage()
    verifier_csv_reel()


if __name__ == "__main__":
    verifier_nettoyage()

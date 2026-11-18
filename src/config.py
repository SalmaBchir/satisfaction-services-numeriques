"""
config.py : centralise la configuration du projet.

Ce module centralise les paramètres nécessaires :
- à la gestion des fichiers et des données ;
- à la structuration du jeu de données ;
- à l'analyse statistique et descriptive ;
- à la préparation des données ;
- à la définition du problème de machine learning ;
- à la vérification de cohérence de la configuration.

Ce module ne contient aucun traitement de données ni entraînement de modèle.

Utilisation : from src.config import ...
"""

from pathlib import Path


# ----------------------------------------------------------------------------------------
# 1. CHEMINS ET FICHIERS
# ----------------------------------------------------------------------------------------

# Racine du projet : répertoire parent de src/.
# __file__ désigne le fichier courant ; parent.parent permet de remonter à la racine.
RACINE = Path(__file__).resolve().parent.parent

# Répertoires de données
DOSSIER_DONNEES_BRUTES = RACINE / "data" / "raw"
DOSSIER_DONNEES_TRAITEES = RACINE / "data" / "processed"
DOSSIER_QUESTIONNAIRE = RACINE / "questionnaire"

# Fichiers sources
FICHIER_REPONSES_BRUTES = DOSSIER_DONNEES_BRUTES / "reponses_brutes.csv"
FICHIER_DICTIONNAIRE = DOSSIER_QUESTIONNAIRE / "dictionnaire_variables.csv"

# Paramètres de lecture des fichiers CSV
ENCODAGE_CSV = "utf-8-sig"  # Prend en charge les fichiers UTF-8 avec ou sans BOM.
SEPARATEUR_CSV = ","        # Séparateur de colonnes du CSV.


# ----------------------------------------------------------------------------------------
# 2. NOMS DES 26 COLONNES DU DATAFRAME
# ----------------------------------------------------------------------------------------

# Les en-têtes du CSV reprennent les intitulés des questions du questionnaire.
# Après vérification de ces en-têtes, le DataFrame utilise les noms courts ci-dessous.

NOMS_COLONNES_DATAFRAME = [
    "horodateur",               # 1  Ajouté automatiquement par Google Forms
    "age",                      # 2
    "statut_professionnel",     # 3
    "zone_residence",           # 4
    "aisance_numerique",        # 5
    "abonnement",               # 6
    "satisfaction_globale",     # 7  Variable cible à prédire
    "intention_reutilisation",  # 8
    "equipement_numerique",     # 9
    "frequence_utilisation",    # 10
    "nombre_commandes_12_mois", # 11
    "duree_session_minutes",    # 12
    "nombre_problemes_12_mois", # 13
    "date_derniere_commande",   # 14
    "facilite_utilisation",     # 15  \
    "facilite_navigation",      # 16   |
    "temps_reponse",            # 17   |
    "disponibilite",            # 18   | Grille de 9 critères
    "design_interface",         # 19   |
    "securite_percue",          # 20   |
    "accessibilite",            # 21   |
    "fiabilite",                # 22   |
    "qualite_service",          # 23  /
    "note_assistance",          # 24  Facultative : note du service client, vide si aucun contact
    "points_forts",             # 25  Texte libre facultatif
    "points_faibles",           # 26  Texte libre facultatif
]

NB_COLONNES_ATTENDU = len(NOMS_COLONNES_DATAFRAME)


# ----------------------------------------------------------------------------------------
# 3. FAMILLES DE COLONNES DU DATAFRAME
# ----------------------------------------------------------------------------------------

# Variables temporelles
VARIABLES_TEMPORELLES = [
    "horodateur",
    "date_derniere_commande",
]

# Variables quantitatives discrètes : comptages (valeurs entières issues d'un dénombrement)
VARIABLES_QUANTITATIVES_DISCRETES = [
    "nombre_commandes_12_mois",
    "nombre_problemes_12_mois",
]

# Variables quantitatives continues : grandeurs mesurées.
# L'âge représente une durée, même s'il est recueilli en années entières.
# La durée d'une session représente un temps d'utilisation, exprimé en minutes.
VARIABLES_QUANTITATIVES_CONTINUES = [
    "age",
    "duree_session_minutes",
]

# Critères évalués sur une échelle de 1 à 5
VARIABLES_GRILLE_EVALUATION = [
    "facilite_utilisation",
    "facilite_navigation",
    "temps_reponse",
    "disponibilite",
    "design_interface",
    "securite_percue",
    "accessibilite",
    "fiabilite",
    "qualite_service",
]

# Variables ordinales de type Likert
VARIABLES_ORDINALES_LIKERT = (
    [
        "aisance_numerique",
        "satisfaction_globale",
        "intention_reutilisation",
    ]
    + VARIABLES_GRILLE_EVALUATION
    + ["note_assistance"]
)

# Variables catégorielles nominales : absence d'ordre naturel
VARIABLES_QUALITATIVES_NOMINALES = [
    "statut_professionnel",
    "abonnement",
    "equipement_numerique",
]

# Variables catégorielles ordinales
# zone_residence : l'ordre rural < ville moyenne < grande ville traduit un gradient d'urbanisation.
# Les niveaux représentent des types de territoires distincts, sans garantir des écarts équivalents entre deux niveaux successifs.
# La préparation des données prévoit donc deux encodages :
# ordinal (0, 1, 2) et one-hot. Leur pertinence est ensuite évaluée lors de l'entraînement et de la comparaison des modèles
# afin de retenir l'approche la plus adaptée.
VARIABLES_QUALITATIVES_ORDINALES = [
    "zone_residence",
    "frequence_utilisation",
]

# Variables textuelles libres
VARIABLES_TEXTUELLES = [
    "points_forts",
    "points_faibles",
]

# Variables destinées à être représentées numériquement pour la modélisation.
# Les variables de type Likert restent statistiquement qualitatives ordinales,
# même lorsqu'elles sont représentées par des nombres.
VARIABLES_A_ENCODER_NUMERIQUEMENT = (
    VARIABLES_QUANTITATIVES_DISCRETES
    + VARIABLES_QUANTITATIVES_CONTINUES
    + VARIABLES_ORDINALES_LIKERT
)

# Regroupement des variables qualitatives
VARIABLES_QUALITATIVES = (
    VARIABLES_QUALITATIVES_NOMINALES
    + VARIABLES_QUALITATIVES_ORDINALES
)


# ----------------------------------------------------------------------------------------
# 4. RÔLE DE CHAQUE VARIABLE
# ----------------------------------------------------------------------------------------

# Variable cible : satisfaction globale à prédire
COLONNE_CIBLE = "satisfaction_globale"

# Variables exclues du modèle :
# - horodateur : métadonnée liée à la collecte ;
# - intention_reutilisation : mesurée simultanément à la cible et susceptible d'être
#   fortement liée à la satisfaction globale (risque de quasi-redondance ou de fuite de données).
#   Elle est exclue des variables prédictives, mais conservée pour l'analyse descriptive.
COLONNES_EXCLUES = [
    "horodateur",
    "intention_reutilisation",
]

# Variables explicatives :
# toutes les variables disponibles,
# sauf la cible, les variables exclues et les commentaires textuels, qui seront analysés séparément.
# date_derniere_commande est conservée comme variable source.
# Elle sera transformée en nombre de jours depuis la dernière commande,
# calculé par rapport à la date de réponse au questionnaire (horodateur).
COLONNES_EXPLICATIVES = [
    colonne
    for colonne in NOMS_COLONNES_DATAFRAME
    if colonne != COLONNE_CIBLE
    and colonne not in COLONNES_EXCLUES
    and colonne not in VARIABLES_TEXTUELLES
]


# ----------------------------------------------------------------------------------------
# 5. CORRESPONDANCE DES RÉPONSES ET DES CODES DES VARIABLES CATÉGORIELLES
# ----------------------------------------------------------------------------------------

# Réponses attendues pour les variables catégorielles et codes associés.
CODES_REPONSES = {
    "statut_professionnel": {
        "Étudiant(e)": "etudiant",
        "En emploi": "emploi",
        "Sans emploi, retraité(e) ou autre": "sans_emploi_autre",
    },

    "zone_residence": {
        "Dans une grande ville ou son agglomération (plus de 100 000 habitants)": "grande_ville",
        "Dans une ville moyenne ou une petite ville": "ville_moyenne",
        "Dans une commune rurale": "rural",
    },

    "abonnement": {
        "Oui, j’ai un abonnement Amazon Prime": "avec_abonnement",
        "Non, je n’ai pas d’abonnement Amazon Prime": "sans_abonnement",
    },

    "equipement_numerique": {
        "Principalement un smartphone": "smartphone",
        "Principalement un ordinateur": "ordinateur",
        "Les deux à peu près autant": "les_deux",
    },

    "frequence_utilisation": {
        "Presque tous les jours": "quotidienne",
        "Plusieurs fois par mois": "plusieurs_par_mois",
        "Environ une fois par mois": "mensuelle",
        "Quelques fois par an": "occasionnelle",
    },
}

# Ordre des modalités des variables qualitatives ordinales,
# du niveau le plus faible au niveau le plus élevé.
ORDRE_ORDINAL = {
    "zone_residence": [
        "rural",
        "ville_moyenne",
        "grande_ville",
    ],
    "frequence_utilisation": [
        "occasionnelle",
        "mensuelle",
        "plusieurs_par_mois",
        "quotidienne",
    ],
}


# ----------------------------------------------------------------------------------------
# 6. FORMATS ET PLAGES DE VALEURS
# ----------------------------------------------------------------------------------------

# Formats des dates dans le CSV exporté par Google Sheets (France).
# Elles sont lues comme du texte, puis converties en datetime dans le DataFrame.
FORMAT_HORODATEUR = "%d/%m/%Y %H:%M:%S"  # Exemple : 17/11/2026 14:32:10
FORMAT_DATE = "%d/%m/%Y"                 # Exemple : 17/11/2026

# Plages de valeurs autorisées par le questionnaire.
PLAGES_VALIDES = {
    "age": (18, 99),
    "nombre_commandes_12_mois": (0, 300),
    "duree_session_minutes": (1, 600),
    "nombre_problemes_12_mois": (0, 300),
}

# Bornes communes aux échelles de notation de type Likert.
ECHELLE_MIN = 1
ECHELLE_MAX = 5


# ----------------------------------------------------------------------------------------
# 7. SEUILS ET CRITÈRES DE LA COLLECTE
# ----------------------------------------------------------------------------------------

# Seuil utilisé uniquement pour une classification binaire complémentaire (satisfait / non satisfait).
# Objectif principal : prédire la note de satisfaction de 1 à 5 ; la cible reste COLONNE_CIBLE sur toute son échelle.
# satisfait = 1 si satisfaction_globale >= SEUIL_SATISFACTION, sinon 0.
# La distribution des notes est observée lors de l'analyse descriptive ; la forme de la cible est décidée lors de la modélisation.
# La classification binaire répond à l'objectif de distinguer les utilisateurs satisfaits des non satisfaits.
SEUIL_SATISFACTION = 4

# Tranches d'âge utilisées pour la description de l'échantillon.
# Intervalles : [18, 25), [25, 35), [35, 45), [45, 55), [55, 65), [65, 100).
# Bornes basses incluses, bornes hautes exclues : pd.cut(..., right=False) obligatoire.
BORNES_TRANCHES_AGE = [
    18, 25, 35, 45, 55, 65, 100,
]

ETIQUETTES_TRANCHES_AGE = [
    "18 à 24 ans",
    "25 à 34 ans",
    "35 à 44 ans",
    "45 à 54 ans",
    "55 à 64 ans",
    "65 ans et plus",
]

# Critères de collecte définis avant la diffusion du questionnaire :
# - taille de la collecte (nombre de réponses) : taille minimale à respecter
#   et taille cible souhaitée ;
# - proportions minimales pour la diversité de l'échantillon.
CRITERES_COLLECTE = {
    "taille_minimale_collecte": 100,
    "taille_cible_collecte": 200,
    "part_minimale_par_groupe_abonnement": 0.25,
    "part_minimale_non_etudiants": 0.30,
}


# ----------------------------------------------------------------------------------------
# 8. DÉTECTION DE DONNÉES PERSONNELLES DANS LES COMMENTAIRES
# ----------------------------------------------------------------------------------------

# Expressions régulières destinées à repérer certains formats de données personnelles.
# Elles ne garantissent pas la détection de toutes les données personnelles.
MOTIFS_DONNEES_PERSONNELLES = {
    "e-mail": r"[\w.+-]+@[\w-]+\.[\w\.-]+",
    "téléphone": r"(?<!\d)(?:\+33|0033|0)[\s.-]?[1-9](?:[\s.-]?\d{2}){4}(?!\d)",
    "lien web": r"(?:https?://|www\.)\S+",
}


# ----------------------------------------------------------------------------------------
# 9. AUTO-CONTRÔLE DE LA CONFIGURATION
# ----------------------------------------------------------------------------------------

def _verifier_dictionnaire():
    """Compare config.py et questionnaire/dictionnaire_variables.csv (noms, ordre, nature, rôle, codes)."""
    import csv

    with open(FICHIER_DICTIONNAIRE, encoding=ENCODAGE_CSV, newline="") as fichier:
        lignes = list(csv.DictReader(fichier))

    variables = [ligne["variable"] for ligne in lignes]
    assert variables == NOMS_COLONNES_DATAFRAME, (
        "NOMS_COLONNES_DATAFRAME ne correspond pas au dictionnaire des variables :\n"
        f"  dictionnaire : {variables}\n"
        f"  config.py    : {NOMS_COLONNES_DATAFRAME}"
    )

    # Nature : début du texte attendu dans le dictionnaire, selon la famille définie ici.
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
    import re

    for ligne in lignes:
        variable = ligne["variable"]
        if variable in PLAGES_VALIDES:
            trouve = re.search(r"entre (\d+) et (\d+)", ligne["modalites"])
            assert trouve, f"Plage introuvable dans le dictionnaire pour {variable}."
            assert (int(trouve.group(1)), int(trouve.group(2))) == PLAGES_VALIDES[variable], (
                f"Plage différente pour {variable} entre le dictionnaire et config.py."
            )

    print("Dictionnaire des variables : noms, ordre, natures, rôles, codes et plages cohérents.")


def _verifier():
    """Vérifie la cohérence des paramètres définis dans ce module."""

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

    assert ECHELLE_MIN < ECHELLE_MAX, (
        "Les bornes de l'échelle de notation sont incohérentes."
    )

    # Seuil strictement supérieur au minimum : sinon tous les répondants seraient « satisfaits ».
    assert ECHELLE_MIN < SEUIL_SATISFACTION <= ECHELLE_MAX, (
        "Le seuil de satisfaction doit être supérieur au minimum de l'échelle "
        "et ne pas dépasser son maximum."
    )

    # Formats de dates : vérification de la compatibilité de chaque format avec un exemple.
    from datetime import datetime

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

    # Vérification des critères de collecte
    assert CRITERES_COLLECTE["taille_minimale_collecte"] > 0, (
        "La taille minimale de la collecte doit être strictement positive."
    )
    assert CRITERES_COLLECTE["taille_minimale_collecte"] <= CRITERES_COLLECTE["taille_cible_collecte"], (
        "La taille minimale de la collecte ne peut pas dépasser la taille cible."
    )

    for cle in (
        "part_minimale_par_groupe_abonnement",
        "part_minimale_non_etudiants",
    ):
        assert 0 <= CRITERES_COLLECTE[cle] <= 1, (
            f"Le critère {cle} doit être compris entre 0 et 1."
        )

    # Comparaison avec le dictionnaire des variables, s'il existe
    if FICHIER_DICTIONNAIRE.exists():
        _verifier_dictionnaire()
    else:
        print(f"Dictionnaire introuvable : {FICHIER_DICTIONNAIRE}")

    # Vérification des expressions régulières de détection des données personnelles
    import re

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
            ["06 12 34 56 78", "+33 6 12 34 56 78", "0612345678", "06.12.34.56.78"],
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

    print(f"Racine du projet : {RACINE}")


if __name__ == "__main__":
    _verifier()

"""
config.py : centralise la configuration du projet.

Ce module centralise les paramètres nécessaires :
- à la gestion des fichiers et des données ;
- à la structuration du jeu de données ;
- à l'analyse statistique et descriptive ;
- à la préparation des données ;
- à la définition du problème de machine learning.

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
DOSSIER_QUESTIONNAIRE = RACINE / "questionnaire"

# Fichiers sources
FICHIER_SOUMISSIONS_BRUTES = DOSSIER_DONNEES_BRUTES / "soumissions_brutes.csv"
FICHIER_DICTIONNAIRE = DOSSIER_QUESTIONNAIRE / "dictionnaire_variables.csv"

# Paramètres de lecture des fichiers CSV
ENCODAGE_CSV = "utf-8-sig"  # Prend en charge les fichiers UTF-8 avec ou sans BOM.
SEPARATEUR_CSV = ","        # Séparateur de colonnes du CSV.


# ----------------------------------------------------------------------------------------
# 2. NOMS DES 26 COLONNES DU DATAFRAME
# ----------------------------------------------------------------------------------------

# Les en-têtes du CSV reprennent les intitulés des questions du questionnaire.
# Ces intitulés sont renommés avec des noms courts dans le DataFrame.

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
# calculé par rapport à la date de soumission du questionnaire (horodateur).
COLONNES_EXPLICATIVES = [
    colonne
    for colonne in NOMS_COLONNES_DATAFRAME
    if colonne != COLONNE_CIBLE
    and colonne not in COLONNES_EXCLUES
    and colonne not in VARIABLES_TEXTUELLES
]

# Variables facultatives : le questionnaire n'exige pas de réponse (absence autorisée).
# Pour toutes les autres colonnes, une valeur manquante dans le DataFrame est une absence non autorisée.
VARIABLES_FACULTATIVES = [
    "note_assistance",
    "points_forts",
    "points_faibles",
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

# Seule la durée de session accepte les valeurs décimales.
# Les autres variables numériques doivent contenir des nombres entiers.
VARIABLES_DECIMALES_ACCEPTEES = [
    "duree_session_minutes",
]

VARIABLES_ENTIERES = [
    colonne
    for colonne in VARIABLES_A_ENCODER_NUMERIQUEMENT
    if colonne not in VARIABLES_DECIMALES_ACCEPTEES
]

# Bornes communes aux échelles de notation de type Likert.
ECHELLE_MIN = 1
ECHELLE_MAX = 5


# ----------------------------------------------------------------------------------------
# 7. SEUIL DE SATISFACTION, TRANCHES D'ÂGE ET CONDITIONS DE LA COLLECTE
# ----------------------------------------------------------------------------------------

# Seuil utilisé uniquement pour une classification binaire complémentaire (satisfaction élevée / faible à modérée).
# Objectif principal : prédire la note de satisfaction de 1 à 5 ; la cible reste COLONNE_CIBLE sur toute son échelle.
# satisfaction élevée = 1 si satisfaction_globale >= SEUIL_SATISFACTION, sinon 0 (faible à modérée : note inférieure au seuil).
# La distribution des notes est observée lors de l'analyse descriptive ; la forme de la cible est décidée lors de la modélisation.
# La classification binaire répond à l'objectif de distinguer une satisfaction élevée d'une satisfaction faible à modérée.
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

# Conditions de la collecte définies avant la diffusion du questionnaire :
# - taille minimale de la collecte ;
# - taille cible souhaitée ;
# - proportions minimales attendues pour la diversité des profils des répondants.
CONDITIONS_COLLECTE = {
    "taille_minimale_collecte": 100,
    "taille_cible_collecte": 200,
    "part_minimale_par_groupe_abonnement": 0.25,
    "part_minimale_non_etudiants": 0.30,
}


# ----------------------------------------------------------------------------------------
# 8. VALEURS À EXAMINER ET INCOHÉRENCES
# ----------------------------------------------------------------------------------------

# Les valeurs valides qui dépassent les seuils de vigilance sont signalées « à examiner ».
# Les valeurs hors des plages valides (PLAGES_VALIDES) sont signalées « hors plage ».
# Les seuils sont comparés à ceux de la colonne controle du dictionnaire des variables (CSV).
SEUILS_VIGILANCE = {
    "age": 80,
    "nombre_commandes_12_mois": 200,
    "nombre_problemes_12_mois": 200,
    "duree_session_minutes": 360,
}

# Incohérence entre le nombre de commandes déclarées et la date de la dernière commande.
MOIS_COHERENCE_COMMANDE = 12

# Écart entre la satisfaction globale et l'intention de réutilisation : écart minimal
# (en points de l'échelle de 1 à 5) à partir duquel la soumission est un point de vigilance.
ECART_SATISFACTION_INTENTION = 3


# ----------------------------------------------------------------------------------------
# 9. DÉTECTION DE DONNÉES PERSONNELLES DANS LES COMMENTAIRES
# ----------------------------------------------------------------------------------------

# Expressions régulières destinées à repérer certains formats de données personnelles.
# Elles ne garantissent pas la détection de toutes les données personnelles.
# Le motif du téléphone accepte un chiffre de trop (faute de frappe fréquente) : 11 chiffres au maximum.
MOTIFS_DONNEES_PERSONNELLES = {
    "e-mail": r"[\w.+-]+@[\w-]+\.[\w\.-]+",
    "téléphone": r"(?<!\d)(?:\+33|0033|0)[\s.-]?[1-9](?:[\s.-]?\d{2}){4}(?:[\s.-]?\d)?(?!\d)",
    "lien web": r"(?:https?://|www\.)\S+",
}

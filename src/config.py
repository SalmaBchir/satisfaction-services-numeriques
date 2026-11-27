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

# Variables quantitatives : les grandeurs numériques (comptages et mesures). Seules ces variables sont décrites par une moyenne,
# un écart-type et une asymétrie : les notes de type Likert sont ordinales et se décrivent par leurs effectifs, leur médiane et leur mode.
VARIABLES_QUANTITATIVES = (
    VARIABLES_QUANTITATIVES_DISCRETES
    + VARIABLES_QUANTITATIVES_CONTINUES
)

# Variables destinées à être représentées numériquement pour la modélisation : les quatre variables quantitatives et les treize
# variables de type Likert, soit 17 variables. Cette liste décide de l'encodage et de la lecture du CSV, pas de la nature statistique :
# les variables de type Likert restent qualitatives ordinales, même lorsqu'elles sont représentées par des nombres.
VARIABLES_A_ENCODER_NUMERIQUEMENT = (
    VARIABLES_QUANTITATIVES
    + VARIABLES_ORDINALES_LIKERT
)

# Regroupement des variables qualitatives
VARIABLES_QUALITATIVES = (
    VARIABLES_QUALITATIVES_NOMINALES
    + VARIABLES_QUALITATIVES_ORDINALES
)

# Nature de chaque colonne du DataFrame : un seul libellé par colonne, défini ici une fois pour toutes. Ces libellés sont utilisés tels
# quels par le notebook 02 (description des variables) et par le notebook 04 (tableau des relations avec la satisfaction globale).
NATURE_TEMPORELLE = "temporelle"
NATURE_QUANTITATIVE_DISCRETE = "quantitative discrète"
NATURE_QUANTITATIVE_CONTINUE = "quantitative continue"
NATURE_ORDINALE_LIKERT = "ordinale (Likert)"
NATURE_QUALITATIVE_NOMINALE = "qualitative nominale"
NATURE_QUALITATIVE_ORDINALE = "qualitative ordinale"
NATURE_TEXTUELLE = "textuelle"

FAMILLES_NATURE = [
    (NATURE_TEMPORELLE, VARIABLES_TEMPORELLES),
    (NATURE_QUANTITATIVE_DISCRETE, VARIABLES_QUANTITATIVES_DISCRETES),
    (NATURE_QUANTITATIVE_CONTINUE, VARIABLES_QUANTITATIVES_CONTINUES),
    (NATURE_ORDINALE_LIKERT, VARIABLES_ORDINALES_LIKERT),
    (NATURE_QUALITATIVE_NOMINALE, VARIABLES_QUALITATIVES_NOMINALES),
    (NATURE_QUALITATIVE_ORDINALE, VARIABLES_QUALITATIVES_ORDINALES),
    (NATURE_TEXTUELLE, VARIABLES_TEXTUELLES),
]

NATURES_VARIABLES = {
    variable: nature
    for nature, variables in FAMILLES_NATURE
    for variable in variables
}


# ----------------------------------------------------------------------------------------
# 4. RÔLE DE CHAQUE VARIABLE
# ----------------------------------------------------------------------------------------

# Démarche en trois temps : la liste des variables du modèle n'est pas fixée avant l'analyse descriptive.
# 1. Avant l'analyse : classer les colonnes (section 3 de ce module : qualitative, numérique, ordinale, textuelle,
#    temporelle) pour savoir comment les décrire et les traiter. C'est une classification technique,
#    pas une sélection des variables du modèle.
# 2. Pendant l'analyse descriptive : examiner les variables candidates (distribution, valeurs manquantes,
#    variabilité, relation avec la satisfaction globale, redondances entre variables).
# 3. Après l'analyse : établir une première sélection argumentée des variables candidates, ensuite évaluée
#    et éventuellement ajustée lors des expérimentations.

# Variable cible : satisfaction globale à prédire
COLONNE_CIBLE = "satisfaction_globale"

# Variables exclues des variables explicatives du modèle, pour une raison de méthode (et non d'après une statistique) :
# - satisfaction_globale : la variable cible, celle que l'on prédit ;
# - horodateur : métadonnée de collecte, sans utilité prédictive en elle-même. Elle reste la date de référence
#   qui sert à décrire la période de collecte et à calculer les jours écoulés depuis la dernière commande ;
# - intention_reutilisation : mesurée en même temps que la satisfaction globale, elle en est généralement une conséquence
#   plutôt qu'un facteur explicatif indépendant. Elle reste étudiée dans l'analyse descriptive : sa distribution, son lien
#   avec la satisfaction globale et la corrélation de Spearman avec elle.
# D'autres variables pourront être ajoutées à cette liste après l'analyse descriptive.
COLONNES_EXCLUES = [
    COLONNE_CIBLE,
    "horodateur",
    "intention_reutilisation",
]

# Variables candidates à la modélisation : toutes les colonnes sauf les variables exclues.
# Être candidate ne veut pas dire être retenue : la sélection argumentée vient après l'analyse descriptive.
# Les commentaires libres (points_forts, points_faibles) sont candidats tant qu'ils n'ont pas été analysés : leur usage dans
# la modélisation se décide d'après les résultats de leur analyse (thèmes repérés) et leur nature (texte écrit en même temps
# que la satisfaction globale). Ils ne pourraient entrer dans un modèle que sous forme d'indicateurs, par exemple les thèmes repérés.
# date_derniere_commande est conservée comme variable source : c'est la récence de la dernière commande
# (recence_derniere_commande_jours, ci-dessous) qui est étudiée et qui entrera dans un modèle, pas la date brute.
COLONNES_CANDIDATES = [
    colonne
    for colonne in NOMS_COLONNES_DATAFRAME
    if colonne not in COLONNES_EXCLUES
]

# Variables dérivées de colonnes candidates, dont les noms sont fixés ici une seule fois (dictionnaire, notebooks, documents) :
# - recence_derniere_commande_jours : nombre de jours entre la date de la dernière commande (date_derniere_commande) et la date de
#   soumission du questionnaire (horodateur, c'est la date de réponse) ; elle décrit l'ancienneté de l'expérience d'achat, avant
#   l'évaluation de la satisfaction ; une date de dernière commande neutralisée par le nettoyage donne une récence manquante ;
# - a_contacte_assistance : 1 si le répondant a une note du service client valide (note_assistance), 0 sinon ; la question demande de
#   laisser la note vide si l'on n'a jamais contacté le service client, une note vide est donc lue comme « pas de contact ».
# a_contacte_assistance indique si le service client a déjà été contacté ; note_assistance dit comment il est évalué.
COLONNE_RECENCE_DERNIERE_COMMANDE = "recence_derniere_commande_jours"
COLONNE_A_CONTACTE_ASSISTANCE = "a_contacte_assistance"

# Nature des deux variables dérivées (le libellé de la nature de leur colonne d'origine, suivi de « dérivée »).
NATURES_VARIABLES_DERIVEES = {
    COLONNE_RECENCE_DERNIERE_COMMANDE: f"{NATURE_QUANTITATIVE_CONTINUE} (dérivée)",
    COLONNE_A_CONTACTE_ASSISTANCE: f"{NATURE_QUALITATIVE_NOMINALE} binaire (dérivée)",
}

# Deux familles de variables candidates, dans l'ordre du questionnaire (dictionnaire des variables). Elles servent à regrouper
# les variables dans l'analyse descriptive (notebook 04) et dans les scénarios de modélisation ; elles ne retiennent ni
# n'écartent aucune variable.
# - profil : qui est le répondant (caractéristiques propres au répondant, indépendantes de sa façon d'utiliser Amazon) :
#   l'âge, le statut professionnel, la zone de résidence, l'aisance numérique (note de 1 à 5) et l'abonnement (avec ou sans Prime) ;
# - usage : comment le répondant utilise Amazon : l'équipement numérique, la fréquence d'utilisation, le nombre de commandes et le
#   nombre de problèmes des 12 derniers mois, la durée d'une session, et la récence de la dernière commande (variable dérivée de
#   date_derniere_commande, ci-dessus).
# Le contact avec le service client (a_contacte_assistance) et sa note (note_assistance) forment un groupe à part (assistance) ;
# les neuf critères de la grille forment aussi un groupe à part ; les commentaires libres sont étudiés sous forme d'indicateurs de thèmes.
VARIABLES_PROFIL = [
    "age",
    "statut_professionnel",
    "zone_residence",
    "aisance_numerique",
    "abonnement",
]
VARIABLES_USAGE = [
    "equipement_numerique",
    "frequence_utilisation",
    "nombre_commandes_12_mois",
    "duree_session_minutes",
    "nombre_problemes_12_mois",
    COLONNE_RECENCE_DERNIERE_COMMANDE,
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

# Tranches de récence de la dernière commande (jours écoulés entre la dernière commande et la soumission du questionnaire), pour décrire et comparer.
# Le modèle garde le nombre de jours. Intervalles : [0, 30), [30, 90), [90, 180), [180, plus).
# Bornes basses incluses, bornes hautes exclues : pd.cut(..., right=False) obligatoire.
BORNES_TRANCHES_RECENCE_JOURS = [
    0, 30, 90, 180, float("inf"),
]

ETIQUETTES_TRANCHES_RECENCE = [
    "moins de 30 jours",
    "30 à 89 jours",
    "90 à 179 jours",
    "180 jours et plus",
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


# ----------------------------------------------------------------------------------------
# 10. ANALYSE DESCRIPTIVE : COMMENTAIRES, CORRÉLATIONS ET COMPARAISON DE GROUPES
# ----------------------------------------------------------------------------------------

# Thèmes des commentaires libres (points_forts et points_faibles), repérés par mots-clés.
# Une seule liste de douze thèmes sert aux points forts et aux points faibles : un thème désigne un sujet, pas un avis.
# « Livraison » est repérée dans « livraison rapide » comme dans « livraison en retard » ; le sens se lit en comparant
# les points forts et les points faibles. Un commentaire peut relever de plusieurs thèmes, sans catégorie unique imposée.
# Les mots-clés sont écrits sans majuscule, sans accent et sans ponctuation (apostrophe et trait d'union
# deviennent des espaces) : le texte du commentaire est mis sous cette forme avant la recherche.
# Un mot-clé est cherché comme un mot entier, avec un « s » ou un « x » final facultatif (livraison, livraisons).
# Un thème repéré n'est pas forcément le sujet principal du commentaire.
# Choix de rédaction :
# - « livre » (livre, livré) n'est pas utilisé seul : il désigne aussi bien un livre qu'une livraison ;
# - « rapide », « rapidité » et « vite » ne sont pas des mots-clés seuls : ils qualifient aussi bien la livraison que le
#   remboursement ou le site, et ne désignent donc aucun thème à eux seuls ;
# - « service » repère « service client », « service après-vente » et « qualité du service » ;
# - un colis abîmé, perdu ou déposé au mauvais endroit relève de la livraison (état à la réception) ; un produit « cassé »
#   relève de la qualité des produits, sauf s'il est « arrivé cassé » (livraison) ; « emballage » et « carton » relèvent
#   de l'impact environnemental, « bien emballé » de l'état du colis ;
# - « arnaque », « escroquerie » et « fraude » relèvent des vendeurs ; « faux mail » et « phishing » de la sécurité ;
# - « recherche », « filtre » et « moteur » relèvent de la recherche et de l'accès aux produits ; « on trouve de tout »
#   et les produits ou catégories cités (livres, jouets...) relèvent de la variété et de la disponibilité des produits ;
# - « livraison gratuite », Prime Video et la musique relèvent de l'abonnement Prime ; « gratuit » seul n'est pas utilisé ;
# - quelques fautes de frappe et mots anglais vus dans les réponses sont ajoutés (livraion, sab, delivery, choice...).
# Les thèmes ne sont pas subdivisés (aucun détail ni motif) et aucun sentiment n'est calculé automatiquement.
THEMES_COMMENTAIRES = {
    "Livraison et réception des commandes": [
        "livraison", "delai", "retard", "expedition", "lendemain", "express", "relais", "transporteur", "livreur",
        "avance", "date annoncee", "jour meme", "jours", "24h", "48h",
        "livree", "livrer", "suis livre", "est livre", "me livre", "ete livre",
        "colis", "suivi", "suivre", "emballe", "abime", "abimee", "cabosse", "endommage", "arrive casse",
        "perdu", "perdue", "perte", "jamais arrive", "jamais recu", "adresse", "depose", "deposer", "voisin",
        "devant la porte",
        "campagne", "village", "rural", "rurale", "loin", "km", "voiture", "deplacer", "deplacent", "conduire", "age",
        "livraion", "livraiosn", "livrasion", "delivery",
    ],
    "Qualité du service client": [
        "service", "sav", "sab", "assistance", "chatbot", "relance", "relancer", "reclamation", "humain",
        "joindre", "au telephone", "prise en charge", "pris en charge", "messages automatiques",
        "remboursement", "rembourse", "remboursent", "rembourser", "retour", "retourner", "echange",
        "remplace", "remplacer", "remplacement", "renvoye le produit",
    ],
    "Qualité des produits et fiabilité des vendeurs": [
        "vendeur", "partenaire", "tiers", "externe", "vendu par", "marketplace",
        "arnaque", "escroquerie", "fraude", "contrefacon", "contrefait",
        "conforme", "conformite", "ne correspond pas", "ne correspondent pas", "induit en erreur",
        "trompeur", "description", "decrit", "manquait",
        "qualite des produits", "qualite du produit", "qualite est variable", "defectueux", "defectueuse", "casse",
    ],
    "Variété et disponibilité des produits": [
        "choix", "catalogue", "variete", "on trouve", "on y trouve", "plein de choses", "introuvable",
        "meme endroit", "presque tout", "complet", "tout y est", "specifique", "originalite", "dispo", "choice",
        "stock", "rupture",
        "les livres", "des livres", "de livres", "lirves", "complements alimentaires", "fournitures scolaires",
        "electromenager", "jouet", "pieces auto", "animaux", "hygiene", "bebe", "cadeau", "informatique", "accessoires",
    ],
    "Recherche et accès aux produits": [
        "recherche", "filtre", "moteur",
        "trouve vite", "trouver vite", "trouve facilement", "trouver facilement", "trouve rapidement",
        "trouver rapidement",
    ],
    "Qualité des avis clients": [
        "avis", "commentaire",
    ],
    "Prix, promotions et frais": [
        "prix", "cher", "promo", "promotion", "black", "flash", "offre", "tarif", "frais", "bon marche",
        "rapport", "rentable",
    ],
    "Abonnement Prime et services associés": [
        "prime", "abonnement", "abonne", "resilier", "resiliation", "mois d essai", "essai gratuit",
        "payant", "payante", "livraison gratuite", "video", "musique", "streaming",
    ],
    "Utilisation du site et de l'application": [
        "appli", "application", "site", "interface", "navigation", "page d accueil", "historique", "24 24",
        "facile", "simple", "simplicite", "pratique", "gain de temps", "minutes", "c est regle",
    ],
    "Publicités et sollicitations commerciales": [
        "pub", "publicite", "sponsorise", "sponsorisee", "sponsories", "notification", "mails de promo",
        "mails de promotion", "newsletter", "pousse", "poussez", "pousser", "recommandation",
    ],
    "Confiance et sécurité des achats": [
        "confiance", "fiable", "fiabilite", "securise", "securite", "paiement", "protege", "protection",
        "faux mail", "phishing", "sans souci", "fidele", "ans", "annees", "longtemps",
    ],
    "Impact environnemental et social d'Amazon": [
        "ecologique", "ecologie", "impact", "environnement", "emballage", "carton", "craton",
        "conditions de travail", "commercants", "locaux", "surconsommation",
    ],
}

# Commentaires entiers connus pour n'aborder aucun thème (« rien », « tout va bien », « ok »...), écrits sous la forme normalisée
# des mots-clés. Ils servent au contrôle des commentaires sans thème repéré : un commentaire sans thème repéré qui est l'un de
# ces commentaires n'est pas un thème manqué par les mots-clés. Un commentaire sans lettre ni chiffre (« - ») compte aussi.
# La liste est explicite et courte : une règle plus large classerait à tort comme sans thème des commentaires qui contiennent une
# information exploitable (« rien à signaler sur la livraison » aborde la livraison). Aucune entrée ne doit évoquer un thème :
# « rapide » en est absent, parce qu'il exprime une qualité sans nommer de sujet.
# La liste est établie d'après les réponses de l'export ; un nouveau commentaire de ce genre reste simplement à examiner.
COMMENTAIRES_SANS_THEME = [
    "rien", "ras", "nan", "non", "ok", "bien", "super", "superr", "top", "tout", "nul", "nuuul", "j", "fxc", "fxcv",
    "tout est bien", "tout va bien", "globalement bien", "pas de souci", "rien de particulier", "rien a signaler",
    "rien a dire c est bien", "rien pour le moment", "rien pr le moment", "pas de point negatif", "pas grand chose",
    "je ne vois pas", "je n ai rien a redire", "aucun probleme jusqu ici", "auucn probleme",
    "quelques rates mais rien de grave", "ca pourrait etre mieux", "ca prrait etre mieux",
]

# Couverture de chaque thème par la grille d'évaluation (VARIABLES_GRILLE_EVALUATION), fixée d'après la formulation
# du questionnaire. « Couvert » ne veut pas dire « entièrement mesuré » : la grille ne note que des critères généraux.
# - Oui : un critère de la grille porte directement sur ce thème ;
# - Partiellement : un critère de la grille en couvre une partie seulement ;
# - Non : aucun critère de la grille ne porte sur ce thème.
# Un critère de la grille n'est rattaché qu'à un seul thème, sauf qualite_service (livraison et service client) :
# facilite_navigation relève de la recherche, temps_reponse (affichage, recherche, paiement) de l'utilisation du site.
# Cette couverture sert à interpréter les thèmes ; leur éventuel usage comme variables du modèle se décide après leur analyse.
NIVEAUX_COUVERTURE = ["Oui", "Partiellement", "Non"]

COUVERTURE_THEMES_PAR_LA_GRILLE = {
    "Livraison et réception des commandes": {
        "niveau": "Oui",
        "variables": ["qualite_service"],
        "critere": "Qualité du service rendu (cite la livraison et le suivi)",
    },
    "Qualité du service client": {
        "niveau": "Partiellement",
        "variables": ["qualite_service"],
        "critere": "Qualité du service rendu (cite les retours et les remboursements) ; l'assistance est notée à part (note_assistance)",
    },
    "Qualité des produits et fiabilité des vendeurs": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
    "Variété et disponibilité des produits": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
    "Recherche et accès aux produits": {
        "niveau": "Oui",
        "variables": ["facilite_navigation"],
        "critere": "Facilité de navigation (trouver un produit)",
    },
    "Qualité des avis clients": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
    "Prix, promotions et frais": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
    "Abonnement Prime et services associés": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
    "Utilisation du site et de l'application": {
        "niveau": "Oui",
        "variables": [
            "facilite_utilisation", "temps_reponse", "disponibilite", "design_interface", "accessibilite", "fiabilite",
        ],
        "critere": (
            "Facilité d'utilisation, temps de réponse (affichage, recherche, paiement), disponibilité, design et interface, "
            "accessibilité, fiabilité"
        ),
    },
    "Publicités et sollicitations commerciales": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
    "Confiance et sécurité des achats": {
        "niveau": "Partiellement",
        "variables": ["securite_percue"],
        "critere": "Sécurité perçue (paiement, données) ; la confiance dans le service et l'ancienneté ne sont pas notées",
    },
    "Impact environnemental et social d'Amazon": {
        "niveau": "Non",
        "variables": [],
        "critere": "Aucun",
    },
}

# Qualification de la force d'une corrélation de Spearman, d'après sa valeur absolue.
# Seuils indicatifs, pas universels : ils servent à écrire les constats avec les mêmes mots partout.
# Une borne appartient à la classe supérieure (|rho| = 0,5 est « assez forte »).
# Le signe se lit à part : la qualification ne dit rien du sens de la relation.
SEUILS_QUALIFICATION_CORRELATION = [0.3, 0.5, 0.7]

ETIQUETTES_QUALIFICATION_CORRELATION = [
    "faible",         # |rho| < 0,3
    "modérée",        # 0,3 <= |rho| < 0,5
    "assez forte",    # 0,5 <= |rho| < 0,7
    "forte",          # |rho| >= 0,7
]

# Effectif minimal d'un groupe pour que les constats comparent sa satisfaction à celle des autres groupes.
# Un groupe plus petit reste affiché dans les tableaux, mais une différence calculée sur trop peu de soumissions
# est trop fragile pour être commentée.
EFFECTIF_MINIMAL_COMPARAISON_GROUPES = 30

# Écart minimal (en part, entre 0 et 1) entre la part d'un thème dans les points forts et sa part dans les points faibles
# pour dire qu'il est davantage cité d'un côté. En dessous, le thème est cité dans les deux de façon comparable.
# Seuil indicatif, pas universel : il sert à écrire la lecture des thèmes avec les mêmes mots partout.
ECART_MINIMAL_THEMES_FORTS_FAIBLES = 0.10

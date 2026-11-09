# -*- coding: utf-8 -*-
"""
Configuration du projet : noms de colonnes, rôles des variables, échelles et modalités attendues.
Fichier généré à partir de la définition du questionnaire : l'ordre et le nombre des colonnes doivent rester
identiques à ceux de l'export Google Sheets.
"""

SERVICE = "Amazon France"

# Ordre EXACT des colonnes de l'export Google Sheets (l'horodateur est ajouté par Google en première colonne).
COLUMNS = ['horodateur',
 'age',
 'statut',
 'zone_habitation',
 'aisance_numerique',
 'abonne_prime',
 'satisfaction_globale',
 'intention_reutilisation',
 'appareil_principal',
 'frequence_utilisation',
 'nb_commandes_12m',
 'duree_session_min',
 'nb_problemes_12m',
 'date_derniere_commande',
 'facilite_utilisation',
 'facilite_navigation',
 'temps_reponse',
 'disponibilite',
 'design_interface',
 'securite_percue',
 'accessibilite',
 'fiabilite',
 'qualite_service',
 'assistance_support',
 'points_forts',
 'points_faibles']

# Rôles des variables
CIBLE = "satisfaction_globale"
SEUIL_SATISFAIT = 4          # satisfait = note >= 4 (seuil à confirmer lors de la modélisation, d'après la distribution observée)
CRITERES = ['facilite_utilisation',
 'facilite_navigation',
 'temps_reponse',
 'disponibilite',
 'design_interface',
 'securite_percue',
 'accessibilite',
 'fiabilite',
 'qualite_service']
LIKERT_COLS = ['aisance_numerique',
 'satisfaction_globale',
 'intention_reutilisation',
 'facilite_utilisation',
 'facilite_navigation',
 'temps_reponse',
 'disponibilite',
 'design_interface',
 'securite_percue',
 'accessibilite',
 'fiabilite',
 'qualite_service',
 'assistance_support']
NUM_COLS = ['age', 'nb_commandes_12m', 'duree_session_min', 'nb_problemes_12m']
TEXT_COLS = ['points_forts', 'points_faibles']
DATE_COLS = ['date_derniere_commande']                  # dates saisies par les répondants (jour/mois/année)
FENETRE_COMMANDES_JOURS = 365             # « commandes des 12 derniers mois » = fenêtre de 365 jours
EXCLUES_DU_MODELE = ['horodateur', 'intention_reutilisation', 'points_forts', 'points_faibles']
CATEGORIELLES = ['statut', 'zone_habitation', 'abonne_prime', 'appareil_principal', 'frequence_utilisation']

# Plages de valeurs valides, et seuils au-delà desquels une valeur est seulement « à examiner »
LIKERT_MIN, LIKERT_MAX = 1, 5
PLAGES = {'age': (18, 99),
 'nb_commandes_12m': (0, 300),
 'duree_session_min': (1, 600),
 'nb_problemes_12m': (0, 300)}
SEUILS_A_EXAMINER = {'age': 80, 'nb_commandes_12m': 100, 'duree_session_min': 120}

# Discrétisation de l'âge : tranches [18, 25[, [25, 35[, ...
TRANCHES_AGE = {'bornes': [18, 25, 35, 45, 55, 100],
 'etiquettes': ['18-24', '25-34', '35-44', '45-54', '55 et plus']}

# Modalités attendues (libellé exact dans le formulaire) et codes courts
MODALITES = {'statut': ['Étudiant(e)', 'En emploi', 'Sans emploi, retraité(e) ou autre'],
 'zone_habitation': ['Dans une grande ville ou son agglomération (plus de 100 000 habitants)',
                     'Dans une ville moyenne ou une petite ville',
                     'Dans une commune rurale'],
 'abonne_prime': ['Oui, j’ai un abonnement Amazon Prime',
                  'Non, je n’ai pas d’abonnement Amazon Prime'],
 'appareil_principal': ['Principalement un smartphone',
                        'Principalement un ordinateur',
                        'Les deux à peu près autant'],
 'frequence_utilisation': ['Presque tous les jours',
                           'Plusieurs fois par mois',
                           'Environ une fois par mois',
                           'Quelques fois par an']}
CODES = {'statut': {'Étudiant(e)': 'etudiant',
            'En emploi': 'emploi',
            'Sans emploi, retraité(e) ou autre': 'sans_emploi_autre'},
 'zone_habitation': {'Dans une grande ville ou son agglomération (plus de 100 000 habitants)': 'grande_ville',
                     'Dans une ville moyenne ou une petite ville': 'ville_moyenne',
                     'Dans une commune rurale': 'rural'},
 'abonne_prime': {'Oui, j’ai un abonnement Amazon Prime': 'prime',
                  'Non, je n’ai pas d’abonnement Amazon Prime': 'sans_prime'},
 'appareil_principal': {'Principalement un smartphone': 'smartphone',
                        'Principalement un ordinateur': 'ordinateur',
                        'Les deux à peu près autant': 'les_deux'},
 'frequence_utilisation': {'Presque tous les jours': 'quotidienne',
                           'Plusieurs fois par mois': 'plusieurs_par_mois',
                           'Environ une fois par mois': 'mensuelle',
                           'Quelques fois par an': 'occasionnelle'}}
ORDRES = {'zone_habitation': ['rural', 'ville_moyenne', 'grande_ville'],
 'frequence_utilisation': ['occasionnelle', 'mensuelle', 'plusieurs_par_mois', 'quotidienne']}

# Objectifs de collecte (pour le suivi)
OBJECTIFS = {
    "total": 100,                 # objectif de réponses exploitables
    "minimum": 60,                # en dessous, le projet reste possible mais fragile
    "premiere_livraison": 30,     # Validation 1
    "part_non_etudiants": 0.3,   # diversité : au moins 30 % de personnes qui ne sont pas étudiantes
    "part_min_par_formule": 0.25,  # abonnés Prime et non-abonnés : au moins 25 % chacun
}

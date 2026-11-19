"""
generer_exemple_factice.py : fabrique un FAUX export Google Sheets pour tester le code.

Les données sont inventées : ne tirer AUCUNE conclusion de ce fichier.
Il sert uniquement à vérifier que le code fonctionne.

"""

import csv
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Permet d'écrire « from src.config import ... » même quand on lance ce script depuis tests/.
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from src.config import (  # noqa: E402
    CODES_REPONSES,
    DOSSIER_DONNEES_BRUTES,
    ENCODAGE_CSV,
    FORMAT_DATE,
    FORMAT_HORODATEUR,
    NOMS_COLONNES_DATAFRAME,
    SEPARATEUR_CSV,
    VARIABLES_GRILLE_EVALUATION,
)
from src.collecte import noms_colonnes_csv_attendus  # noqa: E402

# ----------------------------------------------------------------------------------------
# PARAMÈTRES DU SCRIPT
# ----------------------------------------------------------------------------------------

NB_SOUMISSIONS = 120       # nombre de soumissions inventées
GRAINE = 42                # même graine = même fichier à chaque exécution (résultat reproductible)
FICHIER_SORTIE = DOSSIER_DONNEES_BRUTES / "exemple_factice.csv"
DATE_FIN_COLLECTE = datetime(2026, 11, 18, 18, 0, 0)  # dernière soumission possible
DUREE_COLLECTE_JOURS = 8

COMMENTAIRES_POSITIFS = [
    "Livraison rapide et large choix.",
    "Les prix sont souvent intéressants.",
    "Pratique pour les retours.",
    "Le suivi de colis est clair.",
    "Tout est disponible au même endroit.",
]
COMMENTAIRES_NEGATIFS = [
    "Trop de publicités dans les résultats de recherche.",
    "Les avis sont parfois peu fiables.",
    "Le service client est difficile à joindre.",
    "Des retards de livraison en période de fêtes.",
    "Les retours sont parfois compliqués.",
]


# ----------------------------------------------------------------------------------------
# FABRICATION D'UNE SOUMISSION
# ----------------------------------------------------------------------------------------

def limiter(valeur, minimum, maximum):
    """Ramène une valeur dans l'intervalle [minimum, maximum]."""
    return max(minimum, min(maximum, valeur))


def libelle(variable, code):
    """Retrouve le texte de la réponse affichée dans le formulaire à partir de son code."""
    for texte, code_reponse in CODES_REPONSES[variable].items():
        if code_reponse == code:
            return texte
    raise KeyError((variable, code))


def soumission_aleatoire(hasard):
    """Fabrique une soumission plausible, sous forme de dictionnaire {variable: valeur}."""
    horodateur = DATE_FIN_COLLECTE - timedelta(
        seconds=hasard.randint(0, DUREE_COLLECTE_JOURS * 24 * 3600)
    )

    age = int(limiter(round(hasard.gauss(32, 11)), 18, 75))
    statut = hasard.choices(["etudiant", "emploi", "sans_emploi_autre"], weights=[40, 50, 10])[0]
    zone = hasard.choices(["grande_ville", "ville_moyenne", "rural"], weights=[45, 35, 20])[0]
    aisance = int(limiter(round(hasard.gauss(4.2, 0.8)), 1, 5))
    abonnement = hasard.choices(["avec_abonnement", "sans_abonnement"], weights=[55, 45])[0]
    equipement = hasard.choices(["smartphone", "ordinateur", "les_deux"], weights=[45, 20, 35])[0]
    frequence = hasard.choices(
        ["quotidienne", "plusieurs_par_mois", "mensuelle", "occasionnelle"],
        weights=[10, 35, 30, 25],
    )[0]

    # Nombre de commandes sur 12 mois : dépend un peu de la fréquence d'utilisation.
    moyenne_commandes = {"quotidienne": 40, "plusieurs_par_mois": 18, "mensuelle": 8, "occasionnelle": 3}[frequence]
    commandes = max(0, round(hasard.gauss(moyenne_commandes, moyenne_commandes / 2)))
    if hasard.random() < 0.03:
        commandes = 0

    duree = int(limiter(round(hasard.lognormvariate(2.6, 0.6)), 1, 120))
    problemes = sum(hasard.random() < 0.07 for _ in range(commandes))

    # Date de dernière commande : cohérente avec le nombre de commandes.
    if commandes == 0:
        jours_depuis = hasard.randint(366, 900)
    else:
        jours_depuis = int(limiter(hasard.expovariate(commandes / 365), 0, 364))
    date_commande = horodateur.date() - timedelta(days=jours_depuis)

    # Évaluations : une « humeur » commune + un peu de bruit par critère.
    humeur = hasard.gauss(3.9, 0.8) - 0.4 * (problemes > 0)
    criteres = {
        variable: int(limiter(round(humeur + hasard.gauss(0, 0.6)), 1, 5))
        for variable in VARIABLES_GRILLE_EVALUATION
    }
    satisfaction = int(limiter(round(humeur + hasard.gauss(0, 0.4)), 1, 5))
    intention = int(limiter(round(satisfaction + hasard.gauss(0, 0.5)), 1, 5))

    # Note du service client : facultative, vide pour environ 55 % des répondants.
    note_assistance = ""
    if hasard.random() < 0.45:
        note_assistance = int(limiter(round(humeur + hasard.gauss(-0.2, 0.9)), 1, 5))

    # Commentaires libres : facultatifs, vides pour environ 40 % des répondants.
    points_forts = hasard.choice(COMMENTAIRES_POSITIFS) if hasard.random() < 0.6 else ""
    points_faibles = hasard.choice(COMMENTAIRES_NEGATIFS) if hasard.random() < 0.6 else ""

    valeurs = {
        "horodateur": horodateur.strftime(FORMAT_HORODATEUR),
        "age": age,
        "statut_professionnel": libelle("statut_professionnel", statut),
        "zone_residence": libelle("zone_residence", zone),
        "aisance_numerique": aisance,
        "abonnement": libelle("abonnement", abonnement),
        "satisfaction_globale": satisfaction,
        "intention_reutilisation": intention,
        "equipement_numerique": libelle("equipement_numerique", equipement),
        "frequence_utilisation": libelle("frequence_utilisation", frequence),
        "nombre_commandes_12_mois": commandes,
        "duree_session_minutes": duree,
        "nombre_problemes_12_mois": problemes,
        "date_derniere_commande": date_commande.strftime(FORMAT_DATE),
        "note_assistance": note_assistance,
        "points_forts": points_forts,
        "points_faibles": points_faibles,
    }
    valeurs.update(criteres)
    return valeurs


# ----------------------------------------------------------------------------------------
# ANOMALIES VOLONTAIRES
# ----------------------------------------------------------------------------------------

def injecter_anomalies(soumissions):
    """Abîme quelques lignes (positions fixes) et renvoie la liste des anomalies créées."""
    anomalies = []

    def noter(position, description):
        anomalies.append((position, description))

    # 1. Âge hors plage (le vrai formulaire l'interdit : on teste que le code le repère quand même).
    soumissions[7]["age"] = 150
    noter(7, "age = 150 (hors de la plage 18 à 99)")

    # 2. Date de dernière commande postérieure à la date de soumission du questionnaire.
    horodateur = datetime.strptime(soumissions[23]["horodateur"], FORMAT_HORODATEUR)
    soumissions[23]["date_derniere_commande"] = (horodateur.date() + timedelta(days=10)).strftime(FORMAT_DATE)
    noter(23, "date_derniere_commande postérieure à l'horodateur")

    # 3. Plus de commandes avec problème que de commandes.
    soumissions[41]["nombre_commandes_12_mois"] = 2
    soumissions[41]["nombre_problemes_12_mois"] = 5
    noter(41, "nombre_problemes_12_mois (5) > nombre_commandes_12_mois (2)")

    # 4. Adresse e-mail dans un commentaire.
    soumissions[58]["points_faibles"] = "Contactez-moi : jean.dupont@exemple.fr pour plus de détails."
    noter(58, "adresse e-mail dans points_faibles")

    # 5. Numéro de téléphone dans un commentaire.
    soumissions[77]["points_forts"] = "Super service, appelez-moi au 06 12 34 56 78."
    noter(77, "numéro de téléphone dans points_forts")

    # 6. Zéro commande mais dernière commande très récente.
    horodateur = datetime.strptime(soumissions[90]["horodateur"], FORMAT_HORODATEUR)
    soumissions[90]["nombre_commandes_12_mois"] = 0
    soumissions[90]["nombre_problemes_12_mois"] = 0
    soumissions[90]["date_derniere_commande"] = (horodateur.date() - timedelta(days=15)).strftime(FORMAT_DATE)
    noter(90, "0 commande mais dernière commande il y a 15 jours")

    # 7. Des commandes mais dernière commande il y a plus d'un an.
    horodateur = datetime.strptime(soumissions[102]["horodateur"], FORMAT_HORODATEUR)
    soumissions[102]["nombre_commandes_12_mois"] = 12
    soumissions[102]["nombre_problemes_12_mois"] = 0
    soumissions[102]["date_derniere_commande"] = (horodateur.date() - timedelta(days=500)).strftime(FORMAT_DATE)
    noter(102, "12 commandes mais dernière commande il y a 500 jours")

    return anomalies


# ----------------------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------------------

def main():
    hasard = random.Random(GRAINE)
    intitules = noms_colonnes_csv_attendus()

    soumissions = [soumission_aleatoire(hasard) for _ in range(NB_SOUMISSIONS)]
    # Google Forms enregistre les soumissions dans l'ordre d'arrivée : on trie par date.
    soumissions.sort(
        key=lambda soumission: datetime.strptime(soumission["horodateur"], FORMAT_HORODATEUR)
    )
    anomalies = injecter_anomalies(soumissions)

    DOSSIER_DONNEES_BRUTES.mkdir(parents=True, exist_ok=True)
    with open(FICHIER_SORTIE, "w", encoding=ENCODAGE_CSV, newline="") as fichier:
        writer = csv.writer(fichier, delimiter=SEPARATEUR_CSV)
        writer.writerow(intitules)
        for soumission in soumissions:
            writer.writerow([soumission[nom] for nom in NOMS_COLONNES_DATAFRAME])

    print(f"Fichier écrit : {FICHIER_SORTIE}")
    print(f"{len(soumissions)} soumissions inventées, {len(intitules)} colonnes.")
    print("Anomalies volontaires (position = index pandas, dans Excel ou Sheets : ligne = position + 2) :")
    for position, description in anomalies:
        print(f"  - position {position} : {description}")


if __name__ == "__main__":
    main()
